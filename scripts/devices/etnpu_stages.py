"""Per-stage time and memory of the common task through `.to(device.npu)` on ExecuTorch (#443).

The Flip4 measurement of 2026-11-30 (issue #443, comment 7264281338) came from a scratch script
that no longer exists. This is that harness kept in the repository, so the rerun after #443's
step 1-4 changes measures the same stages the same way:

    from_pretrained, torch.export.export, exir.to_edge_transform_and_lower,
    EdgeProgramManager.to_executorch, ExecutorchProgramManager.buffer, torch._C._et_load,
    generate #1 (includes every lowering) and generate #2 (the lowered model).

For each stage: seconds, the process RSS before, at its peak and after (VmRSS sampled every 20 ms
from /proc/self/status), and MemAvailable after (/proc/meminfo). Where /proc is missing (macOS) the
RSS columns say so and the peak is the process high-water mark from getrusage. Both generates are
compared with the reference ids. The JSON also keeps the `.to(npu)` report's cache fields
(cache_lens, cache_refills, delegated_subgraphs, left_outside_delegate, attention, rope).

Measurement only; it changes nothing in torchnative. Usage, on the host or on the device:

    python scripts/devices/etnpu_stages.py <reference.json> <out.json>

reference.json is examples/android's (`model`, `prompt`, `ids`). Run it alone, after `uptime`
(AGENTS.md rule 8). It prints `STAGE <name> <seconds>` lines, one `GENERATE` line per call and
`STAGES_DONE` at the end; its exit code is 0 only when both generates agree with the reference.
"""

import json
import os
import resource
import sys
import threading
import time

import torch

assert hasattr(torch._C, "_aten_implemented"), "not the shim: " + torch.__file__

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from torchnative._vendor.executorch import exir  # noqa: E402
from torchnative._vendor.executorch.exir.program import _program as prog  # noqa: E402
from torchnative.export import et_device  # noqa: E402

PROC = os.path.exists("/proc/self/status")


def _rss_mb():
    if not PROC:
        return None
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024)
    return None


def _available_mb():
    if not os.path.exists("/proc/meminfo"):
        return None
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return round(int(line.split()[1]) / 1024)
    return None


def _hwm_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024))


class Sampler:
    """VmRSS every 20 ms; `window()` returns the peak since the last call."""

    def __init__(self):
        self.peak = 0
        self.low_available = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        if PROC:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        n = 0
        while not self._stop.is_set():
            rss = _rss_mb()
            with self._lock:
                self.peak = max(self.peak, rss or 0)
            n += 1
            if n % 25 == 0:
                avail = _available_mb()
                if avail is not None and (self.low_available is None or avail < self.low_available):
                    self.low_available = avail
            time.sleep(0.02)

    def window(self):
        with self._lock:
            peak, self.peak = self.peak, _rss_mb() or 0
        return peak if PROC else None

    def stop(self):
        self._stop.set()


SAMPLER = Sampler()
STAGES = []
DEPTH = [0]


def measured(name, fn, *a, **k):
    nested = DEPTH[0] > 0
    before = _rss_mb()
    if not nested:
        SAMPLER.window()
    t = time.perf_counter()
    DEPTH[0] += 1
    try:
        return fn(*a, **k)
    finally:
        DEPTH[0] -= 1
        dt = time.perf_counter() - t
        row = {"stage": name, "seconds": round(dt, 2), "rss_before_mb": before,
               "rss_after_mb": _rss_mb(), "available_after_mb": _available_mb()}
        if not nested:
            row["rss_peak_mb"] = SAMPLER.window()
        STAGES.append(row)
        print("STAGE", name, round(dt, 2), flush=True)


def wrap(owner, attr, name):
    orig = getattr(owner, attr)

    def wrapped(*a, **k):
        return measured(name, orig, *a, **k)

    setattr(owner, attr, wrapped)


def main(argv):
    if len(argv) != 3:
        raise SystemExit(__doc__.split("\n\n")[2])
    ref = json.load(open(argv[1]))
    out_path = argv[2]

    # Stages inside generate #1 are timed on their own, and generate #1 also as a whole; the
    # sampler's peak is per outermost stage only, so the nested rows carry no peak.
    wrap(torch.export, "export", "torch.export.export")
    wrap(exir, "to_edge_transform_and_lower", "exir.to_edge_transform_and_lower")
    wrap(prog.EdgeProgramManager, "to_executorch", "EdgeProgramManager.to_executorch")
    buffer = prog.ExecutorchProgramManager.buffer
    prog.ExecutorchProgramManager.buffer = property(
        lambda self: measured("ExecutorchProgramManager.buffer", buffer.fget, self))
    wrap(torch._C, "_et_load", "torch._C._et_load")

    uptime = os.popen("uptime").read().strip()
    tok = AutoTokenizer.from_pretrained(ref["model"])
    model = measured("from_pretrained", AutoModelForCausalLM.from_pretrained, ref["model"],
                     dtype=torch.float32).eval()
    model, report = et_device._compile_model(model)
    inputs = tok(ref["prompt"], return_tensors="pt")
    gens = []
    for call in (1, 2):
        t = time.perf_counter()
        with torch.no_grad():
            out = measured(f"generate #{call}", model.generate, **inputs, do_sample=False,
                           max_new_tokens=len(ref["ids"]))
        s = time.perf_counter() - t
        ids = out[0, inputs["input_ids"].shape[1]:].tolist()
        gens.append({"call": call, "seconds": round(s, 2), "tok_s": round(len(ids) / s, 2),
                     "new_tokens": len(ids), "agrees": ids == ref["ids"],
                     # The ids themselves only when they differ: where they part says whether
                     # it is drift (a late token) or a defect (the first one).
                     **({} if ids == ref["ids"] else {"ids": ids})})
        print("GENERATE", gens[-1], flush=True)
    SAMPLER.stop()

    rep = json.loads(json.dumps(report, default=str))
    cache = rep.get("cache") or {}
    res = {
        "platform": sys.platform, "uptime_before": uptime, "uptime_after": os.popen("uptime").read().strip(),
        "proc_sampling": PROC, "high_water_mb": _hwm_mb(), "lowest_available_mb": SAMPLER.low_available,
        "stages": STAGES, "generate": gens,
        "cache": {k: cache.get(k) for k in ("max_cache_len", "delegated_subgraphs", "left_outside_delegate",
                                              "attention", "rope")},
        "cache_lens": rep.get("cache_lens"), "cache_refills": rep.get("cache_refills"),
        "compiles": rep.get("compiles"), "fully_delegated": rep.get("fully_delegated"),
        "report": rep,
    }
    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=1)
    print("STAGES_DONE", out_path, flush=True)
    return 0 if all(g["agrees"] for g in gens) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
