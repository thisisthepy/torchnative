"""`torch.Event` on mps and cpu answers as upstream's does (SPEC S3.5, issue #146).

transformers 5.18 defers its stop check on `mps` by one step
(`generation/utils.py`, `StopCheck`): it keeps two slots of a host bool, a
host token buffer and `torch.Event(device=input_ids.device, blocking=True)`,
copies into them with `non_blocking=True`, calls `record()`, and
`synchronize()`s the other slot's event before reading it. With `Event.record`
a shim placeholder, every `generate` on mps under 5.18 stopped at that call
(test_stream on transformers 5.18.0: 5 FAIL, all `Event.record`).

The suites here:
1. The observable answers (device, `query()` before and after `record()`,
   `synchronize()`, `wait()`, the `elapsed_time` error, `record()` on cpu
   raising) are collected in a child running the shim and in a child running
   upstream, and must be equal.
2. `synchronize()` after `record()` drains the Metal queue: the child counts
   calls to `torch._C._shim_metal_synchronize`. An unrecorded event does not.
3. The `StopCheck` pattern itself, without transformers (the gate's
   transformers is 5.15.1, which never takes that path): tokens computed on
   mps, copied non-blocking into two rotating host slots, read one step late
   after `synchronize()`. Every token must arrive, equal to upstream's.
4. Devices other than mps and cpu refuse by name at `record()`.

What this cannot find: whether `synchronize()` waits for work that a host
read would not already have waited for. Every host read in this shim
(`.cpu()`, `.item()`, `copy_` to cpu) already completes the work it reads, so
no Python-visible value depends on the drain; (2) only shows the drain is
called.
"""

import json
import os
import subprocess
import sys

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")

from test_shim import _C
import _skip


_REPO_ROOT = str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents
                      if (p / "AGENTS.md").is_file()))
_VENDOR_DIR = os.path.join(_REPO_ROOT, "torchnative", "python")

_ANSWERS = r"""
import json, sys
A = json.loads(sys.argv[1])
import torch
assert hasattr(torch._C, "_aten_implemented") == A["shim"], "wrong torch in this child"

def attempt(fn):
    try:
        return ["ok", fn()]
    except Exception as e:
        return [type(e).__name__, str(e).splitlines()[0]]

out = {}
out["default_device"] = str(torch.Event().device.type)
e = torch.Event(device="mps", blocking=True)
out["mps_device"] = str(e.device)
out["mps_query_unrecorded"] = attempt(e.query)
x = torch.arange(1024, dtype=torch.float32).to("mps") * 3
out["mps_record"] = attempt(lambda: e.record())
out["mps_synchronize"] = attempt(lambda: e.synchronize())
out["mps_query_recorded"] = attempt(e.query)
out["mps_wait"] = attempt(lambda: e.wait())
out["mps_value"] = float(x.sum().cpu())
f = torch.Event(device="mps")
out["mps_elapsed_untimed"] = attempt(lambda: e.elapsed_time(f))
c = torch.Event(device="cpu")
out["cpu_device"] = str(c.device)
out["cpu_query"] = attempt(c.query)
out["cpu_synchronize_unrecorded"] = attempt(lambda: c.synchronize())
out["cpu_record"] = attempt(lambda: c.record())
print(json.dumps(out))
"""

_DRAIN = r"""
import json
import torch
assert hasattr(torch._C, "_aten_implemented"), "not the shim"
calls = [0]
real = torch._C._shim_metal_synchronize
def counting():
    calls[0] += 1
    return real()
torch._C._shim_metal_synchronize = counting
out = {}
e = torch.Event(device="mps", blocking=True)
e.synchronize()
out["unrecorded"] = calls[0]
x = torch.ones(4096).to("mps") * 2
e.record()
e.synchronize()
out["recorded"] = calls[0]
print(json.dumps(out))
"""

_STOPCHECK = r"""
import json, sys
from collections import deque
A = json.loads(sys.argv[1])
import torch
assert hasattr(torch._C, "_aten_implemented") == A["shim"], "wrong torch in this child"
dev = torch.device("mps")
slots = deque((torch.zeros((), dtype=torch.bool), torch.zeros(2, dtype=torch.long),
               torch.Event(device=dev, blocking=True)) for _ in range(2))
streamed = []
state = torch.tensor([3, 7], dtype=torch.long).to(dev)
unfinished = torch.tensor([1, 1], dtype=torch.long).to(dev)
first = True
for step in range(12):
    state = state * 2 + 1
    unfinished = unfinished * (state > 0).long()
    should_stop, tokens_cpu, done = slots[0]
    should_stop.copy_(unfinished.max() == 0, non_blocking=True)
    tokens_cpu.copy_(state, non_blocking=True)
    done.record()
    slots.rotate()
    should_stop_before, tokens_before, done_before = slots[0]
    done_before.synchronize()
    if not first:
        streamed.append(tokens_before.clone().tolist())
    first = False
for *_, done in slots:
    done.synchronize()
streamed.append(slots[1][1].clone().tolist())
print(json.dumps(streamed))
"""


def _run(script, upstream, payload=None):
    env = dict(os.environ)
    env.pop("TORCH_C_ARTEFACT", None)
    if upstream:
        env.pop("PYTHONPATH", None)
        env.pop("TORCH_USE_RTLD_GLOBAL", None)
    else:
        env["PYTHONPATH"] = _VENDOR_DIR
        env["TORCH_USE_RTLD_GLOBAL"] = "1"
    args = [sys.executable, "-c", script]
    if payload is not None:
        args.append(json.dumps(payload))
    proc = subprocess.run(args, capture_output=True, text=True, timeout=600, env=env,
                          cwd=os.path.dirname(os.path.abspath(__file__)))
    lines = proc.stdout.strip().splitlines()
    assert lines, "child produced no JSON (rc=%d):\n%s" % (proc.returncode, proc.stderr[-3000:])
    return json.loads(lines[-1])


def _mps_or_skip(what):
    if not os.path.isfile(os.path.join(_VENDOR_DIR, "torch", "_C.abi3.so")):
        _skip.skip("   (skipped %s: no vendored shim at %s -- run scripts/vendor/install_shim.sh)"
                   % (what, _VENDOR_DIR))
        return False
    try:
        _C._aten_dispatch("aten.ones.default", [1], device=_C.device("mps"))
    except (NotImplementedError, RuntimeError) as e:
        _skip.skip("   (skipped %s: no mps device on this machine -- %s)"
                   % (what, str(e).splitlines()[0]))
        return False
    return True


def _upstream_mps_or_skip(what):
    probe = _run("import torch, json; print(json.dumps(torch.backends.mps.is_available()))",
                 upstream=True)
    if not probe:
        _skip.skip("   (skipped %s: upstream torch sees no mps here)" % what)
        return False
    return True


def test_event_answers_as_upstream_on_mps_and_cpu():
    if not _mps_or_skip("torch.Event answers") or not _upstream_mps_or_skip("torch.Event answers"):
        return
    want = _run(_ANSWERS, upstream=True, payload={"shim": False})
    got = _run(_ANSWERS, upstream=False, payload={"shim": True})
    assert want["mps_record"][0] == "ok" and want["cpu_record"][0] == "RuntimeError", want
    diff = {k: (got.get(k), want[k]) for k in want if got.get(k) != want[k]}
    assert not diff, "shim differs from upstream: %s" % json.dumps(diff, indent=1)


def test_synchronize_drains_the_metal_queue():
    if not _mps_or_skip("Event.synchronize drain"):
        return
    got = _run(_DRAIN, upstream=False)
    assert got == {"unrecorded": 0, "recorded": 1}, got


def test_the_deferred_stop_check_pattern_streams_every_token():
    if not _mps_or_skip("StopCheck pattern") or not _upstream_mps_or_skip("StopCheck pattern"):
        return
    want = _run(_STOPCHECK, upstream=True, payload={"shim": False})
    got = _run(_STOPCHECK, upstream=False, payload={"shim": True})
    assert len(want) == 12, want
    assert got == want, "streamed tokens differ:\nshim     %s\nupstream %s" % (got, want)


def test_other_devices_refuse_by_name():
    if not _mps_or_skip("Event refusal"):
        return
    script = r"""
import json, torch
assert hasattr(torch._C, "_aten_implemented"), "not the shim"
e = torch.Event(device="cuda")
out = {"device": str(e.device)}
for name in ("record", "synchronize", "wait"):
    try:
        getattr(e, name)()
        out[name] = "returned"
    except NotImplementedError as x:
        out[name] = str(x).splitlines()[0]
print(json.dumps(out))
"""
    got = _run(script, upstream=False)
    assert got["device"] == "cuda", got
    for name in ("record", "synchronize", "wait"):
        msg = got[name]
        assert "Event.%s" % name in msg and "cuda" in msg, (name, msg)


def _main():
    items = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_")]
    failures = _skip.run_tests(items, suite="test_mpsevent")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
