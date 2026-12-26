"""End-to-end bench over OpenAI-compatible HTTP APIs (issue #532).

Strata and Magnitude are applications that only expose an HTTP API and speculate on their own, so
the token-level benches (bench_llama_cpp.py, bench_competitors.py) cannot time them. This script
times every engine the same way from the client: streamed chat completion, temperature 0, fixed
max_tokens, the same prompts.

  * TTFT   = seconds from sending the request to the first streamed delta with text.
  * decode = (completion tokens - 1) / (time of last delta - time of first delta), tokens/s.
             Completion tokens come from the `usage` chunk when the engine sends it, otherwise from
             the number of text deltas (recorded per run as `token_source`).
  * Thinking is switched off in every request (`chat_template_kwargs.enable_thinking=false`) so every
    engine answers directly; the first text of each run is stored to show it did.
  * Drafting is recorded per engine: whether speculation was on, and whether it can be turned off.

Engines: torchnative (api_server_torchnative.py, started here), llamacpp (llama-server, started
here), magnitude (`magnitude serve`, started here if not already up), strata (connect to a running
server; it is never started here). An engine that cannot run here is recorded with `status:
skipped` and the reason, never a number from another task.

Model: Qwen3.5-0.8B. It is the smallest model that Magnitude (its families start at Qwen 3.5),
llama.cpp and torchnative (transformers qwen3_5) all load. Strata ships only 35B-class MoE packs
(Qwen3.6/3.8, Ornith, Hy4, Inkling), so no common model exists with it. The weights differ by
engine: torchnative reads the Hugging Face float checkpoint, the other engines read the same
Q8_0 GGUF. Both are recorded in the output.

Smoke: python bench_api.py --smoke      (a few tokens, one prompt, no stored numbers of record)
Full:  python bench_api.py --out tests/bench/results_api.json   (nightly quiet window)
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "AGENTS.md").is_file())
CACHES = Path(os.environ.get("TORCHNATIVE_CACHES", "")) if os.environ.get("TORCHNATIVE_CACHES") else None
if CACHES is None or not CACHES.is_dir():
    CACHES = next((c for c in [ROOT / ".caches", *[p.parent / ".caches" for p in ROOT.parents]] if c.is_dir()),
                  ROOT / ".caches")

ENGINES = ["torchnative", "llamacpp", "magnitude", "strata"]
HF_MODEL = "Qwen/Qwen3.5-0.8B"
GGUF_REPO = "ggml-org/Qwen3.5-0.8B-GGUF"
GGUF_FILE = "Qwen3.5-0.8B-Q8_0.gguf"
MAGNITUDE_ID = f"hf:{GGUF_REPO}/{GGUF_FILE}"
PROMPTS = [
    "Explain in simple words why the sky is blue.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "List five practical tips for learning a new programming language.",
]


def default_gguf():
    """The Q8_0 GGUF in the bench cache, else the copy `magnitude models pull` already downloaded."""
    own = CACHES / "gguf" / GGUF_FILE
    if own.is_file():
        return str(own)
    hub = Path.home() / ".magnitude" / "models" / "hub" / "models--ggml-org--Qwen3.5-0.8B-GGUF" / "snapshots"
    return str(next(hub.glob("*/" + GGUF_FILE), own)) if hub.is_dir() else str(own)


class Skip(Exception):
    pass


def http_json(url, timeout=5.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def wait_up(url, seconds, proc=None):
    end = time.time() + seconds
    while time.time() < end:
        if proc is not None and proc.poll() is not None:
            raise Skip(f"server exited with code {proc.returncode} before it was ready")
        try:
            return http_json(url, 2.0)
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(1.0)
    raise Skip(f"server not ready at {url} after {seconds:.0f}s")


def stream_chat(base, model, prompt, max_tokens, timeout=600.0):
    """One streamed greedy chat completion; returns the client-side timing record."""
    body = json.dumps({
        "model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
        "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(base + "/chat/completions", data=body, headers={
        "Content-Type": "application/json", "Authorization": "Bearer none"})
    t0 = time.perf_counter()
    first = last = None
    deltas, usage, text = 0, None, []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if piece:
                    now = time.perf_counter()
                    first = first if first is not None else now
                    last = now
                    deltas += 1
                    text.append(piece)
    if first is None:
        raise RuntimeError("no text in the stream")
    if usage and usage.get("completion_tokens"):
        n, src = int(usage["completion_tokens"]), "usage"
    else:
        n, src = deltas, "deltas"
    span = last - first
    return {"ttft_s": first - t0, "completion_tokens": n, "token_source": src, "deltas": deltas,
            "decode_tok_s": (n - 1) / span if span > 0 and n > 1 else None,
            "total_s": last - t0, "text": "".join(text)[:200]}


class Backend:
    name = ""

    def __init__(self, args):
        self.args = args
        self.proc = None
        self.started = False

    def start(self):
        raise NotImplementedError

    def stop(self):
        if self.proc is not None and self.started:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def spawn(self, cmd, env=None):
        log = open(self.args.log_dir / f"api-{self.name}.log", "w")
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
        self.started = True


class TorchNative(Backend):
    name = "torchnative"

    def start(self):
        a = self.args
        py = a.python
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "torchnative" / "python"),
                                                           os.environ.get("PYTHONPATH", "")]),
                   HF_HOME=str(CACHES / "hf-home"), HF_HUB_OFFLINE="1", TORCH_USE_RTLD_GLOBAL="1")
        probe = subprocess.run([py, "-I", "-c", "import sys; sys.path.insert(0, sys.argv[1]); import torchnative, "
                                "torch; print(torch.__file__)", str(ROOT / "torchnative" / "python")],
                               capture_output=True, text=True, env=env)
        if probe.returncode != 0:
            raise Skip("import torchnative failed in " + py + ": " + probe.stderr.strip().splitlines()[-1][:200])
        tfile = probe.stdout.strip()
        self.shim = str(ROOT) in tfile
        if not self.shim and not a.allow_upstream_torch:
            raise Skip("the torchnative shim is not built or installed here: `import torch` resolves to "
                       f"upstream ({tfile}); build the wheel in CI, or pass --allow-upstream-torch to check "
                       "the server code only (labelled torchnative-upstream-torch, not a torchnative number)")
        if not self.shim:
            self.name = "torchnative-upstream-torch"
        cmd = [py, str(HERE / "api_server_torchnative.py"), "--model", a.hf_model, "--port", str(a.tn_port),
               "--device", a.tn_device]
        self.spawn(cmd, env)
        self.base = f"http://127.0.0.1:{a.tn_port}/v1"
        health = wait_up(f"http://127.0.0.1:{a.tn_port}/health", a.start_timeout, self.proc)
        self.model = a.hf_model
        return {"base_url": self.base, "model": self.model, "weights": f"{a.hf_model} (HF checkpoint, float32)",
                "device": a.tn_device, "torch_file": health.get("torch_file"), "shim": self.shim,
                "drafting": {"on": False, "can_turn_off": True, "note": "no speculative decoding in generate"}}


class LlamaCpp(Backend):
    name = "llamacpp"

    def start(self):
        a = self.args
        server = a.llama_server or shutil.which("llama-server")
        if not server or not Path(server).is_file():
            raise Skip("llama-server not found (pass --llama-server)")
        gguf = Path(a.gguf)
        if not gguf.is_file():
            raise Skip(f"GGUF not found: {gguf}")
        cmd = [server, "-m", str(gguf), "--port", str(a.ll_port), "--host", "127.0.0.1", "-ngl", "99",
               "--parallel", "1", "--no-webui", "--reasoning-budget", "0"]
        self.spawn(cmd)
        self.base = f"http://127.0.0.1:{a.ll_port}/v1"
        wait_up(f"http://127.0.0.1:{a.ll_port}/health", a.start_timeout, self.proc)
        self.model = "default"
        return {"base_url": self.base, "model": gguf.name, "weights": f"{GGUF_REPO}:{GGUF_FILE}",
                "server": server, "drafting": {"on": False, "can_turn_off": True,
                                               "note": "llama-server speculates only when given a draft model (-md) "
                                                       "or a --spec-type; none given"}}


class Magnitude(Backend):
    name = "magnitude"

    def cli(self, *argv):
        return subprocess.run([self.exe, *argv], capture_output=True, text=True, timeout=600)

    def start(self):
        a = self.args
        self.exe = a.magnitude or shutil.which("magnitude") or str(Path.home() / ".magnitude" / "bin" / "magnitude")
        if not Path(self.exe).is_file():
            raise Skip("magnitude CLI not installed (curl -fsSL https://magnitude.dev/install.sh | sh installs it "
                       "under ~/.magnitude, no sudo)")
        try:
            http_json("http://127.0.0.1:10100/health", 2.0)
        except (urllib.error.URLError, OSError):
            self.spawn([self.exe, "serve"])
            wait_up("http://127.0.0.1:10100/health", a.start_timeout, self.proc)
            # health answers before the engine is installed on a first start
            for _ in range(int(a.start_timeout)):
                st = self.cli("models", "list")
                if "Assessment: Complete" in st.stdout:
                    break
                time.sleep(1)
        listing = self.cli("models", "list").stdout
        if GGUF_FILE not in listing:
            r = self.cli("models", "pull", f"{GGUF_REPO}:Q8_0", "--drafter", a.magnitude_drafter)
            if r.returncode != 0:
                raise Skip("magnitude models pull failed: " + (r.stdout + r.stderr).strip()[-200:])
        else:
            r = self.cli("models", "drafter", MAGNITUDE_ID, a.magnitude_drafter)
        deadline = time.time() + a.start_timeout * 10
        while time.time() < deadline:
            listing = self.cli("models", "list").stdout
            row = next((ln for ln in listing.splitlines() if GGUF_FILE in ln), "")
            if "Downloading" not in row and row:
                break
            time.sleep(3)
        r = self.cli("models", "load", MAGNITUDE_ID)
        if r.returncode != 0:
            raise Skip("magnitude models load failed: " + (r.stdout + r.stderr).strip()[-200:])
        self.base = "http://127.0.0.1:10100/inference/v1"
        self.model = MAGNITUDE_ID
        shown = self.cli("models", "show", MAGNITUDE_ID).stdout
        off = a.magnitude_drafter == "none"
        return {"base_url": self.base, "model": MAGNITUDE_ID, "weights": f"{GGUF_REPO}:{GGUF_FILE}",
                "drafting": {"on": not off, "can_turn_off": True, "requested": a.magnitude_drafter,
                             "note": "per-model drafter set with `magnitude models drafter <id> none|auto`; "
                                     "the API does not report whether a draft was used",
                             "show": shown.strip()[:400]}}


class Strata(Backend):
    name = "strata"

    def start(self):
        a = self.args
        try:
            http_json(a.strata_url + "/models", 2.0)
        except (urllib.error.URLError, OSError, ValueError):
            have = shutil.which("strata") or (Path.home() / ".local" / "bin" / "strata").is_file()
            raise Skip("no Strata server at " + a.strata_url + ("" if have else " and `strata` is not installed")
                       + ". Not installed here: its packs are 35B-class MoE models (Qwen3.6-35B-A3B and up, "
                         "11 to 100+ GB) and this Mac has 16 GB, and it has no pack for Qwen3.5-0.8B or any "
                         "Qwen3 under 30B. To measure it on a bigger machine start `strata launch` and pass "
                         "--strata-url and --strata-model")
        self.base = a.strata_url
        data = http_json(a.strata_url + "/models").get("data") or []
        self.model = a.strata_model or (data[0]["id"] if data else "default")
        return {"base_url": self.base, "model": self.model, "weights": "Strata pack (not the common model)",
                "model_mismatch": True,
                "drafting": {"on": True, "can_turn_off": "unverified",
                             "note": "MTP / DFlash2 drafter on by default; `--spec N` in the pack config sets the "
                                     "window, off is not documented as a switch"}}


BACKENDS = {"torchnative": TorchNative, "llamacpp": LlamaCpp, "magnitude": Magnitude, "strata": Strata}


def summarize(runs):
    def med(xs):
        xs = sorted(x for x in xs if x is not None)
        return xs[len(xs) // 2] if xs else None
    return {"ttft_s_median": med([r["ttft_s"] for r in runs]),
            "decode_tok_s_median": med([r["decode_tok_s"] for r in runs]), "runs": len(runs)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--engines", default=",".join(ENGINES))
    ap.add_argument("--smoke", action="store_true", help="8 tokens, one prompt, one run, no warm-up")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--python", default=str(CACHES / "bench-venv" / "bin" / "python"))
    ap.add_argument("--hf-model", default=HF_MODEL)
    ap.add_argument("--gguf", default=default_gguf())
    ap.add_argument("--llama-server", default=str(CACHES / "llama-server-build" / "bin" / "llama-server"))
    ap.add_argument("--magnitude", default=None)
    ap.add_argument("--magnitude-drafter", choices=["none", "auto"], default="none")
    ap.add_argument("--strata-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--strata-model", default=None)
    ap.add_argument("--tn-device", default="cpu")
    ap.add_argument("--allow-upstream-torch", action="store_true")
    ap.add_argument("--tn-port", type=int, default=8191)
    ap.add_argument("--ll-port", type=int, default=8192)
    ap.add_argument("--start-timeout", type=float, default=300.0)
    ap.add_argument("--log-dir", default=str(CACHES / "bench-api-logs"))
    args = ap.parse_args()
    args.log_dir = Path(args.log_dir)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        args.max_tokens, args.runs, args.warmup, prompts = 8, 1, 0, PROMPTS[:1]
    else:
        prompts = PROMPTS

    result = {"model": "Qwen3.5-0.8B", "smoke": args.smoke, "max_tokens": args.max_tokens, "temperature": 0,
              "prompts": prompts, "runs_per_prompt": args.runs, "warmup": args.warmup,
              "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "loadavg": os.getloadavg(), "engines": {}}
    for name in [e for e in args.engines.split(",") if e]:
        be = BACKENDS[name](args)
        entry = {}
        try:
            entry.update(be.start())
            runs = []
            for _ in range(args.warmup):
                stream_chat(be.base, be.model, prompts[0], args.max_tokens)
            for p in prompts:
                for _ in range(args.runs):
                    r = stream_chat(be.base, be.model, p, args.max_tokens)
                    r["prompt"] = p
                    runs.append(r)
            entry.update(status="ok", summary=summarize(runs), runs=runs)
        except Skip as e:
            entry.update(status="skipped", skip_reason=str(e))
        except Exception as e:  # a failing engine must not hide the others
            entry.update(status="failed", error=f"{type(e).__name__}: {e}")
        finally:
            be.stop()
        result["engines"][be.name if entry.get("status") == "ok" else name] = entry
        print(f"{name}: {entry['status']}" + (f" ({entry.get('skip_reason') or entry.get('error')})"
                                               if entry["status"] != "ok" else
                                               f" ttft {entry['summary']['ttft_s_median']:.3f}s "
                                               f"decode {entry['summary']['decode_tok_s_median']} tok/s"), flush=True)
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
