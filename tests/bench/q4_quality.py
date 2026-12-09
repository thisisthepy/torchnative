#!/usr/bin/env python3
"""Q4_0 and Q4_K quality of the shim's own module replacement on Qwen3-0.6B (issue #16).

Bench only. This file is not a gate suite (its name does not start with
``test_``) and it loads a real model, so the gate never runs it.

What it measures
================

One text (default: the first 256 tokens of Gemstone's README, the text the
numpy reference run of 2026-11-22 used, `.scratch/q4model/q4model.py`), one
forward pass per side, logits at every position. Every side runs in its own
subprocess, one after another, in the foreground:

  ``upstream``   upstream torch, float32, eager attention.  THE REFERENCE P.
  ``shim``       the shim, float32 dense.                   The stack's floor.
  ``shim_q4_0``  the shim, ``torchnative.quant.quantize_(model, "q4_0")``.
  ``shim_q4_k``  the shim, ``torchnative.quant.quantize_(model, "q4_k")``.
  ``gguf``       numpy forward whose seven projection weights per layer are
                 dequantised (gguf-py) from llama.cpp's own file
                 ``.caches/gguf/Qwen3-0.6B-Q4_K_M.gguf``; float32 activations.
  ``ref_float``  the same numpy forward on the dense weights. It must agree
                 with ``upstream`` (KL near zero); otherwise the numpy forward
                 is wrong and the ``gguf``/``ref_*`` columns mean nothing.
  ``ref_q4_0``   numpy forward, weights through gguf-py's Q4_0 writer/reader,
                 activations through Q8_0 (ggml's CPU pairing).
  ``ref_q4_k``   numpy forward, weights through the transcription of
                 llama.cpp's ``quantize_row_q4_K_ref``, activations Q8_K.

In every side ``lm_head`` (tied to the embedding) stays dense, as in the numpy
reference and ``TorchnativeConfig``'s default. ``--quantize-lm-head`` changes
that for the two shim Q4 sides only, and the JSON says so.

For each side against ``upstream``: KL(upstream || side) per position in nats,
its mean with the standard error of the mean, median, p90, max, and top-1
agreement. Paired differences (mean and standard error of the per-position
difference) for: shim_q4_k - shim_q4_0, shim_q4_0 - ref_q4_0,
shim_q4_k - ref_q4_k, shim_q4_k - gguf. Metrics are computed in float64 numpy
in the driver, never on the stack being judged.

Every torch worker asserts which torch it imported
(``hasattr(torch._C, "_aten_implemented")`` is True for the shim sides and
False for ``upstream``); the numpy sides never import torch and assert that.
Load average is recorded before and after every worker.

How to run
==========

Measurements run alone (AGENTS.md §8, §16): check ``uptime`` first, run
nothing else, or dispatch it on CI. From the main checkout (it needs the
vendored ``torchnative/python/torch/``, AGENTS.md §14.1)::

    uptime
    .caches/spike-venv/bin/python tests/bench/q4_quality.py \\
        > .scratch/q4_quality.log 2>&1; echo "EXIT=$?"

Smoke mode (2 layers, 16 tokens; checks plumbing, says nothing about quality)::

    .caches/spike-venv/bin/python tests/bench/q4_quality.py --layers 2 --tokens 16 \\
        > .scratch/q4_quality_smoke.log 2>&1; echo "EXIT=$?"

Output goes to ``--out`` (default ``.scratch/target/q4_quality/<timestamp>``;
inside the repository, under a ``target`` directory so `test_docrefs.py` does
not read the logits): ``<side>.npy`` logits, ``results.json``.

What this cannot measure (AGENTS.md §17.4)
==========================================

* One model, one text, one window: a grade of "one measured run", not a
  population claim. The 2026-11-22 run showed q4_0 and q4_k equal within one
  standard error on this text; a different text can order them differently.
* The ``gguf`` column is llama.cpp's *bytes*, not llama.cpp's *runtime*: no
  llama.cpp binary in ``.caches/llama.cpp/build/bin`` dumps full logits
  (there is no ``llama-perplexity``), so the file is read with gguf-py and the
  arithmetic is numpy with float32 activations, where llama.cpp's CPU path
  quantises activations to Q8_K. The reference run measured that difference
  at about 0.003 nats on q4_k. Q4_K_M also stores some tensors as Q6_K; the
  JSON lists each tensor's type. Embedding and norms come from safetensors.
* Whether the Q4_K writer's bytes equal llama.cpp's (#27 criterion (a)).
  That is ``tests/numerics/test_q4kwriter.py``; this compares model outputs,
  and two writers can differ in bytes and agree in KL.
* Speed. Nothing here is timed beyond each worker's wall time.
* Silent fallback to a dense matmul inside the shim's Q4 modules: the worker
  checks that ``quantize_`` replaced every projection and refuses if
  ``CANDLE_DEQUANTIZE_ALL`` is set, but a dequantise-then-dense matmul behind
  ``QuantizedLinear`` would give a *lower* KL and look like better quality.
  ``tests/numerics/test_q4ref.py`` (the matmul against its exact Q8 x Q4 value)
  is what catches that, not this harness.
* Smoke mode (``--layers``) truncates the model; its KL is not comparable to a
  full run.
"""

import argparse
import glob
import json
import math
import os
import struct
import subprocess
import sys
import time

REPO = str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "AGENTS.md").is_file()))
VENDOR = os.path.join(REPO, "torchnative", "python")
Q4REF_DIR = os.path.join(REPO, "scripts", "q4quality")
MARK = "@@JSON@@"

SIDES = ("upstream", "shim", "shim_q4_0", "shim_q4_k", "gguf", "ref_float", "ref_q4_0", "ref_q4_k")
TORCH_SIDES = {"upstream": False, "shim": True, "shim_q4_0": True, "shim_q4_k": True}
PAIRS = (("shim_q4_k", "shim_q4_0"), ("shim_q4_0", "ref_q4_0"), ("shim_q4_k", "ref_q4_k"),
         ("shim_q4_k", "gguf"), ("shim", "ref_float"))
PROJ = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
GGUF_NAMES = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
              "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
              "mlp.down_proj": "ffn_down"}


# ======================================================================
# metrics: pure numpy, float64. Imported by tests/numerics/test_q4ref.py,
# so nothing above this block may import torch.
# ======================================================================


def log_softmax64(z):
    import numpy as np

    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def kl_per_position(p_logits, q_logits):
    """KL(P || Q) in nats at every position; P is the reference."""
    import numpy as np

    lp, lq = log_softmax64(p_logits), log_softmax64(q_logits)
    return (np.exp(lp) * (lp - lq)).sum(axis=-1)


def mean_se(x):
    """Mean and standard error of the mean (ddof=1)."""
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    n = x.size
    se = float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    return float(x.mean()), se


def paired(a, b):
    """Mean of a - b per position and its standard error: the paired comparison."""
    import numpy as np

    return mean_se(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))


def top1_agreement(p_logits, q_logits):
    import numpy as np

    return float((np.asarray(p_logits).argmax(-1) == np.asarray(q_logits).argmax(-1)).mean())


def summarise(kl, p_logits, q_logits):
    import numpy as np

    m, se = mean_se(kl)
    return {"n": int(kl.size), "kl_mean": m, "kl_se": se, "kl_median": float(np.median(kl)),
            "kl_p90": float(np.quantile(kl, 0.9)), "kl_max": float(kl.max()),
            "kl_last": float(kl[-1]), "top1_agreement": top1_agreement(p_logits, q_logits)}


# ======================================================================
# shared helpers
# ======================================================================


def caches_root():
    """The main checkout's `.caches/` (a worktree has none, AGENTS.md §13)."""
    local = os.path.join(REPO, ".caches")
    if os.path.isdir(local):
        return local
    p = subprocess.run(["git", "-C", REPO, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"cannot locate the main checkout: {p.stderr.strip()}")
    return os.path.join(os.path.dirname(p.stdout.strip()), ".caches")


def snapshot_dir(caches):
    hits = glob.glob(os.path.join(caches, "hf-home", "hub", "models--Qwen--Qwen3-0.6B", "snapshots", "*", ""))
    if not hits:
        raise SystemExit("Qwen3-0.6B is not in .caches/hf-home; refusing (no download from a bench run)")
    return hits[0]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ======================================================================
# torch workers
# ======================================================================


def _to_numpy(torch, t, is_shim):
    import numpy as np

    t = t.detach()
    if not is_shim:
        return t.to(torch.float32).numpy().copy()
    # The shim has no numpy(); tolist() of float32 is exact. Slice to bound the peak.
    out = np.empty(tuple(t.shape), dtype=np.float32)
    for i in range(0, t.shape[0], 8):
        out[i:i + 8] = np.asarray(t[i:i + 8].tolist(), dtype=np.float32)
    return out


def worker_torch(side, args):
    import numpy as np

    if os.environ.get("CANDLE_DEQUANTIZE_ALL", "") not in ("", "0"):
        raise SystemExit("CANDLE_DEQUANTIZE_ALL is set: the Q4 matmul would be bypassed; refusing")
    import torch

    want_shim = TORCH_SIDES[side]
    is_shim = hasattr(torch._C, "_aten_implemented")
    if is_shim != want_shim:
        raise SystemExit(f"side {side} needs the {'shim' if want_shim else 'upstream'} torch, "
                         f"imported {'shim' if is_shim else 'upstream'} from {torch.__file__}")
    from transformers import AutoModelForCausalLM

    ids = json.load(open(os.path.join(args.out, "tokens.json")))["ids"]
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    n_layers = len(model.model.layers)
    if args.layers:
        model.model.layers = torch.nn.ModuleList(list(model.model.layers)[:args.layers])
        model.config.num_hidden_layers = args.layers
        n_layers = args.layers
    meta = {"side": side, "torch_file": torch.__file__, "torch_version": torch.__version__,
            "is_shim": is_shim, "layers": n_layers}
    if side in ("shim_q4_0", "shim_q4_k"):
        from torchnative.quant import QuantizedLinear, quantize_

        fmt = side.split("_", 1)[1]
        keep_lm = not args.quantize_lm_head
        rep = quantize_(model, fmt, predicate=(lambda n, m: n != "lm_head") if keep_lm else None)
        want = {f"model.layers.{i}.{p}" for i in range(n_layers) for p in PROJ}
        missing = sorted(want - set(rep.replaced))
        if missing:
            raise SystemExit(f"quantize_({fmt}) did not replace {len(missing)} projections, e.g. "
                             f"{missing[:3]}; skipped={rep.skipped[:5]}")
        for name in want:
            mod = model.get_submodule(name)
            if not isinstance(mod, QuantizedLinear) or mod.format != fmt:
                raise SystemExit(f"{name} is {type(mod).__name__} after quantize_({fmt})")
        if keep_lm and isinstance(model.lm_head, QuantizedLinear):
            raise SystemExit("lm_head was quantised although it was excluded")
        meta.update({"format": fmt, "replaced": len(rep.replaced), "skipped": [list(s) for s in rep.skipped],
                     "lm_head_quantised": not keep_lm, "dense_bytes": rep.dense_bytes,
                     "quantized_bytes": rep.quantized_bytes})
    t0 = time.time()
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0]
    meta["forward_s"] = time.time() - t0
    arr = _to_numpy(torch, logits, is_shim)
    np.save(os.path.join(args.out, side + ".npy"), arr)
    meta["shape"] = list(arr.shape)
    meta["finite"] = bool(np.isfinite(arr).all())
    return meta


# ======================================================================
# numpy workers (llama.cpp's bytes and the reference arithmetic)
# ======================================================================


def worker_numpy(side, args):
    import numpy as np

    sys.path.insert(0, Q4REF_DIR)
    import q4_gguf_ref as R

    gguf_py = args.gguf_py or os.path.join(args.caches, "llama.cpp", "gguf-py")
    gq, prov = R.load_gguf_quants(gguf_py)
    snap = args.model_dir
    cfg = json.load(open(os.path.join(snap, "config.json")))
    f = open(os.path.join(snap, "model.safetensors"), "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    base = 8 + n

    def T(name):
        m = hdr[name]
        a, b = m["data_offsets"]
        f.seek(base + a)
        raw = f.read(b - a)
        if m["dtype"] == "BF16":
            x = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif m["dtype"] == "F32":
            x = np.frombuffer(raw, np.float32)
        else:
            raise SystemExit(f"{name}: dtype {m['dtype']} not handled")
        return x.reshape(m["shape"]).copy()

    ident = lambda X: X  # noqa: E731

    def q8_0(X):
        return R.gguf_dequantize(gq, "q8_0", R.gguf_quantize(gq, "q8_0", X), X.size).reshape(X.shape)

    def q8_k(X):
        d, q = R.quantize_q8_k_ref(X.reshape(-1))
        return (q.astype(np.float32) * d[:, None]).reshape(X.shape)

    meta = {"side": side, "gguf_py": prov}
    gguf_tensors = None
    if side == "gguf":
        import importlib

        reader = importlib.import_module("gguf.gguf_reader").GGUFReader(args.gguf)
        gguf_tensors = {t.name: t for t in reader.tensors}
        meta["gguf_file"] = args.gguf
        meta["tensor_types"] = {}

    def weight(li, proj):
        if side == "ref_float":
            return T(f"model.layers.{li}.{proj}.weight"), ident
        if side == "ref_q4_0":
            W = T(f"model.layers.{li}.{proj}.weight")
            return R.gguf_dequantize(gq, "q4_0", R.gguf_quantize(gq, "q4_0", W), W.size).reshape(W.shape), q8_0
        if side == "ref_q4_k":
            W = T(f"model.layers.{li}.{proj}.weight")
            return R.gguf_dequantize(gq, "q4_k", R.quantize_q4_k_llamacpp(W.reshape(-1)), W.size).reshape(W.shape), q8_k
        t = gguf_tensors[f"blk.{li}.{GGUF_NAMES[proj]}.weight"]
        W = gq.dequantize(t.data, t.tensor_type).astype(np.float32).reshape(int(t.shape[1]), int(t.shape[0]))
        meta["tensor_types"][f"{li}.{proj}"] = t.tensor_type.name
        return W, ident  # float32 activations; see the docstring

    ids = np.array(json.load(open(os.path.join(args.out, "tokens.json")))["ids"])
    L = len(ids)
    H, KV, D = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    eps, theta = cfg["rms_norm_eps"], cfg["rope_theta"]
    n_layers = args.layers or cfg["num_hidden_layers"]

    def rms(x, w):
        x64 = x.astype(np.float64)
        return (x64 / np.sqrt((x64 * x64).mean(-1, keepdims=True) + eps) * w).astype(np.float32)

    inv = theta ** (-np.arange(0, D, 2, dtype=np.float64) / D)
    ang = np.arange(L)[:, None] * inv[None]
    cos = np.cos(np.concatenate([ang, ang], -1)).astype(np.float32)
    sin = np.sin(np.concatenate([ang, ang], -1)).astype(np.float32)

    def rope(x):
        h = D // 2
        return x * cos[:, None] + np.concatenate([-x[..., h:], x[..., :h]], -1) * sin[:, None]

    mask = np.triu(np.full((L, L), -np.inf, np.float32), 1)
    E = T("model.embed_tokens.weight")
    h = E[ids].copy()
    t0 = time.time()
    for li in range(n_layers):
        p = f"model.layers.{li}."
        W = {proj: weight(li, proj) for proj in PROJ}

        def lin(proj, X):
            w, aq = W[proj]
            return aq(X) @ w.T

        x = rms(h, T(p + "input_layernorm.weight"))
        q = lin("self_attn.q_proj", x).reshape(L, H, D)
        k = lin("self_attn.k_proj", x).reshape(L, KV, D)
        v = lin("self_attn.v_proj", x).reshape(L, KV, D)
        q = rope(rms(q, T(p + "self_attn.q_norm.weight")))
        k = rope(rms(k, T(p + "self_attn.k_norm.weight")))
        k, v = np.repeat(k, H // KV, 1), np.repeat(v, H // KV, 1)
        s = np.einsum("ihd,jhd->hij", q, k) / np.float32(np.sqrt(D)) + mask
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        h = h + lin("self_attn.o_proj", np.einsum("hij,jhd->ihd", s, v).reshape(L, H * D))
        x = rms(h, T(p + "post_attention_layernorm.weight"))
        g, u = lin("mlp.gate_proj", x), lin("mlp.up_proj", x)
        h = h + lin("mlp.down_proj", (g / (1 + np.exp(-g))) * u)
        log(f"{side}: layer {li} {time.time() - t0:.0f}s")
    logits = rms(h, T("model.norm.weight")) @ E.T  # tied lm_head, dense
    np.save(os.path.join(args.out, side + ".npy"), logits.astype(np.float32))
    meta.update({"layers": n_layers, "forward_s": time.time() - t0, "shape": list(logits.shape),
                 "finite": bool(np.isfinite(logits).all())})
    return meta


def worker(side, args):
    if side in TORCH_SIDES:
        meta = worker_torch(side, args)
    else:
        meta = worker_numpy(side, args)
        if "torch" in sys.modules:
            raise SystemExit(f"numpy side {side} imported torch ({sys.modules['torch'].__file__})")
    sys.stdout.write(MARK + json.dumps(meta) + "\n")


# ======================================================================
# driver
# ======================================================================


def child_env(side, out):
    env = dict(os.environ)
    scratch = os.path.join(out, "tmp")
    os.makedirs(scratch, exist_ok=True)
    env.update({"HF_HOME": os.path.join(caches_root(), "hf-home"), "HF_HUB_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1", "TMPDIR": scratch, "XDG_CACHE_HOME": scratch,
                "TORCH_HOME": scratch, "PYTHONDONTWRITEBYTECODE": "1"})
    env.pop("PYTHONPATH", None)
    if TORCH_SIDES.get(side):
        env["PYTHONPATH"] = VENDOR
        env["TORCH_USE_RTLD_GLOBAL"] = "1"
    return env


def tokenize(args):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    text = open(args.text, encoding="utf-8").read()
    ids = tok.encode(text).ids[:args.tokens]
    if len(ids) < args.tokens:
        raise SystemExit(f"{args.text} has only {len(ids)} tokens, {args.tokens} asked")
    json.dump({"ids": ids, "text": args.text}, open(os.path.join(args.out, "tokens.json"), "w"))
    return ids


def run_side(side, args):
    cmd = [args.python, os.path.abspath(__file__), "--worker", side, "--out", args.out,
           "--model-dir", args.model_dir, "--gguf", args.gguf, "--layers", str(args.layers or 0)]
    if args.gguf_py:
        cmd += ["--gguf-py", args.gguf_py]
    if args.quantize_lm_head:
        cmd.append("--quantize-lm-head")
    before = os.getloadavg()
    t0 = time.time()
    p = subprocess.run(cmd, env=child_env(side, args.out), capture_output=True, text=True, cwd=REPO)
    wall = time.time() - t0
    after = os.getloadavg()
    with open(os.path.join(args.out, side + ".log"), "w") as fh:
        fh.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-4000:] + "\n")
        return {"side": side, "error": f"exit {p.returncode}", "loadavg_before": before,
                "loadavg_after": after, "wall_s": wall}
    line = [ln for ln in p.stdout.splitlines() if ln.startswith(MARK)][-1]
    meta = json.loads(line[len(MARK):])
    meta.update({"loadavg_before": before, "loadavg_after": after, "wall_s": wall})
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description="Q4 quality of the shim's quantize_ on Qwen3-0.6B (issue #16)")
    ap.add_argument("--worker", choices=SIDES, help=argparse.SUPPRESS)
    ap.add_argument("--sides", default=",".join(SIDES))
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--layers", type=int, default=0, help="smoke mode: first N layers only (0 = all)")
    ap.add_argument("--text", default="/Volumes/macMini/thisisthepy/Gemstone/README.md")
    ap.add_argument("--out", default=None)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--gguf-py", default=None)
    ap.add_argument("--python", default=None)
    ap.add_argument("--quantize-lm-head", action="store_true")
    args = ap.parse_args(argv)
    args.caches = caches_root()
    args.model_dir = args.model_dir or snapshot_dir(args.caches)
    args.gguf = args.gguf or os.path.join(args.caches, "gguf", "Qwen3-0.6B-Q4_K_M.gguf")

    if args.worker:
        worker(args.worker, args)
        return 0

    import numpy as np

    args.python = args.python or os.path.join(args.caches, "spike-venv", "bin", "python")
    args.out = os.path.abspath(args.out or os.path.join(
        REPO, ".scratch", "target", "q4_quality", time.strftime("%Y%m%d-%H%M%S")))
    if not args.out.startswith(REPO + os.sep):
        raise SystemExit(f"--out must be inside {REPO} (AGENTS.md §2)")
    sides = [s.strip() for s in args.sides.split(",") if s.strip()]
    bad = [s for s in sides if s not in SIDES]
    if bad or "upstream" not in sides:
        raise SystemExit(f"unknown sides {bad}, or 'upstream' (the reference) missing")
    if not os.path.isfile(os.path.join(VENDOR, "torch", "__init__.py")):
        raise SystemExit(f"{VENDOR}/torch is not built (AGENTS.md §14.1); the shim sides would import upstream")
    os.makedirs(args.out, exist_ok=True)
    tokenize(args)
    res = {"issue": 16, "tokens": args.tokens, "layers": args.layers or "all", "text": args.text,
           "smoke": bool(args.layers), "lm_head": "quantised" if args.quantize_lm_head else "dense",
           "loadavg_start": os.getloadavg(), "cpu_count": os.cpu_count(), "sides": {}}
    for s in sides:
        log(f"side {s}")
        res["sides"][s] = run_side(s, args)
        log(f"side {s}: {res['sides'][s].get('error', 'ok')} in {res['sides'][s]['wall_s']:.0f}s")
    res["loadavg_end"] = os.getloadavg()

    ok = [s for s in sides if "error" not in res["sides"][s]]
    if "upstream" not in ok:
        json.dump(res, open(os.path.join(args.out, "results.json"), "w"), indent=1)
        raise SystemExit("upstream side failed; nothing to compare against")
    P = np.load(os.path.join(args.out, "upstream.npy"))
    kls, res["vs_upstream"] = {}, {}
    for s in ok:
        if s == "upstream":
            continue
        Q = np.load(os.path.join(args.out, s + ".npy"))
        kls[s] = kl_per_position(P, Q)
        res["vs_upstream"][s] = summarise(kls[s], P, Q)
    res["paired"] = {}
    for a, b in PAIRS:
        if a in kls and b in kls:
            m, se = paired(kls[a], kls[b])
            res["paired"][f"{a} - {b}"] = {"mean": m, "se": se}
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1)

    print(f"\n{args.tokens} tokens, layers={res['layers']}, KL(upstream || side) per position, nats")
    print("| side | mean KL | stderr | median | p90 | max | top-1 agree |")
    print("|---|---|---|---|---|---|---|")
    for s, v in res["vs_upstream"].items():
        print(f"| {s} | {v['kl_mean']:.4f} | {v['kl_se']:.4f} | {v['kl_median']:.4f} | "
              f"{v['kl_p90']:.4f} | {v['kl_max']:.4f} | {v['top1_agreement']:.3f} |")
    for k, v in res["paired"].items():
        print(f"paired {k}: {v['mean']:+.4f} +- {v['se']:.4f}")
    print(f"loadavg start {res['loadavg_start']} end {res['loadavg_end']}; results: {args.out}/results.json")
    failed = [s for s in sides if s not in ok]
    if failed:
        print(f"FAILED sides: {failed} (logs in {args.out})")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
