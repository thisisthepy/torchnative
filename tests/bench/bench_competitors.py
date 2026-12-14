"""Compare torchnative with ONNX Runtime, LiteRT and llama.cpp on one model and one host.

Bench-only (leader decision D11, issue #283). The result format follows
bench_llama_cpp.py (`models -> <model> -> <backend> -> prefill / decode / verify`,
the same `median_*` key names), so the two files can be read side by side.

Backends (a requested backend that is absent is recorded as {"refused": "<name>: <reason>"}
and printed as `SKIP <backend>: <reason>`; CPU is never substituted for an accelerator):
  torchnative-cpu, torchnative-mps   the shim, run through bench_llama_cpp's own worker
  torchnative-cpu-compiled           the same, through torchnative.compile(model, backend="replay")
                                     and a StaticCache; refused unless every timed decode step was replayed
  onnxruntime-cpu / -coreml / -qnn   upstream torch's dynamo exporter -> ORT session
  litert-cpu / litert-gpu            litert_torch.convert -> .tflite -> ai_edge_litert Interpreter
  onnxruntime-genai-cpu              onnxruntime-genai's model builder -> its Generator (KV cache)
  litert-kv-cpu                      a one-token step graph with a fixed-size KV cache -> Interpreter
  llamacpp-cpu / llamacpp-metal      float32 GGUF -> llama-cpp-python (a pinned bench-only package)

The same work for every backend (owner, 2026-12-13: a decode that recomputes the whole sequence
is not the work torchnative does, so it is not a comparison). The KV-cached backends are
torchnative-*, onnxruntime-genai-cpu, litert-kv-cpu and llamacpp-*; they share
  * the model and dtype: SmolLM2-135M, float32 weights of the same snapshot;
  * the prompt: the same token ids (the Hugging Face tokenizer's), 128 and 512 ids for prefill;
  * the generated length and the clock: the prompt and the first token are outside the clock,
    then decode_tokens - 1 single-token steps through the KV cache are timed (bench_llama_cpp's
    torchnative worker, step for step);
  * the thread count (--threads) and greedy argmax, graded against upstream float32 tokens.
The older static backends (onnxruntime-cpu, litert-cpu) stay, labelled as not comparable.

onnxruntime-genai (ONNX Runtime's own generation loop; the KV cache is its past/present inputs):
  * `python -m onnxruntime_genai.models.builder -i <snapshot> -p fp32 -e cpu` writes the model
    once under .scratch/bench-competitors/; the thread count goes into its genai_config.json.
  * Prefill is `append_tokens` of S ids and one `generate_next_token` on a new Generator.

LiteRT with a KV cache (the scheme of LiteRT's own generative models, built with the plain
converter because the generative API imports tensorflow, which is not approved):
  * One graph `token[1,1], position[1,1], mask[1,M+1], 2*layers caches [1,heads,M,dim] ->
    logits, the new token's key and value per layer`, M = len(prompt) + decode_tokens. The
    harness writes each new key and value into slot t of the Interpreter's input tensors, and
    the mask hides the unused slots.
  * Prefill uses the unpadded full-sequence graph of litert-cpu (a step graph would take the
    prompt one token at a time, which is not how LiteRT prefills).

llama.cpp (the one competitor with a KV cache, so its decode IS comparable with torchnative's):
  * The model is the same float32 weights as a GGUF. It is made once with the converter of the
    llama.cpp checkout under .caches/ (`convert_hf_to_gguf.py --outtype f32`, run by the bench
    venv's interpreter) and cached under .scratch/bench-competitors/. Without that checkout the
    backend refuses by name. Nothing of llama.cpp is copied into this repository.
  * It is fed the same token ids as every other backend (the Hugging Face tokenizer's), through
    `Llama.eval`, and the next token is the argmax of its logits: greedy, no sampler.
  * Prefill is one `eval` of S tokens on an empty context. Decode follows bench_llama_cpp's
    torchnative worker step for step: the prompt and the first token are outside the clock,
    then decode_tokens - 1 single-token steps are timed.
  * llamacpp-cpu offloads no layer; llamacpp-metal offloads all of them and refuses unless
    the installed build reports GPU offload support.

One static-shape scheme for ONNX and LiteRT (no KV cache, labelled in every result):
  * A wrapper `input_ids[1, N] -> logits[1, N, V]` is converted once per N and cached under
    .scratch/bench-competitors/ keyed by model, N and package versions.
  * Prefill: one unpadded graph with N = prompt length, timed on S real tokens (comparable with
    torchnative and llama.cpp prefill, which also compute all positions).
  * Decode: N = len(prompt) + decode_tokens. The prompt is right-padded to N and the logits at
    position t give the next token; every step recomputes the whole fixed-length sequence.
    `kv_cache: "none (fixed-length full recompute)"`. These decode numbers are therefore NOT
    comparable with KV-cached decode (torchnative, llama.cpp) and are recorded for completeness.
  * Causal attention means positions after t cannot influence position t. This is asserted once
    per conversion: the padded run's logits[t] are compared with an unpadded upstream float32
    run, and the backend refuses by name if they differ by more than 1e-4 relative.
  * ONNX: `torch.onnx.export(dynamo=True)` with static shapes, then an ORT session limited to the
    requested provider. CoreML and QNN always get CPU appended by ORT for unsupported nodes: the
    harness refuses unless the requested provider is first in `session.get_providers()`, but cannot
    see the node partition (`partition: "unknown"`).
  * LiteRT: `litert_torch.convert(wrapper, (input_ids,))` (the plain converter; the generative API
    imports tensorflow, which is not approved), `LiteRTModel.export(<.tflite>)`, and timing with
    ai_edge_litert's Interpreter (set_tensor, invoke, get_tensor) to avoid Python per-op overhead.
    litert-cpu is the Interpreter's default CPU path (XNNPACK, from its log line). litert-gpu
    refuses unless TORCHNATIVE_LITERT_GPU_DELEGATE names a library that `load_delegate` loads.
  * torchnative runs through bench_llama_cpp's own worker (dense f32, dynamic KV cache).

Grades (AGENTS.md §16): a backend's tokens are called "agrees" only when they equal upstream
torch float32 greedy tokens on the same prompt; otherwise the first divergence index is recorded.

Run (never in the gate; measurements run alone, AGENTS.md rule 8):
  uv venv .caches/bench-venv --python 3.13
  uv pip install --python .caches/bench-venv/bin/python -r tests/bench/requirements-competitors.txt
  .caches/spike-venv/bin/python tests/bench/bench_competitors.py --backends onnxruntime-cpu,litert-cpu,torchnative-cpu

Everything it makes goes to .scratch/bench-competitors/ (git-ignored). No U+2014 anywhere.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import bench_llama_cpp as L  # stdlib-only at import time; main() is guarded

ALL_BACKENDS = [
    "torchnative-cpu", "torchnative-cpu-compiled", "torchnative-mps",
    "onnxruntime-cpu", "onnxruntime-coreml", "onnxruntime-qnn",
    "litert-cpu", "litert-gpu",
    "onnxruntime-genai-cpu", "litert-kv-cpu",
    "llamacpp-cpu", "llamacpp-metal",
]
ORT_PROVIDER = {
    "onnxruntime-cpu": "CPUExecutionProvider",
    "onnxruntime-coreml": "CoreMLExecutionProvider",
    "onnxruntime-qnn": "QNNExecutionProvider",
}
VERIFY_TOKENS = 32
# --precisions: what each one means per backend family. torchnative loads the
# weights in that dtype or quantises them with `torchnative.quant.quantize_`;
# llama.cpp runs a GGUF of that type (Q8_0 / Q4_0 for int8 / int4). The ONNX
# Runtime and LiteRT paths of this bench export float32 only and record the
# others as refused rather than guessing a quantisation recipe for them.
PRECISIONS = ["fp32", "fp16", "bf16", "int8", "int4"]
TN_PRECISION = {"fp32": ("dense", "f32", "float32"), "fp16": ("dense", "f32", "float16"),
                "bf16": ("dense", "f32", "bfloat16"), "int8": ("quant", "q8_0", None),
                "int4": ("quant", "q4_0", None)}
GGUF_TYPE = {"fp32": "f32", "fp16": "f16", "bf16": "bf16", "int8": "q8_0", "int4": "q4_0"}
SCRATCH = os.path.join(L._ROOT, ".scratch", "bench-competitors")
DEFAULT_BENCH_PY = os.path.join(L._CACHES, "bench-venv", "bin", "python")
DEFAULT_TN_PY = os.path.join(L._CACHES, "spike-venv", "bin", "python")


# ---------------------------------------------------------------- worker side

class Refused(Exception):
    """The backend cannot run here; the message becomes {"refused": "<name>: <reason>"}."""


def _timed_stats(samples_ms: List[float], count: int) -> Dict[str, Any]:
    tok_s = [count / (ms / 1000.0) for ms in samples_ms]
    return {
        "samples_ms": samples_ms,
        "stats_ms": L._stats(samples_ms),
        "median_ms": L._stats(samples_ms)["median"],
        "samples_tok_s": tok_s,
        "stats_tok_s": L._stats(tok_s),
        "median_tok_s": L._stats(tok_s)["median"],
    }


def _load_reference(torch, snap):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(snap, dtype=torch.float32, attn_implementation="eager").eval()


class StaticRunner:
    """One static-shape scheme for ONNX and LiteRT: input_ids[1, N] -> logits[1, N, V].

    `graph(N)` converts (or loads from the cache) one graph per N and returns
    `run(ids_int_array_of_length_N) -> logits ndarray [1, N, V]`. No KV cache.
    """
    kv_cache = "none (fixed-length full recompute)"

    def __init__(self, torch, snap, backend, threads, scratch):
        import numpy as np
        self.np, self.torch, self.snap = np, torch, snap
        self.backend, self.threads, self.scratch = backend, threads, scratch
        self._model = None
        self._graphs: Dict[int, Any] = {}
        self.info: Dict[str, Any] = {"files": {}}

    def model(self):
        if self._model is None:
            self._model = _load_reference(self.torch, self.snap)
        return self._model

    def wrapper(self):
        torch = self.torch
        inner = self.model()

        class Wrap(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.m = inner

            def forward(self, input_ids):
                return self.m(input_ids, use_cache=False).logits
        return Wrap().eval()

    def sample(self, N):
        return self.torch.arange(1, N + 1, dtype=self.torch.int64).reshape(1, N) % 4096

    def graph(self, N):
        if N not in self._graphs:
            self._graphs[N] = self._build(N)
        return self._graphs[N]

    def _build(self, N):
        raise NotImplementedError


class OnnxRunner(StaticRunner):
    def __init__(self, torch, snap, backend, threads, scratch):
        super().__init__(torch, snap, backend, threads, scratch)
        try:
            import onnxruntime as ort
            import onnx
            import onnxscript  # noqa: F401
        except ImportError as e:
            raise Refused(f"{backend}: onnxruntime, onnx and onnxscript are needed ({e})")
        self.ort = ort
        self.want = ORT_PROVIDER[backend]
        avail = ort.get_available_providers()
        if self.want not in avail:
            raise Refused(f"{backend}: {self.want} not in onnxruntime.get_available_providers() {avail}")
        self.key = f"torch{torch.__version__}-onnx{onnx.__version__}"
        self.info.update({"onnxruntime": ort.__version__, "onnx": onnx.__version__, "partition": "unknown",
                          "export": "torch.onnx.export(dynamo=True), static shapes"})

    def _build(self, N):
        path = os.path.join(self.scratch, f"onnx-smollm2-135m-N{N}-{self.key}.onnx")
        if not os.path.isfile(path):
            try:
                prog = self.torch.onnx.export(self.wrapper(), (self.sample(N),), dynamo=True,
                                              input_names=["input_ids"], output_names=["logits"])
                prog.save(path)
            except Exception as e:  # exporter walls are findings, not crashes
                raise Refused(f"{self.backend}: torch.onnx.export(dynamo=True) failed at N={N}: "
                              f"{type(e).__name__}: {str(e)[:300]}")
        so = self.ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        opts: List[Dict[str, str]] = [{}]
        if self.backend == "onnxruntime-qnn":
            be = os.environ.get("TORCHNATIVE_QNN_BACKEND")
            if not be:
                raise Refused(f"{self.backend}: set TORCHNATIVE_QNN_BACKEND to the QNN backend library path")
            opts = [{"backend_path": be}]
        try:
            sess = self.ort.InferenceSession(path, so, providers=[self.want], provider_options=opts)
        except Exception as e:
            raise Refused(f"{self.backend}: session with only {self.want} failed: {type(e).__name__}: {str(e)[:300]}")
        used = sess.get_providers()
        if not used or used[0] != self.want:
            raise Refused(f"{self.backend}: session used {used}, not {self.want} first")
        self.info["files"][str(N)] = path
        self.info["providers_used"] = used
        np = self.np
        return lambda ids: sess.run(["logits"], {"input_ids": np.asarray(ids, dtype=np.int64).reshape(1, N)})[0]


class LiteRTRunner(StaticRunner):
    """litert_torch.convert (plain converter; the generative API needs tensorflow, not approved),
    exported to a .tflite in .scratch and run with ai_edge_litert's Interpreter (no Python
    per-op overhead; set_tensor, invoke, get_tensor per forward)."""

    def __init__(self, torch, snap, backend, threads, scratch):
        super().__init__(torch, snap, backend, threads, scratch)
        try:
            from ai_edge_litert import interpreter as itp
            import litert_torch
            from importlib import metadata
        except ImportError as e:
            raise Refused(f"{backend}: ai_edge_litert and litert_torch are needed ({e})")
        self.itp, self.lt = itp, litert_torch
        self.delegates = None
        if backend == "litert-gpu":
            lib = os.environ.get("TORCHNATIVE_LITERT_GPU_DELEGATE")
            if not lib:
                raise Refused(f"{backend}: no GPU delegate: set TORCHNATIVE_LITERT_GPU_DELEGATE to its library path")
            try:
                self.delegates = [itp.load_delegate(lib)]
            except Exception as e:
                raise Refused(f"{backend}: GPU delegate {lib} not loadable: {type(e).__name__}: {str(e)[:200]}")
            self.info["gpu_delegate_library"] = lib
        v = metadata.version
        self.key = f"torch{torch.__version__}-litert_torch{v('litert-torch')}"
        self.info.update({"litert_torch": v("litert-torch"), "ai_edge_litert": v("ai-edge-litert"),
                          "conversion": "litert_torch.convert(wrapper, (input_ids,)) then LiteRTModel.export(.tflite)",
                          "runtime": "ai_edge_litert.interpreter.Interpreter on the exported .tflite",
                          "cpu_path": ("XNNPACK CPU delegate is the Interpreter default (log line 'Created TensorFlow "
                                       "Lite XNNPACK delegate for CPU'); not asserted by this harness")
                          if backend in ("litert-cpu", "litert-kv-cpu") else None})

    def _build(self, N):
        path = os.path.join(self.scratch, f"litert-smollm2-135m-N{N}-{self.key}.tflite")
        if not os.path.isfile(path):
            try:
                em = self.lt.convert(self.wrapper(), (self.sample(N),))
                em.export(path)
            except Exception as e:
                raise Refused(f"{self.backend}: litert_torch.convert failed at N={N}: {type(e).__name__}: {str(e)[:300]}")
        try:
            it = self.itp.Interpreter(model_path=path, num_threads=self.threads,
                                      experimental_delegates=self.delegates)
            it.allocate_tensors()
        except Exception as e:
            raise Refused(f"{self.backend}: Interpreter creation failed: {type(e).__name__}: {str(e)[:300]}")
        inp, outp = it.get_input_details()[0], it.get_output_details()[0]
        self.info["files"][str(N)] = path
        self.info["input_dtype"] = str(inp["dtype"])
        np = self.np

        def run(ids):
            it.set_tensor(inp["index"], np.asarray(ids).reshape(1, N).astype(inp["dtype"]))
            it.invoke()
            return it.get_tensor(outp["index"])
        return run

    def kv_step(self, M):
        """The one-token step graph over a KV cache of M slots: `step(token, t) -> next token`,
        t being the number of tokens already in the cache."""
        torch, np = self.torch, self.np
        inner = self.model()
        cfg = inner.config
        layers, heads = cfg.num_hidden_layers, cfg.num_key_value_heads
        dim = cfg.hidden_size // cfg.num_attention_heads
        path = os.path.join(self.scratch, f"litert-smollm2-135m-kv{M}-{self.key}.tflite")
        if not os.path.isfile(path):
            from transformers import DynamicCache

            class Step(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.m = inner

                def forward(self, input_ids, position_ids, attention_mask, *kv):
                    cache = DynamicCache([(kv[2 * i], kv[2 * i + 1]) for i in range(layers)])
                    o = self.m(input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask,
                               past_key_values=cache, use_cache=True)
                    new = []
                    for layer in o.past_key_values.layers:
                        new += [layer.keys[:, :, -1:, :], layer.values[:, :, -1:, :]]
                    return (o.logits[:, -1, :], *new)

            sample = (torch.zeros(1, 1, dtype=torch.int64), torch.zeros(1, 1, dtype=torch.int64),
                      torch.ones(1, M + 1, dtype=torch.int64),
                      *[torch.zeros(1, heads, M, dim) for _ in range(2 * layers)])
            try:
                self.lt.convert(Step().eval(), sample).export(path)
            except Exception as e:
                raise Refused(f"{self.backend}: litert_torch.convert of the KV step failed at M={M}: "
                              f"{type(e).__name__}: {str(e)[:300]}")
        try:
            it = self.itp.Interpreter(model_path=path, num_threads=self.threads,
                                      experimental_delegates=self.delegates)
            it.allocate_tensors()
        except Exception as e:
            raise Refused(f"{self.backend}: Interpreter creation failed: {type(e).__name__}: {str(e)[:300]}")

        def ordered(details, word):  # the converter names them ..._args_<i> and ..._output_<i>...
            def position(d):
                tail = d["name"].split(word + "_", 1)[1]
                return int(tail.split("_", 1)[0])
            return sorted(details, key=position)
        ins = ordered(it.get_input_details(), "args")
        outs = ordered(it.get_output_details(), "output")
        if len(ins) != 3 + 2 * layers or len(outs) != 1 + 2 * layers:
            raise Refused(f"{self.backend}: the KV step has {len(ins)} inputs and {len(outs)} outputs, "
                          f"not {3 + 2 * layers} and {1 + 2 * layers}")
        self.info["files"][f"kv{M}"] = path
        self.info["kv_slots"] = M
        tok_d, pos_d, mask_d = ins[0], ins[1], ins[2]
        caches = [np.zeros((1, heads, M, dim), dtype=np.float32) for _ in range(2 * layers)]
        mask = np.zeros((1, M + 1), dtype=mask_d["dtype"])

        def step(token, t):
            mask[0, :] = 0
            mask[0, :t] = 1
            mask[0, M] = 1  # the current token is the last position of the graph
            it.set_tensor(tok_d["index"], np.full((1, 1), token, dtype=tok_d["dtype"]))
            it.set_tensor(pos_d["index"], np.full((1, 1), t, dtype=pos_d["dtype"]))
            it.set_tensor(mask_d["index"], mask)
            for d, c in zip(ins[3:], caches):
                it.set_tensor(d["index"], c)
            it.invoke()
            for d, c in zip(outs[1:], caches):
                c[0, :, t, :] = it.get_tensor(d["index"])[0, :, 0, :]
            return int(it.get_tensor(outs[0]["index"])[0].argmax())
        return step


F32_GGUF = "SmolLM2-135M-F32.gguf"


def _f32_gguf(snap, scratch):
    """The float32 GGUF of the snapshot, converted once and cached in the scratch directory."""
    path = os.path.join(scratch, F32_GGUF)
    if os.path.isfile(path):
        return path
    conv = os.path.join(L._CACHES, "llama.cpp", "convert_hf_to_gguf.py")
    if not os.path.isfile(conv):
        raise Refused(f"no float32 GGUF at {path} and no converter at {conv} to make it")
    tmp = path + ".part"
    p = subprocess.run([sys.executable, conv, snap, "--outtype", "f32", "--outfile", tmp],
                       capture_output=True, text=True)
    if p.returncode != 0 or not os.path.isfile(tmp):
        raise Refused(f"{conv} --outtype f32 failed (exit {p.returncode}): {p.stderr.strip()[-300:]}")
    os.replace(tmp, path)
    return path


def _gguf(snap, scratch, precision):
    """The GGUF of `precision`: the converter's own output type where it has one
    (f32, f16, bf16, q8_0), Q4_0 by `llama-quantize` from the float32 file."""
    if precision == "fp32":
        return _f32_gguf(snap, scratch)
    kind = GGUF_TYPE[precision]
    path = os.path.join(scratch, f"smollm2-135m-{kind}.gguf")
    if os.path.isfile(path):
        return path
    tmp = path + ".part"
    if kind == "q4_0":
        qbin = os.path.join(L._CACHES, "llama.cpp", "build", "bin", "llama-quantize")
        if not os.path.isfile(qbin):
            raise Refused(f"no {qbin} to make a Q4_0 GGUF")
        p = subprocess.run([qbin, _f32_gguf(snap, scratch), tmp, "Q4_0"], capture_output=True, text=True)
    else:
        conv = os.path.join(L._CACHES, "llama.cpp", "convert_hf_to_gguf.py")
        if not os.path.isfile(conv):
            raise Refused(f"no converter at {conv} to make a {kind} GGUF")
        p = subprocess.run([sys.executable, conv, snap, "--outtype", kind, "--outfile", tmp],
                           capture_output=True, text=True)
    if p.returncode != 0 or not os.path.isfile(tmp):
        raise Refused(f"making the {kind} GGUF failed (exit {p.returncode}): {(p.stderr or p.stdout).strip()[-300:]}")
    os.replace(tmp, path)
    return path


def llamacpp_worker(task, prompt, tok, out):
    """llama.cpp through llama-cpp-python: the same ids in, greedy argmax out, KV cache on."""
    backend = task["backend"]
    try:
        import llama_cpp
    except ImportError as e:
        raise Refused(f"{backend}: llama-cpp-python is not installed in the bench venv ({e})")
    import numpy as np
    reps, lens, ndec = int(task["reps"]), task["prompt_lens"], int(task["decode_tokens"])
    threads = int(task["threads"])
    offload = bool(llama_cpp.llama_supports_gpu_offload())
    if backend == "llamacpp-metal" and not offload:
        raise Refused(f"{backend}: this llama-cpp-python build reports no GPU offload support")
    gguf = _gguf(L.SMOLLM2_SNAP, task["scratch"], task.get("precision", "fp32"))
    n_ctx = max(max(lens), len(prompt) + ndec) + 8
    llm = llama_cpp.Llama(model_path=gguf, n_ctx=n_ctx, n_batch=n_ctx, n_threads=threads,
                          n_threads_batch=threads, n_gpu_layers=-1 if backend == "llamacpp-metal" else 0,
                          logits_all=False, verbose=False)
    out["kv_cache"] = "llama.cpp context KV cache"
    out["llama_cpp_python_version"] = llama_cpp.__version__
    out["gpu_offload_supported"] = offload
    out["n_gpu_layers"] = -1 if backend == "llamacpp-metal" else 0
    out["system_info"] = llama_cpp.llama_print_system_info().decode("utf-8", "replace").strip()
    out["files"] = {"gguf": gguf, "gguf_bytes": os.path.getsize(gguf)}

    n_vocab = llm.n_vocab()

    def argmax():  # the logits of the last evaluated token, read where llama.cpp keeps them
        return int(np.argmax(np.ctypeslib.as_array(llama_cpp.llama_get_logits_ith(llm.ctx, -1), shape=(n_vocab,))))

    def first(ids):
        llm.reset()
        llm.eval(ids)
        return argmax()

    def step(token):
        llm.eval([token])
        return argmax()

    prefill: Dict[str, Any] = {}
    for S in lens:
        ids = [int(i) for i in (np.arange(1, S + 1) % 4096)]
        first(ids)  # warmup
        ms = []
        for _ in range(reps):
            t0 = time.perf_counter()
            first(ids)
            ms.append((time.perf_counter() - t0) * 1000.0)
        d = _timed_stats(ms, S)
        prefill[str(S)] = {
            "samples_ttft_ms": ms, "stats_ttft_ms": d["stats_ms"], "median_ttft_ms": d["median_ms"],
            "samples_prefill_tok_s": d["samples_tok_s"], "stats_prefill_tok_s": d["stats_tok_s"],
            "median_prefill_tok_s": d["median_tok_s"],
        }
    out["prefill"] = prefill

    cur = first(prompt)  # warmup, as the torchnative worker: the prompt and 8 steps
    for _ in range(8):
        cur = step(cur)
    ms, ttft5, toks = [], [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        cur = first(prompt)
        ttft5.append((time.perf_counter() - t0) * 1000.0)
        toks = [cur]
        t0 = time.perf_counter()
        for _ in range(1, ndec):
            cur = step(cur)
            toks.append(cur)
        ms.append((time.perf_counter() - t0) * 1000.0)
    out["decode"] = _kv_decode(ms, ttft5, ndec)
    out["verify"] = {"tokens_32": toks[:VERIFY_TOKENS], "text_32": tok.decode(toks[:VERIFY_TOKENS])}
    return out


def genai_worker(task, prompt, tok, out):
    """ONNX Runtime through onnxruntime-genai: its builder's float32 model, its KV-cached loop."""
    backend = task["backend"]
    try:
        import onnxruntime_genai as og
        import onnxruntime
    except ImportError as e:
        raise Refused(f"{backend}: onnxruntime-genai is not installed in the bench venv ({e})")
    import numpy as np
    reps, lens, ndec = int(task["reps"]), task["prompt_lens"], int(task["decode_tokens"])
    d = os.path.join(task["scratch"], f"genai-smollm2-135m-fp32-cpu-{og.__version__}")
    cfg_path = os.path.join(d, "genai_config.json")
    if not os.path.isfile(cfg_path):
        p = subprocess.run([sys.executable, "-m", "onnxruntime_genai.models.builder", "-i", L.SMOLLM2_SNAP,
                            "-o", d, "-p", "fp32", "-e", "cpu", "-c", os.path.join(task["scratch"], "genai-cache")],
                           capture_output=True, text=True)
        if p.returncode != 0 or not os.path.isfile(cfg_path):
            raise Refused(f"{backend}: the model builder failed (exit {p.returncode}): {p.stderr.strip()[-300:]}")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["model"]["decoder"]["session_options"]["intra_op_num_threads"] = int(task["threads"])
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=4)
    model = og.Model(d)
    out["kv_cache"] = "onnxruntime-genai past/present key values"
    out["onnxruntime_genai"], out["onnxruntime"] = og.__version__, onnxruntime.__version__
    out["conversion"] = "onnxruntime_genai.models.builder -p fp32 -e cpu"
    out["files"] = {"model_dir": d}

    def generator(n_prompt, n_new):
        params = og.GeneratorParams(model)
        params.set_search_options(do_sample=False, max_length=n_prompt + n_new, min_length=n_prompt + n_new)
        return og.Generator(model, params)

    def first(g, ids):
        g.append_tokens(np.asarray([ids], dtype=np.int32))
        g.generate_next_token()
        return int(g.get_next_tokens()[0])

    def step(g):
        g.generate_next_token()
        return int(g.get_next_tokens()[0])

    prefill: Dict[str, Any] = {}
    for S in lens:
        ids = [int(i) for i in (np.arange(1, S + 1) % 4096)]
        first(generator(S, 1), ids)  # warmup
        ms = []
        for _ in range(reps):
            g = generator(S, 1)
            t0 = time.perf_counter()
            first(g, ids)
            ms.append((time.perf_counter() - t0) * 1000.0)
        st = _timed_stats(ms, S)
        prefill[str(S)] = {
            "samples_ttft_ms": ms, "stats_ttft_ms": st["stats_ms"], "median_ttft_ms": st["median_ms"],
            "samples_prefill_tok_s": st["samples_tok_s"], "stats_prefill_tok_s": st["stats_tok_s"],
            "median_prefill_tok_s": st["median_tok_s"],
        }
    out["prefill"] = prefill

    g = generator(len(prompt), ndec)  # warmup: the prompt and 8 steps
    first(g, prompt)
    for _ in range(8):
        step(g)
    ms, ttft5, toks = [], [], []
    for _ in range(reps):
        g = generator(len(prompt), ndec)
        t0 = time.perf_counter()
        toks = [first(g, prompt)]
        ttft5.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        for _ in range(1, ndec):
            toks.append(step(g))
        ms.append((time.perf_counter() - t0) * 1000.0)
    out["decode"] = _kv_decode(ms, ttft5, ndec)
    out["verify"] = {"tokens_32": toks[:VERIFY_TOKENS], "text_32": tok.decode(toks[:VERIFY_TOKENS])}
    return out


def _kv_decode(ms, ttft5, ndec):
    d = _timed_stats(ms, ndec - 1)
    return {
        "steps": ndec, "timed_steps": ndec - 1, "comparable_to_kv_cached_decode": True,
        "samples_ttft_prompt5_ms": ttft5, "median_ttft_prompt5_ms": L._stats(ttft5)["median"],
        "samples_decode_ms": ms, "stats_decode_ms": d["stats_ms"],
        "samples_decode_tok_s": d["samples_tok_s"], "stats_decode_tok_s": d["stats_tok_s"],
        "median_decode_tok_s": d["median_tok_s"],
    }


def check_padding(r, N, prompt, torch):
    """Causal attention means positions after t cannot change logits[t]. Assert it once per
    conversion: padded run at N versus the unpadded upstream float32 run."""
    np = r.np
    t = len(prompt) - 1
    padded = np.zeros(N, dtype=np.int64)
    padded[: len(prompt)] = prompt
    got = np.asarray(r.graph(N)(padded))[0, t]
    with torch.no_grad():
        want = r.model()(torch.tensor([prompt]), use_cache=False).logits[0, -1].numpy()
    rel = float(np.abs(got - want).max() / max(float(np.abs(want).max()), 1e-30))
    r.info["padding_check"] = {"N": N, "position": t, "max_rel_diff": rel, "limit": 1e-4}
    if rel > 1e-4:
        raise Refused(f"{r.backend}: logits[{t}] of the padded run at N={N} differ from upstream unpadded "
                      f"by relative {rel:.2e} (> 1e-4)")


def worker_main(task: Dict[str, Any]) -> Dict[str, Any]:
    os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
    import torch
    assert not hasattr(torch._C, "_aten_implemented"), "competitor worker imported the shim, not upstream torch"
    from transformers import AutoTokenizer
    snap = L.SMOLLM2_SNAP
    tok = AutoTokenizer.from_pretrained(snap)
    prompt = tok(L.VERIFY_PROMPT)["input_ids"]
    backend = task["backend"]
    out: Dict[str, Any] = {"backend": backend, "torch_version": torch.__version__, "is_shim": False}

    if backend == "reference":
        model = _load_reference(torch, snap)
        with torch.no_grad():
            g = model.generate(torch.tensor([prompt]), max_new_tokens=VERIFY_TOKENS, min_new_tokens=VERIFY_TOKENS,
                               do_sample=False)
        out["tokens"] = g[0, len(prompt):].tolist()
        return out

    reps, lens, ndec = int(task["reps"]), task["prompt_lens"], int(task["decode_tokens"])
    scratch = task["scratch"]
    os.makedirs(scratch, exist_ok=True)
    try:
        if backend.startswith("llamacpp-"):
            return llamacpp_worker(task, prompt, tok, out)
        if backend == "onnxruntime-genai-cpu":
            return genai_worker(task, prompt, tok, out)
        cls = OnnxRunner if backend in ORT_PROVIDER else LiteRTRunner
        r = cls(torch, snap, backend, int(task["threads"]), scratch)
        np = r.np
        out["kv_cache"] = r.kv_cache

        prefill: Dict[str, Any] = {}
        for S in lens:  # one unpadded graph of exactly S tokens per prompt length
            run = r.graph(S)
            ids = np.asarray((np.arange(1, S + 1) % 4096), dtype=np.int64)
            run(ids)  # warmup
            ms = []
            for _ in range(reps):
                t0 = time.perf_counter()
                run(ids)
                ms.append((time.perf_counter() - t0) * 1000.0)
            d = _timed_stats(ms, S)
            prefill[str(S)] = {
                "samples_ttft_ms": ms, "stats_ttft_ms": d["stats_ms"], "median_ttft_ms": d["median_ms"],
                "samples_prefill_tok_s": d["samples_tok_s"], "stats_prefill_tok_s": d["stats_tok_s"],
                "median_prefill_tok_s": d["median_tok_s"],
            }
        out["prefill"] = prefill

        if backend == "litert-kv-cpu":
            out["kv_cache"] = "fixed-size cache as graph inputs, one token per step"
            step = r.kv_step(len(prompt) + ndec)

            def first():
                nxt = 0
                for t, token in enumerate(prompt):
                    nxt = step(token, t)
                return nxt

            cur = first()  # warmup: the prompt and 8 steps
            for i in range(8):
                cur = step(cur, len(prompt) + i)
            ms, ttft5, toks = [], [], []
            for _ in range(reps):
                t0 = time.perf_counter()
                cur = first()
                ttft5.append((time.perf_counter() - t0) * 1000.0)
                toks = [cur]
                t0 = time.perf_counter()
                for i in range(1, ndec):
                    cur = step(cur, len(prompt) + i - 1)
                    toks.append(cur)
                ms.append((time.perf_counter() - t0) * 1000.0)
            out["decode"] = _kv_decode(ms, ttft5, ndec)
            out["decode"]["prompt_fed"] = "one token per step (the step graph), outside the clock"
            out["verify"] = {"tokens_32": toks[:VERIFY_TOKENS], "text_32": tok.decode(toks[:VERIFY_TOKENS])}
            out.update(r.info)
            return out

        N = len(prompt) + ndec  # decode graph: right-padded, read the logits at position t
        check_padding(r, N, prompt, torch)
        run = r.graph(N)

        def greedy():
            seq = np.zeros(N, dtype=np.int64)
            seq[: len(prompt)] = prompt
            t, toks = len(prompt) - 1, []
            for _ in range(ndec):
                nxt = int(np.asarray(run(seq))[0, t].argmax())
                toks.append(nxt)
                t += 1
                seq[t] = nxt
            return toks

        run(np.zeros(N, dtype=np.int64))  # warmup
        ms, toks = [], []
        for _ in range(reps):
            t0 = time.perf_counter()
            toks = greedy()
            ms.append((time.perf_counter() - t0) * 1000.0)
        d = _timed_stats(ms, ndec)
        out["decode"] = {
            "steps": ndec, "graph_length_N": N, "comparable_to_kv_cached_decode": False,
            "samples_decode_ms": ms, "stats_decode_ms": d["stats_ms"],
            "samples_decode_tok_s": d["samples_tok_s"], "stats_decode_tok_s": d["stats_tok_s"],
            "median_decode_tok_s": d["median_tok_s"],
        }
        out["verify"] = {"tokens_32": toks[:VERIFY_TOKENS], "text_32": tok.decode(toks[:VERIFY_TOKENS])}
        out.update(r.info)
    except Refused as e:
        return {"backend": backend, "refused": str(e)}
    return out


# ---------------------------------------------------------------- driver side

def _uptime() -> str:
    return subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()


def host_info() -> Dict[str, Any]:
    cpu = platform.processor()
    if sys.platform == "darwin":
        r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        cpu = r.stdout.strip() or cpu
    return {"platform": platform.platform(), "machine": platform.machine(), "cpu": cpu,
            "cpu_count": os.cpu_count(), "uptime_start": _uptime(), "loadavg_start": os.getloadavg()}


def _run_worker(python_bin: str, task: Dict[str, Any], shim: bool) -> Dict[str, Any]:
    env = dict(os.environ)
    parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and os.path.abspath(p) != L._SHIM_PATH]
    if shim:
        parts = [L._SHIM_PATH] + parts
    env["PYTHONPATH"] = os.pathsep.join(parts)
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[k] = str(task["threads"])
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_HOME"] = L._DEFAULT_HF_HOME
    proc = subprocess.run([python_bin, os.path.abspath(__file__), "--worker", "--worker-task", json.dumps(task)],
                          capture_output=True, text=True, env=env, cwd=L._ROOT)
    lines = [x for x in proc.stdout.splitlines() if x.startswith("@@JSON@@")]
    if proc.returncode != 0 or not lines:
        return {"refused": f"{task['backend']}: worker exit {proc.returncode}: "
                           f"{(proc.stderr or proc.stdout)[-400:].strip()}"}
    return json.loads(lines[-1][len("@@JSON@@"):])


def first_divergence(ref: List[int], got: List[int]) -> Optional[int]:
    for i in range(min(len(ref), len(got))):
        if ref[i] != got[i]:
            return i
    return None if len(ref) == len(got) else min(len(ref), len(got))


def _foreign_cpu() -> Optional[float]:
    """CPU percent (of one core) used by every process that is not this
    benchmark: not this process, not an ancestor, not a descendant. None when
    `ps` cannot say."""
    try:
        out = subprocess.run(["ps", "-Ao", "pid=,ppid=,pcpu="], capture_output=True, text=True).stdout
    except OSError:
        return None
    rows = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3:
            try:
                rows.append((int(parts[0]), int(parts[1]), float(parts[2])))
            except ValueError:
                pass
    if not rows:
        return None
    parent = {pid: ppid for pid, ppid, _ in rows}
    mine = {os.getpid()}
    pid = os.getpid()
    while pid in parent and parent[pid] not in mine and parent[pid] > 1:
        pid = parent[pid]
        mine.add(pid)
    grew = True
    while grew:
        grew = False
        for pid, ppid, _ in rows:
            if ppid in mine and pid not in mine and ppid != 1:
                mine.add(pid)
                grew = True
    total = round(sum(cpu for pid, _, cpu in rows if pid not in mine), 1)
    if total > 50.0:
        top = max((r for r in rows if r[0] not in mine), key=lambda r: r[2])
        name = subprocess.run(["ps", "-p", str(top[0]), "-o", "comm="], capture_output=True, text=True).stdout.strip()
        sys.stderr.write(f"foreign cpu {total}%: largest is pid {top[0]} at {top[2]}% ({name})\n")
    return total


def _settled_foreign_cpu(max_foreign_cpu: float, patience_s: float = 90.0) -> Optional[float]:
    """`_foreign_cpu()` once it is at or below max_foreign_cpu, waiting up to
    patience_s for it. The previous backend's conversion writes files, and
    macOS's fseventsd then spends most of a core for some seconds (measured
    2026-12-13: 78% and 93% right after the ONNX worker, on a machine reserved
    for this benchmark). That is this benchmark's own wake, so the next backend
    waits for it instead of being measured beside it. What is returned is what
    was there when the wait ended, settled or not."""
    import time

    deadline = time.monotonic() + patience_s
    foreign = _foreign_cpu()
    while foreign is not None and foreign > max_foreign_cpu and time.monotonic() < deadline:
        time.sleep(5.0)
        foreign = _foreign_cpu()
    return foreign


def _alone(r: Dict[str, Any], max_foreign_cpu: float) -> bool:
    """True only when the result has a bracket of other processes' CPU use and
    neither end of it is above max_foreign_cpu.

    Not the load average: a backend that runs four threads lifts the 1-minute
    load above any useful threshold by itself, so the load bracket called the
    competitors "not alone" on a machine where `ps` showed nothing but this
    benchmark (#283, 2026-12-13, two runs inside a window reserved for it).
    The load bracket is still recorded beside it."""
    foreign = [r.get("foreign_cpu_before"), r.get("foreign_cpu_after")]
    return all(x is not None for x in foreign) and max(foreign) <= max_foreign_cpu


def _record_refusal(res: Dict[str, Any], backend: str, why: str) -> None:
    res[backend] = {"refused": why if why.startswith(backend) else f"{backend}: {why}"}
    print(f"SKIP {backend}: {res[backend]['refused'].split(': ', 1)[-1]}")


def parse_args():
    p = argparse.ArgumentParser(description="torchnative vs ONNX Runtime vs LiteRT (bench-only, D11 #283)")
    p.add_argument("--model", choices=["smollm2-135m"], default="smollm2-135m")
    p.add_argument("--backends", default=",".join(ALL_BACKENDS))
    p.add_argument("--prompt-lens", default="128,512")
    p.add_argument("--decode-tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--precisions", default="fp32",
                   help=f"comma list of {PRECISIONS}; results other than fp32 are keyed backend@precision")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-load", type=float, default=2.0)
    p.add_argument("--max-foreign-cpu", type=float, default=50.0,
                   help="percent of one core other processes may use around a run that counts as alone")
    p.add_argument("--bench-python", default=DEFAULT_BENCH_PY, help="interpreter of .caches/bench-venv")
    p.add_argument("--tn-python", default=DEFAULT_TN_PY, help="interpreter that runs the shim")
    p.add_argument("--out", default=os.path.join("tests", "bench", "results_competitors.json"))
    p.add_argument("--worker", action="store_true")
    p.add_argument("--worker-task", default="")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.worker:
        res = worker_main(json.loads(args.worker_task))
        sys.stdout.write("@@JSON@@" + json.dumps(res) + "\n")
        return 0

    load1 = os.getloadavg()[0]
    if load1 > args.max_load:
        sys.stderr.write(f"refusing to start: 1-minute load {load1:.2f} is above --max-load {args.max_load} "
                         f"(measurements run alone, AGENTS.md rule 8)\n")
        return 2
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    unknown = [b for b in backends if b not in ALL_BACKENDS]
    if unknown:
        sys.stderr.write(f"unknown backends {unknown}; choose from {ALL_BACKENDS}\n")
        return 2
    lens = [int(x) for x in args.prompt_lens.split(",")]
    precisions = [x.strip() for x in args.precisions.split(",") if x.strip()]
    bad = [x for x in precisions if x not in PRECISIONS]
    if bad:
        sys.stderr.write(f"unknown precisions {bad}; choose from {PRECISIONS}\n")
        return 2
    scratch = os.path.join(SCRATCH, args.model)
    os.makedirs(scratch, exist_ok=True)

    meta: Dict[str, Any] = {
        "root": L._ROOT, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "prompt_lens": lens, "decode_tokens": args.decode_tokens, "repeats": args.repeats,
        "threads": args.threads, "precisions": precisions, "verify_prompt": L.VERIFY_PROMPT, "verify_tokens": VERIFY_TOKENS,
        "reference": "upstream torch float32, transformers generate, greedy, eager attention",
        "host": host_info(), "bench_python": args.bench_python, "tn_python": args.tn_python,
    }
    results: Dict[str, Any] = {}

    need_ref = bool(backends)
    ref_tokens: Optional[List[int]] = None
    if need_ref:
        if not os.path.isfile(args.bench_python):
            meta["reference_refused"] = f"reference: no bench venv at {args.bench_python} (see requirements-competitors.txt)"
            print("SKIP reference: " + meta["reference_refused"])
        else:
            ref = _run_worker(args.bench_python, {"backend": "reference", "threads": args.threads}, shim=False)
            if "refused" in ref:
                meta["reference_refused"] = ref["refused"]
                print("SKIP reference: " + ref["refused"])
            else:
                ref_tokens = ref["tokens"]
                meta["bench_torch_version"] = ref["torch_version"]

    for b, prec in [(b, x) for x in precisions for b in backends]:
        key = b if prec == "fp32" else f"{b}@{prec}"
        if prec != "fp32" and not (b.startswith("torchnative") or b.startswith("llamacpp-")):
            _record_refusal(results, key, f"{b}: this bench exports float32 only for this backend")
            continue
        if b.startswith("torchnative"):
            # `torchnative-cpu-compiled` (issue #505): the same worker and the same
            # loop, the module attached with `torchnative.compile(model,
            # backend="replay")` and stepping through a StaticCache.
            compiled = b.endswith("-compiled")
            dev = b.split("-")[1]
            if lens != L.PREFILL_LENGTHS or args.decode_tokens != L.DECODE_STEPS:
                _record_refusal(results, key, f"bench_llama_cpp's worker fixes prompt lengths {L.PREFILL_LENGTHS} "
                                            f"and {L.DECODE_STEPS} decode steps; got {lens} and {args.decode_tokens}")
                continue
            if not os.path.isfile(args.tn_python):
                _record_refusal(results, key, f"no interpreter at {args.tn_python}")
                continue
            foreign_before = _settled_foreign_cpu(args.max_foreign_cpu)
            try:
                r = L.run_torchnative_task(
                    args.tn_python,
                    {"model": args.model, "format": TN_PRECISION[prec][1], "device": dev, "mode": TN_PRECISION[prec][0],
                     "dtype": TN_PRECISION[prec][2],
                     "reps": args.repeats, "warmup": 1, "profile": False,
                     "kv_cache": "static" if compiled else "dynamic",
                     "compile": "replay" if compiled else None},
                    args.threads, L._DEFAULT_GGUF_VENV)
            except Exception as e:  # noqa: BLE001
                _record_refusal(results, key, f"worker failed: {e}")
                continue
            if not r.get("is_shim"):
                _record_refusal(results, key, "worker did not run the shim (torch._C has no _aten_implemented)")
                continue
            r["foreign_cpu_before"], r["foreign_cpu_after"] = foreign_before, _foreign_cpu()
            if compiled:
                stats = r.get("replay_stats_decode_steps") or {}
                if stats.get("eager") or stats.get("refused") or not stats.get("replayed"):
                    _record_refusal(results, key, f"the worker did not replay every timed decode step: {stats}")
                    continue
                r["kv_cache"] = f"static cache of {L.STATIC_CACHE_LEN}, written in place"
                for section in ("replay_stats_prefill", "replay_stats_decode_other"):
                    seen = r.get(section) or {}
                    if seen.get("eager") or seen.get("refused"):
                        # The decode number stands (every timed step was replayed);
                        # calls of this section ran eagerly and the result says so.
                        print(f"NOTE {b}: {section}: {seen.get('eager')} calls ran eagerly, "
                              f"not replayed: {seen.get('reasons')}")
            else:
                r["kv_cache"] = "dynamic cache (transformers default)"
            toks = r.get("verify", {}).get("tokens_128", [])[:VERIFY_TOKENS]
        else:
            if not os.path.isfile(args.bench_python):
                _record_refusal(results, key, f"no bench venv interpreter at {args.bench_python}")
                continue
            foreign_before = _settled_foreign_cpu(args.max_foreign_cpu)
            before = list(os.getloadavg())
            r = _run_worker(args.bench_python, {
                "backend": b, "reps": args.repeats, "prompt_lens": lens, "decode_tokens": args.decode_tokens,
                "threads": args.threads, "scratch": scratch, "precision": prec}, shim=False)
            if "refused" not in r:
                r["load_before"], r["load_after"] = before, list(os.getloadavg())
                r["foreign_cpu_before"], r["foreign_cpu_after"] = foreign_before, _foreign_cpu()
            if "refused" in r:
                _record_refusal(results, key, r["refused"])
                continue
            toks = r.get("verify", {}).get("tokens_32", [])
        if ref_tokens is not None:
            div = first_divergence(ref_tokens[: len(toks)], toks)
            r["agreement"] = {"grade": "agrees" if div is None else "diverges", "first_divergence_index": div,
                              "compared_tokens": min(len(ref_tokens), len(toks)),
                              "oracle": "upstream torch float32 greedy"}
        else:
            r["agreement"] = {"grade": "not measured: reference unavailable"}
        # Every backend carries the load and the other processes' CPU around its own run; a
        # run with other processes above --max-foreign-cpu was not measured alone (AGENTS.md rule 8)
        # and says so, rather than reading as a clean number (#283, 2026-12-09:
        # the competitors ran while the host load climbed to 7.35 unrecorded).
        r["alone"] = _alone(r, args.max_foreign_cpu)
        results[key] = r
        print(f"done {key}: " + (f"decode median tok/s {r['decode'].get('median_decode_tok_s')}"
                                 if "decode" in r else "no decode"))

    meta["host"]["uptime_end"] = _uptime()
    meta["host"]["loadavg_end"] = os.getloadavg()
    meta["not_alone"] = sorted(k for k, v in results.items() if "refused" not in v and not v.get("alone"))
    meta["reference_tokens"] = ref_tokens
    out_path = args.out if os.path.isabs(args.out) else os.path.join(L._ROOT, args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"metadata": meta, "models": {args.model: results}}, f, indent=2)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
