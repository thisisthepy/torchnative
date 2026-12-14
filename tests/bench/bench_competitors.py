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
  litertlm-cpu / litertlm-gpu        LiteRT-LM (Google's LLM runtime; pip litert-lm-api) running the prebuilt
                                     litert-community SmolLM2-135M .litertlm; CPU = XNNPACK, GPU = WebGPU
                                     (Metal on macOS). Its own tokenizer and quantized weights (see below)
  llamacpp-cpu / llamacpp-metal      GGUF (F32, F16, BF16 or Q8_0) -> llama-cpp-python (a pinned bench-only package)
  strata-metal, magnitude-metal      two GGUF engines that are applications, not libraries (issue: owner
                                     request 2026-12-14); always recorded as refused, with the reason below

Precision axis (owner, 2026-12-14: performance is compared per precision, never across precisions):
  --precisions fp32,fp16,bf16,int8,fp8,int4 runs every engine at every precision it genuinely supports and the
  result is `models -> <model> -> <precision> -> <backend> -> row`; each row records
  `precision: {label, weights, activations}` (activations only as far as known). A table is printed per
  precision and only its own rows are compared. An engine that lacks a precision is recorded as refused
  with the reason: torchnative (cpu, mps, cpu-compiled): fp32/fp16/bf16 via model dtype, int8 = quantize_
  Q8_0 blocks (not on cpu-compiled); llama.cpp: F32/F16/BF16/Q8_0 GGUFs from its own converter;
  onnxruntime-genai: fp32 and int8 (its CPU provider cannot run its fp16/bf16 models); LiteRT-LM: int8
  only (the single litert-community file; labelled weights_differ); the static ONNX/LiteRT and
  litert-kv-cpu schemes: fp32 only. The float32 reference tokens grade only the fp32 tables; below
  fp32 a divergence is expected and says so.

The same work for every backend (owner, 2026-12-13: a decode that recomputes the whole sequence
is not the work torchnative does, so it is not a comparison). The KV-cached backends are
torchnative-*, onnxruntime-genai-cpu, litert-kv-cpu, litertlm-* and llamacpp-*; they share
  * the model and dtype: SmolLM2-135M, float32 weights of the same snapshot;
  * the prompt: the same token ids (the Hugging Face tokenizer's), 128 and 512 ids for prefill;
  * the generated length and the clock: the prompt and the first token are outside the clock,
    then decode_tokens - 1 single-token steps through the KV cache are timed (bench_llama_cpp's
    torchnative worker, step for step);
  * the thread count (--threads) and greedy argmax, graded against upstream float32 tokens.
The older static backends (onnxruntime-cpu, litert-cpu) stay, labelled as not comparable
(comparable_to_kv_cached_decode false) and are left out of every summary.

LiteRT-LM (litertlm-cpu, litertlm-gpu; owner, 2026-12-14: LiteRT's real LLM path, not the plain converter):
  * `uv pip install litert-lm-api==0.20.1` ships a macosx_12_0_arm64 wheel with the native runtime;
    the model is litert-community/SmolLM2-135M-Instruct (SmolLM2_135M_Instruct.litertlm, about 143 MB,
    so 8-bit weights, not float32), downloaded once into .caches/litertlm/. It is NOT the same weights
    as the float32 rows, and the Instruct variant of the same base: labelled weights_differ, the way the
    GGUF entries are labelled.
  * It takes text, not token ids, and tokenizes itself, so the work is LiteRT-LM's own
    litert_lm.Benchmark (the engine's own prefill and decode counters, prefill_tokens=S exactly,
    decode_tokens=N): TTFT and prefill tok/s from the prefill pass, decode tok/s of N tokens after the
    first. Not graded against upstream float32 tokens (different weights); the greedy text is recorded.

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

Strata (github.com/Niko1221/Strata, MIT, Apple Silicon "Metal engine", its Mac guide) and Magnitude
(github.com/magnitudedev/magnitude, Apache-2.0, a Rust engine with a `llama` family) were read from their
own READMEs and docs. Both are installed as an app or by a `curl | sh` installer into the home folder
(not a Python package, nothing to pin in requirements-competitors.txt), both serve an OpenAI-compatible
HTTP API (Magnitude: `magnitude serve`, http://127.0.0.1:10100/inference/v1/chat/completions), and both
run only the model families they ship kernels for (Strata: Qwen3.x, Ornith, Hy4, Inkling MoE packs, with
its own multi-token MTP drafter; Magnitude: `magnitude models families`, with a speculative drafter chosen
by itself). That makes the common task impossible to do honestly through them: the chat API takes text, not
the shared token ids; there is no single-token step to time, so the prompt-and-first-token-outside-the-clock
rule cannot be kept; and speculative drafting changes the work per token. The harness therefore records
both as refused with the reason, never a number from a different task. If a build ever exposes a
token-id completion call with the drafter off and a Llama-family GGUF of SmolLM2-135M loads, add a worker
beside llamacpp_worker; `strata-metal` and `magnitude-metal` are reserved names for that.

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
  .caches/spike-venv/bin/python tests/bench/bench_competitors.py --backends onnxruntime-cpu,litert-cpu,torchnative-cpu --precisions fp32

Everything it makes goes to .scratch/bench-competitors/ (git-ignored). No U+2014 anywhere.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import bench_llama_cpp as L  # stdlib-only at import time; main() is guarded

ALL_BACKENDS = [
    "torchnative-cpu", "torchnative-cpu-compiled", "torchnative-mps",
    "onnxruntime-cpu", "onnxruntime-coreml", "onnxruntime-qnn",
    "litert-cpu", "litert-gpu",
    "onnxruntime-genai-cpu", "litert-kv-cpu", "litertlm-cpu", "litertlm-gpu",
    "llamacpp-cpu", "llamacpp-metal",
    "strata-metal", "magnitude-metal",
]
# Engines that are applications with an HTTP chat API: refused by name, with the reason (see the
# module docstring). The binary name is looked up only to say whether it is installed here.
APP_ENGINES = {
    "strata-metal": (
        "strata",
        "Strata is an app/terminal tool with an OpenAI-compatible server, not a library; it runs only its own "
        "model packs (Qwen3.x, Ornith, Hy4, Inkling MoE GGUFs; no SmolLM2-135M), drafts with its own MTP layer, "
        "and takes text, not the shared token ids; no single-token step can be timed"),
    "magnitude-metal": (
        "magnitude",
        "Magnitude is a service (`magnitude serve`, HTTP chat API) installed by an installer, not a library; its chat "
        "API takes text, not the shared token ids, it picks a speculative drafter itself, and no "
        "single-token step can be timed, so its tok/s is not the task the other backends do"),
}
ORT_PROVIDER = {
    "onnxruntime-cpu": "CPUExecutionProvider",
    "onnxruntime-coreml": "CoreMLExecutionProvider",
    "onnxruntime-qnn": "QNNExecutionProvider",
}
PRECISIONS = ["fp32", "fp16", "bf16", "fp8", "int8", "int4"]
# What each precision means per engine family: (weights, activations). "int8" is weight-only or
# block-quantised 8-bit; the activations column says what is known, not more.
PRECISION_DESC = {
    "torchnative": {
        "fp32": ("float32", "float32"), "fp16": ("float16", "float16"), "bf16": ("bfloat16", "bfloat16"),
        "int8": ("int8 (GGUF Q8_0 blocks: 32 values + one fp16 scale, quantize_ of the float32 weights)", "float32"),
        "int4": ("int4 (GGUF Q4_0 blocks: 32 values + one fp16 scale = 4.5 bits/weight, symmetric, quantize_ of the "
                 "float32 weights; the embedding stays dense)", "float32"),
        "fp8": ("fp8 weight-only: torch.float8_e4m3fn (E4M3, 8 bits/weight, no scale) for every nn.Linear weight "
                "(lm_head included), upcast to float32 per call; embedding and norms float32; M1 has no fp8 "
                "hardware, so this is storage emulation", "float32"),
    },
    "llamacpp": {
        "fp32": ("F32 GGUF", "f32"), "fp16": ("F16 GGUF", "per ggml kernel (not asserted by this harness)"),
        "bf16": ("BF16 GGUF", "per ggml kernel (not asserted by this harness)"),
        "int8": ("Q8_0 GGUF", "per ggml kernel (CPU vec_dot quantises activations to Q8_0; not asserted)"),
        "int4": ("int4 (GGUF Q4_0: 32-value blocks + one fp16 scale = 4.5 bits/weight, symmetric, llama-quantize of the "
                 "F32 GGUF; Q4_K_M, the common choice, is a different k-quant scheme and is not run)",
                 "per ggml kernel (CPU vec_dot quantises activations to Q8_0; not asserted)"),
        "fp8": ("F8_E4M3 GGUF (ggml type 43, E4M3, 8 bits/weight, no scale) for the 210 2-D linear weights; the tied "
                "embedding/lm_head and 1-D norms stay F16/F32; made by make_f8_gguf.py from the F16 GGUF; no fp8 "
                "hardware on M1, CPU dequantises per op",
                "f32 (CPU ggml_vec_dot_f8_e4m3_f32)"),
    },
    "genai": {
        "fp32": ("float32", "float32"), "fp16": ("float16", "float16"), "bf16": ("bfloat16", "bfloat16"),
        "int8": ("int8 weight-only (MatMulNBits, builder -p int8, block 32, symmetric)",
                 "int8 (builder CPU default accuracy_level 4: input A quantised to int8)"),
        "int4": ("int4 weight-only (MatMulNBits 4-bit, builder -p int4, block 32, symmetric)",
                 "int8 (builder CPU default accuracy_level 4: input A quantised to int8)"),
    },
    "litertlm": {"int8": ("8-bit (prebuilt .litertlm, about 1 byte per weight)", "unknown: engine default")},
    "static": {"fp32": ("float32", "float32")},
}
KV_FAMILY_PRECISIONS = {"torchnative": PRECISIONS, "llamacpp": PRECISIONS, "genai": ["fp32", "int8", "int4"],
                        "litertlm": ["int8"], "static": ["fp32"]}
# bench_llama_cpp / converter / builder spellings of a precision
GGUF_OUTTYPE = {"fp32": "f32", "fp16": "f16", "bf16": "bf16", "int8": "q8_0", "int4": "q4_0", "fp8": "f8_e4m3"}
TORCH_DTYPE = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16", "int8": "float32", "int4": "float32",
               "fp8": "float32"}
QUANT_PRECISIONS = ("int8", "int4")  # torchnative quantize_ block formats (GGUF_OUTTYPE spelling)
VERIFY_TOKENS = 32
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


GGUF_NAMES = {"fp32": "SmolLM2-135M-F32.gguf", "fp16": "SmolLM2-135M-F16.gguf",
              "bf16": "SmolLM2-135M-BF16.gguf", "int8": "SmolLM2-135M-Q8_0.gguf", "int4": "SmolLM2-135M-Q4_0.gguf",
              "fp8": "SmolLM2-135M-F8_E4M3.gguf"}


def _gguf(snap, scratch, prec):
    """The GGUF of the snapshot at this precision, converted once (llama.cpp's own converter, run
    from the checkout under .caches; nothing of it is copied here) and cached in the scratch directory."""
    path = os.path.join(scratch, GGUF_NAMES[prec])
    if os.path.isfile(path):
        return path
    if prec == "int4":  # the converter has no q4_0 outtype: llama.cpp's own llama-quantize of the F32 GGUF
        quant = os.path.join(L._CACHES, "llama.cpp", "build", "bin", "llama-quantize")
        if not os.path.isfile(quant):
            raise Refused(f"no int4 GGUF at {path} and no llama-quantize at {quant} to make it")
        src = _gguf(snap, scratch, "fp32")
        p = subprocess.run([quant, src, path + ".part", "Q4_0"], capture_output=True, text=True)
        if p.returncode != 0 or not os.path.isfile(path + ".part"):
            raise Refused(f"{quant} Q4_0 failed (exit {p.returncode}): {p.stderr.strip()[-300:]}")
        os.replace(path + ".part", path)
        return path
    if prec == "fp8":  # neither the converter nor llama-quantize writes F8_E4M3: make_f8_gguf.py rewrites the F16 GGUF
        gpy = os.path.join(L._CACHES, "llama.cpp-latest", "gguf-py")
        if not os.path.isdir(gpy):
            raise Refused(f"no fp8 GGUF at {path} and no gguf-py checkout at {gpy} to make it")
        src = _gguf(snap, scratch, "fp16")
        p = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_f8_gguf.py"),
                            src, path + ".part", gpy], capture_output=True, text=True)
        if p.returncode != 0 or not os.path.isfile(path + ".part"):
            raise Refused(f"make_f8_gguf.py failed (exit {p.returncode}): {p.stderr.strip()[-300:]}")
        os.replace(path + ".part", path)
        return path
    conv = os.path.join(L._CACHES, "llama.cpp", "convert_hf_to_gguf.py")
    if not os.path.isfile(conv):
        raise Refused(f"no {prec} GGUF at {path} and no converter at {conv} to make it")
    tmp = path + ".part"
    p = subprocess.run([sys.executable, conv, snap, "--outtype", GGUF_OUTTYPE[prec], "--outfile", tmp],
                       capture_output=True, text=True)
    if p.returncode != 0 or not os.path.isfile(tmp):
        raise Refused(f"{conv} --outtype {GGUF_OUTTYPE[prec]} failed (exit {p.returncode}): {p.stderr.strip()[-300:]}")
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
    prec = task["precision"]
    gguf = _gguf(L.SMOLLM2_SNAP, task["scratch"], prec)
    n_ctx = max(max(lens), len(prompt) + ndec) + 8
    llm = llama_cpp.Llama(model_path=gguf, n_ctx=n_ctx, n_batch=n_ctx, n_threads=threads,
                          n_threads_batch=threads, n_gpu_layers=-1 if backend == "llamacpp-metal" else 0,
                          logits_all=False, verbose=False)
    out["kv_cache"] = "llama.cpp context KV cache"
    out["llama_cpp_python_version"] = llama_cpp.__version__
    out["gpu_offload_supported"] = offload
    out["n_gpu_layers"] = -1 if backend == "llamacpp-metal" else 0
    out["system_info"] = llama_cpp.llama_print_system_info().decode("utf-8", "replace").strip()
    out["files"] = {"gguf": gguf, "gguf_bytes": os.path.getsize(gguf), "gguf_outtype": GGUF_OUTTYPE[prec]}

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
    """ONNX Runtime through onnxruntime-genai: its builder's model at the task precision, its KV-cached loop."""
    backend = task["backend"]
    try:
        import onnxruntime_genai as og
        import onnxruntime
    except ImportError as e:
        raise Refused(f"{backend}: onnxruntime-genai is not installed in the bench venv ({e})")
    import numpy as np
    reps, lens, ndec = int(task["reps"]), task["prompt_lens"], int(task["decode_tokens"])
    prec = task["precision"]
    d = os.path.join(task["scratch"], f"genai-smollm2-135m-{prec}-cpu-{og.__version__}")
    cfg_path = os.path.join(d, "genai_config.json")
    if not os.path.isfile(cfg_path):
        p = subprocess.run([sys.executable, "-m", "onnxruntime_genai.models.builder", "-i", L.SMOLLM2_SNAP,
                            "-o", d, "-p", prec, "-e", "cpu", "-c", os.path.join(task["scratch"], "genai-cache")],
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
    out["conversion"] = f"onnxruntime_genai.models.builder -p {prec} -e cpu"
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
    for _ in range(min(8, ndec - 1)):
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


LITERTLM_MODEL = "SmolLM2_135M_Instruct.litertlm"
LITERTLM_REPO = "litert-community/SmolLM2-135M-Instruct"


def litertlm_model_path():
    """The prebuilt .litertlm in .caches/litertlm, downloaded once from Hugging Face (not committed)."""
    d = os.path.join(L._CACHES, "litertlm")
    path = os.path.join(d, LITERTLM_MODEL)
    if os.path.isfile(path):
        return path
    import urllib.request
    os.makedirs(d, exist_ok=True)
    url = f"https://huggingface.co/{LITERTLM_REPO}/resolve/main/{LITERTLM_MODEL}"
    try:
        urllib.request.urlretrieve(url, path + ".part")
    except Exception as e:  # noqa: BLE001
        raise Refused(f"no {path} and the download of {url} failed: {type(e).__name__}: {e}")
    os.replace(path + ".part", path)
    return path


def litertlm_worker(task, tok, out):
    """LiteRT-LM through its Python package: its own Benchmark (prefill_tokens=S, decode_tokens=N)."""
    backend = task["backend"]
    try:
        import litert_lm
        from importlib.metadata import version
    except ImportError as e:
        raise Refused(f"{backend}: litert-lm-api is not installed in the bench venv ({e})")
    if task.get("precision", "int8") != "int8":
        raise Refused(precision_refusal(backend, task["precision"]))
    reps, lens, ndec = int(task["reps"]), task["prompt_lens"], int(task["decode_tokens"])
    gpu = backend.endswith("-gpu")
    model = litertlm_model_path()
    max_tokens = max(max(lens), 8) + ndec + 16

    def bench(prefill, decode):
        b = litert_lm.Backend.GPU() if gpu else litert_lm.Backend.CPU(thread_count=int(task["threads"]))
        return litert_lm.Benchmark(model, b, prefill_tokens=prefill, decode_tokens=decode,
                                   max_num_tokens=max_tokens)

    out["kv_cache"] = "LiteRT-LM engine KV cache"
    out["litert_lm_api"] = version("litert-lm-api")
    out["model_file"] = {"repo": LITERTLM_REPO, "file": model, "bytes": os.path.getsize(model)}
    out["quantization"] = "prebuilt .litertlm (about 1 byte per weight: 8-bit), activations per engine default"
    out["backend_runtime"] = "XNNPACK on CPU" if not gpu else "WebGPU delegate (Metal on macOS)"
    out["weights_differ"] = ("SmolLM2-135M-Instruct 8-bit .litertlm, LiteRT-LM's own tokenizer; the float32 rows "
                             "run the base SmolLM2-135M snapshot, so tokens are not graded against them")
    out["files"] = {"litertlm": model}
    try:
        def runs(prefill_tokens, decode_tokens):
            """A fresh engine per setting (the counts are engine settings); one warmup run, then reps."""
            with bench(prefill_tokens, decode_tokens) as bm:
                bm.run()
                return [bm.run() for _ in range(reps)]

        prefill: Dict[str, Any] = {}
        for S in lens:
            rs = runs(S, 2)
            if any(r.last_prefill_token_count != S for r in rs):
                raise Refused(f"{backend}: prefilled {rs[-1].last_prefill_token_count} tokens, wanted {S}")
            ms = [r.time_to_first_token_in_second * 1000.0 for r in rs]
            tps = [r.last_prefill_tokens_per_second for r in rs]
            prefill[str(S)] = {
                "samples_ttft_ms": ms, "stats_ttft_ms": L._stats(ms), "median_ttft_ms": L._stats(ms)["median"],
                "samples_prefill_tok_s": tps, "stats_prefill_tok_s": L._stats(tps),
                "median_prefill_tok_s": L._stats(tps)["median"],
            }
        out["prefill"] = prefill
        rs = runs(5, ndec)  # the 5-token prompt of the other rows
        ttft5 = [r.time_to_first_token_in_second * 1000.0 for r in rs]
        tps = [r.last_decode_tokens_per_second for r in rs]
        counts = [r.last_decode_token_count for r in rs]
        ms = [c / t * 1000.0 for c, t in zip(counts, tps)]
        out["decode"] = {
            "steps": ndec, "timed_steps": counts[-1], "comparable_to_kv_cached_decode": True,
            "decode_clock": "LiteRT-LM BenchmarkInfo.last_decode_tokens_per_second (engine-side)",
            "samples_ttft_prompt5_ms": ttft5, "median_ttft_prompt5_ms": L._stats(ttft5)["median"],
            "samples_decode_ms": ms, "stats_decode_ms": L._stats(ms),
            "samples_decode_tok_s": tps, "stats_decode_tok_s": L._stats(tps),
            "median_decode_tok_s": L._stats(tps)["median"],
        }
        b = litert_lm.Backend.GPU() if gpu else litert_lm.Backend.CPU(thread_count=int(task["threads"]))
        with litert_lm.Engine(model, backend=b) as eng:
            with eng.create_session(apply_prompt_template=False,
                                    sampler_config=litert_lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=0),
                                    max_output_tokens=VERIFY_TOKENS) as sess:
                sess.run_prefill([L.VERIFY_PROMPT])
                text = sess.run_decode().texts[0]
        out["verify"] = {"text_32": text, "tokens_32": [],
                         "note": "text only: LiteRT-LM's tokenizer and weights differ from the float32 reference"}
    except Refused:
        raise
    except Exception as e:  # noqa: BLE001
        raise Refused(f"{backend}: LiteRT-LM failed: {type(e).__name__}: {str(e)[:300]}")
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


def family(backend: str) -> str:
    if backend.startswith("torchnative"):
        return "torchnative"
    if backend.startswith("llamacpp-"):
        return "llamacpp"
    if backend == "onnxruntime-genai-cpu":
        return "genai"
    if backend.startswith("litertlm-"):
        return "litertlm"
    return "static"


def precision_refusal(backend: str, prec: str) -> Optional[str]:
    """Why this engine does not run this precision at all (None when it does or may)."""
    fam = family(backend)
    if backend == "torchnative-cpu-compiled" and prec in QUANT_PRECISIONS:
        return (f"{backend}: the replay capture cannot trace a block-quantised ({GGUF_OUTTYPE[prec].upper()}) linear (measured 2026-12-14: "
                f"NotImplementedError 'this tensor is block-quantised; it has no dense storage for a kernel to read'); "
                f"torchnative-cpu and -mps run int8 eagerly")
    if backend == "torchnative-cpu-compiled" and prec == "fp8":
        return (f"{backend}: the replay capture cannot read a float8_e4m3fn tensor (measured 2026-12-14: 'torch._C shim "
                f"cannot read the raw bytes of a torch.float8_e4m3fn tensor's candle storage'); torchnative-cpu runs "
                f"fp8 weight-only eagerly")
    if backend == "torchnative-mps" and prec == "fp8":
        return (f"{backend}: float8_e4m3fn cannot be moved to the Metal device's compute (measured 2026-12-14: "
                f"RuntimeError 'aten.matmul.default: candle: Metal contiguous to_dtype F8E4M3 F32 not implemented'); "
                f"M1 also has no fp8 hardware; torchnative-cpu runs fp8 weight-only")
    if prec in KV_FAMILY_PRECISIONS[fam]:
        return None
    if fam == "genai" and prec == "fp8":
        return (f"{backend}: onnxruntime-genai 0.20.0's model builder offers int4, int8, bf16, fp16 and fp32 only "
                f"(-p choices); there is no fp8 precision to build, on any provider")
    if fam == "genai":
        return (f"{backend}: onnxruntime-genai 0.20.0's CPU provider cannot run its own {prec} model (measured "
                f"2026-12-14: fp16 fails in a Cast node while loading, bf16 has no Where(bf16) kernel); "
                f"the builder's {prec} targets CUDA/WebGPU/DML")
    if fam == "litertlm":
        return (f"{backend}: the only SmolLM2-135M LiteRT-LM file is the 8-bit {LITERTLM_REPO} "
                f"{LITERTLM_MODEL}; litert-community publishes no {prec} build of it, and the "
                f"engine takes no on-the-fly conversion")
    return (f"{backend}: this scheme is implemented here for float32 only (the static-shape graph is "
            f"exported from the float32 reference), so {prec} is not run")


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
        if backend.startswith("litertlm-"):
            return litertlm_worker(task, tok, out)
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
        text = (proc.stderr or proc.stdout).strip()
        last = text.splitlines()[-1] if text else "no output"  # the exception line, which names the reason
        return {"refused": f"{task['backend']}: worker exit {proc.returncode}: {last[:300]} "
                           f"[stderr tail: {text[-300:]}]"}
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
    print(f"SKIP {backend}: {res[backend]['refused'].split(': ', 1)[-1].split(' [stderr tail', 1)[0]}")


def _cell(r: Dict[str, Any], section: str, key: str) -> str:
    v = (r.get(section) or {}).get(key)
    return "-" if v is None else f"{v:.1f}"


def print_summary(model: str, by_prec: Dict[str, Dict[str, Any]], lens: List[int]) -> None:
    """One table per precision: only rows of the same precision sit together, so every comparison
    in it is like for like. A row whose weights are another checkpoint says so."""
    for prec, rs in by_prec.items():
        print(f"\n== {model} @ {prec} (compare rows inside this table only) ==")
        head = f"{'backend':26} " + " ".join(f"pf{S:<4}tok/s" for S in lens) + "  decode tok/s  kv  note"
        print(head)
        for b, r in rs.items():
            if "refused" in r:
                print(f"{b:26} REFUSED: {r['refused'].split(': ', 1)[-1].split(' [stderr tail', 1)[0][:130]}")
                continue
            pf = " ".join(f"{_cell((r.get('prefill') or {}), str(S), 'median_prefill_tok_s'):>11}" for S in lens)
            dec = r.get("decode") or {}
            kv = "kv" if dec.get("comparable_to_kv_cached_decode", not str(r.get("kv_cache", "")).startswith("none")) else "no-kv"
            note = r.get("weights_differ_label") or ("" if r.get("alone") else "not alone")
            d = dec.get("median_decode_tok_s")
            print(f"{b:26} {pf}  {('-' if d is None else format(d, '.1f')):>12}  {kv:5} {note}")


def parse_args():
    p = argparse.ArgumentParser(description="torchnative vs ONNX Runtime vs LiteRT (bench-only, D11 #283)")
    p.add_argument("--model", choices=["smollm2-135m"], default="smollm2-135m")
    p.add_argument("--backends", default=",".join(ALL_BACKENDS))
    p.add_argument("--precisions", default=",".join(PRECISIONS),
                   help="comma list of fp32,fp16,bf16,int8,fp8,int4; an engine refuses (with the reason) a precision it lacks")
    p.add_argument("--prompt-lens", default="128,512")
    p.add_argument("--decode-tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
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
    scratch = os.path.join(SCRATCH, args.model)
    os.makedirs(scratch, exist_ok=True)

    meta: Dict[str, Any] = {
        "root": L._ROOT, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "prompt_lens": lens, "decode_tokens": args.decode_tokens, "repeats": args.repeats,
        "threads": args.threads, "verify_prompt": L.VERIFY_PROMPT, "verify_tokens": VERIFY_TOKENS,
        "reference": "upstream torch float32, transformers generate, greedy, eager attention",
        "host": host_info(), "bench_python": args.bench_python, "tn_python": args.tn_python,
    }
    precisions = [x.strip() for x in args.precisions.split(",") if x.strip()]
    bad = [x for x in precisions if x not in PRECISIONS]
    if bad:
        sys.stderr.write(f"unknown precisions {bad}; choose from {PRECISIONS}\n")
        return 2
    by_prec: Dict[str, Dict[str, Any]] = {}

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

    for prec in precisions:
        results = by_prec.setdefault(prec, {})
        for b in backends:
            if b in APP_ENGINES:
                binary, why = APP_ENGINES[b]
                found = shutil.which(binary)
                _record_refusal(results, b, why + (f" ({binary} found at {found}, still refused)" if found
                                                   else f" ({binary} is not installed here)"))
                continue
            why_not = precision_refusal(b, prec)
            if why_not:
                _record_refusal(results, b, why_not)
                continue
            if b.startswith("torchnative"):
                # `torchnative-cpu-compiled` (issue #505): the same worker and the same
                # loop, the module attached with `torchnative.compile(model,
                # backend="replay")` and stepping through a StaticCache.
                compiled = b.endswith("-compiled")
                dev = b.split("-")[1]
                if not os.path.isfile(args.tn_python):
                    _record_refusal(results, b, f"no interpreter at {args.tn_python}")
                    continue
                foreign_before = _settled_foreign_cpu(args.max_foreign_cpu)
                try:
                    r = L.run_torchnative_task(
                        args.tn_python,
                        {"model": args.model, "format": GGUF_OUTTYPE[prec] if prec in QUANT_PRECISIONS else "f32",
                         "dtype": TORCH_DTYPE[prec], "device": dev,
                         "mode": "quant" if prec in QUANT_PRECISIONS else "fp8w" if prec == "fp8" else "dense",
                         "prefill_lengths": lens, "decode_steps": args.decode_tokens,
                         "reps": args.repeats, "warmup": 1, "profile": False,
                         "kv_cache": "static" if compiled else "dynamic",
                         "compile": "replay" if compiled else None},
                        args.threads, L._DEFAULT_GGUF_VENV)
                except Exception as e:  # noqa: BLE001
                    _record_refusal(results, b, f"worker failed: {e}")
                    continue
                if not r.get("is_shim"):
                    _record_refusal(results, b, "worker did not run the shim (torch._C has no _aten_implemented)")
                    continue
                r["foreign_cpu_before"], r["foreign_cpu_after"] = foreign_before, _foreign_cpu()
                if compiled:
                    stats = r.get("replay_stats_decode_steps") or {}
                    if stats.get("eager") or stats.get("refused") or not stats.get("replayed"):
                        _record_refusal(results, b, f"the worker did not replay every timed decode step: {stats}")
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
                    _record_refusal(results, b, f"no bench venv interpreter at {args.bench_python}")
                    continue
                foreign_before = _settled_foreign_cpu(args.max_foreign_cpu)
                before = list(os.getloadavg())
                r = _run_worker(args.bench_python, {
                    "backend": b, "precision": prec, "reps": args.repeats, "prompt_lens": lens, "decode_tokens": args.decode_tokens,
                    "threads": args.threads, "scratch": scratch}, shim=False)
                if "refused" not in r:
                    r["load_before"], r["load_after"] = before, list(os.getloadavg())
                    r["foreign_cpu_before"], r["foreign_cpu_after"] = foreign_before, _foreign_cpu()
                if "refused" in r:
                    _record_refusal(results, b, r["refused"])
                    continue
                toks = r.get("verify", {}).get("tokens_32", [])
            w, act = PRECISION_DESC[family(b)][prec]
            r["precision"] = {"label": prec, "weights": w, "activations": act}
            if b.startswith("litertlm-"):
                r["weights_differ_label"] = "weights differ: Instruct variant, 8-bit, LiteRT-LM's own tokenizer"
            if b.startswith("litertlm-"):
                r["agreement"] = {"grade": "not comparable: different weights (Instruct, 8-bit) and tokenizer",
                                  "oracle": "none; greedy text recorded under verify.text_32"}
            elif ref_tokens is not None:
                div = first_divergence(ref_tokens[: len(toks)], toks)
                r["agreement"] = {"grade": "agrees" if div is None else "diverges", "first_divergence_index": div,
                                  "compared_tokens": min(len(ref_tokens), len(toks)),
                                  "oracle": "upstream torch float32 greedy"
                                            + ("" if prec == "fp32" else f" (precision is {prec}: divergence from float32 is expected, "
                                                                          "the tokens are not a same-precision oracle)")}
            else:
                r["agreement"] = {"grade": "not measured: reference unavailable"}
            # Every backend carries the load and the other processes' CPU around its own run; a
            # run with other processes above --max-foreign-cpu was not measured alone (AGENTS.md rule 8)
            # and says so, rather than reading as a clean number (#283, 2026-12-09:
            # the competitors ran while the host load climbed to 7.35 unrecorded).
            r["alone"] = _alone(r, args.max_foreign_cpu)
            results[b] = r
            print(f"done {b}: " + (f"decode median tok/s {r['decode'].get('median_decode_tok_s')}"
                                     if "decode" in r else "no decode"))

    meta["host"]["uptime_end"] = _uptime()
    meta["host"]["loadavg_end"] = os.getloadavg()
    meta["precisions"] = precisions
    meta["not_alone"] = sorted(f"{prec}/{k}" for prec, rs in by_prec.items() for k, v in rs.items()
                               if "refused" not in v and not v.get("alone"))
    meta["reference_tokens"] = ref_tokens
    out_path = args.out if os.path.isabs(args.out) else os.path.join(L._ROOT, args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"metadata": meta, "models": {args.model: by_prec}}, f, indent=2)
    print_summary(args.model, by_prec, lens)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
