# A native program from a model (#710)

Agent design note, 2027-01-02, for the request and first slice in issue #710. Every **proposal** is **not decided**, except where the weights live: the owner decided that on 2027-01-02 (section 4). Nothing was built or run; only the operations of two kept files were counted. Paths are under `torchnative/`; PMP paths are read only.

## 1. What a kept graph file holds today

- **Format.** One file per model: 19-byte magic, SHA-256, then zlib of JSON, at most 64 MiB packed and 1 GiB unpacked (`python/torchnative/compile/kept.py:36-40, 906-931`).
- **Version check.** Format 3 is in a digest with a hash of `torch._C` and `compile/*.py`, torch, transformers, Python, platform, CPU flags, config, module shapes, and size, time and head hash of the weight files (`kept.py:823-905`). Any difference means a compile (`kept.py:921`); no older format is read.
- **Python objects.** Literals are scalars, lists, tuples, graph references, device, dtype, layout, memory format and weight names (`kept.py:189-210`). Conditions are Python text read with `ast` (`kept.py:60-155`); the answer names transformers classes (`kept.py:308-346`). In memory a literal is a `Py<PyAny>` (`rust/torch_c/src/capture.rs:397-410`).
- **Weights.** Not in the file. A constant is a module path, an attribute and a shape (`kept.py:256-257, 280`); quantised blocks are `_PackedIntegers`, a mapped part of the model's file (`kept.py:284-301`, `rust/torch_c/src/packed.rs:17-40`).
- **Lengths.** Records per combination of integer inputs; a blend fits one integer from two records as `a*n+b`, two (prompt length, cache room) from four (`kept.py:316-318, 533-541`; `capture.rs:2764-2780`; `compile/__init__.py:381-395`). Only `StaticCache` (`kept.py:559-561`). The fit is checked on the recorded call only (`kept.py:761-766`).

## 2. What replay needs of Python (stands alone)

- **GIL.** `replay` and `issue` take a `Python` token and run under the GIL (`capture.rs:4828-4832, 5068`). `capture.rs`, `decoder_layer.rs` and `float_run.rs` never release it (no `allow_threads`, `detach`).
- **Held objects.** Every input, weight and node result is a `Py<PyAny>` in `Env` (`capture.rs:4612-4617`); tensors are `PyTensorBase` around a candle tensor (`rust/torch_c/src/tensor.rs:253-255`).
- **Calls back into Python.** Per node it builds a `PyTuple` and a `PyDict` (`capture.rs:5441-5456`) and calls `aten_dispatch` (`capture.rs:5482`; `aten.rs:2802`, 41,781 lines). Fused kinds skip it (`capture.rs:2366-2450`) but still take Python arguments (`decoder_layer.rs:77`, `quant.rs:472-476`). Guards, conditions and the `ModelOutput` are Python (`kept.py:555-673`). `torch_c` is a pyo3 `extension-module` (`rust/torch_c/Cargo.toml:8-10, 42`).
- **Reusable:** the arithmetic is candle code (`quant.rs:480`), the entry points are not.
- **Values a recorded step holds** (`capture.rs:388-410`, `kept.py:189-210`): (1) tensor references: input, weight, earlier result, with shape, dtype, device; (2) literals: int, float (inf, nan), bool, None, str, dtype, device, layout, memory format; (3) lists and tuples of these; (4) integers that follow the length as `a*n+b`; (5) weight names, dense or quantised blocks; (6) the in-place flag, and cache tensors written in place (`index_copy_`, `add_` on the position; `capture.rs:2301-2320, 2437-2455`). Overload strings, condition text and class names leave the plan.
- **What a plan without Python takes.** A closed table of typed ops with kernels that need no dispatcher, refusal of any other op at write time, views and aliasing stated, and `argmax` (the graph returns logits; `generate` picks outside).
- **Operations of Qwen3-0.6B, counted** in a kept file that Gemstone made with 0.1.0b13 on 2026-12-27 (three graphs, the prompt's and the token's): **1,978 nodes** a step of **27 to 29 kinds**. 367 `mul`, 196 quantised products, 169 `slice`, 140 `add`, 113 each of `pow`, `mean`, `add.Scalar` and `rsqrt` (RMSNorm, written out), 112 `transpose`, 84 `view`, 56 to 57 each of `unsqueeze`, `cat`, `neg`, `index_copy_`, `reshape` and `contiguous`, 28 each of attention, `silu`, `arange` and `add_`, and one or two each of `embedding`, `matmul`, `cos`, `sin`, `t`, `_to_copy` and `mul.Scalar`; the token's graph has `where` and `scalar_tensor` too (28 each). Replay fuses many of them, so fewer are issued. The format (q8_0, q4_0) is a matter of the weight, not of the graph (`quant.rs:51-55, 469`). Gemma 4 E4B for comparison: 3,781 to 3,788 nodes of 34 kinds. So the closed table for the first slice has about 30 entries, most of them views and element by element.

## 3. What AOT lacks to call a native library

PMP `python-multiplatform-ksp/src/main/python/typedpython/aot/`, `docs/design/typedpython-aot.md`, SPEC N-17.
- **Link.** One C file, host compiler, `-lm` only (`cc.py:78-83`; library `cc.py:100-106`). No input for extra objects, static libraries or target. No Android or iOS step exists; packaging is open (`typedpython-aot.md:1254-1259`).
- **Arrays.** `list[int]` and `list[float]` cross as counted handles, copied (`typedpython-aot.md:1116-1144`); `bytes` is refused at the boundary (`:602`). No pointer or view.
- **Typed value.** No declaration of a type the program does not compile; anything else is a compile error (`:616-631`). Needed: an `extern` declaration of a model type with `run(tokens) -> tokens`.
- **Mapped files.** No file I/O in the provided library (`:616-631`).
- **Proposal:** the link inputs (objects, libraries, search paths, per target) in `aot-build` and `aot-lib`, an `extern` type, and a read-only file mapping as a handle. The Rust side is built with `panic=abort`: nothing unwinds across the boundary (`:1144`).

## 4. Where the weights live

| Place | Limit (source) |
|---|---|
| iOS, iPadOS | 500 MB for all `__TEXT` sections, 4 GB uncompressed app; macOS 200 GB ([Apple](https://developer.apple.com/help/app-store-connect/reference/app-uploads/maximum-build-file-sizes/)) |
| Apple Background Assets | 200 GB and 200 packs a record, no per-pack limit found ([Apple](https://developer.apple.com/help/app-store-connect/reference/app-uploads/apple-hosted-asset-pack-size-limits)). On-demand resources: 8 GB a pack, deprecated from iOS 27 ([Apple](https://developer.apple.com/help/app-store-connect/reference/on-demand-resources-size-limits/)) |
| Google Play (compressed download) | base 500 MB, asset pack 1.5 GB, 4 GB with install-time packs, 30 GB on-demand; APK 100 MB ([Play](https://support.google.com/googleplay/android-developer/answer/9859372)) |
| Play asset packs | install-time packs are split APKs; fast-follow and on-demand are files in internal storage ([Android](https://developer.android.com/guide/app-bundle/asset-delivery)). `AssetManager.openFd` maps an uncompressed asset ([Android](https://developer.android.com/reference/android/content/res/AssetManager)) |
| Windows PE32+ | image limited to 2 GB; section sizes are 32-bit ([Microsoft](https://learn.microsoft.com/en-us/windows/win32/debug/pe-format)); `LNK1248` over 32-bit ([Microsoft](https://learn.microsoft.com/en-us/cpp/error-messages/tool-errors/linker-tools-error-lnk1248)) |
| Linux ELF | no file limit found; data past 2 GiB needs the medium code model and large sections ([lld](https://lld.llvm.org/ELF/large_sections.html)) |
| GitHub release | each file under 2 GiB, no total limit ([GitHub](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)) |

Sizes, computed from block sizes and not measured: Qwen3-0.6B q4_0 about 0.35 GB, q8_0 about 0.65 GB.

**Decided (owner, 2027-01-02, "1~3 진행" to the question below): a weights file mapped read-only beside the program, on every platform; on the desktop, weights inside the executable are an option.** The program holds the plan and the name of the file. Reasons: the `__TEXT`, PE, code-model and GitHub limits all bite at a few GB; a copy doubles memory. The desktop option is one file (weights appended, mapped at their offset), up to 2 GB on Windows. Android: install-time asset pack, stored uncompressed, mapped from its descriptor. iOS and macOS: bundle resource; large models on iOS: Background Assets. The file is GGUF or a file of our own with the blocks in kernel order (S2.5 keeps them so when they fit in memory, else mapped and slower).

## 5. The tokenizer

The answer needs text to ids, ids to text and special tokens; the chat template (Jinja) stays with the caller. Qwen3 is byte-level BPE from `tokenizer.json`. Options: (a) ids in and out; (b) the Hugging Face `tokenizers` Rust crate, Apache-2.0, works without Python ([repo](https://github.com/huggingface/tokenizers)); features, C dependencies and built size not verified; (c) write the needed part (byte-level BPE and its split rule), with a test against the crate on a corpus. **Proposal:** the first slice takes and gives ids, which is what `generate()` compares; (b) next, behind the `answer` loop; (c) only if (b) is too large.

## 6. Lengths

**Proposal:** at build: one decode plan (1 token) and one prefill plan with the length as a variable, for prompt lengths 1 to P and cache room R (for example P 512, R 2,048; KV cache then 0.24 GB in `float16`, 0.47 GB in `float32` if the head size is 128, to check against `config.json`). Refuse by name: `PromptTooLong`, `CacheFull`, `BatchNotOne`, `CacheDtypeNotBuilt`, `OpNotInPlan`. Chunked prefill is later.

## 7. The IR

| Candidate | Fit |
|---|---|
| StableHLO | 5 years back, 2 forward for portable artifacts ([OpenXLA](https://openxla.org/stablehlo/compatibility)); no op for q8_0/q4_0 blocks or in-place cache writes without `custom_call` |
| GGUF plus graph | GGUF is weights and metadata, aligned, mmap-ready ([spec](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)); the graph is code in llama.cpp |
| safetensors | weights only, not aligned ([IREE](https://iree.dev/guides/parameters/)) |
| ONNX, TOSA, ExecuTorch `.pte` | comparison only; `.pte` aligns segments for mmap ([ExecuTorch](https://docs.pytorch.org/executorch/stable/pte-file-format.html)) |

**Proposal:** our recorded plan in a stable form, plus GGUF-style weights. The kept file is already data (`kept.py:1-13`); drop its Python parts (condition text, class names, overload strings), close the op table, make `a*n+b` a first-class dimension, put a format number and a minimum-reader number in the header, and version the meaning of each op apart from the layout. Others: llama.cpp (graph in code, GGUF mapped), llamafile (weights in the executable; Windows runs under 4 GB, [repo](https://github.com/Mozilla-Ocho/llamafile)), IREE (module plus separate parameters), TVM AOT (parameters linked into C, [format](https://tvm.apache.org/docs/arch/model_library_format.html)), tinygrad (clang JIT, no export found), MAX (no Python-free load confirmed). Our choices come from: weights apart from program (IREE, ExecuTorch), mapped aligned blocks (GGUF), versioned closed op set (StableHLO), C link (TVM). No code is taken.

## 8. What it is worth

Measure alone, one machine, one thread count: program and weights size; time to first token from process start; peak memory; tokens a second against the same model under CPython with kept graphs. Gains: no torch or transformers import, no compile, no JSON or `ast` at start; per step the replay loop and guard check, 1.05 of 4.70 ms for SmolLM2-135M q4_0 (`STEPFUSION.md:9-18`), so at most about 1.3 times there. **Does not get faster:** products, attention and every kernel (same code), and prefill.

## 9. Division of work

The on-device expert's loop: `answer(step, prompt, rules, out) -> Result<End>`, `Step::run(tokens, want)`, `room()`, `len()`. **Theirs:** the loop, `Rules`, `End`, `Step` over plans. **Ours:** the plan and weights files, the kernels without pyo3, `Plan::open(plan, weights) -> Step`, the link. What does not fit:
1. `run(tokens)` takes any count; plans exist for 1 and up to P rows. Add `max_rows()` and a named refusal (or chunking inside `Step`).
2. `Want::Token` needs an argmax op that breaks ties as torch does (first index); ours.
3. `Out` with logits borrows a vocabulary-sized row from the step; use a lifetime or a buffer the caller gives.
4. Temperature, top-k, top-p with a seed cannot equal `generate(do_sample=True)` unless torch's generator is reproduced; only greedy is claimed equal.
5. No `truncate(n)` for drafting (S1.16); add later if wanted.

## 10. Steps

1. **Plan writer and reader.** Python writes a plan for Qwen3-0.6B q8_0 and q4_0; a Rust reader lists nodes. Done when the plan has the nodes of the kept trace (section 2) and an op outside the table is refused by name.
2. **The issue's slice.** Kernels without pyo3; a Rust program with the loop. Done when on macOS arm64 CPU it gives the same greedy tokens as `generate()` for three prompts, and links no Python.
3. **q4_0, lengths, refusals** of section 6, same check.
4. **AOT link.** Link inputs, `extern` type, handle of ids. Done when an `aot-build` program gives the step-2 tokens.
5. **Measurements** (section 8). 6. Tokenizer. 7. Android, iOS, Windows: link and weights placement.

Step 2 comes before the AOT link because it shows that the kernels run without Python; the issue's slice is complete with step 4.

INTENT section 7 says that torchnative is not an export pipeline as its user-facing model. This does not change that: the user writes a TypedPython program, and the plan is a part of its build. INTENT says so.

**Question to the owner, answered 2027-01-02.** The weights beside the program as one mapped file by default, and inside the executable as an option on the desktop? Answer: go on with it ("1~3 진행"). "모델 가중치 자체도 같이 컴파일" (the request) is met by the option; on phones the stores' limits ask for a file beside the program.
