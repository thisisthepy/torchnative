# 0.1.0b12: release notes

**Changes since 0.1.0b11: CPU batch invariance for decode and attention, the
Intel NPU call-count plan, the last pending CompositeImplicit bodies, per-platform
examples, a Windows-native CUDA build, and Windows and aarch64 Linux golden
parity.** The range is `git log --merges 9cfc3138..origin/develop`, where
`9cfc3138` is the 0.1.0b11 release commit.
The release and the cp315t Android wheel on PyPI were approved by the owner:
"올릴거 올려" (2026-12-04, relayed by the team leader).

**No speed claim is made.** Where a pull request states an expected effect (for
example a count of NPU infers per decode step), it is quoted as that pull
request's estimate, not as a measurement. The results below are the pull
requests' statements, backed by the tests and CI runs they name; none was
re-run when this file was written.

---

## 1. Features added

- **Skinny GEMM: an AVX-512 body and its own thread pool (#419, Gemstone #74).**
  `columns_avx512` (avx512f, dq and fma, detected at run time) uses the same
  8-partial-sum arithmetic as the AVX2 body. The kernel has its own persistent
  pool, sized by `TORCHNATIVE_SKINNY_GEMM_THREADS`, `CANDLE_NUM_THREADS`, or on
  Linux the larger of physical cores and `available_parallelism()`. The PR was
  motivated by Gemstone #74 measuring 0.1.0b11's decode step on a Xeon 8573C;
  this release makes no speed claim for it.
- **Fusion over a captured decode step (#231, closes #68).** The owner's
  decisions are recorded in `docs/graph/FUSION.md` section 8 (relayed by the
  leader 2026-11-13 and 2026-11-21). `torchnative/export/regions.py` partitions
  an FX graph into regions. `torchnative/export/patterns.py` matches a fixed
  pattern library (`rms_norm`, `add_rms_norm`, `silu_mul`, `rotary`, `sdpa_kv`)
  and lists each unmatched region with a reason. `match_graph(strict=True)`
  raises `FusionUnmatched` naming each one. `patterns.fusion_backend` attaches
  the report and runs the graph unfused. Status: partial. No fused kernel is
  built yet, and every match reports `kernel: not built`. SPEC S7.6 is planned.
- **The last CompositeImplicit bodies (#401, #430, part of #374).** #401 adds
  eight bodies and two kernels. #430 adds `aten.stft.center`,
  `aten.stft.default` and `aten.lstm.input`, which the owner put in 1.0
  (2026-11-21), plus kernels for `aten.transpose_.default`, `aten.squeeze_.dim`
  and `aten.unsafe_split.Tensor`. The pending list is now empty.
- **Intel NPU: fewer infers per decode step (#469, #471, #473; closes #468,
  #470, #472).**
  - #469: the static fallback compiles one 16-row model and runs one infer per
    16-row block. The shape mode `static-1-row` becomes `static-block`.
  - #471: a Qwen3 layer's q, k and v projections and the q/k head norms run as
    one graph (`qkv_norm_ir`). Other attention shapes refuse by name.
  - #473: a Qwen3 layer's RMSNorms fold into the q/k/v and MLP graphs. A layer
    whose forward reuses the normed rows refuses the fold by name and keeps
    #471's fusion.
  - The PRs estimate 869 to 253 to 141 to 85 infers per Qwen3-0.6B decode step.
    These are estimates; the tester's hardware run is the check.
- **Intel NPU: a dynamically compiled model is verified before it is kept
  (#457, refs #21).** A fixed 3-row probe compares the dynamic model with the
  module's host reference. On a mismatch the leaf falls back to the static path
  and `shape_fallback_reason` says why. `DYNAMIC_PROBE_TOLERANCE = 2**-4` is a
  gross-defect bound marked as an agent proposal, not a derived tolerance.
- **CUDA artefacts and a Windows-native CUDA build (#459, closes #458 and
  #460).** `build-cuda-wheel.yml` uploads the Linux shim and wheel it builds. A
  new `build-windows` job builds with MSVC and CUDA 12.6 on `windows-latest`
  (owner, relayed 2026-11-30: no WSL2). It checks that `_C.pyd` imports
  `nvcuda.dll`, `cudart64_12.dll` and `cublas64_12.dll`. Grade: builds.
- **Per-platform examples (#438, #440, #441, #442, #449, #450, #451; #437).**
  `examples/README.md` is the plan. Each example runs the common task
  (SmolLM2-135M, greedy, 32 tokens) and exits non-zero when a device's ids differ
  from upstream's. Nothing falls back to the CPU.
  - `examples/android` (#440): 32 of 32 ids on `cpu` and `npu` on a Galaxy Z
    Flip4.
  - `examples/macos` (#441): `cpu`, `mps` and `npu`.
  - `examples/linux` (#442, #448): `cpu` 32 of 32 on the x86_64 runner (run
    45959662101) and the aarch64 runner (run 45934950589). `vulkan` reports
    `no_loader` and `cuda` reports `not_built` there. Grade: agrees.
  - `examples/windows` (#449): `cpu`, `npu` and `cuda`, as a step of the windows
    CI job.
  - `examples/web` (#451): 11 tensor cases in Pyodide against upstream 2.13.0's
    answers.
    0.1.0b11 from PyPI stops at `import torch` under Pyodide
    (`No module named '_multiprocessing'`). This release carries the shim's
    `_multiprocessing` and `_posixshmem` stand-ins on Emscripten as well as on
    Android (a1e031fe, `tests/api/test_ipc_stand_ins.py`); the stand-in
    functions refuse by name.
  - `examples/ios` (#450): the app on the arm64 simulator, with a locally built
    cp315t simulator wheel. That wheel is not published.
  - #445 (closes #444): an `hf-xet` recipe for the Android example reads TLS
    roots from the device's CA store. #446 annotates the Android example for
    `typedpythonCheck`.
- **`scripts/wheel/compare_backends.py` (#453, refs #53).** It lists the files
  and the exported `_C` symbols that only one of a setuptools wheel and a
  pypackpack wheel has. It does not close #53.
- **Qwen3-1.7B agreement tests (#425, closes #37).** Seven opt-in tests on the
  Linux runner, skipped by name unless `TORCHNATIVE_QWEN3_1_7B=1` and the
  checkpoint is cached. The float64 oracle streams one decoder layer at a time.
- **A cp315t Android wheel (#478, closes #477).** `build-ft`
  gains an `android-arm64-v8a` row. It builds
  `cp315-cp315t-android_24_arm64_v8a` beside the macOS and manylinux cp315t
  wheels, and `collect` expects four free-threaded wheels. The job itself
  runs only in the release workflow.
- **`tests/bench/q4_quality.py` (#482, part of #16).** A bench-only harness that
  compares the shim's Q4_0 and Q4_K with upstream float32, the Q4_K_M GGUF's
  weights and a numpy reference: KL per position with paired standard errors,
  and top-1 agreement. Each side runs in its own subprocess. It is not in the
  gate.

## 2. Defects fixed

- **A request's SDPA rows depended on what shared the call (#467, closes
  #466).** On CPU, packing two requests, adding masked keys, or adding query
  rows changed a request's attention output bits (4208 of 7488 elements differed
  in the PR's red test). The row kernel is now routed on every build and covers
  prefills too (row tiles for 32 or more rows). Rows and tiles share one
  polynomial `exp`, and the NEON lanes equal the scalar twin.
- **arm64 decode `F.linear` was not batch invariant (#465, closes #464).**
  Accelerate's `sgemm` reduced a row differently with the row count, which
  flipped Gemstone's greedy token at a near-tie. `skinny_gemm::routed()` is now
  true on aarch64 on every build. x86 is unchanged.
- **bfloat16 decode `mm` on x86 widens the weight inside the AVX-512/AVX2 dot
  body (#476, closes #475).** It no longer makes a float32 copy of the weight
  first. The result is bit for bit the widened float32 product. CI bench, shim
  per-step ms: bfloat16 6.24 (batch 1) and 10.83 (batch 4), float32 11.43 and
  13.60.
- **A dispatch mode's `max`/`min`/`sort`/`topk` lost their
  named result (#480, closes #474).** Under a `TorchDispatchMode` the public
  `torch.max(x, 1)` returned a plain `tuple`, so `.values` raised. The public
  bindings now name the answer with the kernels' own result type, as upstream
  does with `torch.return_types`. `torch.kthvalue` and `torch.mode` still have
  no binding and refuse.
- **Namedtuple return types could deadlock (#421).** The `max`, `min`, `sort`,
  `topk` and `linalg.qr` return types were built under a mutex held across a
  Python call. They are now built under a GIL-aware once cell. This was the
  `test_threadstate.py` hang in CI run 44880397455.
- **A Function that saved its own output pinned its graph (#420, closes
  #259).** `prune_dead` now discounts references a node's own ctx holds on its
  outputs, only when the tape alone holds that ctx.
- **Async `reduce_scatter_tensor` and `all_to_all_single` on
  `ProcessGroupLocal` copied out an unfilled buffer (#401, closes #241).**
- **`view.dtype` copied instead of aliasing (#440, closes #436).**
- **`as_strided` and `view_as_real` lost the requested stride order (#430).**
- **CoreML decoder groups attended to unwritten `StaticCache` slots (#441).**
  `_cached_rows` returns the filled prefix and refuses by name a layer that has
  rolled.
- **Windows golden (#422, closes #300).** `contract.rs` chooses per target
  whether upstream's `a * b + c` is fused, because MSVC does not contract it.
  This fixes 30 MSVC-only cases (`uniform_`, `i0`, `kaiser_window`). 56 cases
  are pinned by name as the x86 class Linux already pins.
- **aarch64 Linux parity (#452, closes #447).** float16 from float64 rounds
  through float32 on Linux aarch64, as upstream's wheel does. `kaiser_window`
  and bf16/f16 SDPA masked rows follow gcc's contractions. Upstream's SVE128
  exponentials are selected at run time on SVE CPUs with 128-bit vectors.
- **Intel NPU infer requests leaked two handles per call (#463, closes #462).**
  There is now one request per compiled model.
- **`suite_ledger` failed on a progress descriptor not open at startup (#455,
  closes #454).**

- **The first `.to(device.npu)` lowering on Android copied the weights
  several times (#481, part of #443).** The Rust `.pte` serializer copied each
  weight four or five times; it now borrows named buffers and copies each weight
  once. The vendored exir deep-copied every partition at once; it now copies
  each when `preprocess` reads it (recorded in `vendor_exir.py` and
  `MANIFEST.tsv`). `et_device` now releases the export, edge and executorch
  stages before `_et_load`. The memory saving is not measured on a device, and
  #443's lowering time and partial delegation remain.

## 3. Tests added

- `tests/ops/test_sdpa_decode.py`: a request's rows do not depend on what shares
  the call, bit for bit (#467).
- `tests/ops/test_skinny_gemm.py`: arm64 batch invariance on every build (#465);
  AVX-512 against AVX2 bit identity and thread-policy reporting (#419).
- `tests/devices/npu/test_npufuse.py` (#457, #469, #471, #473) and
  `tests/devices/npu/test_npureuse.py` (#463), on a faked runtime.
- `tests/devices/cuda/test_cuda.py`: the CUDA workflow uploads what it built, and
  the Windows job is native MSVC (#459).
- `tests/export/test_fusion_capture.py` and `tests/export/test_fusion_patterns.py`
  (#231).
- `tests/release/test_compare_backends.py` (#453).
- `tests/models/test_qwen3.py`: the 1.7B suite and a tiny streamed-oracle test
  that runs in every gate (#425).
- `tests/distributed/test_asyncwork.py`: the async collectives against gloo
  (#401).
- `test_cia_frame` rows and golden builders for the new bodies and kernels
  (#401, #430).
- `tests/release/test_cigate.py`: the examples steps in `test.yml` (#442, #449).
- `tests/devices/npu/test_etnpu.py`: no stage and no earlier partition copy
  is alive when `_et_load` runs (#481).
- `tests/numerics/test_q4ref.py`: the KL and standard-error arithmetic of
  `q4_quality.py` (#482).
- Crate tests for the aarch64 f16 and contraction paths (#452), and a
  `suite_ledger` test (#455).

## 4. Deleted

- Nothing was removed from the public surface in this range. The pending
  CompositeImplicit list is now empty (#430), so its refusal example was replaced.

## 5. Documentation corrected

- `docs/graph/FUSION.md` (#231), `DECOMPOSE.md` (#430).
- `docs/perf/SDPA_DECODE.md` and `docs/perf/EXTREMUM_INDEX.md` are new in this
  range (CPU decode attention and index reductions).
- `docs/devices/CUDA.md` section 6 is a Windows-native procedure (#459).
- `examples/README.md` (#438), with the Linux results recorded (#448), and the
  iOS simulator cpu run that agrees (#456).
- `docs/devices/NPUFUSE.md` and SPEC S5.3: the Intel NPU run of 2026-11-30
  (#461, refs #21).

## 6. Wheels

The nine `cp313-abi3` wheels, as in 0.1.0b11 (the list `collect` in
`.github/workflows/publish-pypi.yml` names, pypackpack tags):

- `macosx_11_0_arm64`
- `android_24_arm64_v8a`
- `ios_13_0_arm64_iphoneos`
- `ios_14_0_arm64_iphonesimulator`
- `manylinux_2_17_x86_64`
- `manylinux_2_17_aarch64`
- `win_amd64`
- `win_arm64`
- `pyemscripten_2026_0_wasm32`

Four `cp315-cp315t` free-threaded wheels:

- `macosx_11_0_arm64`
- `manylinux_2_17_x86_64`
- `manylinux_2_17_aarch64`
- `android_24_arm64_v8a`

## 7. Measured but not implemented

- **Q4 quality (#482, #16)** was measured alone on 2026-12-04 (Qwen3-0.6B, 256
  tokens): mean KL shim Q4_0 0.273 and Q4_K 0.278, each within one standard
  error of llama.cpp's reference arithmetic. That is a measurement of the
  harness's branch, not of this release's head.
- **No local benchmark was run for this release.** The NPU infer counts (#469, #471,
  #473) are estimates. The bfloat16 decode `mm` numbers (#475, #476) come from one
  CI bench run on a shared Linux x86 runner (47266431594), not a measurement alone.
- Fusion (#231) matches and reports; it builds no fused kernel yet.
- On Linux x86_64, float32 `lstm` follows the native path while upstream takes
  oneDNN; a test pins the difference (#430). Complex `stft` input is not in the
  golden cases.
- Why a dynamically compiled model returns wrong numbers on the tester's Intel
  NPU is not established (#457, #21).
- #53 stays open: the real LLVM symbol reader in `compare_backends.py` has not
  run in these notes.
- The iOS cp315t simulator wheel is built locally only; publishing it is the
  owner's call (#450).

- Carried over from b11, not re-measured for this release:
  - **`torch.compile` through the stock path.** The b8 notes called it a
    permanent refusal for the structural reason in
    [`../graph/COMPILE.md`](../graph/COMPILE.md) (PEP 523 frame evaluation is
    not available to a Limited-API extension). #194 marked that refusal
    unconfirmed and #208 added the PEP 523-free engine that SPEC S1.8
    describes; nothing in this range touched it.
  - **Architecture coverage.** [`../architectures/ARCH100.md`](../architectures/ARCH100.md)
    measured 215 of 297 `transformers` architectures forwarding, with 82 not
    forwarding for want of 31 operators. That document is a frozen baseline;
    `docs/numerics/AGREE2.md` (2026-09-12) measured 297 of 297 forwarding and
    288 of 290 judgeable architectures agreeing numerically. Neither sweep was
    re-run for this release.

## 8. Gate at this head

Not stated. The notes were written from the pull request descriptions and the
git history before the release run. No gate result for the head of this branch
is claimed. The release run of `publish-pypi.yml` decides.
