# ETDEVICE: ExecuTorch on the device at `.to(device.npu)` (issue #423)

Status: **R5a and R5b built and graded on the macOS arm64 CI gate (fork run 47334091417, 2026-12-04); the Qualcomm HTP delegate ran on a Galaxy Z Flip4 on 2026-12-13 (section 8, #21).** This note records the decisions for step R5 of the Android NPU back end
and the plan that follows from them. Sections 6 and 7 are built (`et_device.py`, tested locally by
`tests/devices/npu/test_etnpu.py`); a real device (R5-D) is not.

## 1. What is already there

| Part | Issue | Grade (CI run 44853272926) |
|---|---|---|
| `executorch.exir` runs on the shim, XNNPACK lowering included | #306 | structural agreement with upstream (S5.7) |
| `executorch_rt`: runtime core, portable kernels, XNNPACK delegate, macOS arm64 and aarch64 Android | #315, #337, #350 | agrees with upstream's runtime bit for bit on macOS arm64 (S5.9, S5.12, S5.14) |
| exir's `flatc` call replaced by the linked flatbuffers parser | #357 | byte for byte (S5.15) |

What was missing when this note was written is the step that joins them; it is now
`torchnative/device/_module_to.py::_lower_for_executorch` (sections 6 and 7).

## 2. Decisions

**Owner direction behind the whole path.** "ExecuTorch가 안드로이드 휠 없는건 빌드하면 되고 기기 안 즉석 컴파일이
되게 구현하면 되고 삼성 엑시노스도 지원이 되거든요. 다시 확인해." (owner, 2026-11-08, relayed 2026-11-14);
delegate order XNNPACK, Vulkan, Qualcomm HTP, Samsung/MediaTek ("그래 그 순서로 진행하자", owner,
2026-11-08); no offline or CI per-model `.pte` pipeline (owner, 2026-11-07).

**How exir reaches the device** (owner, 2026-11-21, asked by the leader: "Rust로 재구현"; option (c)):
the serializer step is re-implemented in Rust, and only exir's passes are vendored. No executorch
Python package goes into the wheel. The program is serialised in memory by the Rust serializer,
not by exir's `_serialize`.

**The shape of `.to(device.npu)`** (agent proposal (i) to (iv) of the 2026-11-21 report; the leader
relayed that it stands with the change above, owner 2026-11-21):

1. Android's NPU candidates become `("executorch", <unit>)` ahead of today's bare `("qnn", ...)`.
   The unit is named by the delegate that will run. XNNPACK comes first in the owner's order and
   runs on the **CPU**, so the resolution says "CPU (ExecuTorch XNNPACK delegate)", never "NPU",
   until the HTP delegate is wired.
2. The same module comes back with its forward swapped. The first call captures with `torch.export`,
   with the sequence length as a symbolic `Dim` (owner, 2026-11-13). It lowers with the XNNPACK
   partitioner, serialises in memory through the Rust serializer, and loads the program into
   `executorch_rt`. Later calls run the method; a shape outside the guards recompiles.
3. Step R5a is the forward without a KV cache: logits agree, and greedy `generate` matches token for
   token through full forwards. Step R5b is the StaticCache as mutable buffers for decode.
4. Tested on the macOS arm64 gate, where `executorch_rt` is built, with
   `TORCHNATIVE_DEVICE_HOST=android`. Then on the Galaxy Tab S9 Ultra (#21).

## 3. What "the serializer step" covers, measured from executorch 1.4.1

| Upstream Python (lines) | Does |
|---|---|
| `exir/_serialize/_program.py` (827), `_flatbuffer_program.py` (359), `_flatbuffer.py` (426), `_dataclass.py` (145), `_named_data_store.py` (246), `padding.py`, `_cord.py`, `_serialize.py` (about 210) | `Program` dataclasses to `program.fbs` bytes: extended header, segments, alignment, named data |
| `backends/xnnpack/serialization/xnnpack_graph_serialize.py` (393), `xnnpack_graph_schema.py` (542) | the XNNPACK delegate payload (`runtime_schema.fbs`) and its header |

The schemas are already vendored: `schema/program.fbs` (42 tables, structs, unions and enums) and
`backends/xnnpack/serialization/runtime_schema.fbs` (31). The emitter (`exir/emit/_emitter.py`,
2117 lines) builds the `Program` dataclasses. It is a pass, so it is vendored, not rewritten.

## 4. Plan and size (agent estimate, not a measurement)

| Step | Work | Estimate |
|---|---|---|
| R5-S1 | Rust serializer for `program.fbs` and the XNNPACK payload (flatbuffers builder over code generated once from the vendored schemas and vendored), called from Python with exir's dataclasses; byte-for-byte tests against upstream's serializer on CI | 4 to 6 agent-days |
| R5-V | Vendor exir's pass subset and the pure-Python modules it imports (pinned v1.4.1, sha256 manifest, `--check`, as #312/#319), trimming imports that only the serializer or tooling need | 2 days |
| R5a | `.to(device.npu)` wiring of section 2, host test on the macOS arm64 gate | 2 to 3 days |
| R5-D | Android wheel carries it; run on the Galaxy Tab (#21) | 1 to 2 days |

Total about 9 to 13 agent-days and several CI rounds. **#423 is part of 1.0** (owner, 2026-11-21,
relayed by the leader: "일을 제대로 하면 될거를 쓸데없이 자꾸 미루려고만 하네? 191, 443, 175 전부 1.0에 넣어" and
"다른건 결정해도 되는데 범위를 축소하는건 결정을 해야 할 일이 아니라 해서는 안될 일인거야."). The steps run in the order
of the table; a blocker is reported with what unblocks it.

## 5. R5-V: how exir's passes are vendored (agent proposal, not confirmed)

The owner's direction is the line in section 2: only exir's passes are vendored, and no executorch
Python package goes into the wheel. Everything below is how this round does it, and is an agent
proposal.

- **Where.** `torchnative/python/torchnative/_vendor/executorch`, a subpackage of the wheel's
  `torchnative` package, so pyproject's existing `torchnative*` package list and `**/*` package
  data carry it with no new packaging rule. Every module is renamed to
  `torchnative._vendor.executorch.*`: the tree never answers `import executorch` and never shadows
  an installed executorch.
- **Written by** `scripts/vendor/vendor_exir.py` from an ExecuTorch checkout at the pin the runtime
  uses (tag v1.4.1, commit e4d02f41). It refuses another commit or a modified checkout.
- **What.** The import closure, read with `ast`, of `executorch.exir`, the XNNPACK partitioner and
  `xnnpack_preprocess`. The closure stops at exir's serializer (R5-S1 replaced it), devtools, the
  flat-tensor (`.ptd`) serializer, the LLM extension and the pytree C++ bindings. Measured on the
  pin: 219 files, 37 byte for byte upstream, 153 only renamed, 7 patched, 20 authored, plus the
  generated `edge.json`, README and manifest.
- **Changes.** Exact (old, new, count) patches that the script refuses to apply if the count is
  wrong. They remove the third-party imports torchnative does not depend on (ruamel.yaml: `edge.yaml`
  becomes `edge.json` at vendor time; tabulate; torchao, including the three affine q/dq configs the
  partitioner asks for their op; numpy; flatbuffers) and send both serializers to the Rust ones.
  The authored `exir/_serialize/{__init__,_program,_serialize}.py` keep upstream's signatures and
  call `torchnative.export.et_serialize`; reading a program back and the `.ptd` half refuse by name.
- **Checked by** `vendor_exir.py --check` (every file's sha256 and size against `MANIFEST.tsv`,
  nothing unlisted; with `--source`, regenerated byte for byte) and two gate suites:
  `tests/release/test_exir_vendor.py` (manifest, no un-renamed `executorch` import, every
  third-party import guarded, wheel package data) and `tests/export/test_et_vendored.py` (the eight
  lowerings of `test_et_serialize.py` through the vendored tree, with executorch, flatbuffers,
  ruamel, tabulate and torchao absent and flatc unreachable, equal byte for byte to executorch
  1.4.1's own programs).
- **Upstream text.** The tree keeps upstream's prose, em-dashes included, as `torchnative/rust/vendor/`
  does; `tests/release/test_style.py` exempts both trees.

## 6. R5a: `.to(device.npu)` through ExecuTorch (agent proposal, not confirmed, except where cited)

The direction is the owner's (section 2); the shape is proposal (i) to (iv), relayed as standing by
the leader on 2026-11-21. What this step adds, in `torchnative/export/et_device.py`:

- **Resolution.** Android's candidates are `("executorch", "CPU (ExecuTorch XNNPACK delegate)")`, then
  `("qnn", "Qualcomm Hexagon NPU")`. The first resolves where the build itself answers: the runtime
  (`torch._C._et_load`), `XnnpackBackend` registered, both Rust serializers, the vendored exir. The
  rule "npu never resolves to the CPU" (`tests/devices/test_devicens.py`) now reads: never under an
  NPU's name. This unit names the CPU and its delegate, exactly.
- **The forward swap.** `.to(device.npu, max_seq_len=N)` returns the same module with an
  `ExecuTorchForward` as its forward, carrying the module's own signature (transformers reads it to
  choose generate's inputs). The first call flattens its arguments, bakes the non-tensor ones in as
  constants, exports a module that takes only the tensors, lowers with the XNNPACK partitioner,
  serialises in memory and loads the program. Later calls run the first program whose guards they
  fit. The guards are each tensor's dtype and each dimension, an int or the range read from the
  exported program's `range_constraints`.
- **Symbolic length.** Integer inputs whose last dimension equals the first integer 2-D input's (token
  ids, masks, positions) share one `Dim("seq", min=1, max=N)`. N defaults to
  `config.max_position_embeddings`, else 512. A longer input compiles again with N doubled until it
  fits. If export refuses the symbolic length, that program has static shapes, and a warning says so.
- **Evidence.** Each program's `delegate_calls` and `operator_calls` counters are read after every
  call and kept on `.torchnative_offload["programs"]`. A graph the partitioner takes nothing of
  refuses. A partial delegation warns and lists the ops left on portable kernels.
- **Not in R5a.** A KV cache, which is R5b (section 7). Backward: an input that requires grad
  refuses.
- **Tested by** `tests/devices/npu/test_etnpu.py` on the macOS arm64 gate with
  `TORCHNATIVE_DEVICE_HOST=android`. It runs a tiny Qwen3 against upstream in separate processes
  (AGREE.md section 2 bound), checks greedy `generate(use_cache=False)` token for token, checks that
  one program serves two lengths, and checks a Linear's delegate counters.

## 7. R5b: the KV cache in the program's mutable buffers (agent proposal, not confirmed)

Measured locally on the shim (macOS arm64, #430's vendored tree) and on upstream torch 2.13.0 with
transformers 5.15.1, the same tiny Qwen3 as `test_etnpu.py`.

- **The recipe.** transformers' `TorchExportableModuleWithStaticCache`: a `StaticCache` whose layer
  tensors are the module's non-persistent buffers, `forward(input_ids, cache_position) -> logits`,
  `StaticLayer.update` writing with `index_copy_`. Built in `et_device._cache_module`, so the user's
  `generation_config` is not touched.
- **One change for non-strict export.** Exported as upstream ships it, non-strict, upstream torch
  itself records no buffer mutation and `run_decompositions` fails ("expected compiled_fn to be
  GraphModule"); the shim answers the same. The layers hold the original tensors while export
  traces the module's buffers. Reading each layer's `keys`, `values` and `cumulative_length` from
  the module's buffers at the start of `forward` makes all six mutations appear (two layers) on
  both sides. Upstream's own route is strict (Dynamo) export, which abi3 rules out here.
- **Initial data.** Mutable buffers live in the method's planned memory, which starts
  uninitialised; the masked attention turned it into NaN logits. Each mutated buffer's placeholder
  gets `meta["et_init_buffer"] = True` (what upstream's `InitializedMutableBufferPass` sets), the
  emitter serialises its initial data, and `executorch_rt` copies it in at load. The marks are
  read back from the graph and must cover every mutated buffer, else a refusal.
- **Positions.** transformers 5.15.1's `generate` passes no `cache_position`, only `position_ids`
  (`[[0..L-1]]`, then `[[L]]`, ...), and a new `DynamicCache` per generate that stays empty. The
  step's positions come from `cache_position`, else `position_ids`, else the `past_key_values`
  object (new object: position 0). The `DynamicCache` is returned untouched.
- **Result.** Greedy tokens equal upstream's, twice (the cache restarts); each of 8 steps' logits
  within the AGREE bound (worst half of it); probe: within 2.6e-7 of upstream's eager cache over a
  prefill and four decodes. Nulling the initial-data marks fails 7 of `test_etnpu.py`'s 8 tests.
- **Limits, refused by name.** Batch 1; no padding; consecutive positions; `max_seq_len` positions
  (the `.to(device.npu, max_seq_len=...)` value); no sliding-window layers (upstream's recipe
  swaps them for full layers, which is wrong past the window).
- **Cache length and delegable attention (issue #443 step 4).** Options A2, B and C were the
  leader's choice on 2026-12-11 among agent proposals; their forms are agent proposals, not the
  owner's words. Measured on the host, SmolLM2-135M float32, 32/32 ids each time.
  - *A2, a growing cache.* Every decode step attends over the whole cache, and the cache was
    `max_position_embeddings` long (8192). It now starts at `INITIAL_CACHE_LEN` (512) or the first
    doubling that holds the prefill. A step past its end drops the program, compiles one twice as
    long (at most `max_seq_len`) and refills it with the sequence's earlier token ids in
    `REFILL_CHUNK`-token calls. generate #2: 2.42 -> 25.68 tok/s.
  - *B, attention.* While exporting, `ALL_ATTENTION_FUNCTIONS["sdpa"]` is a local override
    (removed on exit) without repeat_kv's cache-sized `expand_copy`, the per-layer mask `where` and
    `_safe_softmax`'s guard: KV heads expanded by a `linear` with a one-hot weight, the mask made
    additive once, a plain softmax. Other cases go to upstream's function, counted in the report's
    `attention`. generate #2: 25.68 -> 31.53 tok/s.
  - *C, rotary embedding.* While exporting, each modeling module's `apply_rotary_pos_emb` is one
    whose `rotate_half` is a `linear` with a signed permutation and whose cos and sin broadcast
    without the unsqueeze (batch 1), only after a probe gives the original's answer exactly;
    counted in `rope`. Cache program 244 -> 215 subgraphs; generate #2 31.53 -> 32.68 tok/s.
  - *Found:* one constant feeding two nodes of one delegate subgraph makes exir's later
    fake-tensor run of that delegate fail (`lifted_tensor_6` is not a buffer), so each use gets
    its own constant.
  - *Not removed:* the KV write (`index_put`, 60) and the per-layer cache bookkeeping. The
    reshapes with a symbolic length (242 `view_copy`) and `torch.matmul`'s rank-4 broadcast
    `expand_copy` (124) were on this list until step 6 below. Option E (the cache write in the delegate, a newly vendored kernel) is on
    hold (leader, 2026-12-11).
  - *D, a static decode program: measured, not built* (leader's choice D1 on 2026-12-11, among
    agent proposals). Probe: the cache program exported with a static length of 1 (the prompt fed
    one token per call) against today's symbolic one, the same greedy loop, load 1.4-1.8:
    subgraphs 95 against 215, ops outside the delegate 356 against 600, first call (lowering and
    prefill) 58.5 s against 92.3 s, decode 28.54 ms against 29.02 ms per token, a 5-token prompt
    0.143 s against 0.034 s. Decode does not get faster: about 29 ms per token for 540 MB of float32
    weights is about 18.6 GB/s, so decode is bound by reading the weights, not by the cuts. A static
    decode method beside a symbolic prefill would also need both methods to share one KV arena,
    which `executorch_rt` does not do (it allocates each method's planned memory at load_method).
    What would move decode speed is fewer weight bytes per token (agent proposal, not confirmed).
- **First-call memory (issue #443 step 5).** Agent's analysis and fixes, measured on the Flip4
  (SM-F721N, CPython 3.15.0t, SmolLM2-135M float32, 32 new tokens, adb launcher, 2026-12-12); both
  generates gave the reference's 32 ids in every row.
  - *Cause.* The free-threaded build's allocator (mimalloc) does not give freed memory back to the
    system on the phone: 600 MB of `bytes`, deleted and collected, stayed resident whatever their
    size class. So everything the lowering made as Python `bytes` stayed under the native
    allocations that followed. At the 3648 MB peak, 1894 MB was the Python heap and 1734 MB native.
  - *The program is serialised into the runtime.* `torch._C._et_serialize_pte_load` writes it once,
    into the buffer the loaded program owns (`et_serialize.loading_into_runtime`). It was a 622 MiB
    `bytes` that `torch._C._et_load` then copied. The buffer is a `calloc`, so its pages are resident
    only as they are written.
  - *Packed weights are released.* The shim's loader gives the pages of each delegate segment and
    named-data range back to the system (`madvise`) once the delegates have loaded and freed it as
    often as they will, counted from the program (`tn_et.cpp`, `plan_releases`). XNNPACK packs its
    weights into its own memory during `load_method`, so until then they were resident twice. The
    report's `released_bytes` is what went back: 537,067,520 of 652,299,776 bytes. A method of such
    a program loads once; a second load is refused by name (`EtInvalidState`).
  - *Delegated weights are read in place.* XNNPACK's preprocess hands the named-data store an
    `et_serialize.TensorBytes` (the tensor's storage behind the buffer protocol) where it copied
    the weight into `bytes` twice. The serializer releases each one as its segment is copied. The
    shim's `untyped_storage()` is a copy on every call, so it is asked once and not kept.
  - *Result.*

    | state | VmHWM | resident after the first call | lowest MemAvailable | Python heap, most |
    |---|---|---|---|---|
    | develop 484f050e | 3653 MB | 3413 MB | 769 MB | 1894 MB |
    | program into the runtime, packed weights released | 2956 MB | 2797 MB | 1692 MB | 1425 MB |
    | and weights in place, buffer from `calloc` | 2520 MB | 2263 MB | 1868 MB | 879 MB |

  - *Not done.* The Python heap still holds what the lowering freed (about 880 MB resident, of
    which the imports and the model's loader are about 400 MB). `MIMALLOC_PURGE_DELAY=0` set before
    the interpreter starts, plus one large allocation after the frees, returned all of it in a
    probe (1632 to 81 MB); alone, in a full run, it changed nothing (3725 MB). It is an
    environment variable of the app or launcher, not something torchnative can set.
- **First-call time and partial delegation (issue #443 step 6).** Agent's analysis and fixes,
  from a stack sampler on the Flip4 (0.25 s, main thread) and cProfile on the host, 2026-12-12.
  Same task as step 5; both generates gave the reference's 32 ids in every row.
  - *Graph text nobody reads.* Two XNNPACK passes built `print_readable()` of each delegate's graph
    as the argument of a `logger.debug`, four times per delegate. Under the shim on Android that
    text's code path also retries an import that fails (`torch.distributed`) for every node: 22%
    of the samples, and 1 s on the host. The calls are now behind `isEnabledFor(DEBUG)`.
  - *One sort per partition.* exir called `legalize_graph` after each partition: a copy of every
    node of the whole graph and a recompile, 215 times (20% of the samples).
    `legalize_graph_in_place` computes the same order with the same queue and moves the nodes; the
    module is recompiled once.
  - *Shapes the delegate takes* (`et_device._delegable_shapes`, a pass before the partitioner). A
    `view_copy` whose result has exactly one symbolic dimension gets that one as -1 and the others
    as integers (XNNPACK's reshape takes one inferred dimension; the partitioner refuses a
    symbolic one). An `expand_copy` to the shape its input already has is removed, compared
    without evaluating a symbol. Delegates 213 to 34 (one per layer boundary, cut by the KV
    write), ops on portable kernels 594 to 233. The report's `reshaped` counts both.
  - *The hint call is cached.* A fake-tensor call with symbolic inputs ran its kernel on the hints
    every time; it now goes through the fake-tensor cache like a call without symbols (143,601
    hits, 477 misses in this lowering).
  - *XNNPACK's edge configuration.* exir's default runs every node again to check operator dtypes
    after each pass of each delegate (20% of the samples). The lowering now passes the backend's
    own `get_xnnpack_edge_compile_config()`, which turns that off.
  - *Provenance shared.* torch.fx gives each node a pass creates a `NodeSource` with a deep copy
    of its origin's chain, and exir's passes rebuild every node, so the chains grow by a link per
    pass and are copied again by the next (15% of the samples). While lowering, the copy is the
    object itself (`et_device._shared_provenance`); a `NodeSource` is not changed after it is
    made.
  - *Byte for byte.* All but the shapes pass leave the emitted program's sha256 unchanged (host:
    `2874c7b7...` before and after the first two, `5497582c...` before and after the last three).
  - *Result.*

    | state | first call | generate #2 | VmHWM | delegates | ops outside |
    |---|---|---|---|---|---|
    | step 5 | 523 s | 17.5 tokens/s | 2520 MB | 213 | 594 |
    | graph text and sort | 262 s | 19.2 tokens/s | 2340 MB | 213 | 594 |
    | and the shapes pass | 259 s | 24.5 tokens/s | 2311 MB | 34 | 233 |
    | and the cached hint call | 237 s | 24.5 tokens/s | 2311 MB | 34 | 233 |
    | and XNNPACK's edge configuration | 197.5 s | 24.4 tokens/s | 2300 MB | 34 | 233 |
    | and the provenance shared | 185.8 s | 23.9 tokens/s | 2300 MB | 34 | 233 |

    Single runs, the phone idle (load under 1.0).
  - *Where the 186 s go now* (sampler, before the provenance change): XNNPACK's preprocess runs
    17 passes over each delegate and each rebuilds every node (41%); `run_decompositions` (23%);
    inside both, `linear` on fake tensors is decomposed in Python by the shim's
    CompositeImplicitAutograd body every time (21%).
  - *The `linear` part, done (2026-12-13).* The door decomposed `linear` (and `matmul` under it)
    above the FakeTensorMode each time a pass re-ran a node: 10,529 bodies on a host profile. When
    that mode is the only mode, the arguments are its own fake tensors and no autograd graph is
    being built, nothing else can observe the pieces, so the door hands the mode the op itself
    (`fake_mode_alone` in `bootstrap.py`, the `fake` counter of `_shim_cia_counters`) and the
    mode's cache covers the repeats. With a gradient to record or another mode watching, the body
    runs above the modes as before (`tests/bindings/test_cia_frame.py`). Same phone, single runs,
    both generates equal to the reference's 32 ids, 34 delegates in both:

    | state | lowering | first call | generate #2 |
    |---|---|---|---|
    | develop (a0da6957) | 158.8 s | 182.8 s | 24.2 tokens/s |
    | and the lone fake mode handed the op | 139.2 s | 164.1 s | 24.3 tokens/s |

    Host, under cProfile: lowering 119.2 s to 100.4 s, 1,512 bodies left. VmHWM was not measured
    in these two runs.
  - *Left outside the delegate:* the KV write (`index_put`, 60), the cache-length bookkeeping
    (`select_copy`, `copy`, `add.Scalar`, 90), the positions (`arange`, `add.Tensor`, 65), and
    the mask and embedding at the head.
  - *Device rerun harness.* `scripts/devices/etnpu_stages.py` measures the stages of the Flip4
    table of 2026-11-30 (issue #443, comment 7264281338): seconds, RSS before, at its peak and
    after, and MemAvailable per stage, both generates against the reference ids, and the report's
    cache fields. The script behind that table was a scratch file and is gone; this one runs on the
    host too (no /proc there, so only the high-water mark), checked on 2026-12-11: EXIT=0, 32/32 ids.


## 8. The Qualcomm HTP delegate for the KV cache program (issue #21)

Built and run on a Galaxy Z Flip4 (SM-F721N, SM8475, HTP v69), 2026-12-13. The generate rate is
the median of three interleaved rounds with the phone used by nothing else; every other row is
one run with the phone not alone and says roughly where things stand, not a ranking.

- **What runs.** `torch._C` built with the `executorch-qnn` feature links ExecuTorch's `QnnBackend`
  (C++, compiled from the build cache: `fetch_upstream.py --only qnn`). The ahead-of-time half
  (partitioner, passes, op builders) is in the generated exir tree, and its pybind11 extension is
  built per Python version by `scripts/vendor/build_qnn_adaptor.py` into `torchnative/_qnn`. No
  Qualcomm library is in the repository or the wheel: `libQnnHtp.so`, `libQnnSystem.so`,
  `libQnnHtpPrepare.so`, the stub and the Hexagon skel come from the app (this phone's vendor
  partition has SNPE only), and `et_qnn.refusal()` says which one is missing.
- **Selection.** Where `et_qnn.refusal()` is `None`, `.to(device.npu)` lowers the cache program
  with the Qualcomm partitioner first and XNNPACK for the rest; when that lowering raises, the
  XNNPACK program as before, with the reason in `report["qnn_refusal"]`.
  `TORCHNATIVE_NPU_DELEGATE=qnn|xnnpack` forces either side.
- **Static shapes.** The HTP takes none that are symbolic, so the program is exported for one
  token and `_run_cache` calls it once per token, prefill included. The cache length is fixed per
  program as before (512 first); growing it compiles again.
- **float16.** A float32 graph is computed in float16 on the HTP (`use_fp16`). The delegable
  RMSNorm's `h * h` is infinite there past 256 and the hidden state of SmolLM2-135M reaches 19279,
  so for this back end the mean square is taken of `h / max|h|` and `h` is multiplied as it is
  (`_HALF_RANGE`). Without it the logits were wrong from four layers on; with it they are within
  0.11 of the eager model's at 4 and 8 layers.
- **The cache lives in the delegate.** The partitioner takes the mutated buffers, the lowered
  program no longer names them, and the delegate owns their memory, which upstream leaves
  uninitialised. `vendor_qnn.py` zero-fills it (its one patch), and `_lower_cache` refuses a held
  buffer that does not start as zeros. `info["delegate_held_buffers"]` lists them (90 here).
- **Result, SmolLM2-135M float32, `etnpu_stages.py`, 32 new tokens, greedy.**

  | | Qualcomm HTP (fp16) | XNNPACK (CPU) |
  |---|---|---|
  | ids equal to the reference, generate #1 and #2, three rounds | 32/32 in all six | 32/32 in all six |
  | generate #2, median of three rounds | 24.02 tok/s | 24.00 tok/s |
  | generate #2, the three rounds | 24.04, 21.09, 24.02 | 24.00, 27.51, 22.61 |
  | delegate subgraphs, ops left outside | 1, none | 34, 15 kinds |
  | `to_edge_transform_and_lower` | 219 s | 191 s |
  | `to_executorch` | 29 s | 15 s |
  | program | 315 MB | 622 MB |
  | process RSS after generate #2 | 737 MB | 2022 MB |
  | device memory high water during the run | 3828 MB | 2286 MB |

  At this model size the two are level: the spread between rounds is larger than the difference
  between the back ends. What the HTP path gives today is a whole graph in one delegate, a program
  half the size and a third of the process RSS, not a faster token. The first generate, which
  compiles on the phone, took 224 to 245 s on the HTP and 132 to 178 s on XNNPACK.

- **Where a token's time goes, first cut.** The first 8 layers alone, 32 new tokens, same phone,
  one run: at a 512-long cache the HTP takes 0.45 s and XNNPACK 0.48 s; at a 64-long cache
  0.28 s and 0.34 s. So about 40% of a token at 512 scales with the cache length on both back
  ends, and in that one run the HTP led by 18% once it did not. The rest is not split further yet.
- **That it ran on the unit, by counters.** One run each, 2026-12-13, three generates of 32 new
  tokens (36 executions of the method each). The interrupt count is the kernel's, for the compute
  DSP's link (`glink-native-cdsp` in `/proc/interrupts`), read before and after each generate.

  | | Qualcomm HTP | XNNPACK |
  |---|---|---|
  | method executions, delegate calls, portable operator calls | 108, 108 `QnnBackend`, 0 | 96 (one prefill), 3264 `XnnpackBackend`, 30912 |
  | compute DSP interrupts, generate #1 (compiles), #2, #3 | 513, 72, 72 | 0, 0, 0 |
  | generate #2 and #3, wall | 1.43 s, 1.47 s | 1.23 s, 1.23 s |
  | generate #2 and #3, CPU time of the process, all threads | 0.97 s, 1.00 s | 4.59 s, 4.58 s |

  Two interrupts an execution and none without the delegate: the graph runs on the DSP. The CPU
  column is the second cut of a token's time: of 40 ms an execution on the HTP path, 27 ms are
  this process computing on the CPU and at most 13 ms are spent waiting for the unit. So the unit
  is not what holds the rate at XNNPACK's; what the process does around each call is, and it is
  not split yet (the generate loop in Python, the copy of inputs and logits, the stub).
- **The held buffers are shared with the unit (issue #520).** Split of a warm generate on the
  HTP path, before this: 36 executions took 1.28 s of the generate's 1.48 s, and 0.73 s of that
  was CPU time of the calling thread; the generate loop in Python around them took 0.2 s.
  Upstream gives each buffer the delegate holds one heap block, used as both graph input and
  graph output, so every execute copied all 90 to the DSP and back. `vendor_qnn.py` now gives a
  held buffer two rpcmem blocks registered with the context and swaps their handles after each
  call (its second patch; the compiler spec's `shared_buffer`, off with
  `TORCHNATIVE_QNN_SHARED_BUFFER=0`). It needs `libcdsprpc.so`, a public vendor library an app
  names in `<uses-native-library>`; without it the buffers stay heap blocks. The held buffers
  take twice their size.

  | same phone, 2026-12-13, 32 new tokens | shared (default) | `=0` | XNNPACK |
  |---|---|---|---|
  | ids equal to the reference, every generate | 9 of 9 | 6 of 6 | 6 of 6 |
  | warm generates, tok/s | 26.09, 25.50, 23.20, 23.33, 26.73, 26.80 | 23.90, 23.57, 24.38, 24.33 | 22.57, 22.54, 21.84, 21.85 |
  | CPU time inside the 36 executions | 0.43 to 0.48 s | 0.59 to 0.61 s | 5.1 to 5.3 s |
  | registrations refused | 0 | n/a | n/a |

  Not a ranking yet: three rounds were planned and the phone's connection dropped in the third;
  within a round the shared run came first, on a phone at load under 1, and the other two
  started at load 6 to 10 left by the run before. About 12 ms of CPU time an execute remain on
  the calling thread and are not explained.
- **The wheel.** The cp315t Android wheel's job in `publish-pypi.yml` fetches the Qualcomm trees,
  builds `torch._C` with `executorch-qnn` and builds the adaptor into `torchnative/_qnn`;
  `scripts/wheel/build.py` refuses that file in any other wheel. A publish dry run on develop
  (fork run 49113776374, 2026-12-13) built it: the wheel holds
  `torch/_C.cpython-315t-aarch64-linux-android.so` (18.1 MB) and the adaptor under
  `torchnative/_qnn` (3.38 MB), no Qualcomm library and no `.pte`. That wheel has not been
  installed on a phone; the phone runs above used a locally built extension.
- **Not done.** Compiling on the phone takes four minutes; a context
  binary kept between runs would remove it and is not built. The extension re-enables the GIL on
  the free-threaded interpreter (it does not declare support). The path without a cache
  (`use_cache=False`) is XNNPACK only. Other chipsets are untested.
