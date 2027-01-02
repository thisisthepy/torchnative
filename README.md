English | [한국어](docs/locale/README_ko.md)

<div align="center">

# torchnative

**Run the real PyTorch ecosystem on device, not a reimplementation of it.**

[![PyPI](https://img.shields.io/pypi/v/torchnative?color=blue)](https://pypi.org/project/torchnative/)
[![Python](https://img.shields.io/badge/python-3.13%2B%20(abi3)-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
[![Platforms](https://img.shields.io/badge/platforms-macOS%20%7C%20Android%20%7C%20iOS%20%7C%20Linux%20%7C%20Windows-lightgrey)](#%EF%B8%8F-platform-support)
[![Status](https://img.shields.io/badge/status-beta-orange)](#-status)

[Guide](https://thisisthepy.github.io/torchnative/) ·
[Status in detail](docs/platform/STATUS.md) ·
[Design](docs/design/DESIGN.md) ·
[한국어](docs/locale/README_ko.md)

</div>

---

`torchnative` replaces PyTorch's compiled core, `torch._C`, with a native Rust extension. The
genuine `torch` and `transformers` packages then run on a phone the way they run on a workstation.
Models are not ported, converted or re-expressed. **They are imported.**

```python
from transformers import AutoModelForCausalLM     # the real one
model = AutoModelForCausalLM.from_pretrained("...")
model.generate(...)                                # on the device
```

> [!WARNING]
> **Pre-alpha.** The operator layer agrees with upstream PyTorch numerically, real checkpoints load,
> `transformers` imports and generates, and Android runs the built artefact. Four things are not
> there. `torch.compile` runs on torchnative's own engine, with no Inductor,
> because `abi3` blocks the frame hook upstream's needs. CUDA has never run. The Intel NPU path has only been tested against a fake device (#21). Of the
> nine build targets, **two have never been executed anywhere** (Windows arm64, iOS device) and one
> refuses to build (Android x86_64). Read [Status](#-status) before depending on it.

---

## 💡 Why not a reimplementation

Every other route to on-device inference re-expresses the model somewhere else.

| | approach | cost |
|---|---|---|
| llama.cpp | architectures rewritten in C++ | each new architecture is a porting task |
| ExecuTorch · CoreML | ahead-of-time compiled graph | an export step, and what runs is not what you wrote |
| MLC | lowered to its own runtime | same |
| **torchnative** | **the real Python package** | **the substrate is hard; architectures are free** |

Nobody runs the real thing because `torch._C` cannot be built for mobile: PyTorch's build sets
`INTERN_BUILD_MOBILE` for any Android or iOS toolchain, and that path forces `BUILD_PYTHON` off.
`torchnative` supplies that one module. **Everything above it is upstream source, unmodified.**

---

## ✨ Features

- 🤖 **LLM inference with real `transformers`**: `from_pretrained` loads bit-identical weights,
  `generate` emits upstream's tokens in `float32`, and streaming works across threads.
- 🎯 **Agreement, not just reachability**: 302 ATen operators compared against upstream;
  297 of 297 swept architectures forward and 284 of 285 judgeable ones agree numerically, at a
  tolerance *derived* from upstream's own float32 error.
- 🔁 **Test-time adaptation (implemented, #237)**: `torch.nn.modules.test_time` switches a module between
  online and offline learning, and `torch.optim.test_time` holds the rule that decides what is
  minimised and when. Paper-named methods (Tent, EATA, SAR, CoTTA) stay in `test-time-adapters`.
  The same names import as `torchnative.nn.modules.test_time` and `torchnative.optim.test_time`
  where upstream `torch` is not the shim.
- 🌐 **Federated learning on `torch.distributed`**: `torch.federated` sits beside `torch.distributed`.
  `torch.federated.algorithms.FedAvg`, driven by `torch.federated.FederatedDataParallel` (horizontal
  federated learning), across processes equals the same average computed centrally, element for
  element. Vertical federated learning (`torch.federated.FederatedFeatureParallel`, features split
  across ranks) is partial (#293): it is built and not yet run in CI. Serverless peer-to-peer
  learning (`torch.swarm.SwarmDataParallel`) is partial (#291): gossip averaging with neighbours
  over point-to-point is written, and CI has not run its suite yet.

  ```python
  from torch.federated import FederatedDataParallel
  from torch.federated.algorithms import FedAvg

  fdp = FederatedDataParallel(model, algorithm=FedAvg())   # wrap, as with DDP
  optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
  for batch in local_batches:                              # your own local training
      optimizer.zero_grad()
      loss_fn(fdp(batch)).backward()
      optimizer.step()
  fdp.synchronize(weight=n_local_samples)                  # one federated round (returns None, as DDP methods do)
  ```

  The same names import as `torchnative.federated` where upstream `torch` is not the shim.
- ⚡ **Accelerators without silent fallback**: Metal and Vulkan compute on the real GPU, a CoreML
  graph runs on the Apple Neural Engine, and anything that would fall back to the host refuses by
  name instead.
- 🧩 **NPUs through `torch.compile`**: `model.to(torchnative.device.npu)` puts the module under
  `torch.compile` with the host's NPU as the back end and hands back the **same `nn.Module`**, so it
  still trains and still generates. Each new input shape compiles once; later calls reuse it.
- 📦 **One wheel per platform**: `cp313-abi3`, so one binary loads on CPython 3.13 and later.

---

## 🚀 Quick start

```sh
uv add --prerelease allow torchnative transformers
# or, with pypackpack
ppp core add "torchnative==0.1.0b15"
```

`transformers` is not a dependency of torchnative, and every example below imports it. Add it beside
torchnative, with either tool.

Stream tokens from a real Hugging Face model:

```python
import torch
from threading import Thread
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

name  = "HuggingFaceTB/SmolLM2-135M"
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
tok   = AutoTokenizer.from_pretrained(name)

streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
inputs   = tok("On-device inference is", return_tensors="pt")

Thread(target=model.generate, kwargs=dict(**inputs, max_new_tokens=32, streamer=streamer)).start()

for piece in streamer:          # yields as the model decodes
    print(piece, end="", flush=True)
```

On an M-series desktop the first token arrives in **34 ms**, then **47 tokens/s**. In `float32`
the tokens are the ones upstream emits; in `bfloat16` they diverge, because upstream disagrees with
*itself* under a change of accumulation order.

Make it faster without waiting for a compile:

```python
from torchnative.compile import in_background
from torchnative.quant import quantize_

quantize_(model, "q8_0")        # or "q4_0"; leave it out to stay in float32
model = in_background(model)    # returns at once; a thread of its own compiles
model.generate(**inputs, max_new_tokens=32)   # answers now, and faster once the graphs are there
```

The graphs are for `generate` on one sequence, on the CPU and on `mps`. Any other call runs as before. With
`in_background(model, cache_dir="graphs")` the next start reads the graphs instead of compiling.

Adapt at test time, then put the base weights back:

```python
from torch.nn.modules.test_time import TestTimeModuleMixin
from torch.optim.test_time import EntropyMinimization

class Classifier(TestTimeModuleMixin, nn.Module):   # opt in, as with LazyModuleMixin
    def online_parameters(self):
        return self.norm.parameters()

model.online()                                   # eval mode, only online_parameters() can move
optimizer = torch.optim.SGD(model.online_parameters(), lr=1e-3)
tta = EntropyMinimization(model, optimizer)      # the rule: what to minimise, and when
for batch in stream:
    prediction = tta.step(batch)                 # predicts, then adapts
tta.reset()                                      # parameters, buffers and optimizer state, bit for bit
```

Send it to the NPU without giving up the module:

```python
from torchnative import device

model.to(device.npu)   # resolves the host's NPU and wraps the module in torch.compile with it;
                       # returns the same nn.Module
model.generate(...)    # the first call per input shape captures and compiles for the NPU,
                       # a new shape compiles again; a UserWarning names anything left on the CPU
```

`torch.compile` here does not use Dynamo's frame hook (PEP 523, outside the stable ABI torchnative
is built for). `torch.compile(model)` itself is answered by the same engine and returns upstream's
`OptimizedModule`; the back end left unsaid is the engine's own (the captured graph run as it is),
`fullgraph=True` raises on a graph break as upstream does, and `backend="inductor"`, `mode=` and
`options=` refuse by name (#505). `torch.export` also works for getting a graph.
Moving the NPU back ends onto this path is in progress (#21); today the Apple Neural Engine back end
still lowers at `.to()` time.

On macOS the Neural Engine is reached through `coremltools`, which torchnative does not install:
`uv add coremltools`, on CPython **3.13**. coremltools 9.0 publishes macOS wheels for CPython up to
3.13. On 3.14 and later the package builds from its sdist without its native part
(`libcoremlpython`), and `device.npu` then refuses by name.

More task pages are in the [guide](https://thisisthepy.github.io/torchnative/).

---

## 🧩 How it works

```mermaid
flowchart TB
    A["your code · transformers · torch/*.py<br/><i>upstream Python, unmodified</i>"]
    B["torch._C, replaced<br/><b>_aten_dispatch</b>: the single door every operator passes"]
    C["kernels, Rust, backed by candle"]
    D["CPU · Metal · Vulkan"]
    E["CoreML · OpenVINO · QNN<br/><i>whole subgraphs, behind a module</i>"]
    A --> B --> C --> D
    B -- "graph capture" --> E
```

- **One door.** Every operator reaches its kernel through `_aten_dispatch`, and nothing bypasses it.
  An unimplemented operator names itself instead of failing downstream, and graph capture has
  exactly one place to attach.
- **Fixed front end, swapped back end.** The user keeps the real `transformers` model; an NPU back
  end replaces leaves or submodules in place, and a vendor blob is never something you hold.
- **Refuse by name.** What is not supported says so, with the reason. A silent CPU fallback is
  made unrepresentable rather than merely avoided.
- **Stable ABI.** Built against CPython's limited API (`abi3-py313`): one binary per platform.

---

## 📊 Status

Every number below has a run behind it. The long form, with the measurement and caveat for every
row, is [`docs/platform/STATUS.md`](docs/platform/STATUS.md).

| | |
|---|---|
| ATen operators | **302**, each compared against upstream |
| Golden comparison cases | **11,420 / 11,420**, values, shapes, dtypes, through the door and through the member |
| Smoke tests | **480** in `test_shim.py` alone; the gate runs every suite in `tests/` |
| Signature and schema tables | **5,024 of 5,037** entries checked against upstream |
| Architectures, forward | **297 of 297** swept (reachability; not a fresh full sweep, see the long form) |
| Architectures, agree with upstream | **284 of 285** judgeable, at a derived tolerance ([`AGREE.md`](docs/numerics/AGREE.md)) |
| Training | `loss.backward()` through upstream's own autograd path, matching upstream to one float32 ulp |
| Test-time adaptation | `Tent` on SmolLM2-135M: entropy **4.1604 → 2.9828**, revert bit-identical ([`ADAPT.md`](docs/models/ADAPT.md)) |
| `torch.distributed` | **eleven collectives** agree with upstream gloo at world 3 and 4 ([`COLLECT2.md`](docs/distributed/COLLECT2.md)) |
| Accelerators | Metal and Vulkan compute on the real GPU; CoreML runs on the Neural Engine; NNAPI executes on the CPU reference driver only ([`NPU2.md`](docs/graph/NPU2.md)) |
| Not working | `torch.compile` with Inductor (refused by name; the frame hook is outside abi3, [`COMPILE.md`](docs/graph/COMPILE.md)), CUDA never run, Intel NPU never run on hardware |

<!-- DOCWATCH: count golden_ops_covered ge 302 -->
<!-- DOCWATCH: count golden_cases_total ge 11420 -->
<!-- DOCWATCH: count golden_cases_passed ge 11420 -->
<!-- DOCWATCH: count golden_cases_failed eq 0 -->
<!-- DOCWATCH: count golden_pending eq 0 -->
<!-- DOCWATCH: count smoke_ok ge 480 -->
<!-- DOCWATCH: count schema_entries_matched ge 5024 -->
<!-- DOCWATCH: count schema_entries_total ge 5037 -->
<!-- DOCWATCH: symbol-in-file docs/architectures/ARCH300.md 290 present -->
<!-- DOCWATCH: symbol-in-file docs/architectures/ARCH300.md 297 present -->
<!-- DOCWATCH: symbol-in-file docs/architectures/ARCH300.md 7 present -->
<!-- DOCWATCH: symbol-in-file docs/architectures/ARCH300.md 6 present -->
<!-- DOCWATCH: symbol-in-file docs/numerics/AGREE.md 284 present -->
<!-- DOCWATCH: symbol-in-file docs/numerics/AGREE.md 285 present -->
<!-- DOCWATCH: symbol-in-file tests/numerics/test_agree.py test_the_report_cannot_count_an_unjudgeable_architecture_as_agreeing present -->
<!-- DOCWATCH: symbol-in-file tests/numerics/test_agree.py test_the_oracle_factor_is_stated_and_is_not_a_free_parameter present -->
<!-- DOCWATCH: symbol-in-file tests/_support/test_shim.py test_a_real_training_loop_runs_through_loss_backward_and_agrees_with_upstream present -->
<!-- DOCWATCH: op-implemented aten.native_batch_norm.default -->
<!-- DOCWATCH: symbol-in-file torchnative/rust/torch_c/src/device.rs _shim_mps_host_readback_ops present -->
<!-- DOCWATCH: symbol-in-file torchnative/rust/torch_c/src/bootstrap.py ProcessGroupLocal present -->

---

## 🖥️ Platform support

**Legend**: ✅ measured working · ❌ measured refusing · ⚠️ built, never executed ·
🔲 not built · n/a not applicable to that platform

| | macOS<br>arm64 | Android<br>arm64 | Android<br>x86_64 | iOS sim<br>arm64 | iOS device<br>arm64 | Linux<br>x86_64 | Linux<br>aarch64 | Windows<br>x86_64 | Windows<br>arm64 | WASM |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| in the target matrix | ✅ | ✅ | ✅ *listed, refuses* | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | n/a *deliberately* |
| rust target installed | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| target CPython | ✅ | ✅ | ❌ *none exists, none downloadable* | ✅ | ✅ | ✅ | ✅ *PBS `20260825`* | ✅ | ✅ *PBS `20260825`* | ✅ *Pyodide 3.14* |
| candle builds | ✅ | ✅ | 🔲 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| candle **computes** | ✅ | ✅ | 🔲 | ✅ | ⚠️ | ✅ *CI* | ✅ *here* | ✅ *CI* | ⚠️ | ✅ *under Node* |
| CUDA extension **builds** | n/a | n/a | n/a | n/a | n/a | 🔲 *CI job written, never run* | 🔲 *not targeted* | 🔲 | n/a | n/a |
| CUDA **computes** | n/a | n/a | n/a | n/a | n/a | ⚠️ | 🔲 *not targeted* | ⚠️ | n/a | n/a |
| extension builds | ✅ | ✅ | 🔲 | ✅ | ✅ | ✅ *`cargo-zigbuild`* | ✅ *`cargo-zigbuild`* | ✅ *`cargo-xwin`* | ✅ *`cargo-xwin`* | ✅ *emscripten* |
| wheel builds | ✅ | ✅ | ❌ *refuses by name* | ✅ | ✅ | ✅ *`manylinux_2_17_x86_64`* | ✅ *`manylinux_2_17_aarch64`* | ✅ *`win_amd64`* | ✅ *`win_arm64`* | ⚠️ *by hand, not by `build.py`* |
| symbols resolve | ✅ | ✅ | n/a | ✅ | ✅ *118 names against the device framework* | ⚠️ *weaker: ELF names only versioned imports* | ⚠️ *same* | ✅ *PE names every one* | ✅ *PE names every one* | ✅ *stub behaviour proven against the real host* |
| `dlopen` + `PyInit_` runs | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | ✅ |
| installs | ✅ | ✅ | n/a | ✅ | ⚠️ | ✅ | ✅ *pip matched the tag on real aarch64 Linux* | ✅ | ⚠️ | ✅ *mounted, no wheel* |
| `import torch` | ✅ | ✅ | n/a | ✅ | ⚠️ | ✅ | ✅ | ✅ | ⚠️ | ✅ |
| computes | ✅ | ✅ | n/a | ✅ | ⚠️ | ✅ | ✅ *glibc 2.17 **and** modern* | ✅ | ⚠️ | ✅ |
| **on PyPI `0.1.0b8`** | ✅ | ✅ | 🔲 *refuses* | ✅ | ✅ | ✅ | ✅ *since `0.1.0b0`* | ✅ | ✅ *since `0.1.0b0`* | ✅ |
| can be run *here* | ✅ | emulator | ❌ *no x86-64 emulator on Apple Silicon* | simulator | ❌ | CI | ✅ *Docker, native aarch64* | CI | ❌ | ✅ *Node* |

| device | macOS | Android | iOS | Linux | Windows | WASM | what it is |
|---|:--:|:--:|:--:|:--:|:--:|:--:|---|
| `cpu` | ✅ | ✅ | ⚠️ | ⚠️ | ⚠️ | ✅ | the only device that holds a tensor |
| `meta` | ✅ | ✅ | ⚠️ | ⚠️ | ⚠️ | 🔲 | shape and dtype, no storage |
| `mps` | ✅ | n/a | 🔲 | n/a | n/a | n/a | candle's Metal backend, on. An op whose kernel would compute on the **CPU under an `mps` label** is refused at the door, naming the op, **66** of them (this cell said 54), listed at runtime by `_C._shim_mps_host_readback_ops()`. A transformer forwards here ([`MPSATTN.md`](docs/devices/MPSATTN.md)) |
| `vulkan` | ✅ | ❌ | n/a | 🔲 | 🔲 | n/a | thirty-one ops through real `VkBuffer`s; a pretrained BERT forwards and agrees with upstream ([`VULKAN7.md`](docs/devices/VULKAN7.md)) |
| NNAPI · CoreML | ✅ *CoreML* | ✅ *NNAPI* | 🔲 | n/a | n/a | n/a | both execute; CoreML reaches the Neural Engine, NNAPI has met only a CPU driver |
| `cuda` | n/a | n/a | n/a | ⚠️ | ⚠️ | n/a | wired, never compiled or run ([`CUDA.md`](docs/devices/CUDA.md)) |

The dtype and quantisation matrices, and the reasoning behind every cell, are in
[`docs/platform/STATUS.md`](docs/platform/STATUS.md#platform-support) and
[`docs/platform/WHEELMATRIX.md`](docs/platform/WHEELMATRIX.md).

---

## 🗺️ Roadmap

| | |
|---|---|
| ✅ implemented: device abstraction | `torch.device` vocabulary, per-device dispatch, a `Repr` arm per device; `torchnative.device` with `cpu` · `mps` · `vulkan` · `cuda` · `npu` |
| ✅ implemented: `torchnative.transformers` | all 49 `Auto*` classes, enumerated from `transformers`, returning real models |
| 🟡 partial: NPU back ends (#21) | Apple ANE: `to(device.npu)` lowers SmolLM2-135M into 15 grouped decoder programs and `generate` matches upstream float32 greedy 20/20 tokens on an M1 (batch 1; power not measured, [`docs/graph/ANEGEN.md`](docs/graph/ANEGEN.md)). Intel NPU is wired through OpenVINO and no hardware has run it. Hexagon refuses by name after resolving |
| ✅ implemented: eager training | Backward, optimizer steps, double-backward (relu, gelu, layer_norm and embedding included), `autograd.Function` and hooks agree. `mark_dirty` and a few hook kinds refuse by name |
| 🟡 partial: federated learning (#20) | Multi-process FedAvg (`torch.federated.algorithms`, `torch.federated.FederatedDataParallel`) works. Secure aggregation, privacy and participant selection do not exist yet. Vertical FL (`FederatedFeatureParallel`) is partial (#293): built, not yet run in CI. `torch.swarm` (`SwarmDataParallel`, gossip over point-to-point, #291) is written and not yet measured |

> This table records what has been **measured**, not what is planned. No row promises more than a run shows. **Last re-measured 2026-09-07**
> ([`docs/verification/REMEASURE2.md`](docs/verification/REMEASURE2.md)); where it disagrees with a
> `docs/` file, the file is the measurement and this is the summary.

**Planned, not measured (#18):** kernel bundles that satisfy the Hugging Face `kernels` contract and
resolve at build time ([`DESIGN.md`](docs/design/DESIGN.md) §8). **Not on the roadmap:**
Inductor behind `torch.compile`; the name itself runs on torchnative's engine (#505), and `torch.export` also gives a graph. The long-form
roadmap and the API it is heading for are in
[`docs/platform/STATUS.md`](docs/platform/STATUS.md#roadmap).

---

## 📦 Install

```sh
uv add --prerelease allow torchnative transformers
# or, with pypackpack
ppp core add "torchnative==0.1.0b15"
```

`transformers` is listed because the examples use it; torchnative does not depend on it. The macOS
NPU path also needs `coremltools` on CPython 3.13 (see the quick start).

Nine platform wheels tagged `cp313-abi3`, plus three free-threaded `cp315-cp315t` wheels
(macOS arm64, Linux x86_64, Linux aarch64). Each carries the `_C` extension **and** the vendored
upstream tree, so `import torch` resolves to *this* build. It cannot coexist with an installed
PyTorch. `0.0.1a0` on PyPI is a broken `py3-none-any` skeleton; ask for `0.1.0b0` or later. There
is no sdist.

**Build from source** (Rust toolchain, CPython 3.13+):

```sh
bash scripts/vendor/vendor_torch.sh     # assemble the vendored torch tree
bash scripts/vendor/install_shim.sh     # build the extension and install it
python scripts/wheel/build.py                            # -> dist/*.whl
python scripts/wheel/verify.py dist/torchnative-*.whl    # clean venv, real import
```

Cross-compilation: [`docs/platform/RUST_CROSSBUILD.md`](docs/platform/RUST_CROSSBUILD.md).

---

## 🧪 Verification

Correctness here means *agreeing with upstream PyTorch*, so the strategy is comparison, not
assertion.

- **Golden comparison**: every operator runs on upstream torch and on this shim, compared on value,
  shape and dtype.
- **The harness tests itself**: `--self-test` injects plausible misimplementations into each
  comparator and fails if any is accepted.
- **Tokens are not enough**: a wrong `gelu` produced identical tokens with logits off by 5.9e-04,
  so end-to-end tests compare logits too.
- **Documentation is checked**: DOCWATCH markers tie the numbers on this page to live runs.

```sh
bash tests/run.sh                # the gate
python tests/golden/compare.py                  # golden comparison against upstream
```

---

## 📖 Documentation

- 🌐 **[Guide](https://thisisthepy.github.io/torchnative/)**: getting started, concepts, task
  guides, English and Korean (source in [`docs/guide/`](docs/guide/index.html))
- 📊 **[Status in detail](docs/platform/STATUS.md)**: every measurement and caveat behind the tables above
- 🏛️ **[Design](docs/design/DESIGN.md)**: why only `torch._C`, and the decisions that constrain the rest
- 🇰🇷 **[한국어 README](docs/locale/README_ko.md)**

`docs/` records what was measured, what was assumed, and where an earlier conclusion turned out to
be wrong. Corrections stay visible so that a reader can see what changed.

## 🤝 Contributing

Work starts from an issue and lands through a pull request into `develop`; tests come first. The
[contributing page of the guide](https://thisisthepy.github.io/torchnative/contributing.html)
explains the workflow and the verification standard.

## 🔗 Ecosystem

- [PythonMultiplatform](https://github.com/thisisthepy/PythonMultiplatform): embeds CPython 3.13
  in Kotlin Multiplatform, the deployment target for this library
- [pypackpack](https://github.com/thisisthepy/pypackpack): the build and bundling tool
- [Hugging Face `kernels`](https://github.com/huggingface/kernels): the fused-kernel contract this
  adopts, with resolution moved from runtime download to build time

## 📜 License

**Apache-2.0**: see [LICENSE](LICENSE).

The repository and the wheel carry different licences. This repository contains only this
project's code; the vendored PyTorch tree is assembled at build time and not redistributed here. A
**platform wheel** carries upstream PyTorch's entire Python tree with `torch._C` replaced, so most
of its files are upstream's, under upstream's terms, which is why `pyproject.toml`'s `license` is
torch 2.13.0's own `License-Expression`, verbatim:

```
Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause
AND BSD-3-Clause AND BSL-1.0 AND MIT
```

`scripts/wheel/build.py` ships torch's `dist-info`, third-party notices included.
