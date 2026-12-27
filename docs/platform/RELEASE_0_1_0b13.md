# 0.1.0b13: release notes

**Changes since 0.1.0b12: language models compile in the background and answer
from the first token, the compiled graphs are kept between starts, weights are
multiplied from the file they lie in, and Gemma 4 runs, its QAT checkpoints from
their packed integers.** The range is `git log --merges v0.1.0b12..origin/develop`
at `cb4b95ee`.

Every number below names the pull request or the run it comes from and the
machine it was measured on. They are single measurements on one Mac (M1) and one
phone (Galaxy Z Flip4, Snapdragon 8+ Gen 1), not promises for other devices.

---

## 1. What a user gets

Qwen3-0.6B in `q8_0` on the Mac with 4 threads, greedy, a prompt of 512 tokens and
128 new ones, the slowest and the fastest of four runs:

| | 0.1.0b12 | 0.1.0b13 with `in_background` and `static_cache` |
|---|---|---|
| prompt, tokens per second | 176 to 224 | 636 to 646 |
| answer, tokens per second | 15.6 to 19.1 | 29.8 to 32.6 |

The answers of the two versions are not the same text: the kernels round differently.
Within 0.1.0b13 all four runs gave the same tokens.


- **Gemma 4 E4B, Google's QAT checkpoint for mobile.** On the Mac with 4 threads
  a prompt of 512 tokens is read at 145 tok/s and one of 2,048 at 137 tok/s, then
  about 19 tokens a second (#665). On the phone with 4 threads it answers with
  11.8 to 12.2 tokens a second after a prompt of 128 (#660). In 0.1.0b12 this
  checkpoint had no kernels of its own.
- **A restart does not compile again.** With `cache_dir` the graphs are read in
  1.7 to 2.8 s for E4B with its drafter, where the compile takes 70 to 87 s, and
  in 0.4 s for Qwen3-0.6B, where it takes 12 to 13 s (#649, Mac).

How to use it:

```python
from torchnative.compile import in_background, static_cache

fast = in_background(model, cache_dir="graphs")   # returns at once
fast.generate(ids, past_key_values=static_cache(model.config, 4096), max_new_tokens=256)
```

## 2. Features added

- **`torchnative.compile.in_background` (#583).** A model that answers at once,
  uncompiled, and gets faster when its graphs are there. The compile rests while
  a call runs. Answers are the same before, during and after.
- **Compiled graphs are kept between starts (#649, #651, #657).** `cache_dir=`.
  A file that does not fit the model, the code or the settings is not used.
- **`torchnative.compile.static_cache` (#597, #626).** A cache that grows with the
  tokens up to its limit, also for models with sliding-window layers.
- **`generate(assistant_model=...)` on a compiled model (#628, #634).**
- **Gemma 4: from a GGUF file (#603, #604), its QAT checkpoints from their packed
  integers (#599, #617) and from the file itself (#631, #632).** transformers' own
  QAT layers unpack the whole weight in every forward. A layer that cannot be
  converted without loss stays transformers' own, with one line in the log.
- **`device_map` splits a model by layers in one process, with tiers for the
  experts of a mixture (#533, #534, #535; #531).**
- **More architectures and refusals:** in-place arithmetic on meta tensors, which
  Gemma 4 needs to load (#594).

## 3. Speed

- **Prompts.** Integer kernels for block weights (#547, #550, #560, #561, #567,
  #575, #621, #653), Apple's matrix unit for long prompts and their attention
  (#618, #658, #664, #665), work split by core speed (#576). Gemma's last layers
  read only the last row of a prompt (#662).
- **Decode.** A decoder layer over a static cache is one kernel (#578, #625, #656,
  #660). Fewer nodes, checks and Python calls for each token (#514, #517, #543,
  #563, #568, #570, #577, #615). Attention over a long cache (#620, #654), one
  row of a block weight (#605, #652), `gelu` and `tanh` (#644), rows of a table (#666).
- **Drafting.** Gemma 4's drafter runs from compiled graphs too: a call takes about
  10 ms on the phone where it took 13 to 14 ms (#668). With one drafted token code is
  answered 23 % faster there and Korean 10 %, chat 2 %.
- **Compile.** Each graph is made once (#640, #645).
- **Metal.** Compile capture, fused prefill and kernels (#556, #557).

## 4. Memory

- A checkpoint is mapped, not read into memory (#580). Weights in blocks are
  multiplied from the file where memory is short (#612). A tied table is kept once
  (#585). Interleaved weights take the place of the original (#565).
- A compile and a caller take no memory for the unused room of a cache (#587), a
  finished answer's cache is freed at once (#642), and a compiled graph holds at
  most 16 sizes (#650).

## 5. Defects fixed

- Two Dynamo traces at a time in one process disturbed each other (#589).
- Zeroed memory on Linux (#594).
- `torch.set_num_threads(n)` works before the first computation; in 0.1.0b12 it raised
  `NotImplementedError` at any time (#670).
- `round`, `floor` and `ceil` no longer make a new graph for every length (#670).
- A static cache's mask is as wide as the cache is filled (#592).
- Android and arm64 Linux take the interleaved kernels, chosen at run time (#566).

## 6. Known limits

- `torch.set_num_threads` raises `RuntimeError` once the thread pools run, unless the
  number is the one they run with. Upstream takes a new one at any time.
- With its drafter Gemma 4 E4B takes about twice the memory on the phone, 1.1 GB of
  its own where it takes 0.5 GB without (#668).
- A whole Gemma QAT checkpoint in the bfloat16 its config names was not compiled with
  this version, and 0.1.0b12 could not do it; load it with `dtype=torch.float32`. The
  packed weights are not affected.
- The first answer after a load without kept graphs is uncompiled.
- The compile path is measured on arm64 (Apple and Snapdragon). On x86 the tests
  pass; its speed was not measured for these notes.
- The limits section 7 of [`RELEASE_0_1_0b12.md`](RELEASE_0_1_0b12.md) carries
  still stand where nothing above names them.

## 7. Documentation corrected

- Which fusions of a decode step are written and what is left (#536).
- `bfloat16` subnormals become zero on `mps` in hardware, as in upstream (#549).
- What the quality of Google's QAT checkpoint was measured with, and why its logits
  alone do not judge it (#596, #602).
- How the compile learns which sizes vary, and what a kept graph depends on
  ([`../SPEC.md`](../SPEC.md) S1.15 and S1.17; #611, #639).

## 8. Measured but not implemented

- **Memory of a drafter.** Of the 0.5 GB that Gemma 4 E4B's drafter adds, 256 MB are
  its table in `float32`. Leaving it in its file is written and not in this version
  (#673).
- Carried over from 0.1.0b12, not measured again for this release:
  - **`torch.compile` through the stock path.** The structural reason is in
    [`../graph/COMPILE.md`](../graph/COMPILE.md): PEP 523 frame evaluation is not
    available to a Limited-API extension. The compile this version uses goes through
    the engine of SPEC S1.8, which does not need it.
  - **Architecture coverage.** [`../architectures/ARCH100.md`](../architectures/ARCH100.md)
    measured 215 of 297 `transformers` architectures forwarding and 82 not. That
    document is a frozen baseline; `docs/numerics/AGREE2.md` (2026-09-12) measured 297
    of 297 forwarding and 288 of 290 judgeable ones agreeing numerically.

## 9. Wheels

The same thirteen as 0.1.0b12: nine `cp313-abi3` wheels (macOS arm64, Android
arm64, iOS device and simulator, manylinux x86_64 and aarch64, Windows amd64 and
arm64, Pyodide) and four `cp315-cp315t` ones (macOS arm64, manylinux x86_64 and
aarch64, Android arm64).

## 10. Gate at this head

The batch that made this head passed the full gate (#676). The wheels are checked
by the release run of `publish-pypi.yml`, first as a dry run.
