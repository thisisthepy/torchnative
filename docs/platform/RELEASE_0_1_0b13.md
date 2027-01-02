# 0.1.0b13: release notes

**Changes since 0.1.0b12: language models compile in the background and answer
from the first token, the compiled graphs are kept between starts, weights are
multiplied from the file they lie in, and Gemma 4 runs, its QAT checkpoints from
their packed integers.** The range is `git log --merges v0.1.0b12..origin/develop`
at `bba08f7b`, and #683 and #684.

The numbers are from one Mac (M1) and one phone (Galaxy Z Flip4,
Snapdragon 8+ Gen 1), not promises for other devices.

- **Mac:** measured on this version's own `cp313-abi3` wheel, from the dry run
  52170185674 of `publish-pypi.yml` at `6b6978c5`, with Python 3.13 and transformers
  5.23.0, other programs open. Five rounds, each a new process with kept graphs. The
  number of a round is the median of its runs, the first one left out, and the lowest and
  the highest round are given. The wheel of `22de7f2c`, from before #674, #677 to #684 and
  #689, was measured in turn with it: no answer was slower by more than 3 % (median of
  the pairs).
- **Phone:** measured on `c2d83a96`, an earlier commit, and not measured again. Kernels that
  changed after it: the attention of long prompts goes over its keys and values in blocks
  (#663) and `log_softmax` (#675). Python 3.15 without the GIL, 4 threads, Gemma 4 E4B QAT, a prompt of
  128 tokens and 64 new ones, the phone cooled before each answer. Where a number is
  from an older build, its commit stands beside it.

---

## 1. What a user gets

Qwen3-0.6B in `q8_0` on the Mac with 4 threads, greedy, a prompt of 512 tokens and
128 new ones. The numbers of 0.1.0b12 are older: the slowest and the fastest of four runs
on the same Mac, not measured beside those of 0.1.0b13. So the two columns show the size
of the change, they are not one comparison:

| | 0.1.0b12 | 0.1.0b13 with `in_background` and `static_cache` |
|---|---|---|
| prompt, tokens per second | 176 to 224 | 667 to 697 |
| answer, tokens per second | 15.6 to 19.1 | 33.7 to 34.9 |

The answers of the two versions are not the same text: the kernels round differently.
Within 0.1.0b13 eight runs, in two processes, gave the same tokens (at `22de7f2c`).

The wheel for Python 3.15 without the GIL (`cp315t`), medians of 3 rounds: Qwen3-0.6B reads
at 668 tok/s and answers with 33.7; Gemma 4 E4B reads 512 tokens at 149 tok/s and 2,048 at
141 and answers with 17.7 and 17.1. E4B's answers scattered (15.0 to 17.8).

- **Gemma 4 E4B, Google's QAT checkpoint for mobile.** On the Mac with 4 threads a
  prompt of 512 tokens is read at 131 to 150 tok/s and one of 2,048 at 138 to 142, the
  first answer after a start left out. The answer comes at 15.9 to 18.5 tokens a second after
  512 tokens and at 15.9 to 17.5 after 2,048, from the kept graphs. Right after a compile the
  first answer is slower (seen at `22de7f2c`: 50 tok/s, then 3.7 tokens a second).
  On a cool phone (Galaxy Z Flip4, 4 threads) it answers with 12.2 to 12.5 tokens a second over 64 tokens when the graphs are kept from an earlier start. The phone lowers
  its clocks as it warms: in one answer without a pause the speed went from 10.4 tokens a
  second to 6.0 after a minute. In 0.1.0b12 this checkpoint had no kernels of its own.
- **A restart does not compile again.** With `cache_dir` the graphs are read in 1.6 to
  2.2 s for E4B with its drafter, where a first start with the compile took 83 s. For
  Qwen3-0.6B it is 0.3 s against 13 s (Mac, single starts).

How to use it:

```python
from torchnative.compile import in_background, static_cache

fast = in_background(model, cache_dir="graphs")   # returns at once
fast.generate(ids, past_key_values=static_cache(model.config, 4096), max_new_tokens=256)
```

## 2. Features added

- **`torchnative.compile.in_background` (#583).** A model that answers at once,
  uncompiled, and gets faster when its graphs are there. The compile rests while
  a call runs. Greedy answers are the same before, during and after; a
  sampled one after `torch.manual_seed` may differ while it compiles (section 6). It runs the model and its
  drafter in a thread of its own, their hooks included: a hook that is meant for one
  request has to look at the thread it is in.
- **Compiled graphs are kept between starts (#649, #651, #657).** `cache_dir=`.
  A file that does not fit the model, the code or the settings is not used.
- **`torchnative.compile.static_cache` (#597, #626).** A cache that grows with the
  tokens up to its limit, also for models with sliding-window layers.
- **`generate(assistant_model=...)` on a compiled model (#628, #634).**
- **Gemma 4: from a GGUF file (#603, #604), its QAT checkpoints from their packed
  integers (#599, #617) and from the file itself (#631, #632).** transformers' own
  QAT layers unpack the whole weight in every forward. A layer that cannot be
  converted without loss stays transformers' own, with one line in the log.
- **`device_map` splits a model by layers in one process (#533, #534, #535).**
- **The rarely used experts of a mixture can stay on disk (#531):** with
  `device_map="cpu", hot_experts=N, cold_device="disk", cold_cache_bytes=...` N experts of
  each block stay in memory and the others are read when a token needs them. This is for
  the CPU; section 6 names what does not run on MPS.
- **More architectures and refusals:** in-place arithmetic on meta tensors, which
  Gemma 4 needs to load (#594); `masked_scatter_`, which transformers' continuous batching
  needs for its sliding-window layers.

## 3. Speed

- **Prompts.** Integer kernels for block weights (#547, #550, #560, #561, #567,
  #575, #621, #653), Apple's matrix unit for long prompts and their attention
  (#618, #658, #664, #665, #674: 8 % less time for a prompt of 2,048 tokens on the
  phone, Qwen3-0.6B, little at 1,024), work split by core speed (#576). Gemma's last layers
  read only the last row of a prompt (#662).
- **Decode.** A decoder layer over a static cache is one kernel (#578, #625, #656,
  #660). Fewer nodes, checks and Python calls for each token (#514, #517, #543,
  #563, #568, #570, #577, #615). Attention over a long cache (#620, #654), one
  row of a block weight (#605, #652), `gelu` and `tanh` (#644), rows of a table (#666).
- **Drafting.** Gemma 4's drafter runs from compiled graphs too (#668): a call takes
  9.4 to 10.0 ms on the phone after a restart, where it took 12.9 to 14.4 ms before
  (`ad73d533`). With one drafted token against none, one answer each: code 15.3 against
  12.4 tokens a second, Korean 13.4 against 12.2, on chat no sure gain. The drafted
  Korean answer had other tokens than the plain one: two were practically tied, and this
  checkpoint's 8-bit ranges make the last bits depend on how the tokens are grouped.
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
- transformers 5.24 to 5.27 changed what a compile relies on; 0.1.0b13 works with 5.15 to
  5.27 (#681; 5.24 itself was not run).
- `Tensor.nelement()` was missing, and with it saving a model whose embeddings are tied (#682).
- `log_softmax` over the last axis was too high by the same amount for every entry, up to
  1.4e-3 with 262,144 entries. Chosen tokens do not change; losses and perplexities were
  slightly too low (#678).
- A tensor indexed with a list: an empty list raised `IndexError`, and on MPS any list was
  refused, because its index was made on the CPU. `torch.bincount` was missing (#683).
- `torch.set_num_threads(n)` works before the first computation; in 0.1.0b12 it raised
  `NotImplementedError` at any time (#670).
- `round`, `floor` and `ceil` no longer make a new graph for every length (#670).
- Kept graphs of a model with more than one attention mask, as Gemma 4, were refused in
  most starts: their order followed Python's hash seed. A file none of whose graphs takes
  a prompt now leads to one warning and a compile (#677), and so does one whose drafter
  graphs take no call (#679).
- A static cache's mask is as wide as the cache is filled (#592).
- Android and arm64 Linux take the interleaved kernels, chosen at run time (#566).

## 6. Known limits

- `torch.set_num_threads` raises `RuntimeError` once the thread pools run, unless the
  number is the one they run with. Upstream takes a new one at any time.
- With its drafter Gemma 4 E4B takes about twice the memory on the phone: after a
  restart 1.1 GB of its own at the highest, where it takes 0.5 GB without (`ad73d533` and
  `8f3b2306`, older builds). A first start, which compiles, takes more: 1.6 GB at the
  highest with the drafter, 0.7 GB without (`8f3b2306`). The pages of the model's file
  come on top; the system can drop those.
- A whole Gemma QAT checkpoint in the bfloat16 its config names was not compiled with
  this version, and 0.1.0b12 could not do it; load it with `dtype=torch.float32`. The
  packed weights are not affected.
- The first answer after a load without kept graphs is uncompiled.
- **A seed set with `torch.manual_seed` may be undone while a model compiles.** Dynamo puts
  the global random state back after each trace, for the whole process. A sampled answer in
  that time can therefore differ from the same seed's answer before or after. It is as in
  upstream; a `torch.Generator` of your own is not affected. Repaired after 0.1.0b13 (#688).
- **A call with a drafter beside the compile can fail with a `TypeError`** (#699). Who meets it:
  a program that calls `generate(..., assistant_model=...)` while `in_background` still compiles
  the same model or drafter in its thread. What it sees: that call raises
  `TypeError: _only_accepted() missing 1 required positional argument: 'kwargs'` (or the same for
  another hook), or, the other way round, the compile ends with one line in the log and the model
  stays uncompiled. It is a race of a few instructions, seen on the free-threaded build. What helps:
  make the call again, or draft only when `model.torchnative_compile["background"].wait()` has
  returned. Plain calls are not affected. Repaired after 0.1.0b13.
- **MoE models do not run on MPS, and there are no expert tiers on a GPU.** A small Mixtral and a small Qwen3-MoE, both with random weights,
  do not generate there: `generate()` stops with `NotImplementedError` at `topk` (#685).
  0.1.0b12 stops at the same place. So `hot_experts` with the hot ones on `mps` does not work
  either. Run on an M1 with transformers 5.15.1: on the CPU a small Qwen3-MoE answers with
  the same tokens whether its experts are in memory or on disk. No MoE model of a real size
  was run, and experts split between a CUDA device and the CPU were not tried.
- **A write through `x[i]` is lost, without an error, when `i` is a tensor that holds one
  integer** (#692): `x[torch.tensor(1)].zero_()` changes nothing, where upstream changes `x`,
  and a gradient through `x[i]` is refused. It is so in 0.1.0b12 too. `x[int(i)]` and
  `x[i] = value` are right.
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

- **Memory of a drafter.** 256 MB of what Gemma 4 E4B's drafter adds are its table in
  `float32`. Leaving it in its file is written and not in this version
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

## 10. Gate

Everything up to `bba08f7b` passed the full gate in run 52146703335 (#687). The list
index of #683, the gate's run with the newest transformers (#684) and these notes go
through one more full gate, and the wheels through a dry run of `publish-pypi.yml`,
before the tag is set.
