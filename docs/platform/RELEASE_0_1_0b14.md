# 0.1.0b14: release notes

**Changes since 0.1.0b13: on 64-bit Arm a conversation's keys and values take half
the memory, mixture-of-experts models run on MPS, writes through `x[i]` with a tensor
`i` are kept, and Gemma 4's drafter takes about 300 MB less.** The range is #698 (which
holds #673, #690, #691 and the fix of #692), #696, #699, #701, #702 and #704.

The numbers are from one Mac (M1) and one phone (Galaxy Z Flip4, Snapdragon 8+ Gen 1),
not promises for other devices. They are from the builds of the single changes; the
wheels of this version were not measured.

---

## 1. Features added

### Keys and values in `float16` (#638)

`torchnative.compile.static_cache` keeps them in `float16` on processors that multiply
such numbers without widening them first (FEAT_FHM, asked at run time). Nothing has to
be changed in a program.

Qwen3-0.6B in `q4_0` on the phone, 4 threads, whole answers through `generate`, two runs
of each type:

| tokens in the cache | | `float16`, tok/s | `float32`, tok/s |
|---|---|---|---|
| 512 | from rest | 58.1 / 58.6 | 52.8 / 54.0 |
| 512 | after 90 s without a pause | 27.7 / 27.9 | 27.4 / 27.5 |
| 2,048 | from rest | 38.5 / 39.8 | 31.0 / 30.6 |
| 2,048 | after 90 s without a pause | 19.1 / 19.1 | 18.5 / 18.4 |

At 2,048 tokens the process held about 230 MB less.

**On a hot phone a short answer to a new prompt gets slower.** Reading the prompt takes
longer with `float16`, and a hot phone gains little for each token of the answer. After
95 s of work, both types in turn:

| prompt | `float16` | `float32` |
|---|---|---|
| 512 tokens | 4.35 to 4.46 s | 4.15 to 4.20 s, twice 4.41 and 4.54 |
| 2,048 tokens | 29.04 to 29.10 s | 28.89 to 29.01 s |

That is about 0.2 s at 512 tokens and 0.1 s at 2,048. By the table above, an answer after
512 tokens makes up for it only after some 450 tokens, one after 2,048 after some 65.

**To turn it off:** set `TORCHNATIVE_KV_FLOAT16=0` in the environment for `float32`
everywhere, or ask for one cache with `static_cache(model.config, 4096, dtype=torch.float32)`.

- Quality, Qwen3-0.6B in `q8_0` over 7,159 tokens: the loss changes by -0.00004 (standard
  error 0.00003), the same top token in 99.93 %. Where two tokens are practically tied an
  answer may differ from `float32`'s: 5 of 8 greedy answers of 32 tokens were the same.
- Gemma 4, other processors, calls with several sequences, and a cache or type that the
  caller chose stay in `float32`.
- Until the compiled graphs are there, a cache is in `float32`.

### Mixture of experts

- **A small Mixtral and a small Qwen3-MoE generate on MPS, with the tokens of the CPU
  (#685).** `topk`, `one_hot`, `nonzero`, `where` with one argument and `index_add` compute
  on the device. **This is not a gain in speed.** A Qwen3-MoE with random weights (8 layers,
  16 experts) gave 2.6 tokens a second on MPS and 12.4 on the CPU; PyTorch gave 5.7 and 19.6.
  `device_map="auto"` therefore leaves such a model on the CPU; MPS has to be named.
- On the CPU `index_add_` adds rows of `float32` where they are. In a prompt of 64 tokens
  through two layers with the sizes of Qwen3-30B-A3B's (32 experts, random weights) it takes
  1.0 to 1.1 ms on the Mac, where it took about 18.

### Gemma 4's drafter (#623)

- `torchnative.compile.drafter.table_in_file(drafter, dtype)` leaves the drafter's table in
  its file and reads only the rows that are needed. After a restart E4B with its drafter
  takes about 300 MB less memory of its own, with the same answers.
- Kept graphs are read one record at a time. The format of their file is a new one, so **the
  first start after the update compiles once more**.
- A request that used the drafter while the background compile drafted with it could end
  with `TypeError: _only_accepted() missing 1 required positional argument: 'kwargs'` (#699).

### Uncompiled prompts (#704)

- `torch.cat` of tensors that do not lie in order writes its result once; it copied every entry
  three times. transformers' rotary embedding does this to the query in every layer of an
  uncompiled prompt. Qwen3-0.6B in `q8_0` on the Mac, 4 threads, reads 64 tokens in 113 and
  115 ms, where it took 132 and 130, and 512 tokens in 857 and 864 ms, where it took 1,038.
  Gemma 4 E4B gains nothing that could be measured.

## 2. Defects fixed

- **`x[i]` with a tensor `i` that holds one integer is a view of `x`, as in PyTorch (#692).**
  It was a copy: `x[i].zero_()` changed nothing and said nothing, and a gradient through it
  was refused. Every version up to 0.1.0b13 has this fault. numpy integers, objects with
  `__index__` and 0-d masks work as an index too.
- `index_add` with an index out of range raises PyTorch's error for a tensor of more than one
  axis: `RuntimeError` with the index and the size. It was `IndexError`.
- A compile in the background no longer moves the random seed of the caller (#701).

## 3. Known limits

- On MPS a one-dimensional index or mask that lies on the CPU is refused, and so are
  `linspace` and `arange` with a float unless they name `dtype=torch.float32` (#697).
- On CUDA the five operators named under "Mixture of experts" are refused by name; they have not run there.
- The limits section 6 of [`RELEASE_0_1_0b13.md`](RELEASE_0_1_0b13.md) carries still stand
  where nothing above names them.
- Gemma 4 E4B (the QAT checkpoint) has a slightly higher loss than with PyTorch: 3.026 against 3.016
  over ten texts of 3,311 tokens, six runs of each (difference 0.0095, standard error 0.0040). 0.1.0b13
  has the same. The cause is being looked for (#707). The model rounds its activations to 8 bits in
  every layer, which enlarges differences in the last digit: a prompt read in parts can therefore give
  another token than the same prompt read whole.
- On a Mac's GPU (`mps`) a quantised model is not compiled yet: compiling stops and the model goes on
  uncompiled. Qwen3-0.6B in `q4_0` then answers with 48 tokens a second on an M1.

## 4. Documentation corrected

- The notes of 0.1.0b13 name two defects that were found after it, #692 and #699, and what
  to do until the update.
- What a hot phone does with `float16` keys and values, and what it costs a short answer
  ([`../perf/PERF_ANDROID.md`](../perf/PERF_ANDROID.md)).
- The dry run of the wheels now builds the tree that `main` gets, which differs from
  `develop`'s ([`PUBLISH_CI.md`](PUBLISH_CI.md), #696).

## 5. Measured but not implemented

- **Apple's matrix unit for prompts of 32 to 95 tokens.** The attention product alone is faster
  there in all 168 cases measured. In a whole model no gain was shown, and the last digits of a
  prompt's numbers would depend on how it is split, as they do from 96 tokens on. Not in this version.
- Carried over from 0.1.0b13, not measured again for this release:
  - **`torch.compile` through the stock path.** The structural reason is in
    [`../graph/COMPILE.md`](../graph/COMPILE.md): PEP 523 frame evaluation is not available to a
    Limited-API extension. The compile this version uses goes through the engine of SPEC S1.8.
  - **Architecture coverage.** [`../architectures/ARCH100.md`](../architectures/ARCH100.md)
    measured 215 of 297 `transformers` architectures forwarding and 82 not. That document is a
    frozen baseline; `docs/numerics/AGREE2.md` (2026-09-12) measured 297 of 297 forwarding and
    288 of 290 judgeable ones agreeing numerically.

## 6. Wheels

The same thirteen files as 0.1.0b13, for the same platforms.

## 7. Gate

Every change passed the full gate before it was merged: #701 and #702 together in run 53250096277,
#704 in run 53259338967. The commit that raises the version changes no code; the wheels are built
once in a dry run of `publish-pypi.yml` on the tree that `main` gets, before the tag: run
53275551844 on `6b30a8cb`, 16 of 16 jobs, the full gate included. After it only these notes changed.
