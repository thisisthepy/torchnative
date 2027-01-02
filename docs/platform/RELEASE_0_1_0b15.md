# 0.1.0b15: release notes

**Two faults that gave wrong answers without an error are repaired, and `generate()` of
transformers runs on a Mac's GPU (`mps`) with its options and with compiled steps.** The range
is #708, #711, #714, #715, #717, #718, #720, #723, #725, #728, #735, #738, #739, #740 and #742.

**Who should update:** everybody who gives a model several prompts of different lengths in one
batch, on any device, everybody who uses `mps`, and everybody who compiles a quantised model with
`model = in_background(model)`.

The numbers are from one Mac (M1), not promises for other devices. They are from builds of the
single changes; the wheels of this version were not measured.

---

## 1. Defects fixed

### Wrong answers in 0.1.0b13 and 0.1.0b14

- **A batch of prompts of different lengths, on every device (#729).** With left padding, which
  `generate()` needs, the shorter prompts of a batch got wrong answers. The first rows of such a prompt see no key
  at all; attention answered NaN for them, where PyTorch answers zeros. Each prompt of a batch now
  answers as it does alone, in `float32` up to rounding. One prompt at a time was never affected.
- **Quantised models on `mps`, where more than one row is cut out of a larger tensor (#709).** The
  product took the rows from the start of that tensor. A model called with `logits_to_keep` of 2 or
  more gave the logits of other tokens. `logits_to_keep=1`, which `generate()` uses, was right.
- **Indices on `mps` were not checked (#716).** An index outside its dimension in `index_copy_` was
  written into the next row or beyond the tensor, and `index_select` and `embedding` read another row. Such
  an index now touches nothing and raises `IndexError`. The error comes at the next wait for the GPU, not
  in the call itself.

### Others

- **`model = in_background(model)` left a `q8_0` or `q4_0` model uncompiled (#741)**, in 0.1.0b14 and on every device. The
  answers were right, without the speed, and only the log said so. A program that kept the first model under another name
  was not affected.
- `scaled_dot_product_attention` in `float32` with a head of 256, as Gemma has, failed on `mps` with
  "Failed to create pipeline" (#727).
- A prompt longer than its static cache is refused in words, with the room it has and the room it needs. The
  type of the error is `ValueError` now; it was `IndexError` (#708).
- Special values that answered otherwise than PyTorch (#732): `x ** 0.5` and `x ** -0.5` at -0.0 and at
  minus infinity, softmax of a single number, `addmm` with `alpha=0`, `floor_divide` of the smallest `int64` by
  -1, which ended the process with a panic, and the gradients of `x ** 0` and of `relu` at NaN. `torch.normal` refuses
  a negative deviation.
- `torch.take_along_dim`, NumPy's names for arguments (`input=`, `axis=`, `keepdims=`), and assignments such as
  `x[1, [2, 3]] = v` work on every device (#730).

## 2. Features added

### `generate()` on a Mac's GPU (#712, #724, #730)

- **Its options run on `mps`.** Sampling, beams, penalties, stop strings, batches and the others ended at the first
  token with a refused operator. 48 sets of options give PyTorch's tokens with a small Qwen3 on `mps`, uncompiled and with
  `in_background`. A seed gives the same text as on the CPU. **A watermark is still refused**, by name.
- **`torchnative.compile.in_background` compiles a model on `mps`**, and its answers run from the graphs. In
  0.1.0b14 compiling stopped there and the model went on uncompiled.
- A step reads the GPU once. For this `generate()` keeps the token ids on the CPU where the caller cannot notice,
  and returns them on the device they came from.

Speed of Qwen3-0.6B in `q4_0` on the M1, tokens a second, next to llama.cpp b13649 with Metal:

| tokens in the cache | | 0.1.0b15, compiled | llama.cpp |
|---|---|---|---|
| 512 | answer | 80 | 98 to 102 |
| 512 | prompt | 1,557 | 1,750 |
| 1,900 | answer | 54 | 83 to 85 |
| 1,900 | prompt | 1,175 | 1,428 |

0.1.0b14 answered with 48 tokens a second there.

So a compiled model on the GPU is faster than it was and **still slower than llama.cpp**, more so with a long prompt.

The keys and values stay in `float32` on `mps`. `float16` is there on request (`dtype=torch.float16`, or
`TORCHNATIVE_KV_FLOAT16=1`): it takes half the memory, gave the same 600 tokens in six answers, and took
15.0 ms a token where `float32` took 18.4 with 1,900 tokens in the cache. With 256 it is no faster.

### Groundwork without a use yet (#710)

A plan file (a recorded graph that needs no Python), a weights file beside it, and the CPU kernels as a crate without
Python. Nothing runs from them in this version, and they have no public interface.

## 3. Known limits

- The index error on `mps` names neither the operator nor the line, and with several threads it can come up in another
  thread than the one that caused it.
- `max` and `min` of two `int32` tensors, and `floor_divide` and `remainder` of a `float` by a number, are refused on `mps`.
- On Apple's CPUs the square root in `float32` may be off by one or two units in the last place (#736).
- Gemma 4 and mixture-of-experts models were not measured on `mps` in this version.
- The limits section 3 of [`RELEASE_0_1_0b14.md`](RELEASE_0_1_0b14.md) carries still stand where nothing above names them.

## 4. Documentation corrected

- **What `float16` keys and values change in an answer (#734).** The notes of 0.1.0b14 say that an answer may differ where
  two tokens are practically tied. With `q8_0` and `q4_0` weights that is too weak: the likeliest token
  is another one at 1 to 3 % of the positions, and a sampled answer of the same seed soon is a different text, between a model
  before and after its compile too. The answers are not worse for it: changing the word vectors by a millionth moves the logits as
  much. `dtype=torch.float32` or `TORCHNATIVE_KV_FLOAT16=0` gives the same bits before and after.
- SPEC S7.7 said that a row which sees no key answers NaN. PyTorch 2.13.0 answers zeros, and so does this version (#729).
- The table of operators on `mps` ([`../devices/matrix.md`](../devices/matrix.md) section 7.22): 21 more compute on the device, 66 are refused.

## 5. Measured but not implemented

- **Where the rest of the time on `mps` goes.** A step takes 10.1 ms at any length, and 3.95 ms more for each 1,000 tokens in a
  `float32` cache (1.93 in `float16`). Nothing copies the whole cache. Next is to make the writes into a `float16` cache cheaper,
  and then that type may become the default there.
- Carried over from 0.1.0b14, not measured again for this release:
  - Apple's matrix unit for prompts of 32 to 95 tokens (section 5 of [`RELEASE_0_1_0b14.md`](RELEASE_0_1_0b14.md)).
  - **`torch.compile` through the stock path.** The structural reason is in
    [`../graph/COMPILE.md`](../graph/COMPILE.md): PEP 523 frame evaluation is not available to a
    Limited-API extension. The compile this version uses goes through the engine of SPEC S1.8.
  - **Architecture coverage.** [`../architectures/ARCH100.md`](../architectures/ARCH100.md)
    measured 215 of 297 `transformers` architectures forwarding and 82 not. That document is a
    frozen baseline; `docs/numerics/AGREE2.md` (2026-09-12) measured 297 of 297 forwarding and
    288 of 290 judgeable ones agreeing numerically.

## 6. Wheels

The same thirteen files as 0.1.0b14, for the same platforms.

## 7. Gate

The changes up to #740 passed the full gate together in run 53317996160. #742, the README's new example and these notes
have a run of their own before they are merged. The wheels are built once in a dry run of `publish-pypi.yml` on the tree
that `main` gets, before the tag.
