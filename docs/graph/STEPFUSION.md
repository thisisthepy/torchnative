# What is left to fuse in a compiled decode step

Issue #536. Written 2026-12-23. An agent proposal; A, B, C, D and F of §3 are written, E is not.

## 1. Where the step goes

SmolLM2-135M, `backend="replay"`, one thread, M1 with other work running, 10th percentile over 400
steps (`tests/bench/decode_step_split.py`). Read the shares, not the milliseconds.

| | q4_0 | fp32 |
|---|---|---|
| step | 4.70 ms | 18.84 ms |
| products | 2.79 | 15.92 |
| other operators | 1.32 | 1.64 |
| replay loop (argument tuples and dictionaries, result checks, releases) | 0.57 | 0.67 |
| guard check | 0.39 | 0.47 |
| other Python | 0.09 | 0.09 |

Everything but the products is about 2.3 ms of a q4_0 step, half of it, and does not depend on the
weight format. It is also mostly serial, so its share grows with the thread count. The same run at
four threads was drowned by the other work and is not quoted.

A step issues 962 nodes. The largest after the 211 products (q4_0, one thread):

| nodes | calls | us a call | us a step |
|---|---|---|---|
| attention | 30 | 10.1 | 303 |
| RMSNorm (fused) | 61 | 2.2 | 136 |
| `add.Tensor` (60 residual, 30 cache position) | 92 | 1.4 | 127 |
| `index_copy_` (cache append) | 60 | 1.9 | 112 |
| SiLU times up (fused) | 30 | 2.4 | 72 |
| `add_.Scalar` (cache position) | 30 | 2.2 | 67 |
| rotary (fused) | 60 | 0.9 | 53 |
| `transpose`, `view`, `unsqueeze`, `reshape` | 311 | 0.5 | 159 |
| `contiguous` | 60 | 0.7 | 41 |

Each of them also pays its part of the replay loop, about 0.6 us a node.

## 2. What a layer still issues outside its kernels

- **Head split, 6 nodes:** `view` and `transpose` for each of q, k and v.
- **cos and sin, 2 nodes:** the same two `unsqueeze` calls in every layer.
- **Cache append, 5 nodes:** the position (`arange` is already merged) plus `cumulative_length`,
  `cumulative_length.add_(1)`, and one `index_copy_` each for key and value.
- **Head merge, 4 nodes:** `transpose`, `contiguous`, `reshape`, `contiguous`.
- **Residual, 2 nodes.**
- **Products, 7 nodes:** q, k and v read one input, gate and up read another. Each product
  quantises that input again and opens its own parallel region.

## 3. Candidates

Gains are estimates for q4_0 at one thread: measured cost of the nodes removed, plus 0.6 us of
replay loop for each, minus the cost of what replaces them.

| | Change | Nodes removed | Estimated gain |
|---|---|---|---|
| A | Merge repeated `unsqueeze` (add it to `CSE_OPS`) | 58 | 0.06 ms |
| B | Cache append as one kernel a layer | 90 | 0.2 to 0.25 ms |
| C | Head split and merge as one view each | 180 | 0.15 to 0.2 ms |
| D | Residual add summed straight from its two operands (it already skips the dispatcher) | 0 | 0.05 to 0.1 ms |
| E | q, k, v as one product call, gate and up as another | 90 | 0.05 ms, more with threads (below) |
| F | Guard plan: `__code__`, `type`, `__mro__`, tuple and list items read in Rust instead of by a Python call | 0 | 0.05 to 0.1 ms |

Together about 0.55 to 0.75 ms of 4.7, or 1.13 to 1.19 times the tokens per second at one thread.
That alone does not close the gap to llama.cpp.

**E is the one that may matter most at four threads**, where a step opens 211 parallel regions and
E leaves 121. The cost of a region is not known: it has to be measured alone, before writing E.

Conditions each must meet, or the match is refused by name as the existing ones are:

- **A.** No write reaches the operand or either view, the rule `CSE_OPS` already applies.
- **B.** Both writes, the position's increment and their order are kept: the caches and the position
  are the caller's own tensors and must hold after the step what the recorded nodes leave in them,
  including their versions. The four nodes must be next to each other and the
  positions inside the cache; anything else goes node by node, which also keeps `index_copy_`'s own
  errors.
- **C.** Each view is read only by the next and nothing writes in between: a merge of several rows
  copies, and the copy has to see the memory as it was. The strides are eager's as well.
- **D.** Same shape, both contiguous `float32`, no broadcasting, no `alpha`; else the dispatcher. (The add kernel alone
  drops the strides a strided operand's sum keeps in eager, and a later `mean` then adds in another
  order: the replay did that before this issue.)
- **E.** Same input node, same format, no bias, and no node between the products that reads one of
  their results and feeds another. The activation is quantised once; the dots are unchanged.

None changes an arithmetic operation, so every result must be **bit-equal** to the unfused replay.

## 4. Order

1. A, D: small, and they check the estimate of 0.6 us a node.
2. B, then C.
3. Measure the cost of a parallel region alone. E if it is worth it.
4. F.

## 5. How to measure

- **Correct:** `tests/export/test_compile_replay.py` compares the replay with the eager step bit for
  bit; each candidate adds a case it takes and a case it refuses. Then greedy tokens on
  SmolLM2-135M and Qwen3.5-0.8B on `cpu` and `mps`, as the issue asks.
- **Worth it, by day:** nodes a step (exact, independent of load) and
  `tests/bench/decode_step_split.py` at one thread, before and after interleaved.
- **Worth it, for the record:** tokens per second at 1, 2 and 4 threads for fp32, q8_0 and q4_0
  with `tests/bench/bench_competitors.py`, alone in the nightly window.
- A candidate whose night result is within the spread between rounds is taken out again.
