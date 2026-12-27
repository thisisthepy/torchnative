"""`_log_softmax` over a vocabulary is as exact as `float32` allows (`log_softmax_body` in aten.rs, issue #675).

Its sum was taken in `float32`, one term after another: near 1 the many small terms were rounded
away, and every entry of a row came out too high, by 1e-3 at 262144 entries. The rule is stated
here in Python's `float`, which is `float64`: `x - max - log(sum(exp(x - max)))`.

Only the last axis: along any other, upstream itself adds one term after another in `float32`,
and the kernel gives its bits.
"""

import math

import _C
import _skip

OP = "aten._log_softmax.default"


def _row(n, seed):
    """One large entry, as a language model's logits have, and the rest spread below it."""
    values, state = [], seed
    for _ in range(n):
        state = (state * 1103515245 + 12345) % (1 << 31)
        values.append(state / (1 << 31) * 16.0 - 8.0)
    values[n // 3] = 18.0
    return _C._tensor_from_flat(values, [n], dtype=_C.float32).tolist()


def _wanted(row):
    top = max(row)
    logsum = math.log(math.fsum(math.exp(v - top) for v in row))
    return [v - top - logsum for v in row]


def _mean_and_largest(got, want):
    gaps = [g - w for g, w in zip(got, want)]
    return math.fsum(gaps) / len(gaps), max(map(abs, gaps))


def test_a_vocabulary_along_the_last_axis():
    for n in (1000, 49152, 262144):
        rows = [_row(n, seed) for seed in (1, 2)]
        got = _C._aten_dispatch(OP, _C._tensor_from_flat(rows[0] + rows[1], [2, n], dtype=_C.float32), -1, False).tolist()
        for row, out in zip(rows, got):
            mean, largest = _mean_and_largest(out, _wanted(row))
            # The values reach 27, where neighbouring `float32` lie 1.9e-6 apart.
            assert abs(mean) < 5e-7 and largest < 5e-6, (n, mean, largest)


def _main():
    items = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    return _skip.run_tests(items, "ops/test_log_softmax_sum")


if __name__ == "__main__":
    raise SystemExit(1 if _main() else 0)
