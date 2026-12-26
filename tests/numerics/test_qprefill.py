"""From 32 activation rows a block-quantised linear is the dense matmul of the dequantised weight (issue #541).

`_C._quantized_linear` runs QMatMul for a decode (few rows): each activation row
is quantised to q8 blocks and dotted in integers. A prefill multiplies many rows
by the same weight, and there the dense GEMM is several times faster, so from
`TORCHNATIVE_QPREFILL_ROWS` rows (default 32) the weight is dequantised once,
across the thread pool, and multiplied in float32. On Apple that is done a tile of
the weight at a time (issue #610). Claims:

* *dense*: for 32 and 130 rows the result equals, bit for bit, the float32
  matmul of `x` with `_C._dequantize(w)` transposed, for q4_0 and q8_0, where the
  weight is one tile;
* *tiles*: with a weight of several tiles in both directions, uneven at the ends, the
  result is exact where every sum is (integers), so no tile is missing, twice there or
  in another's place; and for real values and the other formats it is the dense
  matmul's within the bound of a float32 sum taken in another order;
* *below the threshold*: 31 rows still equal 31 one-row QMatMul calls, bit for
  bit, so the decode path is untouched;
* *default*: a weight whose rows are packed in fours takes the integer kernels for any
  number of rows, and on Apple up to 95 (issue #610).

What this cannot find: speed. TTFT is the bench's claim.
"""

import os
import struct
import subprocess
import sys

os.environ.pop("TORCHNATIVE_QPREFILL_ROWS", None)
# The claims below are the dense route's; the integer route (the default off
# Apple) is held to one-row calls bit for bit by test_qgemm.py.
os.environ["TORCHNATIVE_QPREFILL_KERNEL"] = "dense"

import _C  # noqa: E402
import _skip  # noqa: E402


def _bits(t):
    flat = _flat(t)
    return struct.pack(f"<{len(flat)}f", *flat)


def _flat(t):
    out, stack = [], [t.tolist()]
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(reversed(item))
        else:
            out.append(item)
    return out


def _operands(rows, k=64, n=12, seed=3):
    import random

    rng = random.Random(seed)
    x = _C._tensor_from_flat([rng.uniform(-2, 2) for _ in range(rows * k)], [rows, k], dtype=_C.float32)
    w = _C._tensor_from_flat([rng.uniform(-1, 1) for _ in range(n * k)], [n, k], dtype=_C.float32)
    return x, w


def test_many_rows_are_the_dense_matmul_of_the_dequantised_weight_bit_for_bit():
    for fmt in ("q4_0", "q8_0"):
        for rows in (32, 130):
            x, w = _operands(rows)
            q = _C._quantize(w, fmt)
            have = _C._quantized_linear(x, q)
            want = x.matmul(_C._dequantize(q).t())
            assert _bits(have) == _bits(want), f"{fmt} rows={rows}: not the dense matmul of the dequantised weight"
    print("ok   test_many_rows_are_the_dense_matmul_of_the_dequantised_weight_bit_for_bit")


def _tiled_shapes():
    # 128 or 256 rows by 768 columns is a tile; 259 leaves rows after the last group of four.
    return [(rows, n, k) for rows in (33, 256) for n, k in ((259, 1792), (12, 2560))]


def test_a_weight_of_many_tiles_gives_exact_sums_of_integers():
    import random

    rng = random.Random(7)
    for fmt, low, high in (("q4_0", -8, 7), ("q8_0", -127, 127)):
        for rows, n, k in _tiled_shapes():
            # The value that sets a block's scale to 1 is in each block, so the blocks are the integers.
            w = [float(low if i % 32 == 5 else rng.randint(low, high)) for i in range(n * k)]
            w = _C._tensor_from_flat(w, [n, k], dtype=_C.float32)
            x = [float(rng.randint(-3, 3)) for _ in range(rows * k)]
            x = _C._tensor_from_flat(x, [rows, k], dtype=_C.float32)
            q = _C._quantize(w, fmt)
            assert _bits(_C._dequantize(q)) == _bits(w), fmt
            have, want = _C._quantized_linear(x, q), x.matmul(w.t())
            assert _bits(have) == _bits(want), f"{fmt} {rows} rows, weight {n} x {k}"
            batched = _C._quantized_linear(x.view(1, rows, k), q)
            assert list(batched.shape) == [1, rows, n] and _bits(batched) == _bits(want), fmt
    print("ok   test_a_weight_of_many_tiles_gives_exact_sums_of_integers")


def test_every_format_in_tiles_is_the_dense_matmul_within_rounding():
    for fmt in ("q4_0", "q8_0", "q4_k", "q6_k"):
        for rows, n, k in _tiled_shapes():
            x, w = _operands(rows, k, n)
            q = _C._quantize(w, fmt)
            dense = _C._dequantize(q)
            have, want = _flat(_C._quantized_linear(x, q)), _flat(x.matmul(dense.t()))
            # Two orders of one sum differ by at most 2 k u times the sum of the magnitudes.
            bound = _flat(x.abs().matmul(dense.abs().t()))
            worst = max(abs(a - b) / m for a, b, m in zip(have, want, bound))
            assert worst <= 2 * k * 2.0**-24, f"{fmt} {rows} rows, weight {n} x {k}: {worst}"
    print("ok   test_every_format_in_tiles_is_the_dense_matmul_within_rounding")


def test_fewer_rows_still_run_the_quantised_kernel_bit_for_bit():
    for fmt in ("q4_0", "q8_0"):
        x, w = _operands(31)
        q = _C._quantize(w, fmt)
        have = _flat(_C._quantized_linear(x, q))
        rows = [_flat(_C._quantized_linear(x[i:i + 1], q)) for i in range(31)]
        want = [v for row in rows for v in row]
        assert struct.pack(f"<{len(have)}f", *have) == struct.pack(f"<{len(want)}f", *want), fmt
    print("ok   test_fewer_rows_still_run_the_quantised_kernel_bit_for_bit")


def _default_route():
    # Run in a process of its own, where no route was chosen.
    for fmt in ("q4_0", "q8_0"):
        for rows in (32, 95, 96, 130):
            x, w = _operands(rows)
            q = _C._quantize(w, fmt)
            have = _bits(_C._quantized_linear(x, q))
            ones = b"".join(_bits(_C._quantized_linear(x[i:i + 1], q)) for i in range(rows))
            dense = _bits(x.matmul(_C._dequantize(q).t()))
            assert ones != dense
            is_dense = sys.platform in ("darwin", "ios") and rows >= 96
            assert have == (dense if is_dense else ones), f"{fmt}: {rows} rows took the other route"


def test_the_default_route_is_chosen_by_the_number_of_rows():
    if _C._quantized_rows_kernel() == "ggml":
        return _skip.skip("this CPU has no kernels for rows packed in fours")
    env = {k: v for k, v in os.environ.items() if not k.startswith("TORCHNATIVE_QPREFILL")}
    done = subprocess.run([sys.executable, __file__, "default"], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    print("ok   test_the_default_route_is_chosen_by_the_number_of_rows")


if __name__ == "__main__":
    if sys.argv[1:] == ["default"]:
        os.environ.pop("TORCHNATIVE_QPREFILL_KERNEL", None)
        _default_route()
        raise SystemExit(0)
    failures = 0
    for name, fn in sorted(list(globals().items())):
        if not name.startswith("test_") or not callable(fn):
            continue
        _skip._state["current"] = name
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        _skip._state["current"] = None
    raise SystemExit(1 if failures else 0)
