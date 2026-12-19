"""From 32 activation rows a block-quantised linear is the dense matmul of the dequantised weight (issue #541).

`_C._quantized_linear` runs QMatMul for a decode (few rows): each activation row
is quantised to q8 blocks and dotted in integers. A prefill multiplies many rows
by the same weight, and there the dense GEMM is several times faster, so from
`TORCHNATIVE_QPREFILL_ROWS` rows (default 32) the weight is dequantised once,
across the thread pool, and multiplied in float32. Claims, exact:

* *dense*: for 32 and 130 rows the result equals, bit for bit, the float32
  matmul of `x` with `_C._dequantize(w)` transposed, for q4_0 and q8_0;
* *below the threshold*: 31 rows still equal 31 one-row QMatMul calls, bit for
  bit, so the decode path is untouched.

What this cannot find: speed. TTFT is the bench's claim.
"""

import os
import struct

os.environ.pop("TORCHNATIVE_QPREFILL_ROWS", None)
# The claims below are the dense route's; the integer route (`qgemm.rs`, the
# default off Apple) is checked bit for bit by its own crate test.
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


def test_fewer_rows_still_run_the_quantised_kernel_bit_for_bit():
    for fmt in ("q4_0", "q8_0"):
        x, w = _operands(31)
        q = _C._quantize(w, fmt)
        have = _flat(_C._quantized_linear(x, q))
        rows = [_flat(_C._quantized_linear(x[i:i + 1], q)) for i in range(31)]
        want = [v for row in rows for v in row]
        assert struct.pack(f"<{len(have)}f", *have) == struct.pack(f"<{len(want)}f", *want), fmt
    print("ok   test_fewer_rows_still_run_the_quantised_kernel_bit_for_bit")


if __name__ == "__main__":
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
