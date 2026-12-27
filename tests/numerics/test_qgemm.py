"""The CPU quantised matmul over many rows is the one-row matmul, bit for bit (issue #177).

candle's `k_quants::matmul` ran one barrier-synchronised parallel region per
activation row, each one streaming the whole weight matrix. The tiled form
(one parallel region, each worker walking every row for its own column range)
reorders *which (row, column) pair is computed when*, never *how* one is: each
output element is still one `vec_dot` over the same quantised blocks. So the
claim is exact, not a tolerance. On AArch64 the interleaved q4_0/q8_0 kernels also
take four rows at a time, with `sdot` or, where the CPU has i8mm, `smmla` (issue
#541); a single row always goes through `sdot`, so the same comparison holds all three
to each other:

* *rows*: `_quantized_linear(x)` for an `m`-row `x` equals, bit for bit, the
  `m` one-row calls `_quantized_linear(x[i:i+1])`, for q4_0, q8_0 and q4_k, at
  row counts that do and do not fill a tile and column counts that leave a
  1-, 2- and 3-column tail after the 4-column groups. The same for an f16 weight on
  AArch64 below 32 rows (issue #623), above which it goes to the dense product.
* *lossless*: on operands whose quantisation is exact (scale 1, integer
  weights, activation blocks with absmax 127), the batched result equals a
  float64 integer matmul exactly. A tiling that dropped, duplicated or
  misplaced a row or column fails here even if it did so consistently.

What this cannot find: speed. Whether the tiled form is faster is the bench's
claim (tests/bench/bench_llama_cpp.py), measured alone.
"""

import os
import platform
import random
import struct
import subprocess
import sys
import tempfile

# This file's claims are about QMatMul. From 32 rows `_quantized_linear` takes
# the dense route instead (issue #541, tests/numerics/test_qprefill.py), so the
# route is pinned off before `_C` reads the setting.
os.environ["TORCHNATIVE_QPREFILL_ROWS"] = "0"

import _C
import _skip

_FORMATS = ("q4_0", "q8_0", "q4_k")
# rows: below four, one four-row group and 1 or 3 more, below one tile, one tile + 1, a prefill that is not a tile multiple
_ROWS = (2, 3, 4, 5, 6, 7, 11, 17, 130)
# out features: no 4-column group at all, then tails of 0, 1, 2 and 3 columns after two groups
_COLS = (3, 8, 9, 10, 11)


def _dense(values, shape):
    return _C._tensor_from_flat(list(values), list(shape), dtype=_C.float32)


def _flat(t):
    out, stack = [], [t.tolist()]
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(reversed(item))
        else:
            out.append(item)
    return out


def _bits(values):
    return struct.pack(f"<{len(values)}f", *values)


def _no_dequantize_all():
    for var in ("CANDLE_DEQUANTIZE_ALL", "CANDLE_DEQUANTIZE_ALL_F16"):
        assert os.environ.get(var, "") in ("", "0"), (
            f"{var} is set: candle would multiply by dequantised weights and this "
            "file would measure a dense matmul. Refusing rather than passing."
        )


def _cpu_flags():
    """What the operating system says this CPU has, or None where this file cannot ask."""
    if platform.machine().lower() not in ("arm64", "aarch64"):
        return set()
    if sys.platform == "darwin":
        names = {"asimddp": "FEAT_DotProd", "i8mm": "FEAT_I8MM"}
        out = {}
        for flag, name in names.items():
            asked = subprocess.run(["sysctl", "-n", f"hw.optional.arm.{name}"], capture_output=True, text=True)
            out[flag] = asked.stdout.strip() == "1"
        return {flag for flag, there in out.items() if there}
    if sys.platform == "linux":
        with open("/proc/cpuinfo") as f:
            return {w for line in f if line.startswith("Features") for w in line.split(":", 1)[1].split()}
    return None


def test_the_rows_kernel_is_the_one_this_cpu_has():
    """The row tests below pass on whichever kernel runs, so this says which one did. With
    TORCHNATIVE_EXPECT_ROWS_KERNEL set (CI's arm64 Linux job: `smmla`), any other is a failure."""
    kernel = _C._quantized_rows_kernel()
    flags = _cpu_flags()
    expected = os.environ.get("TORCHNATIVE_EXPECT_ROWS_KERNEL")
    print(f"    qgemm: several rows of q4_0 and q8_0 go through {kernel}")
    assert expected in (None, "", kernel), f"expected {expected}, got {kernel}; the CPU has {sorted(flags or ())}"
    if flags is None:
        return
    want = "ggml"
    if "asimddp" in flags and os.environ.get("TORCHNATIVE_INTERLEAVE") != "0":
        want = "smmla" if "i8mm" in flags and os.environ.get("TORCHNATIVE_I8MM") != "0" else "sdot"
    assert kernel == want, f"{kernel} runs and the CPU has {sorted(flags)}"


def test_two_and_three_rows_go_through_the_kernel_of_this_cpu():
    """The bits are the same whichever kernel runs, so the one that ran says its name (#623).
    With TORCHNATIVE_EXPECT_ROWS_KERNEL set, any other is a failure, and so is none."""
    _no_dequantize_all()
    expected = os.environ.get("TORCHNATIVE_EXPECT_ROWS_KERNEL") or _C._quantized_rows_kernel()
    if expected == "ggml":
        expected = "none"  # it takes every row by itself
    rnd = random.Random(623)
    for fmt in ("q4_0", "q8_0"):
        qw = _C._quantize(_dense([rnd.gauss(0.0, 0.05) for _ in range(4 * 64)], [4, 64]), fmt)
        for m in (1, 2, 3, 4, 6, 7, 8, 11):
            _C._quantized_few_rows_kernel()  # what ran before is not what is asked
            _C._quantized_linear(_dense([rnd.gauss(0.0, 1.3) for _ in range(m * 64)], [m, 64]), qw, None)
            got = _C._quantized_few_rows_kernel()
            want = expected if m % 4 in (2, 3) else "none"
            assert got == want, f"{fmt}, {m} rows: {got} ran, not {want}"


def test_two_and_three_rows_by_a_weight_in_its_file():
    """A weight that stays in its file is not packed (#608). Two and three rows go through a kernel of their own (#623),
    with the bits of one-row calls and of the packed weight."""
    _no_dequantize_all()
    rnd = random.Random(608)
    rows, cols = 12, 512
    ggml = _C._quantized_rows_kernel() == "ggml"
    for fmt in ("q4_0", "q8_0"):
        qw = _C._quantize(_dense([rnd.gauss(0.0, 0.05) for _ in range(rows * cols)], [rows, cols]), fmt)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "blocks")
            with open(path, "wb") as file:
                file.write(bytes(64) + bytes(_C._quantized_blob(qw)))
            mapped = _C._quantized_mapped(path, 64, (rows, cols), fmt)
            for m in (1, 2, 3, 4, 6, 7):
                x = [rnd.gauss(0.0, 1.3) for _ in range(m * cols)]
                _C._quantized_few_rows_kernel()  # what ran before is not what is asked
                got = _flat(_C._quantized_linear(_dense(x, [m, cols]), mapped, None))
                kernel = _C._quantized_few_rows_kernel()
                if m < 4:
                    assert kernel == ("in the file" if m > 1 and not ggml else "none"), f"{fmt}, {m} rows: {kernel} ran"
                single = []
                for i in range(m):
                    single += _flat(_C._quantized_linear(_dense(x[i * cols:(i + 1) * cols], [1, cols]), mapped, None))
                assert _bits(got) == _bits(single), f"{fmt}, {m} rows are not {m} one-row calls"
                assert _bits(got) == _bits(_flat(_C._quantized_linear(_dense(x, [m, cols]), qw, None))), (fmt, m)
            del mapped


def _check_rows(fmt, rows=_ROWS, cols=_COLS):
    _no_dequantize_all()
    rnd = random.Random(177)
    k = 512  # a multiple of every format's block (q4_k: 256)
    checked = 0
    for n in cols:
        w = [rnd.gauss(0.0, 0.05) for _ in range(n * k)]
        qw = _C._quantize(_dense(w, [n, k]), fmt)
        for m in rows:
            x = [rnd.gauss(0.0, 1.3) for _ in range(m * k)]
            batched = _flat(_C._quantized_linear(_dense(x, [m, k]), qw, None))
            single = []
            for i in range(m):
                single += _flat(_C._quantized_linear(_dense(x[i * k:(i + 1) * k], [1, k]), qw, None))
            if _bits(batched) != _bits(single):
                bad = [j for j in range(m * n) if _bits([batched[j]]) != _bits([single[j]])]
                raise AssertionError(
                    f"{fmt} m={m} n={n}: {len(bad)} of {m * n} elements differ between the "
                    f"batched matmul and one-row calls; first at row {bad[0] // n}, "
                    f"col {bad[0] % n}: {batched[bad[0]]!r} vs {single[bad[0]]!r}"
                )
            checked += m * n
    print(f"    qgemm: {fmt}: batched == one-row calls bit for bit, {checked} elements "
          f"over m in {rows} x n in {cols}")


def test_q4_0_batched_rows_equal_one_row_calls_bit_for_bit():
    _check_rows("q4_0")


def test_q8_0_batched_rows_equal_one_row_calls_bit_for_bit():
    _check_rows("q8_0")


def test_q4_k_batched_rows_equal_one_row_calls_bit_for_bit():
    _check_rows("q4_k")


def test_one_row_over_many_groups_equals_four_rows_bit_for_bit():
    """One row takes a run of 4-column groups in one call (#609), four rows go through another kernel. Columns: more groups than
    threads times their shares, so that a run has several, with and without a tail."""
    for fmt in ("q4_0", "q8_0"):
        _check_rows(fmt, rows=(4,), cols=(256, 303))


def test_f16_rows_equal_one_row_calls_bit_for_bit_below_32():
    if platform.machine().lower() not in ("arm64", "aarch64"):
        return _skip.skip("only the aarch64 kernel reads an f16 weight where it lies")
    # columns: threads take the weight's rows 16 at a time, in groups of four
    _check_rows("f16", rows=(2, 3, 4, 5, 7, 17, 31), cols=(3, 8, 16, 41))


def test_lossless_operands_give_the_exact_integer_matmul():
    _no_dequantize_all()
    rnd = random.Random(1770)
    k = 64
    for fmt in ("q4_0", "q8_0"):
        for n in _COLS:
            blob = bytearray()
            dense = []
            for _ in range(n):
                row = []
                for _ in range(k // 32):
                    if fmt == "q8_0":
                        qs = [rnd.randint(-127, 127) for _ in range(32)]
                        blob += struct.pack("<e", 1.0) + struct.pack("<32b", *qs)
                        row += qs
                    else:
                        nib = [rnd.randint(0, 15) for _ in range(32)]
                        blob += struct.pack("<e", 1.0) + bytes(
                            (nib[j] & 15) | ((nib[j + 16] & 15) << 4) for j in range(16))
                        row += [v - 8 for v in nib]
                dense.append(row)
            qw = _C._quantized_from_blob(bytes(blob), [n, k], fmt)
            for m in _ROWS:
                xs = []
                for _ in range(m):
                    r = [rnd.randint(-126, 126) for _ in range(k)]
                    r[0], r[32] = 127, -127
                    xs.append(r)
                got = _flat(_C._quantized_linear(_dense([float(v) for r in xs for v in r], [m, k]), qw, None))
                want = [float(sum(a * b for a, b in zip(xs[i], dense[j]))) for i in range(m) for j in range(n)]
                assert got == want, (
                    f"{fmt} m={m} n={n}: the lossless matmul is not exact; first difference at "
                    f"{next(j for j in range(m * n) if got[j] != want[j])}"
                )
    print(f"    qgemm: q4_0 and q8_0 lossless operands give the exact integer matmul "
          f"over m in {_ROWS} x n in {_COLS}")


def test_the_blocks_come_back_unchanged_from_the_interleaved_storage():
    """A CPU build with dotprod holds q4_0/q8_0 weights interleaved (issue #505);
    the blob, the dense values and a run in between must not show it."""
    rnd = random.Random(5050)
    k = 96
    for fmt, size in (("q4_0", 18), ("q8_0", 34)):
        for n in (1, 3, 4, 5, 7, 8, 11):
            blob = b"".join(
                struct.pack("<e", rnd.uniform(-1, 1)) + rnd.randbytes(size - 2) for _ in range(n * k // 32)
            )
            q = _C._quantized_from_blob(blob, [n, k], fmt)
            assert bytes(_C._quantized_blob(q)) == blob, f"{fmt} n={n}"
            _C._quantized_linear(_dense([1.0] * k, [1, k]), q, None)
            assert bytes(_C._quantized_blob(q)) == blob, f"{fmt} n={n} after a matmul"
            rows = [
                _flat(_C._dequantize(_C._quantized_from_blob(blob[i * size * 3:(i + 1) * size * 3], [1, k], fmt)))
                for i in range(n)  # one row is never interleaved
            ]
            assert _bits(_flat(_C._dequantize(q))) == _bits([v for r in rows for v in r]), f"{fmt} n={n} dense"


def _main():
    items = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    failures = _skip.run_tests(items, suite="test_qgemm")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
