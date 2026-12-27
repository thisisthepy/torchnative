"""Rows of 2, 4 and 8-bit integers that stay in a file: read, and multiplied from there (issue #630).

The products are held to integers multiplied by numpy, exactly. How many rows of
the input there are decides which way through the kernel they take: one, two or
four side by side, and with `smmla` two rows of the weight by up to four, or from
eight on four rows of the weight, taken apart once for all of the input. Needs no torch,
as test_qgemm.py: the only CI machine with `smmla` runs both.
"""

import os
import sys
import tempfile

import numpy as np

import _C
import _skip

# bits, columns, rows: with and without a rest after the kernel's 16 bytes, its 64, and its rows
SHAPES = ((4, 32, 5), (4, 160, 37), (4, 2560, 600), (2, 256, 37), (2, 768, 33), (8, 32, 18), (8, 96, 37), (8, 2560, 40), (8, 5, 3), (4, 5152, 22))
ROWS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 33)


def _tensor(values, dtype=None):
    values = np.asarray(values)
    return _C._tensor_from_flat(values.reshape(-1).tolist(), list(values.shape), dtype=dtype or _C.float32)


def _values(stored, bits):
    """The integers of the bytes `stored`."""
    if bits == 8:
        return stored.view(np.int8).astype(np.int64)
    parts = [(stored >> bits * part & (1 << bits) - 1).astype(np.int64) - (1 << bits - 1) for part in range(8 // bits)]
    return np.stack(parts, -1).reshape(len(stored), -1)


def _weights():
    generator = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as folder:
        for number, (bits, columns, rows) in enumerate(SHAPES):
            stored = generator.integers(0, 256, (rows, columns * bits // 8), dtype=np.uint8)
            stored[0], stored[1], stored[2] = 0, 255, 128  # the ends of the ranges
            path = os.path.join(folder, str(number))
            with open(path, "wb") as file:
                file.write(b"12345" + stored.tobytes())
            yield generator, bits, _values(stored, bits), _C._PackedIntegers(path, 5, (rows, columns), bits, False)


def _product(x, packed, step, scale, bias=None):
    out = _C._quantized_linear_srq(_tensor(x), packed, _tensor(step), _tensor(scale[:, None]), _tensor(0.0), bias)
    return np.array(out.tolist(), np.float32)


def test_the_kernel_is_the_one_that_was_asked_for():
    wanted = os.environ.get("TORCHNATIVE_EXPECT_ROWS_KERNEL")
    if wanted in ("smmla", "sdot"):
        assert _C._PackedIntegers.kernel() == wanted


def test_rows_are_read():
    for generator, bits, values, packed in _weights():
        assert (packed.shape, packed.bits) == (values.shape, bits)
        ids = [[len(values) - 1, 0], [2, 1]]
        got = _C._quantized_embedding(_tensor(ids, _C.int64), packed)
        assert np.array_equal(np.array(got.tolist()), values[np.array(ids)]), (bits, values.shape)
        for wrong in (len(values), -1):
            try:
                _C._quantized_embedding(_tensor([wrong], _C.int64), packed)
            except IndexError:
                continue
            raise AssertionError(f"row {wrong} was read")


def test_products_are_those_of_the_integers():
    step = np.float32(0.25)  # the products of the step and the scales are exact
    for generator, bits, values, packed in _weights():
        scale = generator.integers(1, 9, len(values)).astype(np.float32) / 8
        for count in ROWS:
            integers = generator.integers(-128, 128, (count, values.shape[1]))
            integers[0] = -128
            wanted = (integers @ values.T).astype(np.float32) * (step * scale)
            assert np.array_equal(_product(integers * step, packed, step, scale), wanted), (bits, values.shape, count)
            if count > 1 and values.shape[1] * bits // 8 % 16 == 0:
                assert _C._PackedIntegers.ran() == _C._PackedIntegers.kernel(), (bits, values.shape, count)


def test_a_long_prompt_has_the_bits_of_its_parts():
    """From 64 rows on Apple's float GEMM multiplies them, where a float holds every sum. An 8-bit
    table of 2560 columns can go past 2^24 with an input of -128 only, and takes the integers' way then."""
    apple = sys.platform in ("darwin", "ios")
    for generator, bits, values, packed in _weights():
        columns, scale = values.shape[1], np.where(np.arange(len(values)) % 2, -0.125, 0.25).astype(np.float32)
        for count in (63, 64, 131, 300):
            integers = generator.integers(-128, 128, (count, columns))
            integers[1], integers[2] = 0, generator.integers(-1, 1, columns)
            for lowest in (False, True):
                if lowest:
                    integers[3] = -128
                x = integers.astype(np.float32)
                got = _product(x, packed, np.float32(1), scale)
                fits = np.abs(integers).sum(1).max() << bits - 1 <= 1 << 24
                assert fits or bits == 8, (bits, columns)
                ran = "gemm" if apple and count >= 64 and fits else _C._PackedIntegers.kernel()
                if columns * bits // 8 % 16 == 0:
                    assert _C._PackedIntegers.ran() == ran, (bits, values.shape, count, lowest)
                assert np.array_equal(got, (integers @ values.T).astype(np.float32) * scale), (bits, values.shape, count)
                parts = np.concatenate([_product(x[at:at + 32], packed, np.float32(1), scale) for at in range(0, count, 32)])
                assert got.tobytes() == parts.tobytes(), (bits, values.shape, count, lowest)


def test_a_row_has_one_answer_alone_and_among_others():
    """With a bias and an output that is rounded to 8 bits."""
    for generator, bits, values, packed in _weights():
        rows, columns = values.shape
        scale, bias = (_tensor(generator.random(shape).astype(np.float32)) for shape in ((rows, 1), (rows,)))
        x = generator.standard_normal((33, columns)).astype(np.float32)
        limit = float(np.sqrt(columns)) * 2 ** (bits - 2) / 100

        def run(x):
            out = _C._quantized_linear_srq(_tensor(x), packed, _tensor(0.03), scale, _tensor(limit), bias)
            return np.array(out.tolist(), np.float32)

        together = run(x)
        assert len(np.unique(together)) > 3 or rows < 5
        for count in (1, 3, 8):
            for first in range(0, len(x), count):
                part = slice(first, first + count)
                assert np.array_equal(run(x[part]), together[part]), (bits, values.shape, count, first)


def test_an_input_without_a_range_is_not_rounded_to_8_bits():
    for generator, bits, values, packed in _weights():
        scale = generator.random(len(values)).astype(np.float32)
        for count in ROWS[:5]:
            x = generator.standard_normal((count, values.shape[1])).astype(np.float32)
            x[0, 3] = 30
            wanted = x.astype(np.float64) @ values.T * scale
            error = np.sqrt(np.square(_product(x, packed, 0.0, scale) - wanted).mean() / np.square(wanted).mean())
            assert error < 1e-3, (bits, values.shape, count, error)
        x[0], x[-1, 1] = 0, np.nan
        got = _product(x, packed, 0.0, scale)
        assert not got[0].any() and np.isnan(got[-1]).all()


def test_what_is_not_in_the_file_is_refused():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "table")
        with open(path, "wb") as file:
            file.write(bytes(100))
        for offset, shape, bits in ((0, (10, 10), 8), (60, (10, 8), 4)):
            _C._PackedIntegers(path, offset, shape, bits)
        for offset, shape, bits in ((1, (10, 10), 8), (61, (10, 8), 4), (0, (7, 3), 2), (0, (7, 16), 3), (0, (0, 16), 4)):
            try:
                _C._PackedIntegers(path, offset, shape, bits)
            except ValueError:
                continue
            raise AssertionError(f"{shape} of {bits} bits from {offset} was taken")


def _main():
    items = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    return 1 if _skip.run_tests(items, suite="test_packed_integers") else 0


if __name__ == "__main__":
    sys.exit(_main())
