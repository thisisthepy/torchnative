"""`tanh` and `gelu(approximate="tanh")` of `f32` in one pass (issue #643).

Held to numpy's float64: no less accurate than with the C library's `tanh`, and
the same bits for a value wherever it stands, alone or among others.
"""

import sys

import numpy as np

import _C
import _skip

BETA = float(np.float32(np.sqrt(2 / np.pi)))
SPECIAL = (0.0, -0.0, 1e-40, -1e-40, 1e30, float("inf"), float("nan"))


def _values():
    """All sizes, from the smallest normal numbers to where `tanh` is 1."""
    size = np.concatenate([np.geomspace(1e-37, 12, 30001), np.linspace(0, 12, 30002)])
    return np.concatenate([size, -size]).astype(np.float32)


def _run(op, x, **kwargs):
    x = np.asarray(x, np.float32)
    tensor = _C._tensor_from_flat(x.reshape(-1).tolist(), list(x.shape), dtype=_C.float32)
    return np.array(_C._aten_dispatch(f"aten.{op}.default", tensor, **kwargs).tolist(), np.float32)


def _tanh(x):
    return _run("tanh", x)


def _gelu(x):
    return _run("gelu", x, approximate="tanh")


def test_tanh_is_accurate():
    x = _values()
    wanted = np.tanh(x.astype(np.float64))
    error = np.abs(_tanh(x) - wanted) / np.spacing(np.abs(wanted).astype(np.float32))
    assert error.max() < 3, (error.max(), x[error.argmax()])


def test_gelu_is_accurate():
    x = _values()
    wide = x.astype(np.float64)
    wanted = 0.5 * wide * (1 + np.tanh(BETA * (wide + 0.044715 * wide**3)))
    error = np.abs(_gelu(x) - wanted) / (1 + np.abs(wide))
    assert error.max() < 1.2e-7, (error.max(), x[error.argmax()])


def test_a_value_has_one_answer():
    x = _values()[::1501]
    for run in (_tanh, _gelu):
        together = run(x)
        assert np.array_equal(together, np.array([run([v])[0] for v in x]))
        for length in (1, 2, 3, 5, 7):
            assert np.array_equal(run(x[:length]), together[:length])
        many = run(np.tile(x, 200))  # enough for several threads
        assert np.array_equal(many, np.tile(together, 200))


def test_gelu_is_what_it_is_lowered_to():
    """Upstream's decomposition, by the operators a delegate gets, has gelu's bits."""
    x = _values()
    cube = x * x * x
    inner = np.float32(BETA) * (x + np.float32(0.044715) * cube)
    assert np.array_equal(_gelu(x), np.float32(0.5) * x * (1 + _tanh(inner)))


def test_the_ends():
    got = _tanh(SPECIAL + (-float("inf"),))
    assert np.array_equal(got, np.float32([0, -0.0, 1e-40, -1e-40, 1, 1, np.nan, -1]), equal_nan=True)
    assert np.signbit(got[1])
    got = _gelu(SPECIAL + (-float("inf"),))
    assert np.array_equal(got[4:], np.float32([1e30, np.inf, np.nan, np.nan]), equal_nan=True)
    assert not got[:2].any() and np.signbit(got[1])


def _main():
    items = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    return 1 if _skip.run_tests(items, suite="test_tanh_lanes") else 0


if __name__ == "__main__":
    sys.exit(_main())
