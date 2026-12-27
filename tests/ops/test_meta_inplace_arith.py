"""`add_`, `sub_`, `mul_` and `div_` on a meta tensor, with a number and with a tensor.

transformers builds a model on meta in `from_pretrained`, and Gemma 4 scales its rotary
frequencies there with `inv_freq /= factor`: every load stopped at `torch._C shim has no
meta kernel for aten.div_.Scalar`.

The expected answers are those of torch 2.13.0 on meta. Its `mul_` looks at no dtype there.
"""

import os
import pathlib
import sys

_TESTS_DIR = pathlib.Path(__file__).resolve().parents[1]
_SUPPORT_DIR = _TESTS_DIR / "_support"
if str(_SUPPORT_DIR) not in sys.path:
    sys.path.insert(0, str(_SUPPORT_DIR))

_VENDOR_DIR = str(_TESTS_DIR.parent / "torchnative" / "python")
if _VENDOR_DIR not in sys.path:
    sys.path.insert(0, _VENDOR_DIR)

import _skip  # noqa: E402

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")  # the shim has no libtorch_global_deps

import torch  # noqa: E402

assert hasattr(torch._C, "_aten_implemented"), f"upstream torch, not the shim: {torch.__file__}"


OPS = ("add_", "sub_", "mul_", "div_")
FLOATS = (torch.float32, torch.float64, torch.bfloat16, torch.float16)
INTS = (torch.int64, torch.int32, torch.uint8)


def _meta(shape, dtype=torch.float32):
    return torch.empty(shape, dtype=dtype, device="meta")


def _refused(call):
    try:
        call()
    except RuntimeError as error:
        assert not isinstance(error, NotImplementedError), error
        return str(error)
    raise AssertionError("taken")


def test_the_receiver_comes_back_with_its_shape_dtype_and_stride():
    for op in OPS:
        for dtype in FLOATS:
            for other in (2.0, 2, _meta((2, 3)), _meta((3,)), _meta((2, 1)), _meta(()), _meta((3,), torch.float64),
                          _meta((3,), torch.int64)):
                x = _meta((2, 3), dtype)
                assert getattr(x, op)(other) is x
                assert tuple(x.shape) == (2, 3) and x.dtype == dtype and x.device.type == "meta"
        flipped = _meta((3, 2)).t()
        for other in (2.0, _meta((2, 3))):
            assert getattr(flipped, op)(other).stride() == (1, 2)
    x = kept = _meta((4,))
    x /= 8.0
    x += 1
    x -= _meta((4,))
    x *= _meta((1,))
    assert x is kept


def test_an_answer_the_receiver_cannot_hold_is_refused():
    for dtype in INTS:
        for op in OPS:
            for other in (2, _meta((2, 3), torch.int32)):
                call = lambda: getattr(_meta((2, 3), dtype), op)(other)
                _refused(call) if op == "div_" else call()
            for other in (2.0, _meta((2, 3))):
                call = lambda: getattr(_meta((2, 3), dtype), op)(other)
                call() if op == "mul_" else _refused(call)


def test_an_operand_that_would_make_the_receiver_larger_is_refused():
    for op in OPS:
        for shape in ((4, 2, 3), (2, 4)):
            _refused(lambda: getattr(_meta((2, 3)), op)(_meta(shape)))
        said = _refused(lambda: getattr(_meta((3,)), op)(_meta((2, 3))))
        assert said == "output with shape [3] doesn't match the broadcast shape [2, 3]", said


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failures = _skip.run_tests(tests, suite="test_meta_inplace_arith")
    sys.exit(1 if failures else 0)
