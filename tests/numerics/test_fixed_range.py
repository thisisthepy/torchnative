"""Products of blocks with 8-bit integers, which are not rounded a second time (issue #602).

A model trained for fixed ranges has its activations on a grid of 8 bits. The
block kernels round a float activation by the largest value of each block, off
that grid; given the integers, they must return the integer sums themselves.
"""
import os
import pathlib
import sys

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "torchnative" / "python"), str(_REPO_ROOT / "tests" / "_support")]

import torch
import _skip
import torchnative.quant as quant
from torchnative.compile import attach_to_module

FORMATS = ("q4_0", "q8_0", "q2_k")
ROWS = (1, 3, 4, 5, 9, 40)  # one row, the kernels' groups of four and eight with a rest, a prompt


def _integer_blocks(fmt, out, columns):
    """Blocks of scale 1, and their integers."""
    size = {"q4_0": 8, "q8_0": 128, "q2_k": 2}[fmt]
    w = torch.randint(-size, size, (out, columns))
    blob = bytearray()
    one = b"\x00\x3c"  # 1.0 in float16
    if fmt == "q2_k":
        for block in (w.reshape(-1, 256) + 2).tolist():
            blob += b"\x21" * 16  # of every 16 values: scale 1, and 2 is taken off
            for half in (block[:128], block[128:]):
                blob += bytes(half[i] | half[i + 32] << 2 | half[i + 64] << 4 | half[i + 96] << 6 for i in range(32))
            blob += one + one
    else:
        for block in w.reshape(-1, 32).tolist():
            blob += one
            if fmt == "q8_0":
                blob += bytes(v & 255 for v in block)
            else:
                blob += bytes((block[i] + 8) | (block[i + 16] + 8) << 4 for i in range(16))
    blocks = torch._C._quantized_from_blob(bytes(blob), [out, columns], fmt)
    assert torch.equal(torch._C._dequantize(blocks), w.float()), fmt
    return blocks, w


def _integers(rows, columns):
    x = torch.randint(-128, 128, (rows, columns))
    x[0, :7] = torch.tensor([-128, 127, -128, 0, -1, -128, 1])
    x[-1] = -128  # whole rows of the value that has no negative
    return x


def _raises(kind, call, text):
    try:
        call()
    except kind as error:
        assert text in str(error), error
    else:
        raise AssertionError(f"no {kind.__name__}")


def test_the_sums_are_those_of_the_integers():
    torch.manual_seed(1)
    for fmt in FORMATS:
        for out in (1, 4, 7, 64):  # the columns after the last group of four go another way
            blocks, w = _integer_blocks(fmt, out, 512)
            for rows in ROWS:
                x = _integers(rows, 512)
                got = torch._C._quantized_linear(x.to(torch.int8), blocks, None)
                assert got.dtype == torch.float32 and got.shape == (rows, out)
                assert torch.equal(got.long(), x @ w.t()), (fmt, out, rows)
    x = _integers(6, 512).reshape(2, 3, 512)
    assert torch.equal(torch._C._quantized_linear(x.to(torch.int8), blocks, None).long(), x @ w.t())


def test_the_blocks_own_scales_are_applied():
    torch.manual_seed(2)
    for fmt in FORMATS:
        blocks = torch._C._quantize(torch.randn(16, 512), fmt)
        w = torch._C._dequantize(blocks).double()
        for rows in (1, 5):
            x = _integers(rows, 512)
            want = x.double() @ w.t()
            got = torch._C._quantized_linear(x.to(torch.int8), blocks, None)
            assert (got.double() - want).abs().max() <= 2e-5 * (x.double().abs() @ w.abs().t()).max(), (fmt, rows)


def _round(x, scale):
    return torch.clamp(torch.round(x / scale), -128.0, 127.0) * scale if scale else x


class _Layer(torch.nn.Module):
    """What `_quantized_linear_srq_op` reads of a layer."""

    def __init__(self, blocks, input_scale, weight_scale, output_scale, bias):
        super().__init__()
        self.qweight, self.out_features = blocks, blocks.shape[0]
        self.register_buffer("input_activation_scale", torch.tensor(input_scale))
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer("output_activation_scale", torch.tensor([output_scale]))
        self.register_buffer("bias", bias)
        self._handle = next(quant._HANDLES)
        quant._LAYERS[self._handle] = self

    def forward(self, x):
        return quant._quantized_linear_srq_op(x, self._handle)


def test_a_layer_of_fixed_ranges_is_one_call():
    torch.manual_seed(3)
    step = 0.0613
    for fmt in FORMATS:
        blocks, w = _integer_blocks(fmt, 24, 512)
        scales = torch.rand(24) * 0.01 + 0.001
        for rows in ROWS:
            x = torch.randn(rows, 512) * 3  # some beyond the range
            x[0, :4] = torch.tensor([0.5, 1.5, 2.5, -0.5]) * step  # halves go to the even number
            for bias in (None, torch.randn(24)):
                for coarse in (0.0, 0.25):
                    layer = _Layer(blocks, step, scales[:, None], coarse, bias)
                    integers = torch.clamp(torch.round(x / torch.tensor(step)), -128, 127).to(torch.int8)
                    want = torch._C._quantized_linear(integers, blocks, None) * (step * scales)
                    want = _round(want if bias is None else want + bias, coarse)
                    assert torch.equal(layer(x), want), (fmt, rows, coarse)
        plain = _Layer(blocks, 0.0, scales, 0.0, None)
        assert torch.equal(plain(x), torch._C._quantized_linear(x, blocks, None) * scales)


def test_one_row_answers_as_in_a_batch():
    """The error of 1 % that rounding twice made in a single row."""
    torch.manual_seed(4)
    blocks, w = _integer_blocks("q4_0", 64, 2048)
    x = _round(torch.randn(40, 2048), 0.03)
    want = x.double() @ w.t().double()
    layer = _Layer(blocks, 0.03, torch.ones(64), 0.0, None)
    error = lambda got, want: ((got.double() - want).norm() / want.norm()).item()
    assert error(layer(x[:1]), want[:1]) < 1e-6 and error(layer(x), want) < 1e-6
    assert error(torch._C._quantized_linear(x[:1], blocks, None), want[:1]) > 1e-3, "nothing to repair any more"


def test_a_compiled_layer_replays_it():
    torch.manual_seed(5)
    layer = _Layer(_integer_blocks("q2_k", 8, 256)[0], 0.05, torch.rand(8), 0.5, None)
    net = attach_to_module(torch.nn.Sequential(layer), backend="replay")
    with torch.no_grad():
        for rows in (5, 9, 14, 3):
            x = torch.randn(1, rows, 256)
            assert torch.equal(net(x), layer(x)), rows
            if rows == 9:
                made = net.torchnative_compile["engine"].stats["translate"]
    assert net.torchnative_compile["engine"].stats["translate"] == made, "a new length compiled again"


def test_refusals():
    blocks, _ = _integer_blocks("q4_0", 4, 32)
    one, four = torch.ones(1), torch.ones(4)
    call = torch._C._quantized_linear_srq
    _raises(RuntimeError, lambda: call(torch.ones(1, 31), blocks, one, four, one), "cannot be multiplied")
    _raises(RuntimeError, lambda: call(torch.ones(1, 32), blocks, one, one, one), "must have 4 elements")
    _raises(NotImplementedError, lambda: call(torch.ones(1, 32).double(), blocks, one, four, one), "float32")
    _raises(NotImplementedError, lambda: torch._C._quantized_linear(torch.ones(1, 32, dtype=torch.int32), blocks, None), "int8")
    q4_1 = torch._C._quantize(torch.randn(4, 32), "q4_1")
    _raises(RuntimeError, lambda: torch._C._quantized_linear(torch.ones(1, 32, dtype=torch.int8), q4_1, None), "integers")


if __name__ == "__main__":
    only = sys.argv[1:]
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and (not only or any(o in n for o in only))]
    raise SystemExit(1 if _skip.run_tests(tests, suite="test_fixed_range") else 0)
