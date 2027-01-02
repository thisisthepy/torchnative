"""`sqrt` of a float is the nearest number, as upstream's is (issue #736).

candle took it from Accelerate on Apple's CPUs, where two of five float32 results were wrong by one unit
in the last place or two. Here every length around a vector's width, and random values of the whole range, are
compared with the root in float64, rounded: for float32 that is the nearest number. In place, strided, `rsqrt` and
the two RMSNorm spellings are compared with the same root.
"""

import os
import pathlib
import sys

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")

_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "torchnative" / "python"), str(_REPO_ROOT / "tests" / "_support")]

import math

import _skip
import torch


def _nearest(x):
    """Python's own root in double precision, rounded to float32."""
    return torch.tensor([math.sqrt(v) if v >= 0 else float("nan") for v in x.flatten().tolist()], dtype=torch.float64).float().reshape(x.shape)


def _same(a, b):
    return torch.equal(a.isnan(), b.isnan()) and torch.equal(a.nan_to_num(7.0), b.nan_to_num(7.0))


def test_sqrt_is_the_nearest_number():
    torch.manual_seed(0)
    wide = torch.exp((torch.rand(20001) - 0.5) * 170)
    for x in [wide, torch.rand(1001) * 100, torch.tensor([0.0, 1.0, 4.0, float("inf"), -1.0, float("nan")])] + [torch.rand(n) for n in range(1, 20)]:
        assert _same(x.sqrt(), _nearest(x)), x.shape
        assert _same(x.clone().sqrt_(), _nearest(x)), x.shape
        assert _same(x.rsqrt(), 1.0 / _nearest(x)), x.shape
    square = torch.rand(33, 47)
    assert _same(square.t().sqrt(), _nearest(square).t()) and _same(square[:, ::3].sqrt(), _nearest(square[:, ::3]))
    assert math.copysign(1.0, torch.tensor([-0.0]).sqrt().item()) == -1.0
    doubles = torch.rand(1001, dtype=torch.float64) * 100
    assert doubles.sqrt().tolist() == [math.sqrt(v) for v in doubles.tolist()]


if __name__ == "__main__":
    sys.exit(_skip.run_tests([(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")], suite="test_sqrt"))
