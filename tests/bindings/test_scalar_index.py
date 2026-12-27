"""`x[i]` with a 0-d integer tensor `i` is `x[int(i)]`: a view, not a copy (issue #692).

Upstream's index walk reads such a tensor and calls `select`. The expected values are what
PyTorch 2.13.0 gives for the same lines, on the CPU and on mps.
"""

import os
import pathlib
import sys

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
_REPO = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path.insert(0, str(_REPO / "torchnative" / "python"))

import test_shim  # noqa: F401  (installs the shim under test)
import torch

import _skip

DEVICES = ("cpu",) + (("mps",) if torch.backends.mps.is_available() else ())
DTYPES = (torch.int64, torch.int32, torch.int16, torch.int8)


def _x(device="cpu"):
    return torch.arange(6.0, device=device).reshape(2, 3)


def test_a_write_through_the_result_reaches_the_tensor():
    places = (
        (lambda i: i, [[0, 1, 2], [0, 0, 0]]),
        (lambda i: (slice(None), i), [[0, 0, 2], [3, 0, 5]]),
        (lambda i: (i, i), [[0, 1, 2], [3, 0, 5]]),
        (lambda i: (i, None), [[0, 1, 2], [0, 0, 0]]),
        (lambda i: (Ellipsis, i), [[0, 0, 2], [3, 0, 5]]),
    )
    for device in DEVICES:
        for dtype in DTYPES:
            i = torch.tensor(1, dtype=dtype)
            for place, want in places:
                x = _x(device)
                x[place(i)].zero_()
                assert x.tolist() == want, (device, dtype, place(i), x.tolist())
        x = _x(device)
        x[torch.tensor(1, device=device)].zero_()
        assert x.tolist() == [[0, 1, 2], [0, 0, 0]], device


def test_the_slice_is_not_copied():
    x = _x()
    assert x[torch.tensor(1)].data_ptr() == x[1].data_ptr()
    assert x[torch.tensor(-1), :2].data_ptr() == x[1].data_ptr()


def test_an_assignment_takes_it_as_an_integer():
    for device in DEVICES:
        i, last = torch.tensor(1), torch.tensor(-1)
        x = _x(device)
        x[i] = 9
        assert x.tolist() == [[0, 1, 2], [9, 9, 9]]
        x = _x(device)
        x[:, last] = torch.tensor([7.0, 8.0], device=device)
        assert x.tolist() == [[0, 1, 7], [3, 4, 8]]
        x = _x(device)
        x[i, 0:2] = 9
        assert x.tolist() == [[0, 1, 2], [9, 9, 5]]
        x = _x(device)
        x[i] = torch.ones(3, dtype=torch.int64, device=device)
        assert x.tolist() == [[0, 1, 2], [1, 1, 1]]


def test_beside_other_tensor_indices():
    x = _x()
    assert x[torch.tensor(1), torch.tensor([0, 2])].tolist() == [3, 5]
    assert x[torch.tensor([1, 0]), torch.tensor(-1)].tolist() == [5, 2]


def test_a_gradient_goes_through_it():
    x = _x().requires_grad_()
    (x[torch.tensor(1)] * 2).sum().backward()
    assert x.grad.tolist() == [[0, 0, 0], [2, 2, 2]]


def test_an_index_out_of_range_is_refused_as_upstream_does():
    for index, want in (
        (torch.tensor(2), "index 2 is out of bounds for dimension 0 with size 2"),
        ((slice(None), torch.tensor(-4)), "index -4 is out of bounds for dimension 1 with size 3"),
    ):
        for write in (False, True):
            x = _x()
            try:
                x.__setitem__(index, 1.0) if write else x[index]
            except IndexError as error:
                assert want in str(error), (write, str(error))
            else:
                raise AssertionError((index, write, "was not refused"))


def test_a_tensor_without_a_number_keeps_its_road():
    """Ours only: upstream refuses a meta index here. Graph capture relies on the fake one."""
    i = torch.empty((), dtype=torch.int64, device="meta")
    assert tuple(torch.empty(3, 4, device="meta")[i].shape) == (4,)
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode() as mode:
        x, i = mode.from_tensor(_x()), mode.from_tensor(torch.tensor(1))
        assert tuple(x[i].shape) == (3,)


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    raise SystemExit(1 if _skip.run_tests(tests, suite="test_scalar_index") else 0)
