"""`x[i]` with a 0-d integer tensor `i` is `x[int(i)]`: a view, not a copy (issue #692).

Upstream's index walk reads such a tensor and calls `select`. The expected values are what
PyTorch 2.13.0 gives for the same lines. `test_every_kind_of_index_agrees_with_upstream`
runs upstream itself, in its own process.
"""

import json
import os
import pathlib
import subprocess
import sys

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
_REPO = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
_VENDOR = str(_REPO / "torchnative" / "python")
sys.path.insert(0, _VENDOR)

import torch

import _skip

DEVICES = ("cpu",) + (("mps",) if torch.backends.mps.is_available() else ())
DTYPES = (torch.int64, torch.int32, torch.int16, torch.int8)


def _x(device="cpu"):
    return torch.arange(6.0).reshape(2, 3).to(device)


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
        ((None, torch.tensor(0), 3), "index 3 is out of bounds for dimension 2 with size 3"),
    ):
        for write in (False, True):
            x = _x()
            try:
                x.__setitem__(index, 1.0) if write else x[index]
            except IndexError as error:
                assert want in str(error), (write, str(error))
            else:
                raise AssertionError((index, write, "was not refused"))


_SCRIPT = r"""
import json, sys
import torch
try:
    import numpy as np
except ImportError:
    np = None

class Position:
    def __index__(self):
        return 1

device = sys.argv[1]
fresh = lambda: torch.arange(6.0).reshape(2, 3).to(device)
KINDS = {"int64": torch.tensor(1), "int8": torch.tensor(1, dtype=torch.int8), "negative": torch.tensor(-1),
         "there": torch.tensor(1, device=device), "__index__": Position(), "True": True, "False": False,
         "bool": torch.tensor(True), "bool False": torch.tensor(False), "uint8": torch.tensor(1, dtype=torch.uint8),
         "one element": torch.tensor([1], device=device), "too large": torch.tensor(5), "too small": torch.tensor(-5), "text": "a"}
if np is not None:
    KINDS.update({"np.int64": np.int64(1), "np.uint8": np.uint8(1), "array 0-d": np.array(1), "array 1-d": np.array([1, 0]),
                  "np.bool": np.bool_(True), "np.float32": np.float32(1)})

def add(x, at):
    x[at] += 1

def gradient(x, at):
    x.requires_grad_()
    (x[at] * 2).sum().backward()
    return x.grad

WAYS = {"read": lambda x, at: x[at], "zero_": lambda x, at: (x[at].zero_(), x)[1], "=": lambda x, at: (x.__setitem__(at, 9.0), x)[1],
        "+=": lambda x, at: (add(x, at), x)[1], "gradient": gradient}
PLACES = {"x[i]": lambda i: i, "x[i, :]": lambda i: (i, slice(None)), "x[:, i]": lambda i: (slice(None), i),
          "x[..., i]": lambda i: (Ellipsis, i), "x[i, 1:]": lambda i: (i, slice(1, None))}
rows = {}
for kind, i in KINDS.items():
    for place, at in PLACES.items():
        for way, f in WAYS.items():
            try:
                r = f(fresh(), at(i))
                rows[" ".join((place, kind, way))] = [list(r.shape), r.tolist()]
            except Exception as error:
                rows[" ".join((place, kind, way))] = [type(error).__name__]
print(json.dumps(rows))
"""

# With these the index stays a tensor. There some rows are refused by name here: a write beside
# a slice that is not whole, and a gradient, as the tape has no rule for `index.Tensor`.
_STAYS_A_TENSOR = ("one element", "bool", "True", "False", "uint8", "array 1-d")


def _rows(side, device):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "TORCH_C_ARTEFACT")}
    if side == "shim":
        env["PYTHONPATH"] = _VENDOR
    done = subprocess.run([sys.executable, "-c", _SCRIPT, device], capture_output=True, text=True, timeout=300, env=env)
    assert done.returncode == 0, side + ":\n" + done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_every_kind_of_index_agrees_with_upstream():
    for device in DEVICES:
        ours, theirs = _rows("shim", device), _rows("upstream", device)
        assert set(ours) == set(theirs) and len(ours) >= 350, (len(ours), len(theirs))
        wrong = {}
        for row, want in theirs.items():
            if ours[row] == ["NotImplementedError"] != want:
                refused_there = want in (["TypeError"], ["IndexError"])
                assert refused_there or any(word in row for word in _STAYS_A_TENSOR), (device, row, want)
            elif ours[row] != want:
                wrong[row] = (ours[row], want)
        assert not wrong, (device, len(wrong), list(wrong.items())[:5])


def test_a_compiled_graph_keeps_the_index_an_input():
    import torchnative.compile as C

    def read(x, i):
        return x[i] * 2

    def clear(x, i):
        x[i].zero_()
        return x + 1

    def give(x, i):
        return x[i]

    for f, replays in ((read, True), (clear, False), (give, False)):
        C.replay_stats(reset=True)
        fast = torch.compile(f, backend=C._replay_backend)
        for k in (0, 1, 1, 0):
            x, i = _x(), torch.tensor(k)
            want_x = _x()
            want = f(want_x, i)
            got = fast(x, i)
            assert torch.equal(got, want) and torch.equal(x, want_x), (f.__name__, k, got, want)
        assert bool(C.replay_stats()["replayed"]) is replays, (f.__name__, C.replay_stats())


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
