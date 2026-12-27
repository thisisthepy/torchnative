"""A tensor indexed with a Python list, read and written, on the CPU and on MPS (issue #683).

Every answer is upstream's: the same probe runs on torchnative's torch and on upstream's, each in a
process of its own, and the rows must be equal, the exception's type included. One type differs on
purpose: for a position past the end upstream raises AcceleratorError on MPS, from the GPU, and
torchnative IndexError, as on the CPU.

What this cannot see: CUDA, which shares the path with MPS.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import _skip

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
_TREE = _ROOT / "torchnative" / "python"

_READS = (
    "x[[0, 2]]", "x[[2, 0, 0]]", "x[[-1, 0]]", "x[[]]", "x[[], 1]", "x[1, []]", "x[:, []]", "x[:, [3, 1]]",
    "x[..., [0]]", "x[[0, 1], [2, 3]]", "x[[[0, 1], [2, 0]],]", "x[[[]]]", "x[[1.7]]", "x[[1.7, 0.2],]",
    "x[[True, False, True]]", "x[[False] * 3]", "x[[True] * 3]", "x[:, [True, False, False, True]]",
    "x[None, [0, 2]]", "x[1:, [0, 1]]", "x[(0, 2), :]", "x[[3]]", "x[[True, False]]", "e[[]]", "e[:, [1]]",
    "i[[2, 0]]", "b[[1]]",
)
_WRITES = (
    "x[[0, 2]] = 5", "x[[-1]] = 7", "x[[]] = 1", "x[:, [1, 3]] = 0", "x[[True, False, True]] = 9",
    "x[:, [True, False, False, True]] = 9", "x[[False] * 3] = 9", "x[[True, False]] = 9", "x[[3]] = 9", "i[[True, False, True]] = 9",
)
_PROBE = """
import json, sys, torch
device, reads, writes, shim = json.loads(sys.argv[1])
assert hasattr(torch._C, "_aten_implemented") == shim, torch.__file__
def fresh():
    x = torch.arange(12.0).reshape(3, 4).to(device)
    return dict(x=x, e=torch.zeros(0, 4, device=device), i=torch.arange(3, device=device),
                b=torch.tensor([True, False], device=device))
def show(t):
    return [str(t.dtype), t.device.type, list(t.shape), t.cpu().tolist()]
rows = {}
for text in reads:
    try:
        rows[text] = show(eval(text, fresh()))
    except Exception as error:
        rows[text] = type(error).__name__
for text in writes:
    names = fresh()
    try:
        exec(text, names)
        rows[text] = show(names[text[0]])
    except Exception as error:
        rows[text] = type(error).__name__
print("ROWS " + json.dumps(rows))
"""


def _rows(device, shim, writes):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    if shim:
        env.update(PYTHONPATH=str(_TREE), TORCH_USE_RTLD_GLOBAL="1")
    done = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", _PROBE, json.dumps([device, _READS, writes, shim])],
        env=env, capture_output=True, text=True, timeout=300)
    lines = [line for line in done.stdout.splitlines() if line.startswith("ROWS ")]
    assert done.returncode == 0 and lines, done.stderr[-2000:]
    return json.loads(lines[-1][5:])


def _compare(device, writes=_WRITES):
    ours, upstream = _rows(device, True, writes), _rows(device, False, writes)
    assert len(ours) == len(_READS) + len(writes)
    if device == "mps":
        for text in ("x[[3]]", "x[[3]] = 9"):
            assert (ours.pop(text), upstream.pop(text)) == ("IndexError", "AcceleratorError"), text
    wrong = {text: (ours[text], upstream[text]) for text in upstream if ours[text] != upstream[text]}
    assert not wrong, "\n".join(f"{text}: ours {a}, upstream {b}" for text, (a, b) in wrong.items())


def test_a_list_index_on_the_cpu_is_upstreams():
    _compare("cpu")


def test_a_list_index_on_mps_is_upstreams():
    probe = "import torch; raise SystemExit(not torch.backends.mps.is_available())"
    if sys.platform != "darwin" or subprocess.run([sys.executable, "-c", probe], check=False).returncode:
        _skip.skip("no mps on this host")
        return
    _compare("mps")


if __name__ == "__main__":
    tests = [test_a_list_index_on_the_cpu_is_upstreams, test_a_list_index_on_mps_is_upstreams]
    raise SystemExit(1 if _skip.run_tests([(t.__name__, t) for t in tests], suite="test_index_by_list") else 0)
