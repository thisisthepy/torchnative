"""The CPU kernels compiled without Python (issue #710, step 2) answer with the bits that Python gets.

`TORCHNATIVE_NATIVE_KERNELS` names the program `tn-kernels`; `tests/run.sh` builds it and sets the name. Without
the name the test says SKIP, and with a name that is no file it fails.
"""

import os
import pathlib
import platform
import random
import subprocess
import sys
import tempfile

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "torchnative" / "python"), str(_REPO_ROOT / "tests" / "_support")]

import torch
import torch.nn.functional as F

import _skip

PROGRAM = os.environ.get("TORCHNATIVE_NATIVE_KERNELS")


def _needs_program(test):
    def run():
        if PROGRAM is None:
            _skip.skip("TORCHNATIVE_NATIVE_KERNELS does not name the program tn-kernels")
            return
        test()
    return run


def _numbers(seed, *shape):
    draw = random.Random(seed)
    count = 1
    for n in shape:
        count *= n
    return torch.tensor([draw.gauss(0.0, 1.0) for _ in range(count)], dtype=torch.float32).reshape(shape)


def _bytes(tensor):
    return tensor.contiguous().numpy().tobytes()


def _run(name, sizes, data):
    with tempfile.TemporaryDirectory() as folder:
        given, got = pathlib.Path(folder, "in"), pathlib.Path(folder, "out")
        given.write_bytes(data)
        subprocess.run([PROGRAM, name, *map(str, sizes), str(given), str(got)], check=True)
        return got.read_bytes()


@_needs_program
def test_attention():
    """One token against a cache, a short prompt, and a prompt long enough for Apple's BLAS."""
    for rows, keys in ((1, 40), (1, 700), (8, 8), (60, 60), (200, 200)):
        q, k, v = (_numbers(seed, 1, 4, n, 32) for seed, n in ((1, rows), (2, keys), (3, keys)))
        want = F.scaled_dot_product_attention(q, k, v, is_causal=rows == keys)
        got = _run("attend", (4, rows, keys, 32), _bytes(q) + _bytes(k) + _bytes(v))
        assert got == _bytes(want), f"{rows} rows against {keys} keys"


@_needs_program
def test_quantised_product():
    """Row counts on both sides of 96, where Apple changes the kernel, and one that is no multiple of four."""
    weight = _numbers(4, 64, 256)
    for name in ("q8_0", "q4_0"):
        q = torch._C._quantize(weight, name)
        for rows in (1, 7, 95, 96, 130):
            x = _numbers(5, 1, rows, 256)
            want = torch._C._quantized_linear(x, q)
            got = _run("multiply", (name, 64, 256, rows), torch._C._quantized_blob(q) + _bytes(x))
            assert got == _bytes(want), f"{name}, {rows} rows"


@_needs_program
def test_no_python_in_the_program():
    tool = {"Darwin": ["otool", "-L"], "Linux": ["ldd"]}.get(platform.system())
    if tool is None:
        return
    said = subprocess.run([*tool, PROGRAM], check=True, capture_output=True, text=True).stdout
    assert "ython" not in said, said


if __name__ == "__main__":
    sys.exit(_skip.run_tests(
        [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")],
        suite="test_native_kernels",
    ))
