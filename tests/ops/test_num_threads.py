"""`torch.set_num_threads` (SPEC S1.18): it sets the size of every pool before the first computation, and says so
when it comes too late. Each case is a process of its own, because a pool starts once."""
import os
import subprocess
import sys

_VENDOR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "torchnative", "python")
# The gate's own process may find upstream's torch, which has a `set_num_threads` too.
_OURS = 'import os, torch\nassert hasattr(torch._C, "_aten_implemented"), "not torchnative: " + torch.__file__\n'


def _run(code, **env):
    clean = {k: v for k, v in os.environ.items() if k not in ("RAYON_NUM_THREADS", "CANDLE_NUM_THREADS")}
    clean.update(PYTHONPATH=os.path.realpath(_VENDOR_DIR), TORCH_USE_RTLD_GLOBAL="1")
    done = subprocess.run([sys.executable, "-c", _OURS + code], capture_output=True, text=True, env={**clean, **env})
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.split()


def test_the_number_reaches_every_pool():
    assert _run("torch.set_num_threads(3); print(torch.get_num_threads(), *torch._C._started_threads())") == ["3"] * 5


def test_it_wins_over_the_environment():
    out = _run("torch.set_num_threads(2); print(torch.get_num_threads(), *torch._C._started_threads())",
               RAYON_NUM_THREADS="4", CANDLE_NUM_THREADS="4")
    assert out == ["2"] * 5


def test_too_late_it_refuses_and_changes_nothing():
    out = _run("""
torch.set_num_threads(3)
torch.rand(8, 8) @ torch.rand(8, 8)
torch.set_num_threads(3)
try:
    torch.set_num_threads(2)
except RuntimeError as error:
    assert "before the first computation" in str(error), error
    print("refused", torch.get_num_threads(), os.environ["RAYON_NUM_THREADS"], os.environ["CANDLE_NUM_THREADS"])
""")
    assert out == ["refused", "3", "3", "3"]


def test_what_is_no_number_of_threads_is_refused():
    out = _run("""
for wrong, kind in ((0, RuntimeError), (-1, RuntimeError), (1.5, TypeError)):
    try:
        torch.set_num_threads(wrong)
    except kind:
        print("refused")
""")
    assert out == ["refused"] * 3


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
