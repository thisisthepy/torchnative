"""`UntypedStorage.from_file(shared=False)` maps the file instead of copying it (issue #579).

`torch.load(mmap=True)` and safetensors' default backend both open a checkpoint
through it. A copy has the right contents and costs the whole checkpoint in
memory until the load ends, so what is checked here is the memory the process is
charged with, besides the contents and that a write never reaches the file.
"""

import ctypes
import os
import subprocess
import sys
import tempfile

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")

import _skip

_REPO_ROOT = str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents
                      if (p / "AGENTS.md").is_file()))
_VENDOR_DIR = os.path.join(_REPO_ROOT, "torchnative", "python")
_MB = 1024 * 1024
_SIZE = 256 * _MB


def _charged():
    """Bytes of memory that are this process's own: not the pages of a file it has mapped."""
    if sys.platform == "darwin":
        class Usage(ctypes.Structure):
            # rusage_info_v0: a uuid, seven counters, ri_phys_footprint, two times.
            _fields_ = [("uuid", ctypes.c_uint8 * 16), ("counters", ctypes.c_uint64 * 7),
                        ("footprint", ctypes.c_uint64), ("times", ctypes.c_uint64 * 2)]
        usage = Usage()
        assert ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 0, ctypes.byref(usage)) == 0
        return usage.footprint
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) * 1024 for line in f if line.startswith("RssAnon"))


def _write(path):
    with open(path, "wb") as f:
        f.truncate(_SIZE)
        f.seek(100 * _MB)
        f.write(bytes(range(256)) * 4096)  # 1 MB


def _child_memory(path):
    import torch

    assert hasattr(torch._C, "_aten_implemented"), "wrong torch in this child"
    control = _charged()
    held = bytearray(os.urandom(_MB)) * 64
    assert _charged() - control > 48 * _MB, "the reading does not see 64 MB"
    del held

    before = _charged()
    storage = torch.UntypedStorage.from_file(path, False, _SIZE)
    part = storage[100 * _MB : 101 * _MB]
    values = torch.tensor([], dtype=torch.uint8).set_(part, 0, (_MB,), (1,))
    assert values.shape == (_MB,) and bytes(values[:256].tolist()) == bytes(range(256))
    assert sum(storage[at] for at in range(0, _SIZE, _MB)) == 0  # a page in each megabyte
    grown = _charged() - before
    assert grown < 32 * _MB, f"{grown / _MB:.0f} MB more for a file of {_SIZE // _MB} MB"


def _child_private(path):
    import torch

    n = 2 * _MB
    one, two = (torch.UntypedStorage.from_file(path, False, n) for _ in range(2))
    # The one way bytes get into a storage here; upstream's would be `copy_`.
    one._shim_fill(b"\x07" * n)
    assert one[0] == 7 and one[n - 1] == 7, "the write is not seen through its own storage"
    assert two[0] == 0 and two[n - 1] == 0, "the write is seen through another mapping"
    with open(path, "rb") as f:
        assert f.read(n) == bytes(n), "the write reached the file"
    assert one._get_filename() is None and len(one) == n


def _child_edges(path):
    import torch

    with open(path, "wb") as f:
        f.write(b"abc")
    from_file = torch.UntypedStorage.from_file
    assert len(from_file(path, False, 0)) == 0
    whole = from_file(path, False, 3)
    assert [whole[i] for i in range(3)] == list(b"abc") and len(from_file(path, False, 2)) == 2
    for name, size, words in ((path, 4, "size <3> is smaller than the required mapping size <4>"),
                              (path + ".none", 0, "unable to open file")):
        try:
            from_file(name, False, size)
        except RuntimeError as e:
            assert words in str(e), str(e)
        else:
            raise AssertionError(f"{name} of {size} bytes was accepted")


def _child_lent(path):
    import torch

    tensor = torch.zeros(_SIZE // 4)
    before = _charged()
    handles = [tensor.untyped_storage() for _ in range(4)]
    assert _charged() - before < 32 * _MB, "asking a tensor for its storage copied it"
    storage = tensor[5:].untyped_storage()
    assert len(storage) == _SIZE and storage._cdata == handles[0]._cdata
    tensor[3] = 1.0  # as upstream, the storage is the tensor's memory and not what it was
    assert [storage[i] for i in range(12, 16)] == [0, 0, 128, 63]
    try:
        storage[0] = 1
    except NotImplementedError as e:
        assert "snapshot" in str(e), str(e)
    else:
        raise AssertionError("a write into a tensor's storage was accepted")
    alone = torch.arange(6, dtype=torch.int16).reshape(2, 3).t().untyped_storage()
    junk = [torch.full((6,), 77, dtype=torch.int16) for _ in range(200)]  # would take freed memory
    assert [alone[i] for i in range(12)] == [0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0] and junk
    assert len(torch.zeros(0).untyped_storage()) == 0


def _run(child):
    if not os.path.isfile(os.path.join(_VENDOR_DIR, "torch", "__init__.py")):
        _skip.skip("torchnative/python is not vendored on this machine")
        return
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([_VENDOR_DIR, os.path.dirname(_skip.__file__)]))
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "checkpoint.bin")
        _write(path)
        done = subprocess.run([sys.executable, os.path.abspath(__file__), child, path],
                              env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-1500:]


def test_a_mapped_file_is_not_charged_to_the_process():
    if sys.platform not in ("darwin", "linux", "android"):
        _skip.skip(f"no reading of the process's own memory on {sys.platform}")
        return
    _run("memory")


def test_a_tensor_lends_its_storage_and_copies_nothing():
    if sys.platform not in ("darwin", "linux", "android"):
        _skip.skip(f"no reading of the process's own memory on {sys.platform}")
        return
    _run("lent")


def test_a_write_stays_in_its_own_mapping():
    _run("private")


def test_sizes_and_refusals():
    _run("edges")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        {"memory": _child_memory, "private": _child_private, "edges": _child_edges, "lent": _child_lent}[sys.argv[1]](sys.argv[2])
        raise SystemExit(0)
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    raise SystemExit(1 if _skip.run_tests(tests, suite="test_storagemap") else 0)
