"""Operator results become `torch.Tensor` without the Python `Tensor.__new__` (issue #562).

`tensor.rs`'s `promote_now` allocates the registered class through `TensorBase`'s own `tp_new`. What
comes out must be what `Tensor(base)` gives: the class, a `__dict__`, weak references, garbage
collection, the storage and the dtype; and the Python constructor must still serve its own callers.
"""

import gc
import os
import pathlib
import sys
import weakref

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_VENDOR_DIR = _ROOT / "torchnative" / "python"
for _path in (_ROOT / "tests" / "_support", _VENDOR_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import _skip

# The vendored tree has no libtorch_global_deps to load (VENDOR.md wall 1).
os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")


def _torch():
    if not (_VENDOR_DIR / "torch" / "__init__.py").is_file():
        _skip.skip("vendored tree not built")
        return None
    import torch

    assert hasattr(torch._C, "_aten_implemented"), "upstream torch, not the shim"
    return torch


def test_operator_results_do_not_run_the_python_constructor():
    torch = _torch()
    if torch is None:
        return
    a, b = torch.ones(2, 3), torch.ones(2, 3)
    installed, calls = torch.Tensor.__dict__["__new__"], []
    inner = getattr(installed, "__func__", installed)

    def counted(cls, *args, **kwargs):
        calls.append(args)
        return inner(cls, *args, **kwargs)

    torch.Tensor.__new__ = counted
    try:
        got = [a + b, a.t(), a.view(6), torch._C._aten_dispatch("aten.mul.Tensor", a, b)]
        during = len(calls)
        torch.Tensor(a)
        assert len(calls) == during + 1, "the counter does not see the constructor"
    finally:
        torch.Tensor.__new__ = installed
    assert during == 0, during
    assert all(type(t) is torch.Tensor for t in got), [type(t) for t in got]
    assert got[0].tolist() == [[2.0] * 3] * 2


def test_a_result_is_an_ordinary_tensor_object():
    torch = _torch()
    if torch is None:
        return
    a = torch.arange(6)
    v = a.view(2, 3)
    assert type(v) is torch.Tensor and v.dtype == torch.int64
    v[0, 0] = 7
    assert a[0].item() == 7, "a view does not share its base's storage"
    v.note = {"x": 1}
    assert v.note == {"x": 1} and v.__dict__ == {"note": {"x": 1}}
    ref = weakref.ref(v)
    v.itself = v
    del v
    gc.collect()
    assert ref() is None, "a result in a cycle is not collected"


def test_subclasses_and_the_constructor_are_unchanged():
    torch = _torch()
    if torch is None:
        return
    p = torch.nn.Parameter(torch.ones(2))
    assert type(p) is torch.nn.Parameter and type(p + 1) is torch.Tensor
    with torch.no_grad():
        assert p.add_(1) is p
    assert type(torch.Tensor(p)) is torch.Tensor and tuple(torch.Tensor(2, 3).shape) == (2, 3)


def test_results_are_released():
    torch = _torch()
    if torch is None:
        return
    a = torch.ones(4)
    before = sys.getrefcount(torch.Tensor)
    for _ in range(2000):
        a + a
    gc.collect()
    assert abs(sys.getrefcount(torch.Tensor) - before) < 50, (before, sys.getrefcount(torch.Tensor))


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(list(globals().items())):
        if not name.startswith("test_") or not callable(fn):
            continue
        _skip._state["current"] = name
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            if name in _skip._state["skipped"]:
                print(f"SKIP test_native_rewrap: {name} -- {_skip._state['skipped'][name]}")
            else:
                print(f"ok   {name}")
        _skip._state["current"] = None
    raise SystemExit(1 if failures else 0)
