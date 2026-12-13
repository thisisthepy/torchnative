"""`torch.compile` is answered by torchnative's engine (#505, SPEC S1.8).

Upstream's `torch.compile` drives Dynamo through CPython's frame-evaluation
hook (PEP 523), which an abi3 extension cannot set, and refuses outright on
Python 3.15. Until #505 the name died inside upstream's wrapper on
`torch._C._dynamo.eval_frame.set_skip_guard_eval_unsafe`, while
`torchnative.compile` next to it compiled the same function.

Now `torch.compile` is `torchnative.compile.torch_compile`:

* a module comes back as upstream's own `OptimizedModule` around it. The module
  itself is not touched, `_orig_mod` is it, and the state dict carries
  upstream's `_orig_mod.` prefix;
* a function comes back compiled, and `torch.compile(backend=...)` with no
  target is the decorator;
* the back end left unsaid is the engine's own, where upstream's is Inductor;
  `backend="inductor"` written out refuses by name (#274), as do the arguments
  that only mean something to Inductor or to the frame hook;
* `fullgraph=True` uses upstream's one-graph converter (`convert_frame_assert`,
  what `optimize_assert` uses), so a graph break raises upstream's `Unsupported`
  before the function body runs;
* `torch.__dict__["compile"]` is still upstream's function: the vendored
  `torch/__init__.py` is not edited, the name is answered by a property on the
  module's class (`bootstrap.py::_install_torch_compile`).

Nullification this file is meant to catch: removing `_install_torch_compile()`
from the bootstrap turns every test here red (upstream's function refuses);
making `_EngineContext.__call__` return its argument (no engine) turns
`test_a_compiled_module_reaches_the_back_end_and_leaves_the_module_alone`,
`test_a_function_and_the_decorator_form_compile` and
`test_the_default_back_end_is_the_engines_and_inductor_by_name_refuses` red,
because the back end is never called.
"""

import os
import pathlib
import sys

_TESTS_DIR = pathlib.Path(__file__).resolve().parents[1]
_SUPPORT_DIR = _TESTS_DIR / "_support"
if str(_SUPPORT_DIR) not in sys.path:
    sys.path.insert(0, str(_SUPPORT_DIR))

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_VENDOR_DIR = str(_REPO_ROOT / "torchnative" / "python")
if _VENDOR_DIR not in sys.path:
    sys.path.insert(0, _VENDOR_DIR)
os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")

import _skip  # noqa: E402


def _imports():
    if not os.path.isfile(os.path.join(_VENDOR_DIR, "torch", "__init__.py")):
        return None
    import torch

    assert hasattr(torch._C, "_aten_implemented"), "upstream torch, not the shim"
    return torch


def _model(torch):
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, x, scale=1.0):
            return torch.relu(self.proj(x)) * scale + 1

    torch.manual_seed(0)
    return Block().eval(), torch.randn(2, 8)


def _counting_backend(calls):
    def backend(gm, example_inputs):
        calls.append(len(example_inputs))
        return gm.forward

    return backend


def test_torch_compile_is_the_engines_and_upstreams_function_is_still_in_the_dict():
    torch = _imports()
    if torch is None:
        _skip.skip("   (skipped: no vendored torch tree)")
        return
    import types

    import torchnative.compile as C

    assert torch.compile is C.torch_compile, torch.compile
    assert torch.__dict__["compile"].__module__ == "torch", torch.__dict__["compile"]
    assert isinstance(torch, types.ModuleType)
    import torch.compiler

    model, _x = _model(torch)
    assert type(torch.compiler.compile(model)).__name__ == "OptimizedModule"
    print("ok   compile_torch: torch.compile is the engine's entry point; upstream's stays in the module dict")


def test_a_compiled_module_reaches_the_back_end_and_leaves_the_module_alone():
    torch = _imports()
    if torch is None:
        _skip.skip("   (skipped: no vendored torch tree)")
        return
    from torch._dynamo.eval_frame import OptimizedModule

    model, x = _model(torch)
    calls = []
    compiled = torch.compile(model, backend=_counting_backend(calls))
    assert isinstance(compiled, OptimizedModule), type(compiled)
    assert compiled._orig_mod is model
    assert "forward" not in model.__dict__, "the module itself was rewired"
    assert not hasattr(model, "torchnative_compile")
    with torch.no_grad():
        want = model(x)
        assert calls == [], "the back end ran before the compiled module was called"
        assert torch.equal(compiled(x), want)
        assert len(calls) == 1, calls
        assert torch.equal(compiled(x), want)
        assert len(calls) == 1, f"the second call with the same inputs compiled again: {calls}"
        assert torch.equal(compiled(x, scale=3.0), model(x, scale=3.0))
    assert sorted(compiled.state_dict()) == ["_orig_mod.proj.bias", "_orig_mod.proj.weight"]
    engine = compiled.dynamo_ctx.engine
    assert engine.stats["translate"] >= 1 and engine.stats["fail"] == 0, engine.stats
    print("ok   compile_torch: a module comes back as OptimizedModule, compiled once per guard set, itself untouched")


def test_a_function_and_the_decorator_form_compile():
    torch = _imports()
    if torch is None:
        _skip.skip("   (skipped: no vendored torch tree)")
        return
    calls = []
    backend = _counting_backend(calls)

    def plain(a, b):
        return (a * b).sum() + 1

    @torch.compile(backend=backend)
    def decorated(a, b):
        return (a - b).abs().sum()

    _model_, x = _model(torch)
    y = x + 2
    compiled = torch.compile(plain, backend=backend)
    assert torch.equal(compiled(x, y), plain(x, y))
    assert len(calls) == 1, calls
    assert torch.equal(decorated(x, y), (x - y).abs().sum())
    assert len(calls) == 2, calls
    print("ok   compile_torch: a function and the decorator form both go through the back end")


def test_the_default_back_end_is_the_engines_and_inductor_by_name_refuses():
    torch = _imports()
    if torch is None:
        _skip.skip("   (skipped: no vendored torch tree)")
        return
    from torch._dynamo.backends import registry

    model, x = _model(torch)
    with torch.no_grad():
        want = model(x)
        assert torch.equal(torch.compile(model)(x), want)
        assert torch.equal(torch.compile(model, backend="eager")(x), want)
        assert torch.equal(torch.compile(model, dynamic=False)(x), want)
        calls = []
        registry.set_default_backend(_counting_backend(calls))
        try:
            assert torch.equal(torch.compile(model)(x), want)
        finally:
            registry.set_default_backend(None)
        assert len(calls) == 1, "set_default_backend's choice was not the back end left unsaid"
    try:
        torch.compile(model, backend="inductor")
    except NotImplementedError as exc:
        assert "'inductor'" in str(exc) and "no Inductor" in str(exc), str(exc)
    else:
        raise AssertionError("backend='inductor' was accepted")
    try:
        torch.compile(model, backend="no-such-backend")(x)
    except Exception as exc:  # noqa: BLE001
        assert type(exc).__name__ == "InvalidBackend", type(exc)
    else:
        raise AssertionError("an unknown back end name was accepted")
    print("ok   compile_torch: the unsaid back end is the engine's (or set_default_backend's); 'inductor' refuses by name")


def test_arguments_the_engine_cannot_honour_refuse_by_name():
    torch = _imports()
    if torch is None:
        _skip.skip("   (skipped: no vendored torch tree)")
        return
    model, _x = _model(torch)
    for name, value in (
        ("mode", "reduce-overhead"),
        ("options", {"triton.cudagraphs": True}),
        ("name", "artefact"),
        ("recompile_limit", 4),
        ("isolate_recompiles", True),
        ("shapes_spec", object()),
    ):
        try:
            torch.compile(model, **{name: value})
        except NotImplementedError as exc:
            assert f"torch.compile: {name}=" in str(exc), str(exc)
        else:
            raise AssertionError(f"torch.compile accepted {name}={value!r}")
    try:
        torch.compile(model, mode="default", options={"a": 1})
    except RuntimeError as exc:
        assert "both can't be specified" in str(exc), str(exc)
    else:
        raise AssertionError("mode and options together were accepted")
    assert torch.compile(model, disable=True) is model
    assert type(torch.compile(model, mode="default")).__name__ == "OptimizedModule"
    print("ok   compile_torch: mode, options, name, recompile_limit, isolate_recompiles, shapes_spec refuse by name")


def test_fullgraph_raises_upstreams_unsupported_where_the_default_breaks_the_graph():
    torch = _imports()
    if torch is None:
        _skip.skip("   (skipped: no vendored torch tree)")
        return
    from torch._dynamo.exc import Unsupported

    ran = []

    def branches(x):
        ran.append(1)
        if x.sum() > 0:
            return x + 1
        return x - 1

    def smooth(x):
        return torch.relu(x) * 2 + 1

    x = torch.ones(3)
    calls = []
    backend = _counting_backend(calls)
    assert torch.equal(torch.compile(smooth, fullgraph=True, backend=backend)(x), smooth(x))
    assert len(calls) == 1, calls
    try:
        torch.compile(branches, fullgraph=True, backend=backend)(x)
    except Unsupported as exc:
        assert "Data-dependent branching" in str(exc), str(exc)
    else:
        raise AssertionError("fullgraph=True ran a function with a data-dependent branch")
    assert ran == [], "the function body ran although the trace refused"
    assert len(calls) == 1, f"a partial graph reached the back end under fullgraph: {calls}"
    # The same function without fullgraph: the graph breaks at the branch and resumes.
    assert torch.equal(torch.compile(branches, backend=backend)(x), x + 1)
    assert len(calls) >= 2, calls

    class Branching(torch.nn.Module):
        def forward(self, x):
            if x.sum() > 0:
                return x + 1
            return x - 1

    compiled = torch.compile(Branching(), fullgraph=True, backend=backend)
    assert compiled.dynamo_ctx.fullgraph is True
    try:
        compiled(x)
    except Unsupported:
        pass
    else:
        raise AssertionError("fullgraph=True ran a module with a data-dependent branch")
    print("ok   compile_torch: fullgraph=True raises upstream's Unsupported before the body runs; the default resumes")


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
                print(f"SKIP test_compile_torch: {name} -- {_skip._state['skipped'][name]}")
        _skip._state["current"] = None
    raise SystemExit(1 if failures else 0)
