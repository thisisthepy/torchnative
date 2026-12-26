"""`aten.index_put_`, `aten.index_put` and `aten._safe_softmax` have meta kernels (issue #21).

Why: a `torch.export` with **static** shapes of a module that writes into a
buffer runs the write on meta tensors. transformers' `StaticCache.update`
calls `Tensor.index_copy_`, upstream decomposes that to `aten.index_put_`,
and the fake tensor mode (`torch/_subclasses/fake_impls.py::index_put_impl`)
runs the kernel to learn the result. With a symbolic dimension it never did,
so the KV cache program of `.to(device.npu)` (exported with a symbolic
sequence length) worked, and a one-token static export, which the Qualcomm
back end needs because HTP takes static shapes only, stopped at
`torch._C shim has no meta kernel for aten.index_put_.default`.

Upstream's rule (`torch/_meta_registrations.py`, 2.13.0): `meta_index_put_`
returns `self`; `meta_index_put` returns `torch.empty_like(self)`. Neither
reads the indices or the values.

Nullification: removing the `"aten.index_put_.default"` arm of `meta_table`
(`torchnative/rust/torch_c/src/aten.rs`) turns the first and the third test
red; removing the `"aten.index_put.default"` arm turns the second red; removing
the `"aten._safe_softmax.default"` arm turns the `_safe_softmax` test red.
"""

import os
import pathlib
import sys

_TESTS_DIR = pathlib.Path(__file__).resolve().parents[1]
_SUPPORT_DIR = _TESTS_DIR / "_support"
if str(_SUPPORT_DIR) not in sys.path:
    sys.path.insert(0, str(_SUPPORT_DIR))

_VENDOR_DIR = str(_TESTS_DIR.parent / "torchnative" / "python")
if _VENDOR_DIR not in sys.path:
    sys.path.insert(0, _VENDOR_DIR)

import _skip  # noqa: E402

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")  # the shim has no libtorch_global_deps

import torch  # noqa: E402

assert hasattr(torch._C, "_aten_implemented"), f"upstream torch, not the shim: {torch.__file__}"


def test_index_put_in_place_on_a_meta_tensor_returns_the_receiver():
    x = torch.empty(2, 3, 5, 4, device="meta")
    where = torch.empty(2, dtype=torch.long, device="meta")
    values = torch.empty(2, 3, 2, 4, device="meta")
    out = torch.ops.aten.index_put_.default(x, [None, None, where], values)
    assert out is x, type(out)
    assert tuple(x.shape) == (2, 3, 5, 4) and x.dtype == torch.float32 and x.device.type == "meta"
    print("ok   meta_index_put: index_put_ on a meta tensor returns the receiver, shape and dtype unchanged")


def test_index_put_on_a_meta_tensor_returns_a_new_one_of_the_same_shape_and_dtype():
    for dtype in (torch.float32, torch.bfloat16, torch.int64):
        x = torch.empty(4, 6, dtype=dtype, device="meta")
        where = torch.empty(3, dtype=torch.long, device="meta")
        values = torch.empty(3, 6, dtype=dtype, device="meta")
        out = torch.ops.aten.index_put.default(x, [where], values)
        assert out is not x
        assert tuple(out.shape) == (4, 6) and out.dtype == dtype and out.device.type == "meta", (out.shape, out.dtype)
    print("ok   meta_index_put: index_put on a meta tensor returns a new meta tensor of the input's shape and dtype")


def test_safe_softmax_on_a_meta_tensor_keeps_the_shape_and_takes_the_dtype_argument():
    """The Qualcomm partitioner keeps `_safe_softmax` undecomposed, so exir runs it on fake
    tensors; without this kernel the lowering stopped at `no meta kernel for
    aten._safe_softmax.default` (Galaxy Z Flip4, 2026-12-13)."""
    x = torch.empty(2, 9, 4, 4, device="meta")
    out = torch.ops.aten._safe_softmax.default(x, -1)
    assert tuple(out.shape) == (2, 9, 4, 4) and out.dtype == torch.float32 and out.device.type == "meta"
    half = torch.ops.aten._safe_softmax.default(torch.empty(3, 5, dtype=torch.bfloat16, device="meta"), 1)
    assert half.dtype == torch.bfloat16 and tuple(half.shape) == (3, 5)
    cast = torch.ops.aten._safe_softmax.default(torch.empty(3, 5, dtype=torch.int64, device="meta"), 1, torch.float32)
    assert cast.dtype == torch.float32
    for bad in (lambda: torch.ops.aten._safe_softmax.default(x, 4),
                lambda: torch.ops.aten._safe_softmax.default(torch.empty(3, dtype=torch.int64, device="meta"), 0)):
        try:
            bad()
        except (IndexError, NotImplementedError, RuntimeError):
            continue
        raise AssertionError("a dimension out of range or an integer result was accepted")
    print("ok   meta_index_put: _safe_softmax on a meta tensor keeps the shape, takes dtype, refuses what the dense kernel refuses")


def test_a_static_export_of_a_module_that_index_copies_into_a_buffer_succeeds():
    class Cache(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("keys", torch.zeros(1, 2, 8, 4))

        def forward(self, states, position):
            self.keys.index_copy_(2, position, states)
            return self.keys.sum(dim=2)

    module = Cache().eval()
    states = torch.ones(1, 2, 1, 4)
    position = torch.tensor([3])
    with torch.no_grad():
        ep = torch.export.export(module, (states, position), strict=False)
    targets = [str(n.target) for n in ep.graph.nodes if n.op == "call_function"]
    assert any("index_put" in t or "index_copy" in t for t in targets), targets
    out = ep.module()(states, position)
    want = torch.zeros(1, 2, 4)
    want += 1.0
    assert torch.equal(out, want), out
    print(f"ok   meta_index_put: a static export of an index_copy_ into a buffer succeeds and runs ({targets})")


def test_the_decomposed_index_put_holds_its_indices_as_a_list():
    """Upstream's parser hands `Tensor?[] indices` on as a list whatever the caller wrote, and
    `_index_copy`'s decomposition writes a tuple. A back end's builder may test for the list
    (ExecuTorch's Qualcomm one does)."""

    class Cache(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("keys", torch.zeros(1, 2, 8, 4))

        def forward(self, states, position):
            self.keys.index_copy_(2, position, states)
            return self.keys.sum(dim=2)

    with torch.no_grad():
        ep = torch.export.export(Cache().eval(), (torch.ones(1, 2, 1, 4), torch.tensor([3])), strict=False)
    nodes = [n for n in ep.run_decompositions().graph.nodes
             if n.op == "call_function" and "index_put" in str(n.target)]
    assert nodes, "the decomposition no longer goes through index_put; this test needs another route"
    for node in nodes:
        assert isinstance(node.args[1], list), (str(node.target), type(node.args[1]).__name__)
    print(f"ok   meta_index_put: {len(nodes)} decomposed index_put node(s) hold a list of indices")


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failures = _skip.run_tests(tests, suite="test_meta_index_put")
    sys.exit(1 if failures else 0)
