"""`.to(device.npu)` picks the Qualcomm HTP delegate where it can run (issue #21).

`torchnative.export.et_qnn` says whether the Qualcomm back end can run in this
process and lowers with its partitioner; `et_device.ExecuTorchForward` asks it
when it compiles the KV cache program and falls back to XNNPACK, with the
reason in the report. The lowering itself needs a Snapdragon with the
Qualcomm libraries, so it is measured on a phone (issue #21's comments); what
is held here, on any host:

* off Android the refusal is a sentence naming what is missing, computed from
  the build, and it never raises;
* the choice: no refusal means the Qualcomm lowering is tried; a refusal, or a
  lowering that raises, means the XNNPACK program with the reason recorded and
  (for a failure) a warning; `TORCHNATIVE_NPU_DELEGATE` forces either side and
  refuses any other value;
* a program with static shapes is run one token a call, in order, and returns
  the logits of every token or of the last `logits_to_keep`, and a symbolic
  one is still one call.

Nullifications: making `_run_cache` always take the single-call branch turns
`test_a_one_token_program_is_called_once_per_token_in_order` red; dropping the
`except` of `_lower_cache_for_this_device` turns
`test_a_failed_qualcomm_lowering_falls_back_to_xnnpack_with_the_reason` red;
returning None from `et_qnn._refusal` on this host turns the first test red.
"""

import os
import pathlib
import sys
import warnings

_TESTS_DIR = pathlib.Path(__file__).resolve().parents[2]
_SUPPORT_DIR = _TESTS_DIR / "_support"
if str(_SUPPORT_DIR) not in sys.path:
    sys.path.insert(0, str(_SUPPORT_DIR))

_VENDOR_DIR = str(_TESTS_DIR.parent / "torchnative" / "python")
if _VENDOR_DIR not in sys.path:
    sys.path.insert(0, _VENDOR_DIR)

import _skip  # noqa: E402

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")  # the shim has no libtorch_global_deps

import torch  # noqa: E402

from torchnative.export import et_device, et_qnn  # noqa: E402


class _Method:
    def __init__(self):
        self.calls = []

    def execute(self, inputs):
        ids, pos = inputs
        self.calls.append((ids.tolist(), pos.tolist()))
        # One row of "logits" per token: the token id and its position.
        return [torch.stack([ids[0].to(torch.float32), pos.to(torch.float32)], dim=-1).unsqueeze(0)]


def _forward(step_tokens):
    fwd = et_device.ExecuTorchForward.__new__(et_device.ExecuTorchForward)
    fwd._cache = et_device._CacheProgram(_Method(), {"step_tokens": step_tokens})
    return fwd


def _on_a_qualcomm_phone():
    return "QnnBackend" in list(getattr(torch._C, "_et_registered_backends", lambda: [])())


def test_the_refusal_names_what_is_missing_and_does_not_raise():
    if _on_a_qualcomm_phone():
        _skip.skip("   (skipped: this build has the Qualcomm back end)")
        return
    et_qnn._STATE.clear()
    why = et_qnn.refusal()
    assert isinstance(why, str) and "QnnBackend" in why and "executorch-qnn" in why, why
    assert et_qnn.refusal() is why, "the refusal is computed once"
    print(f"ok   et_qnn: off a Qualcomm build the refusal is a sentence: {why[:70]}...")


def test_a_one_token_program_is_called_once_per_token_in_order():
    fwd = _forward(1)
    ids = torch.tensor([[11, 12, 13, 14]])
    pos = torch.arange(5, 9)
    out = fwd._run_cache(ids, pos)
    assert fwd._cache.method.calls == [([[11]], [5]), ([[12]], [6]), ([[13]], [7]), ([[14]], [8])]
    assert out.tolist() == [[[11.0, 5.0], [12.0, 6.0], [13.0, 7.0], [14.0, 8.0]]], out.tolist()
    fwd = _forward(1)
    last = fwd._run_cache(ids, pos, keep=1)
    assert len(fwd._cache.method.calls) == 4, "every token still goes through the cache"
    assert last.tolist() == [[[14.0, 8.0]]], last.tolist()
    two = _forward(1)._run_cache(ids, pos, keep=2)
    assert two.tolist() == [[[13.0, 7.0], [14.0, 8.0]]], two.tolist()
    one = _forward(1)._run_cache(ids[:, :1], pos[:1])
    assert one.tolist() == [[[11.0, 5.0]]], one.tolist()
    print("ok   et_qnn: a static program runs one token a call, in order, and keeps the logits asked for")


def test_a_symbolic_program_is_still_one_call():
    fwd = _forward(None)
    ids = torch.tensor([[11, 12, 13]])
    fwd._run_cache(ids, torch.arange(3))
    assert fwd._cache.method.calls == [([[11, 12, 13]], [0, 1, 2])], fwd._cache.method.calls
    print("ok   et_qnn: a program with a symbolic length takes the whole input in one call")


def _choose(refusal, lower, env=None):
    """Run `_lower_cache_for_this_device` with `et_qnn.refusal` and `_lower_cache` replaced."""
    fwd = et_device.ExecuTorchForward.__new__(et_device.ExecuTorchForward)
    fwd._model, fwd._forward, fwd.report = object(), None, {}
    keep = (et_qnn.refusal, et_device._lower_cache, os.environ.get("TORCHNATIVE_NPU_DELEGATE"))
    et_qnn.refusal = lambda: refusal
    et_device._lower_cache = lower
    if env is None:
        os.environ.pop("TORCHNATIVE_NPU_DELEGATE", None)
    else:
        os.environ["TORCHNATIVE_NPU_DELEGATE"] = env
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            program = fwd._lower_cache_for_this_device(64)
        return program, fwd.report, [str(w.message) for w in caught]
    finally:
        et_qnn.refusal, et_device._lower_cache = keep[0], keep[1]
        if keep[2] is None:
            os.environ.pop("TORCHNATIVE_NPU_DELEGATE", None)
        else:
            os.environ["TORCHNATIVE_NPU_DELEGATE"] = keep[2]


def test_the_qualcomm_lowering_is_used_where_the_back_end_can_run():
    seen = []

    def lower(model, forward, n, qnn=False):
        seen.append(qnn)
        return "program"

    program, report, caught = _choose(None, lower)
    assert program == "program" and seen == [True], seen
    assert report == {"npu_delegate": "QnnBackend", "qnn_refusal": None}, report
    assert caught == [], caught
    seen.clear()
    program, report, caught = _choose("libQnnHtp.so does not load", lower)
    assert seen == [False] and report == {"npu_delegate": "XnnpackBackend",
                                          "qnn_refusal": "libQnnHtp.so does not load"}, (seen, report)
    assert caught == [], "an unavailable back end is the report's business, not a warning per compile"
    print("ok   et_qnn: no refusal lowers for QnnBackend; a refusal lowers for XnnpackBackend and is recorded")


def test_a_failed_qualcomm_lowering_falls_back_to_xnnpack_with_the_reason():
    seen = []

    def lower(model, forward, n, qnn=False):
        seen.append(qnn)
        if qnn:
            raise RuntimeError("no builder for aten.foo")
        return "fallback"

    program, report, caught = _choose(None, lower)
    assert program == "fallback" and seen == [True, False], seen
    assert report["npu_delegate"] == "XnnpackBackend" and "no builder for aten.foo" in report["qnn_refusal"], report
    assert len(caught) == 1 and "QnnBackend lowering failed" in caught[0] and "aten.foo" in caught[0], caught
    print("ok   et_qnn: a Qualcomm lowering that raises gives the XNNPACK program, a warning and the reason")


def test_the_environment_variable_forces_either_side_and_refuses_anything_else():
    seen = []

    def lower(model, forward, n, qnn=False):
        seen.append(qnn)
        if qnn:
            raise RuntimeError("no builder for aten.foo")
        return "program"

    program, report, _ = _choose(None, lower, env="xnnpack")
    assert seen == [False] and report["qnn_refusal"] == "TORCHNATIVE_NPU_DELEGATE=xnnpack", (seen, report)
    for refusal, words in ((None, "aten.foo"), ("libQnnHtp.so does not load", "libQnnHtp.so")):
        try:
            _choose(refusal, lower, env="qnn")
        except (RuntimeError, et_device.ExecuTorchUnsupported) as exc:
            assert words in str(exc), str(exc)
        else:
            raise AssertionError("TORCHNATIVE_NPU_DELEGATE=qnn fell back silently")
    try:
        _choose(None, lower, env="vulkan")
    except et_device.ExecuTorchUnsupported as exc:
        assert "'vulkan'" in str(exc) and "'qnn', 'xnnpack'" in str(exc), str(exc)
    else:
        raise AssertionError("an unknown TORCHNATIVE_NPU_DELEGATE was accepted")
    print("ok   et_qnn: TORCHNATIVE_NPU_DELEGATE=xnnpack skips, =qnn makes a refusal an error, others are refused")


def test_held_buffers_are_read_from_the_qualcomm_delegates_with_whether_they_start_as_zeros():
    """The Qualcomm partitioner moves mutated buffers into its delegate, which owns their memory
    at run time; that memory can only start as zeros, so a buffer that does not is named."""
    from types import SimpleNamespace as NS

    def module(backend, mutated, constants, state=None):
        inner = NS(constants=constants, state_dict=state or {},
                   graph_signature=NS(buffers_to_mutate=mutated))
        return NS(backend_id=backend, original_module=inner)

    graph_module = NS(
        lowered_module_0=module(et_qnn.DELEGATE, {"out0": "keys", "out1": "length"},
                                {"keys": torch.zeros(1, 2, 4, 4)}, {"length": torch.tensor([3])}),
        lowered_module_1=module("XnnpackBackend", {"out0": "other"}, {"other": torch.ones(2)}),
        lowered_module_2=module(et_qnn.DELEGATE, {"out0": "gone"}, {}),
    )
    nodes = [NS(op="get_attr", name=f"lowered_module_{i}", target=f"lowered_module_{i}") for i in range(3)]
    nodes.append(NS(op="call_function", name="lowered_module_like", target=None))
    held = et_qnn.held_buffers(NS(graph=NS(nodes=nodes), graph_module=graph_module))
    assert held == {"keys": True, "length": False, "gone": False}, held
    print("ok   et_qnn: held_buffers names the Qualcomm delegates' mutated buffers; zeros True, "
          "a non-zero start and a missing value False, another back end's not listed")


def test_the_half_range_rmsnorm_equals_the_plain_one_and_survives_float16():
    """The Qualcomm HTP computes a float32 graph in float16, where the plain form's h * h is
    infinite past |h| = 256; a decoder's hidden state reaches 19279 (SmolLM2-135M). The form
    traced for that back end must be the same function in float32, and must still be right
    when every operation is done in float16."""
    from types import SimpleNamespace as NS

    torch.manual_seed(0)
    width, eps = 64, 1e-5
    mod = NS(weight=torch.rand(width) + 0.5)
    forward = et_device._delegable_rmsnorm_forward(mod, eps)
    ordinary = torch.randn(1, 3, width)
    massive = torch.randn(1, 3, width)
    massive[0, 0, 5] = 19279.0
    massive[0, 1, 7] = -40000.0
    tiny = torch.randn(1, 3, width) * 1e-6
    for name, h in (("ordinary", ordinary), ("massive", massive), ("tiny", tiny)):
        plain = forward(h)
        et_device._HALF_RANGE[0] = True
        try:
            ranged = forward(h)
        finally:
            et_device._HALF_RANGE[0] = False
        assert torch.allclose(ranged, plain, rtol=2e-5, atol=1e-6), (name, float((ranged - plain).abs().max()))

    # Every operation in float16, as the HTP does: the half-range form written out.
    def in_half(h, ranged):
        h = h.to(torch.float16)
        w = mod.weight.to(torch.float16)
        if ranged:
            peak = h.abs().amax(dim=-1, keepdim=True).clamp_min(et_device._HALF_PEAK_FLOOR)
            y = h / peak
            var = (y * y).mean(-1, keepdim=True)
            e = torch.tensor(eps ** 0.5, dtype=torch.float16) / peak
            return (w * (h * (torch.rsqrt(var + e * e) / peak))).float()
        var = (h * h).mean(-1, keepdim=True)
        return (w * (h * torch.rsqrt(var + torch.tensor(eps, dtype=torch.float16)))).float()

    want = forward(massive)
    lost = in_half(massive, ranged=False)
    kept = in_half(massive, ranged=True)
    assert float((lost[0, 0] - want[0, 0]).abs().max()) > 1.0, "the plain form no longer overflows; this test's premise is gone"
    assert torch.isfinite(kept).all()
    assert torch.allclose(kept, want, rtol=5e-3, atol=5e-3), float((kept - want).abs().max())
    print("ok   et_qnn: the half-range RMSNorm equals the plain one in float32 (ordinary, massive, tiny) "
          "and stays within 5e-3 in float16 where the plain one is lost")


def test_cartesian_prod_is_itertools_product_as_the_index_put_builder_needs():
    """ExecuTorch's Qualcomm builder for index_put enumerates the axes an index leaves whole with
    torch.cartesian_prod; the shim had no such function (found on the phone, 2026-12-13)."""
    import itertools

    a, b, c = torch.arange(2), torch.arange(3), torch.tensor([7, 9])
    got = torch.cartesian_prod(a, b, c)
    assert got.dtype == torch.int64 and tuple(got.shape) == (12, 3), (got.dtype, tuple(got.shape))
    assert got.tolist() == [list(p) for p in itertools.product(a.tolist(), b.tolist(), c.tolist())]
    one = torch.cartesian_prod(b)
    assert one.tolist() == [0, 1, 2], one.tolist()
    try:
        torch.cartesian_prod(torch.zeros(2, 2), b)
    except RuntimeError as exc:
        assert "Expect a 1D vector, but got shape [2, 2]" in str(exc), str(exc)
    else:
        raise AssertionError("a 2-D tensor was accepted")
    print("ok   et_qnn: torch.cartesian_prod equals itertools.product, returns one tensor as it is, refuses 2-D")


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failures = _skip.run_tests(tests, suite="test_et_qnn")
    sys.exit(1 if failures else 0)
