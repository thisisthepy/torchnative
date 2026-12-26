"""Neighbouring `float32` steps of a replayed trace run as one kernel (`float_run.rs`, #629).

Every comparison is `torch.equal` with the same trace issued step by step, which is how
the recorded program itself ran.

Nullifications this file is meant to catch: a step that reads another step's result, a
result read after the run that is not handed out, a value written in place that something
else still reads, and a run that is not left when it meets operands it does not take.
"""

import os
import pathlib
import sys

_TESTS_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_TESTS_DIR / "_support"))
_VENDOR_DIR = str(_TESTS_DIR.parent / "torchnative" / "python")
if _VENDOR_DIR not in sys.path:
    sys.path.insert(0, _VENDOR_DIR)
os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")

import _skip  # noqa: E402

DIM, HIDDEN, SMALL = 64, 1536, 32


def _torch():
    if not os.path.isfile(os.path.join(_VENDOR_DIR, "torch", "__init__.py")):
        _skip.skip("vendored tree not built")
        return None
    import torch

    assert hasattr(torch._C, "_aten_implemented"), "upstream torch, not the shim"
    return torch


def _operands(torch, seed, rows=1):
    """The input, the layer's own input, three norms, the layer's scale, five weights, their scales."""
    torch.manual_seed(seed)
    shapes = [(HIDDEN, DIM), (HIDDEN, DIM), (DIM, HIDDEN), (SMALL, DIM), (DIM, SMALL)]
    return [torch.randn(1, rows, DIM), torch.randn(1, rows, SMALL), *(torch.rand(DIM) + 0.5 for _ in range(3)),
            torch.tensor([0.75]), *(torch._C._quantize(torch.randn(*s), "q4_0") for s in shapes),
            *(torch.rand(s[0], 1) * 0.1 for s in shapes), torch.tensor(0.03), torch.tensor(0.04)]


def _tail(torch, o, leak=None, reread=False):
    """What follows the attention in Gemma 4's layer, as transformers issues it."""
    x, own, n0, n1, n2, layer_scale = o[:6]
    q, scales, (into, out) = o[6:11], o[11:16], o[16:]

    def rms(h, weight):
        return h * torch.pow(h.pow(2).mean(-1, keepdim=True) + 1e-6, -0.5) * weight

    def linear(h, k):
        return torch._C._quantized_linear_srq(h, q[k], into, scales[k], out, None)

    gelu = lambda h: torch.nn.functional.gelu(h, approximate="tanh")
    m = rms(x, n0)
    gate = linear(m, 0)
    gated = gelu(gate) * linear(m, 1)
    y = x + rms(linear(gated, 2), n1)
    # The last is a weight without scales, as `per_layer_projection` can be.
    y = y + rms(torch._C._quantized_linear(gelu(linear(y, 3)) * own, q[4], None), n2)
    before = y
    y *= layer_scale
    results = [y]
    if leak:
        results.append({"gate": gate, "gated": gated}[leak])
    if reread:
        results.append(before + 1.0)
    return results


def _record(torch, o, **how):
    torch._C._capture_begin(o, in_place=True)
    outs = _tail(torch, o, **how)
    return torch._C._capture_end(list(outs)), outs


def _replayed(torch, trace, o):
    torch._C._capture_replay_counters(True)
    outs = trace.replay(o)
    return list(outs), torch._C._capture_replay_counters(True)


def _same(torch, have, want, what):
    assert len(have) == len(want), what
    for k, (h, w) in enumerate(zip(have, want)):
        assert torch.equal(h, w), f"{what}: result {k} differs"


def test_a_run_answers_as_its_steps():
    """One row, a few and enough for every loop to be split; the counters say what ran."""
    torch = _torch()
    if torch is None:
        return
    with torch.no_grad():
        for rows in (1, 3, 40):
            trace, _ = _record(torch, _operands(torch, 1, rows))
            assert trace.fusion()["float_runs"] == 1, trace.fusion()
            want = _tail(torch, _operands(torch, 2, rows))
            have, counters = _replayed(torch, trace, _operands(torch, 2, rows))
            _same(torch, have, want, f"{rows} rows")
            # The layer's own input is a part of a table with one for every layer.
            o = _operands(torch, 2, rows)
            o[1] = torch.stack((o[1], o[1]), dim=2)[:, :, 1]
            assert rows == 1 or not o[1].is_contiguous()
            have, counters = _replayed(torch, trace, o)
            _same(torch, have, want, f"{rows} rows, a strided input of the layer")
            assert counters["float_runs"] == 1 and counters["fused_fallbacks"] == 0, counters
            assert counters["dispatched"] == 0 and counters["fused_rms_norm"] == 3 and counters["quantized_linear"] == 1, counters


def test_what_is_read_after_a_run_is_handed_out():
    torch = _torch()
    if torch is None:
        return
    with torch.no_grad():
        for how in ({"leak": "gate"}, {"leak": "gated"}, {"reread": True}):
            trace, _ = _record(torch, _operands(torch, 1, 3), **how)
            assert trace.fusion()["float_runs"] >= 1, (how, trace.fusion())
            want = _tail(torch, _operands(torch, 2, 3), **how)
            have, counters = _replayed(torch, trace, _operands(torch, 2, 3))
            _same(torch, have, want, str(how))
            assert counters["float_runs"] >= 1, (how, counters)


def test_heads_and_their_rotation_join_a_run():
    """The split into heads, their norm, the rotary embedding and a pure call made twice, whose first
    result has to live as long as the second is read: the second heads are one run."""
    torch = _torch()
    if torch is None:
        return

    def heads(o, angles, apart=False):
        x, n0, weight = o[0], o[2], o[2][:16]
        rows = x.shape[1]
        out = []
        for scale in (1.0, 2.0):
            h = (x * n0).view(1, rows, 4, 16)
            h = h * torch.pow(h.pow(2).mean(-1, keepdim=True) + 1e-6, -0.5) * (o[3][:16] if apart else weight)
            cos, sin = angles[0].unsqueeze(2), angles[1].unsqueeze(2)
            h = h * cos + torch.cat((-h[..., 8:], h[..., :8]), dim=-1) * sin
            out.append(torch.softmax(h.transpose(1, 2), -1) * scale)
        return out

    def operands(seed, rows):
        return _operands(torch, seed, rows), [torch.rand(1, rows, 16), torch.rand(1, rows, 16)]

    with torch.no_grad():
        for rows, apart in ((1, False), (5, False), (5, True)):
            o, angles = operands(1, rows)
            torch._C._capture_begin(o + angles, in_place=True)
            trace = torch._C._capture_end(heads(o, angles, apart))
            report = trace.fusion()
            assert report["fused_rope"] == 2 and report["same"] >= 2, report
            # With another node between those of the norm, no run may start inside the norm.
            assert apart or report["float_runs"] == 1, report
            o, angles = operands(2, rows)
            have, counters = _replayed(torch, trace, o + angles)
            _same(torch, have, heads(o, angles, apart), f"{rows} rows, apart {apart}")
            assert counters["float_runs"] == report["float_runs"] and counters["fused_rope"] == 2, counters
            assert counters["same"] >= 2 and counters["fused_fallbacks"] == 0, counters


def test_operands_a_run_does_not_take_go_to_its_steps():
    """A strided input, and grad mode; then the same trace runs whole again."""
    torch = _torch()
    if torch is None:
        return
    with torch.no_grad():
        trace, _ = _record(torch, _operands(torch, 1, 3))
        o, eager = _operands(torch, 2, 3), _operands(torch, 2, 3)
        for operands in (o, eager):
            operands[0] = torch.stack((operands[0], operands[0]), dim=-1)[..., 0]
            assert not operands[0].is_contiguous()
        have, counters = _replayed(torch, trace, o)
        _same(torch, have, _tail(torch, eager), "a strided input")
        assert counters["float_runs"] == 0 and counters["fused_fallbacks"] >= 1, counters
    with torch.enable_grad():
        have, counters = _replayed(torch, trace, _operands(torch, 2, 3))
        assert counters["float_runs"] == 0, counters
    with torch.no_grad():
        want = _tail(torch, _operands(torch, 2, 3))
        _same(torch, have, want, "grad mode")
        have, counters = _replayed(torch, trace, _operands(torch, 2, 3))
        _same(torch, have, want, "again")
        assert counters["float_runs"] == 1, counters


def _main():
    tests = [
        test_a_run_answers_as_its_steps,
        test_what_is_read_after_a_run_is_handed_out,
        test_heads_and_their_rotation_join_a_run,
        test_operands_a_run_does_not_take_go_to_its_steps,
    ]
    return _skip.run_tests([(t.__name__, t) for t in tests], suite="test_float_run")


if __name__ == "__main__":
    sys.exit(_main())
