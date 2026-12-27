"""`backend="replay"`: the captured graph replayed from Rust, in-place writes included (#505).

`torchnative.compile(model, backend="replay")` runs a captured graph once with the
shim's recorder open and replays that record on every later call
(`CaptureTrace.replay`): the same operators, in the same order, through the same
door, with no Python between them. A decode step writes its key/value cache in
place, so the recorder gains a mode that records in-place operators instead of
refusing them: `torch._C._capture_begin(inputs, in_place=True)`. Such a trace is
an ordered script: it refuses `backward`, and it reads its constants live.

Nullifications this file is meant to catch:

* replaying an in-place trace on copies of its inputs, or dropping the in-place
  node, turns `test_an_in_place_trace_writes_where_the_program_wrote` red;
* accepting in-place operators without `in_place=True` turns
  `test_without_the_mode_an_in_place_operator_is_still_refused` red;
* a back end that never replays (always `gm.forward`) turns
  `test_the_replay_back_end_replays_and_agrees_with_eager` red on its counters;
* swallowing the recorder's refusal, or replaying a refused graph, turns
  `test_a_graph_the_recorder_refuses_runs_eagerly_and_says_why` red.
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
    import torchnative.compile as C

    return torch, C


def _step(torch, cache, x, pos, w):
    """A decode-shaped region: read the cache, write one slot in place, read it again."""
    before = cache.sum()
    view = cache[:, 1:3]
    cache.index_copy_(1, pos, x)
    cache.add_(1.0)
    return torch.mm(view.reshape(2, -1), w) + before


def test_an_in_place_trace_writes_where_the_program_wrote():
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(0)
    w = torch.randn(8, 3)
    x, pos = torch.randn(2, 1, 4), torch.tensor([2])
    cache = torch.zeros(2, 4, 4)
    with torch.no_grad():
        torch._C._capture_begin([cache, x, pos], in_place=True)
        out = _step(torch, cache, x, pos, w)
        trace = torch._C._capture_end([out])
        assert trace.in_place is True
        # The same program on fresh tensors, eagerly and replayed.
        x2, pos2 = torch.randn(2, 1, 4), torch.tensor([2])
        eager_cache, replay_cache = torch.ones(2, 4, 4), torch.ones(2, 4, 4)
        want = _step(torch, eager_cache, x2, pos2, w)
        (have,) = trace.replay([replay_cache, x2, pos2])
    assert torch.equal(have, want), (have, want)
    assert torch.equal(replay_cache, eager_cache), "the replay did not write into the cache it was given"
    assert not torch.equal(replay_cache, torch.ones(2, 4, 4))
    print("ok   compile_replay: an in-place trace writes into the tensors it is given, and a view taken before the write sees it")


def test_a_record_made_from_its_own_data_replays_the_same():
    """Issue #639: `_capture_restore` reads `CaptureTrace.graph()` back. Results, writes, fused
    kernels and `agrees` must not tell the two apart; data that does not hold is a `ValueError`."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(0)
    w = torch.randn(8, 3)
    x, pos, cache = torch.randn(2, 1, 4), torch.tensor([2]), torch.zeros(2, 4, 4)
    with torch.no_grad():
        torch._C._capture_begin([cache, x, pos], in_place=True)
        out = _step(torch, cache, x, pos, w)
        first, second = torch.split(out, 1)
        out = torch.cat([first, second], dim=0).to(torch.float64)
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + 1e-6)
        trace = torch._C._capture_end([out, cache])
    restore = torch._C._capture_restore
    again = restore(trace.graph(), trace.constant_values, in_place=trace.in_place)
    assert again.in_place and trace.agrees(again) is None, trace.agrees(again)
    assert again.graph() == trace.graph() and again.fusion() == trace.fusion()
    x2, pos2 = torch.randn(2, 1, 4), torch.tensor([1])
    caches = torch.ones(2, 4, 4), torch.ones(2, 4, 4)
    with torch.no_grad():
        (want, _), (have, kept) = trace.replay([caches[0], x2, pos2]), again.replay([caches[1], x2, pos2])
    assert torch.equal(have, want) and torch.equal(*caches) and kept is caches[1]
    assert not torch.equal(caches[1], torch.ones(2, 4, 4))

    value = torch._C._capture_value
    n = len(trace)

    def broken(change, constants=None):
        graph = trace.graph()
        change(graph)
        try:
            restore(graph, trace.constant_values if constants is None else constants, in_place=True)
        except ValueError as e:
            return str(e)
        raise AssertionError("a record that does not hold was taken")

    nested = []
    for _ in range(9):
        nested = [nested]
    for change, says in (
        (lambda g: g.pop("nodes"), "nodes"),
        (lambda g: g["nodes"][0].update(op="aten.no_such.op"), "no operator"),
        (lambda g: g["nodes"][0].update(args=[value("node", 0)]), "names no value"),  # its own result
        (lambda g: g["nodes"][0].update(args=[value("node", 1)]), "names no value"),  # a later one
        (lambda g: g["nodes"][0].update(args=[value("input", 3)]), "names no value"),
        (lambda g: g["nodes"][0].update(args=[value("const", 0, 1)]), "names no value"),
        (lambda g: g["nodes"][0].update(args=[nested]), "too deeply"),
        (lambda g: g["nodes"][0].update(args=[w]), "is a tensor"),
        (lambda g: g["nodes"][0].update(outputs=[]), "returns one value"),
        (lambda g: g["nodes"][0].update(sequence="yes"), "sequence"),
        (lambda g: g.update(outputs=[value("node", n)]), "names no value"),
        (lambda g: g.update(outputs=[3]), "no value"),
        (lambda g: g["placeholders"][0].update(shape=[2, -4]), "shape"),
        (lambda g: g["placeholders"][0].update(shape=[2**40, 2**40]), "no tensor has the shape"),
        (lambda g: g["placeholders"][0].update(dtype="torch.float99"), "no dtype"),
        (lambda g: g["constants"][0].update(shape=[3, 8]), "another shape"),
    ):
        assert says in broken(change), (says, broken(change))
    assert "constants for a record" in broken(lambda g: None, [])
    assert "not a tensor" in broken(lambda g: None, [1.0] * len(trace.constants))
    print("ok   compile_replay: a record read back from its data is the same record, and data that does not hold is refused")


def test_a_replay_hands_back_tensors_and_leaves_promotion_as_it_found_it():
    """Issue #505: while a replay issues its nodes their results stay `TensorBase` (no
    `Tensor.__new__` per result); what it hands back must be `torch.Tensor` all the same,
    whether an output is a node's result, an input or an in-place receiver, and an operator
    called after the replay, or after a replay that raised, must return `torch.Tensor` again."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(0)
    w = torch.randn(4, 4)
    with torch.no_grad():
        x, cache = torch.randn(2, 4), torch.zeros(2, 4)
        torch._C._capture_begin([x, cache], in_place=True)
        mid = torch.mm(x, w)
        cache.add_(mid)
        out = torch.nn.functional.silu(mid) * 2.0
        trace = torch._C._capture_end([out, mid, x, cache])
        x2, cache2 = torch.randn(2, 4), torch.zeros(2, 4)
        got_out, got_mid, got_x, got_cache = trace.replay([x2, cache2])
        for name, value in (("node result", got_out), ("intermediate", got_mid),
                            ("input", got_x), ("in-place receiver", got_cache)):
            assert type(value) is torch.Tensor, (name, type(value))
        assert got_x is x2 and got_cache is cache2
        assert torch.equal(got_mid, torch.mm(x2, w))
        assert torch.equal(got_out, torch.nn.functional.silu(torch.mm(x2, w)) * 2.0)
        assert torch.equal(cache2, torch.mm(x2, w))
        assert type(got_mid + 1) is torch.Tensor, "an operator after the replay returned a bare TensorBase"
        try:
            trace.replay([torch.randn(3, 4), torch.zeros(3, 4)])  # the guard refuses the shape
        except RuntimeError:
            pass
        else:
            raise AssertionError("a replay with another shape was accepted")
        try:
            trace.replay([x2, torch.zeros(2, 5)])
        except RuntimeError:
            pass
        assert type(torch.mm(x2, w)) is torch.Tensor, "promotion stayed deferred after a replay that raised"
    print("ok   compile_replay: a replay returns torch.Tensor for a node result, an intermediate, an input and "
          "an in-place receiver, and promotion is back after it, raised or not")


def test_the_replay_profile_names_the_operators_and_is_off_unless_asked():
    """`torch._C._capture_replay_profile` (#505): where a replay's time goes, by operator."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    w = torch.randn(4, 4)
    with torch.no_grad():
        x = torch.randn(2, 4)
        torch._C._capture_begin([x])
        out = torch.nn.functional.silu(torch.mm(x, w)) + torch.mm(x, w)
        trace = torch._C._capture_end([out])
        torch._C._capture_replay_profile(False)
        trace.replay([x])
        assert torch._C._capture_replay_profile() == {}, "the profile recorded while off"
        try:
            torch._C._capture_replay_profile(True)
            trace.replay([x])
            trace.replay([x])
            table = torch._C._capture_replay_profile()
        finally:
            torch._C._capture_replay_profile(False)
        assert table["aten.mm.default"][0] == 4 and table["aten.silu.default"][0] == 2, table
        assert all(calls > 0 and nanoseconds > 0 for calls, nanoseconds in table.values()), table
        assert torch._C._capture_replay_profile() == {}, "a reading did not empty the table"
    print(f"ok   compile_replay: the replay profile counts each operator's calls and time ({len(table)} kinds), and is empty while off")


def test_a_replay_lets_a_result_go_after_its_last_reader():
    """Issue #505. A replay used to hold every node's result until it returned, so a long
    call (a 512-token prefill: 2109 results) wrote each one into memory it had not touched.
    A chain of 50 adds now holds two at a time, a result read again at the end is still
    there when it is read, and `backward` (which reads them all) still keeps them."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(0)
    with torch.no_grad():
        x = torch.randn(4, 4)
        torch._C._capture_begin([x])
        early = x * 3.0
        y = early
        for _ in range(50):
            y = y + 1.0
        out = y - early                       # `early` is read again 51 nodes later
        trace = torch._C._capture_end([out])
        (got,) = trace.replay([x])
        assert torch.equal(got, out), "the replay's value changed"
        peak = torch._C._capture_replay_held_peak()
        assert len(trace) == 52 and peak <= 3, (len(trace), peak)
        x2 = torch.randn(4, 4)
        (again,) = trace.replay([x2])
        y2 = x2 * 3.0
        want = y2
        for _ in range(50):
            want = want + 1.0
        assert torch.equal(again, want - y2), "a second replay on new input disagrees with eager"
    a = torch.randn(3, 3, requires_grad=True)
    torch._C._capture_begin([a])
    loss = ((a * 2.0) + 1.0).sum()
    trace = torch._C._capture_end([loss])
    grads = trace.backward([a])
    assert grads, "backward over a trace returned nothing"
    print(f"ok   compile_replay: a replay of 52 nodes holds {peak} results at most; backward still reads all")


def _rms(torch, x, w, eps=1e-5, weight_first=True):
    """RMSNorm as transformers writes it for a float32 hidden state."""
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return w * y if weight_first else y * w


def test_a_recorded_rmsnorm_replays_as_one_kernel_bit_equal_to_the_six_operators():
    """Issue #536. `pow, mean, add, rsqrt, mul, mul` over a float32 host tensor are matched in the
    recorded graph and replayed as one kernel; the answer is bit-equal (`torch.equal`, not a
    tolerance) to the eager six, for either operand order of the last product, and the counters say
    which road ran. Turning the fuser off (never matching) turns the counter assertions red; a kernel
    that rounds differently turns `torch.equal` red."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(0)
    with torch.no_grad():
        for weight_first, n, rows, mag in ((True, 576, 3, 7.0), (False, 576, 3, 7.0), (True, 1, 5, 1.0),
                                           (False, 7, 4, 1e-3), (True, 2049, 2, 1e3), (False, 64, 33, 1.0)):
            x, w = torch.randn(1, rows, n), torch.randn(n)
            torch._C._capture_begin([x, w])
            out = _rms(torch, x, w, 1e-5, weight_first)
            trace = torch._C._capture_end([out])
            report = trace.fusion()
            assert report["fused_rms_norm"] == 1 and report["folded_into_fused"] == 5, report
            assert report["issued"] == len(trace) - 5 and report["refusals"] == [], report
            x2, w2 = torch.randn(1, rows, n) * mag, torch.randn(n)
            torch._C._capture_replay_counters(True)
            (have,) = trace.replay([x2, w2])
            counters = torch._C._capture_replay_counters(True)
            assert counters["fused_rms_norm"] == 1 and counters["fused_fallbacks"] == 0, counters
            assert counters["dispatched"] == 0, counters   # nothing else was recorded
            assert torch.equal(have, _rms(torch, x2, w2, 1e-5, weight_first)), ("the fused kernel is not bit-equal", n, rows)
    print("ok   compile_replay: a recorded RMSNorm replays as one kernel, bit-equal to the six operators, "
          "for both operand orders, rows of 1 to 2049 and 2 to 33 of them")


def test_gemmas_rmsnorm_replays_as_one_kernel_with_the_bits_of_its_pow():
    """Issue #613. Gemma takes the inverse root as `pow(m, -0.5)`, whose last bit is not `rsqrt`'s."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(0)

    def norm(x, w, power=-0.5):
        return x * torch.pow(x.pow(2).mean(-1, keepdim=True) + 1e-6, power) * w

    with torch.no_grad():
        for n, rows, mag in ((2560, 1, 7.0), (256, 40, 1e-3), (7, 300, 1e3), (2560, 128, 1.0)):
            x, w = torch.randn(1, rows, n), torch.randn(n)
            torch._C._capture_begin([x, w])
            out = norm(x, w)
            trace = torch._C._capture_end([out])
            assert trace.fusion()["fused_rms_norm"] == 1, trace.fusion()
            x2, w2 = torch.randn(1, rows, n) * mag, torch.randn(n)
            torch._C._capture_replay_counters(True)
            (have,) = trace.replay([x2, w2])
            counters = torch._C._capture_replay_counters(True)
            assert counters["fused_rms_norm"] == 1 and counters["dispatched"] == 0, counters
            assert torch.equal(have, norm(x2, w2)), (n, rows)
        x, w = torch.randn(2, 64), torch.randn(64)
        torch._C._capture_begin([x, w])
        out = norm(x, w, -0.25)
        trace = torch._C._capture_end([out])
        assert trace.fusion()["fused_rms_norm"] == 0, trace.fusion()
        assert torch.equal(trace.replay([x, w])[0], out)


def test_gelu_and_tanh_split_over_the_pool_keep_their_bits():
    """Issue #613. Off Apple `tanh` is a call of the C library for each element."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    gelu = lambda x: torch.nn.functional.gelu(x, approximate="tanh")
    for f in (gelu, torch.tanh):
        for n in (65536, 70001, 262144):
            x = torch.randn(n) * 3
            before = torch._C._row_threads_counters()
            whole = f(x)
            after = torch._C._row_threads_counters()
            if before["enabled"] and before["threads"] > 1:
                assert after["split_calls"] == before["split_calls"] + 1, (n, before, after)
            # Parts of 4,096 are below the size that is split.
            assert torch.equal(whole, torch.cat([f(part) for part in x.split(4096)])), n
            assert torch.equal(f(x.reshape(1, -1, 1)).flatten(), whole)


def test_an_rmsnorm_the_fuser_does_not_take_is_named_and_still_replays_unfused():
    """Issue #536: the unfused replay is the fallback and every refusal is named."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(1)
    with torch.no_grad():
        # An intermediate the program also returns: folding it away would lose it.
        x, w = torch.randn(2, 64), torch.randn(64)
        torch._C._capture_begin([x, w])
        mean = x.pow(2).mean(-1, keepdim=True)
        out = w * (x * torch.rsqrt(mean + 1e-6))
        trace = torch._C._capture_end([out, mean])
        report = trace.fusion()
        assert report["fused_rms_norm"] == 0 and len(report["refusals"]) == 1, report
        assert "node" in report["refusals"][0] and "returns" in report["refusals"][0], report["refusals"]
        x2 = torch.randn(2, 64)
        have, have_mean = trace.replay([x2, w])
        assert torch.equal(have_mean, x2.pow(2).mean(-1, keepdim=True)) and torch.equal(have, _rms(torch, x2, w, 1e-6))
        # float64: matched by shape, refused by dtype, by name.
        x, w = torch.randn(2, 64, dtype=torch.float64), torch.randn(64, dtype=torch.float64)
        torch._C._capture_begin([x, w])
        out = _rms(torch, x, w)
        trace = torch._C._capture_end([out])
        report = trace.fusion()
        assert report["fused_rms_norm"] == 0 and "float64" in report["refusals"][0], report
        x2 = torch.randn(2, 64, dtype=torch.float64)
        (have,) = trace.replay([x2, w])
        assert torch.equal(have, _rms(torch, x2, w)), "the unfused fallback changed the answer"
        # float16 and bfloat16 are refused the same way and keep the eager answer (issue #505).
        for dt in (torch.float16, torch.bfloat16):
            x, w = torch.randn(2, 64, dtype=dt), torch.randn(64, dtype=dt)
            torch._C._capture_begin([x, w])
            out = _rms(torch, x, w)
            trace = torch._C._capture_end([out])
            report = trace.fusion()
            assert report["fused_rms_norm"] == 0 and str(dt).split(".")[1] in report["refusals"][0], report
            x2 = torch.randn(2, 64, dtype=dt)
            (have,) = trace.replay([x2, w])
            assert torch.equal(have, _rms(torch, x2, w)), ("the unfused fallback changed the answer", dt)
        # Fused by shape, refused at run time: grad mode on. The six run, the answer is eager's.
        x, w = torch.randn(2, 64), torch.randn(64)
        torch._C._capture_begin([x, w])
        out = _rms(torch, x, w)
        trace = torch._C._capture_end([out])
        assert trace.fusion()["fused_rms_norm"] == 1
        torch._C._capture_replay_counters(True)
        with torch.enable_grad():
            (have,) = trace.replay([x, w])
        counters = torch._C._capture_replay_counters(True)
        assert counters["fused_rms_norm"] == 0 and counters["fused_fallbacks"] == 1, counters
        assert counters["fallback_reasons"] == ["grad mode is on"], counters
        assert counters["dispatched"] == 6, counters
        assert torch.equal(have, _rms(torch, x, w))
    print("ok   compile_replay: an RMSNorm with a returned intermediate, a float64 one and one replayed with grad "
          "mode on are refused by name and replay unfused with the eager answer")


def test_view_nodes_skip_the_dispatcher_unless_a_write_reaches_them():
    """Issue #536: `t`, `view`, `reshape` and `_unsafe_view` run without `aten_dispatch` when nothing
    writes through them and the trace does not return them; a view that a write reaches, or that the
    trace returns, goes through the dispatcher as before, and is named."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(2)
    with torch.no_grad():
        x, w = torch.randn(1, 4, 6), torch.randn(5, 6)
        torch._C._capture_begin([x, w])
        out = torch.matmul(x, w.t()).view(1, 4, 5).reshape(4, 5).sum()
        trace = torch._C._capture_end([out])
        report = trace.fusion()
        assert report["view_only"] == 3, report            # t, view, reshape
        assert report["through_dispatcher"] == len(trace) - 3, report
        x2, w2 = torch.randn(1, 4, 6), torch.randn(5, 6)
        torch._C._capture_replay_counters(True)
        (have,) = trace.replay([x2, w2])
        counters = torch._C._capture_replay_counters(True)
        assert counters["view_only"] == 3 and counters["dispatched"] == len(trace) - 3, counters
        assert torch.equal(have, torch.matmul(x2, w2.t()).view(1, 4, 5).reshape(4, 5).sum())
        # A write through a view: the view is issued through the dispatcher, so the cache sees it.
        cache = torch.zeros(2, 6)
        torch._C._capture_begin([cache], in_place=True)
        v = cache.view(12)
        v.add_(1.0)
        returned = cache.view(3, 4)
        trace = torch._C._capture_end([returned])
        report = trace.fusion()
        assert report["view_only"] == 0 and len(report["refusals"]) == 2, report
        assert any("a write reaches it" in r for r in report["refusals"]), report["refusals"]
        assert any("the trace returns it" in r for r in report["refusals"]), report["refusals"]
        fresh = torch.zeros(2, 6)
        (have,) = trace.replay([fresh])
        assert torch.equal(fresh, torch.ones(2, 6)) and torch.equal(have, torch.ones(3, 4)), (fresh, have)
    print("ok   compile_replay: view nodes skip the dispatcher unless a write reaches them or the trace returns "
          "them, and those are named")


def test_getitem_unsqueeze_transpose_slice_skip_the_dispatcher_unless_a_write_reaches_them():
    """Issue #536 step 2: `transpose`, `unsqueeze`, `slice` and `select` take the same dispatcher-free road
    as `view`, under the same rule: a write that reaches the node, or a trace that returns it, sends it
    through the dispatcher and is named. The answer is `torch.equal` to eager's."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(3)

    def fn(x):
        a = x.transpose(0, 1)[1:3]
        b = a.unsqueeze(0)[0, 1]
        return (b * 2.0).sum() + a.sum()

    with torch.no_grad():
        x = torch.randn(4, 5, 6)
        torch._C._capture_begin([x])
        out = fn(x)
        trace = torch._C._capture_end([out])
        report = trace.fusion()
        assert report["view_only"] >= 4 and report["refusals"] == [], report
        x2 = torch.randn(4, 5, 6)
        torch._C._capture_replay_counters(True)
        (have,) = trace.replay([x2])
        counters = torch._C._capture_replay_counters(True)
        assert counters["view_only"] == report["view_only"], (counters, report)
        assert torch.equal(have, fn(x2)), "a view fast path changed the answer"
        # A write through a slice, and a returned transpose: both go through the dispatcher, named.
        cache = torch.zeros(3, 4)
        torch._C._capture_begin([cache], in_place=True)
        sl = cache[1:3]
        sl.add_(1.0)
        tr = cache.transpose(0, 1)
        trace = torch._C._capture_end([tr])
        report = trace.fusion()
        assert report["view_only"] == 0 and len(report["refusals"]) == 2, report
        assert any("a write reaches it" in r for r in report["refusals"]), report["refusals"]
        assert any("the trace returns it" in r for r in report["refusals"]), report["refusals"]
        fresh = torch.zeros(3, 4)
        (have,) = trace.replay([fresh])
        assert torch.equal(fresh[1:3], torch.ones(2, 4)) and torch.equal(have, fresh.transpose(0, 1))
    print("ok   compile_replay: transpose, unsqueeze, slice and select skip the dispatcher unless a write reaches "
          "them or the trace returns them")


def test_a_to_that_changes_nothing_is_the_source_unless_a_write_could_tell():
    """Issue #536 step 2: `_to_copy` to the same dtype and device is run without a copy when no write reaches
    its source or its result and the trace does not return it; a different dtype is still a real copy; a
    source that is written in place keeps the copy (and is named)."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(4)
    to_copy = torch.ops.aten._to_copy.default
    with torch.no_grad():
        x = torch.randn(3, 4)
        torch._C._capture_begin([x])
        out = to_copy(x, dtype=torch.float32) * 2.0 + to_copy(x, dtype=torch.float64).float()
        trace = torch._C._capture_end([out])
        report = trace.fusion()
        assert report["maybe_noop_to"] == 3 and report["refusals"] == [], report   # two to float32, one back
        x2 = torch.randn(3, 4)
        torch._C._capture_replay_counters(True)
        (have,) = trace.replay([x2])
        counters = torch._C._capture_replay_counters(True)
        # The float32 one is elided; the float64 one is a real conversion and is dispatched.
        assert counters["view_only"] == 1, counters
        assert torch.equal(have, x2 * 2.0 + x2.double().float())
        # The source is written in place after the copy was read: the copy must stay a copy.
        cache = torch.zeros(3)
        torch._C._capture_begin([cache], in_place=True)
        before = to_copy(cache, dtype=torch.float32)
        cache.add_(1.0)
        out = before + 0.0
        trace = torch._C._capture_end([out])
        report = trace.fusion()
        assert report["maybe_noop_to"] == 0 and any("write reaches its source" in r for r in report["refusals"]), report
        fresh = torch.zeros(3)
        (have,) = trace.replay([fresh])
        assert torch.equal(have, torch.zeros(3)) and torch.equal(fresh, torch.ones(3)), (have, fresh)
    print("ok   compile_replay: a no-op `to` is the source itself unless a write could tell, and is named when not")


def _gate(torch, g, u, silu_first=True):
    s = torch.nn.functional.silu(g)
    return s * u if silu_first else u * s


def test_a_prompt_s_fused_rows_split_over_the_pool_keep_every_bit():
    """Issue #572: for a prompt's rows the fused RMSNorm, `silu * up` and rotary embedding are split over the
    thread pool. The answer equals the eager operators bit for bit, last short part and strided operand included,
    and `_row_threads_counters` says the split happened (and that one decode row is not split)."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(11)

    def rope(x, c, s):
        h = x.shape[-1] // 2
        return x * c + torch.cat((-x[..., h:], x[..., :h]), dim=-1) * s

    def replayed(fn, first, second, kind):
        torch._C._capture_begin(first)
        trace = torch._C._capture_end([fn(*first)])
        assert trace.fusion()[kind] == 1, trace.fusion()
        torch._C._capture_replay_counters(True)
        before = torch._C._row_threads_counters()["split_calls"]
        (have,) = trace.replay(second)
        assert torch._C._capture_replay_counters(True)[kind] == 1, "the fused kernel did not run"
        assert torch.equal(have, fn(*second)), ("not bit-equal", kind, tuple(second[0].shape))
        return torch._C._row_threads_counters()["split_calls"] - before

    state = torch._C._row_threads_counters()
    can = state["enabled"] and state["threads"] > 1
    with torch.no_grad():
        for rows, many in ((128, True), (131, True), (1, False)):
            for fn, make, kind in (
                (lambda x, w: _rms(torch, x, w), lambda: [torch.randn(1, rows, 577) * 5.0, torch.randn(577)], "fused_rms_norm"),
                (lambda g, u: _gate(torch, g, u), lambda: [torch.randn(1, rows, 1535) * 9.0, torch.randn(1, rows, 1535)], "fused_silu_mul"),
                (rope, lambda: [torch.randn(1, rows, 9, 64).transpose(1, 2), torch.randn(1, 1, rows, 64), torch.randn(1, 1, rows, 64)], "fused_rope"),
            ):
                split = replayed(fn, make(), make(), kind)
                assert (split > 0) == (many and can), (kind, rows, split, state)
    print("ok   compile_replay: a prompt's fused RMSNorm, silu*up and rotary embedding are split over the pool, "
          f"bit-equal to the eager operators (threads={state['threads']}, enabled={state['enabled']})")


def test_a_recorded_silu_times_up_replays_as_one_kernel_bit_equal_to_the_two_operators():
    """Issue #536 step 2: `silu(g)` read only by `mul(silu, u)` is one kernel, bit-equal (`torch.equal`) to the
    two eager operators for both operand orders; a silu the trace also returns, a float64 pair and grad mode
    on are refused by name and replay unfused with eager's answer."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(5)
    with torch.no_grad():
        for silu_first in (True, False):
            g, u = torch.randn(1, 1, 1536) * 3.0, torch.randn(1, 1, 1536)
            torch._C._capture_begin([g, u])
            out = _gate(torch, g, u, silu_first)
            trace = torch._C._capture_end([out])
            report = trace.fusion()
            assert report["fused_silu_mul"] == 1 and report["folded_into_fused"] == 1, report
            assert report["refusals"] == [] and report["issued"] == len(trace) - 1, report
            g2, u2 = torch.randn(1, 1, 1536) * 9.0, torch.randn(1, 1, 1536)
            torch._C._capture_replay_counters(True)
            (have,) = trace.replay([g2, u2])
            counters = torch._C._capture_replay_counters(True)
            assert counters["fused_silu_mul"] == 1 and counters["dispatched"] == 0, counters
            assert torch.equal(have, _gate(torch, g2, u2, silu_first)), "the fused kernel is not bit-equal"
        # The silu is returned as well: folding it away would lose it.
        g, u = torch.randn(2, 8), torch.randn(2, 8)
        torch._C._capture_begin([g, u])
        s = torch.nn.functional.silu(g)
        trace = torch._C._capture_end([s * u, s])
        report = trace.fusion()
        assert report["fused_silu_mul"] == 0 and len(report["refusals"]) == 1, report
        assert "returns" in report["refusals"][0], report["refusals"]
        have, have_s = trace.replay([g, u])
        assert torch.equal(have_s, torch.nn.functional.silu(g)) and torch.equal(have, _gate(torch, g, u))
        # float64: matched by shape, refused by dtype, by name.
        g, u = torch.randn(2, 8, dtype=torch.float64), torch.randn(2, 8, dtype=torch.float64)
        torch._C._capture_begin([g, u])
        out = _gate(torch, g, u)
        trace = torch._C._capture_end([out])
        report = trace.fusion()
        assert report["fused_silu_mul"] == 0 and "float64" in report["refusals"][0], report
        (have,) = trace.replay([g, u])
        assert torch.equal(have, _gate(torch, g, u))
        # float16 and bfloat16 are refused the same way and keep the eager answer (issue #505).
        for dt in (torch.float16, torch.bfloat16):
            x, w = torch.randn(2, 64, dtype=dt), torch.randn(64, dtype=dt)
            torch._C._capture_begin([x, w])
            out = _rms(torch, x, w)
            trace = torch._C._capture_end([out])
            report = trace.fusion()
            assert report["fused_rms_norm"] == 0 and str(dt).split(".")[1] in report["refusals"][0], report
            x2 = torch.randn(2, 64, dtype=dt)
            (have,) = trace.replay([x2, w])
            assert torch.equal(have, _rms(torch, x2, w)), ("the unfused fallback changed the answer", dt)
        # Fused by shape, refused at run time: grad mode on.
        g, u = torch.randn(2, 8), torch.randn(2, 8)
        torch._C._capture_begin([g, u])
        out = _gate(torch, g, u)
        trace = torch._C._capture_end([out])
        assert trace.fusion()["fused_silu_mul"] == 1
        torch._C._capture_replay_counters(True)
        with torch.enable_grad():
            (have,) = trace.replay([g, u])
        counters = torch._C._capture_replay_counters(True)
        assert counters["fused_silu_mul"] == 0 and counters["fused_fallbacks"] == 1, counters
        assert counters["fallback_reasons"] == ["grad mode is on"] and counters["dispatched"] == 2, counters
        assert torch.equal(have, _gate(torch, g, u))
    print("ok   compile_replay: SiLU times up replays as one kernel, bit-equal to the two operators; the cases it "
          "does not take are named and replay unfused")


def _rope(torch, x, cos, sin):
    """Llama's `apply_rotary_pos_emb` for one operand, as transformers writes it."""
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * cos) + (rotated * sin)


def test_a_recorded_rotary_embedding_replays_as_one_kernel_bit_equal_to_the_six_operators():
    """Issue #536 step 3: `x * cos + cat([-x2, x1]) * sin` is one kernel, bit-equal (`torch.equal`) to the
    eager operators, for a transposed (non-contiguous) x and cos/sin broadcast over heads; halves that are
    not [0:h] and [h:d], a float64 x and grad mode on are refused by name and replay unfused with eager's
    answer."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(6)

    def operands(seq, dtype=torch.float32):
        x = (torch.randn(1, seq, 3, 64, dtype=dtype) * 4.0).transpose(1, 2)
        angle = torch.randn(1, seq, 64, dtype=dtype) * 3.0
        return x, angle.cos().unsqueeze(1), angle.sin().unsqueeze(1)

    with torch.no_grad():
        for seq in (1, 5):
            x, cos, sin = operands(seq)
            torch._C._capture_begin([x, cos, sin])
            out = _rope(torch, x, cos, sin)
            trace = torch._C._capture_end([out])
            report = trace.fusion()
            assert report["fused_rope"] == 1 and report["folded_into_fused"] == 6, report
            assert report["refusals"] == [] and report["issued"] == len(trace) - 6, report
            x2, cos2, sin2 = operands(seq)
            torch._C._capture_replay_counters(True)
            (have,) = trace.replay([x2, cos2, sin2])
            counters = torch._C._capture_replay_counters(True)
            assert counters["fused_rope"] == 1 and counters["fused_fallbacks"] == 0, counters
            assert torch.equal(have, _rope(torch, x2, cos2, sin2)), "the fused kernel is not bit-equal"
        # Halves swapped the other way round: not the rotation, refused by name.
        x, cos, sin = operands(2)
        torch._C._capture_begin([x, cos, sin])
        out = (x * cos) + (torch.cat((-x[..., :32], x[..., 32:]), dim=-1) * sin)
        trace = torch._C._capture_end([out])
        report = trace.fusion()
        assert report["fused_rope"] == 0 and any("halves" in r for r in report["refusals"]), report
        (have,) = trace.replay([x, cos, sin])
        assert torch.equal(have, (x * cos) + (torch.cat((-x[..., :32], x[..., 32:]), dim=-1) * sin))
        # float64: matched by shape, refused by dtype, by name.
        x, cos, sin = operands(2, torch.float64)
        torch._C._capture_begin([x, cos, sin])
        out = _rope(torch, x, cos, sin)
        trace = torch._C._capture_end([out])
        report = trace.fusion()
        assert report["fused_rope"] == 0 and any("float64" in r for r in report["refusals"]), report
        (have,) = trace.replay([x, cos, sin])
        assert torch.equal(have, _rope(torch, x, cos, sin))
        # float16 and bfloat16 are refused the same way and keep the eager answer (issue #505).
        for dt in (torch.float16, torch.bfloat16):
            x, w = torch.randn(2, 64, dtype=dt), torch.randn(64, dtype=dt)
            torch._C._capture_begin([x, w])
            out = _rms(torch, x, w)
            trace = torch._C._capture_end([out])
            report = trace.fusion()
            assert report["fused_rms_norm"] == 0 and str(dt).split(".")[1] in report["refusals"][0], report
            x2 = torch.randn(2, 64, dtype=dt)
            (have,) = trace.replay([x2, w])
            assert torch.equal(have, _rms(torch, x2, w)), ("the unfused fallback changed the answer", dt)
        # Fused by shape, refused at run time: grad mode on.
        x, cos, sin = operands(2)
        torch._C._capture_begin([x, cos, sin])
        out = _rope(torch, x, cos, sin)
        trace = torch._C._capture_end([out])
        assert trace.fusion()["fused_rope"] == 1
        torch._C._capture_replay_counters(True)
        with torch.enable_grad():
            (have,) = trace.replay([x, cos, sin])
        counters = torch._C._capture_replay_counters(True)
        assert counters["fused_rope"] == 0 and counters["fused_fallbacks"] == 1, counters
        assert counters["fallback_reasons"] == ["grad mode is on"], counters
        assert torch.equal(have, _rope(torch, x, cos, sin))
    print("ok   compile_replay: the rotary embedding replays as one kernel, bit-equal to the six operators; the "
          "cases it does not take are named and replay unfused")


def _repeat_attend(torch, q, kc, vc, mask, rep):
    """transformers' `repeat_kv` then SDPA, as the decode step records it."""
    b, hk, s, d = kc.shape
    key = kc[:, :, None, :, :].expand(b, hk, rep, s, d).reshape(b, hk * rep, s, d)
    value = vc[:, :, None, :, :].expand(b, hk, rep, s, d).reshape(b, hk * rep, s, d)
    return torch.nn.functional.scaled_dot_product_attention(q, key, value, attn_mask=mask, scale=0.125)


def test_attention_over_repeated_caches_reads_the_caches_without_the_copies_bit_equal():
    """Issue #536 step 4: SDPA whose key and value are `repeat_kv` of a cache runs on the caches themselves
    (the kernel indexes heads by group), bit-equal (`torch.equal`) to eager, with the repeat nodes folded; a
    write into the cache between the repeat and the attention is refused by name and replays as recorded."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(7)

    def operands():
        q = torch.randn(1, 9, 1, 64)
        kc, vc = torch.randn(1, 3, 96, 64), torch.randn(1, 3, 96, 64)
        mask = (torch.arange(96)[None, None, None, :] <= 40).expand(1, -1, 1, 96)
        return q, kc, vc, mask

    with torch.no_grad():
        q, kc, vc, mask = operands()
        torch._C._capture_begin([q, kc, vc, mask])
        out = _repeat_attend(torch, q, kc, vc, mask, 3)
        trace = torch._C._capture_end([out])
        report = trace.fusion()
        assert report["gqa_sdpa"] == 1 and report["refusals"] == [], report
        # Two chains of unsqueeze (via the full slices indexing records), expand and reshape.
        assert report["folded_into_fused"] >= 6, report
        q2, kc2, vc2, mask2 = operands()
        torch._C._capture_replay_counters(True)
        (have,) = trace.replay([q2, kc2, vc2, mask2])
        counters = torch._C._capture_replay_counters(True)
        assert counters["gqa_sdpa"] == 1 and counters["fused_fallbacks"] == 0, counters
        assert torch.equal(have, _repeat_attend(torch, q2, kc2, vc2, mask2, 3)), "not bit-equal"
        # A write lands in the cache after the repeat copied it: the copy is the answer, so refuse.
        q, kc, vc, mask = operands()

        def written(q, kc, vc, mask):
            b, hk, s, d = kc.shape
            key = kc[:, :, None, :, :].expand(b, hk, 3, s, d).reshape(b, hk * 3, s, d)
            value = vc[:, :, None, :, :].expand(b, hk, 3, s, d).reshape(b, hk * 3, s, d)
            kc.add_(1.0)
            return torch.nn.functional.scaled_dot_product_attention(q, key, value, attn_mask=mask, scale=0.125)

        k_before = kc.clone()
        torch._C._capture_begin([q, kc, vc, mask], in_place=True)
        written(q, kc, vc, mask)
        trace = torch._C._capture_end([kc])
        report = trace.fusion()
        assert report["gqa_sdpa"] == 0 and any("writes between" in r for r in report["refusals"]), report
        kc.copy_(k_before)
        trace.replay([q, kc, vc, mask])
    print("ok   compile_replay: attention over repeated caches reads the caches, bit-equal, without the copies; "
          "a write between the repeat and the attention is refused by name")


def test_a_block_quantised_linear_is_recorded_and_replayed_bit_equal():
    """Issue #540: under `backend="replay"` a `QuantizedLinear` (q8_0, q4_0) is captured instead of refused,
    recorded as one `torchnative.quantized_linear` node, and replayed against fresh inputs bit-equal
    (`torch.equal`) to eager. Dropping the record would hand back the recorded result and fail on the second
    input; dynamo reading `qweight` would refuse the capture."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, C = got
    from torchnative.quant import quantize_

    for fmt in ("q8_0", "q4_0"):
        torch.manual_seed(8)
        m = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.SiLU(), torch.nn.Linear(128, 64)).eval()
        quantize_(m, fmt)
        C.replay_stats(reset=True)
        C.attach_to_module(m, backend="replay")
        with torch.no_grad():
            m(torch.randn(1, 64))
            torch._C._capture_replay_counters(True)
            x = torch.randn(1, 64)
            have = m(x)
            counters = torch._C._capture_replay_counters(True)
            want = torch._C._quantized_linear(
                torch.nn.functional.silu(torch._C._quantized_linear(x, m[0].qweight, m[0].bias)), m[2].qweight, m[2].bias)
        stats = C.replay_stats()
        assert stats["refused"] == 0 and stats["replayed"] >= 1, stats
        assert counters["quantized_linear"] == 2, counters
        assert torch.equal(have, want), f"{fmt}: the replay is not bit-equal to eager"
    print("ok   compile_replay: block-quantised linears (q8_0, q4_0) are recorded and replayed, bit-equal to eager")


def test_a_residual_add_read_by_an_rmsnorm_runs_without_the_dispatcher_bit_equal():
    """Issue #536 step 2: `h = a + b` followed by `rmsnorm(h)` runs the add kernel itself without the
    dispatcher; `torch.equal` to eager. It is not folded into the norm's kernel (h is also the next
    residual's operand), so the node count is unchanged and the counters say which road ran. An add nothing
    normalises, and a float64 one, stay on the dispatcher."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(6)

    def block(a, b, w):
        h = a + b
        return h + _rms(torch, h, w), (a + 1.0) + b   # the second add is read by nothing normalising

    with torch.no_grad():
        a, b, w = torch.randn(1, 3, 64), torch.randn(1, 3, 64), torch.randn(64)
        torch._C._capture_begin([a, b, w])
        outs = block(a, b, w)
        trace = torch._C._capture_end(list(outs))
        report = trace.fusion()
        assert report["fused_rms_norm"] == 1 and report["fast_residual_adds"] == 1, report
        a2, b2 = torch.randn(1, 3, 64), torch.randn(1, 3, 64)
        torch._C._capture_replay_counters(True)
        have = trace.replay([a2, b2, w])
        counters = torch._C._capture_replay_counters(True)
        assert counters["fused_rms_norm"] == 1, counters
        want = block(a2, b2, w)
        assert all(torch.equal(h, e) for h, e in zip(have, want)), "the residual add is not bit-equal"
        # Operands that are not contiguous go through the dispatcher, which keeps their strides.
        a3, b3 = torch.randn(1, 64, 3).transpose(1, 2), torch.randn(2, 3, 64)[1:]
        assert not a3.is_contiguous()
        have = trace.replay([a3, b3, w])
        assert all(torch.equal(h, e) for h, e in zip(have, block(a3, b3, w))), "a strided residual add differs"
        a, b = torch.randn(1, 3, 64, dtype=torch.float64), torch.randn(1, 3, 64, dtype=torch.float64)
        w = torch.randn(64, dtype=torch.float64)
        torch._C._capture_begin([a, b, w])
        outs = block(a, b, w)
        trace = torch._C._capture_end(list(outs))
        assert trace.fusion()["fast_residual_adds"] == 0
        have = trace.replay([a, b, w])
        assert all(torch.equal(h, e) for h, e in zip(have, block(a, b, w)))
    print("ok   compile_replay: a residual add read by an RMSNorm runs without the dispatcher, bit-equal; others "
          "stay on it")


def test_a_chain_of_views_is_made_at_once_unless_something_reads_or_writes_between():
    """Issue #536: the split and the merge of the attention heads are one node each, with eager's values,
    shape and strides, for one row (where the merge copies nothing) and several (where it copies). A chain
    stops at a view something else reads, and one with a write inside is left alone."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(9)

    def heads(x):
        b, n, _ = x.shape
        q = x.view(b, n, -1, 8).transpose(1, 2)                                    # 2 nodes
        return (q * 2.0).transpose(1, 2).contiguous().reshape(b, n, -1).contiguous() + 1.0    # 4 nodes

    def read_between(x):
        a = x.view(x.shape[0], x.shape[1], -1, 8)
        return a.transpose(1, 2) * 2.0, a + 1.0

    def written_between(x, c):
        held = c.transpose(0, 1).contiguous()     # a copy of c as it is here
        x = x * 2.0
        c.add_(1.0)
        return held.view(-1) + 0.0, x

    with torch.no_grad():
        for n in (1, 5):
            for fn, folded in ((heads, 4), (read_between, 0)):
                x = torch.randn(1, n, 24)
                torch._C._capture_begin([x])
                outs = fn(x)
                outs = list(outs) if isinstance(outs, tuple) else [outs]
                trace = torch._C._capture_end(outs)
                report = trace.fusion()
                assert report["folded_views"] == folded and report["refusals"] == [], (fn.__name__, report)
                x = torch.randn(1, n, 24)
                torch._C._capture_replay_counters(True)
                have = trace.replay([x])
                counters = torch._C._capture_replay_counters(True)
                assert counters["view_only"] == report["view_only"], (counters, report)
                want = fn(x)
                want = want if isinstance(want, tuple) else (want,)
                for h, e in zip(have, want):
                    assert torch.equal(h, e) and h.shape == e.shape and h.stride() == e.stride(), (fn.__name__, n)
        x, c = torch.randn(3), torch.randn(3, 4)
        given = [x, c.clone()]
        torch._C._capture_begin(given, in_place=True)
        trace = torch._C._capture_end(list(written_between(*given)))
        assert trace.fusion()["folded_views"] <= 1, trace.fusion()
        mine, eager = c.clone(), c.clone()
        have, want = trace.replay([x, mine]), written_between(x, eager)
        assert all(torch.equal(h, e) for h, e in zip(have, want)) and torch.equal(mine, eager)
        assert torch.equal(have[0], c.t().reshape(-1)), "the copy was taken after the write"
    print("ok   compile_replay: a chain of views is one node, with eager's strides, and stops at a reader or a write")


def _append(torch, length, kc, vc, k, v):
    """`transformers`' `StaticCache.update`, then a read of both caches and of the length."""
    pos = torch.arange(k.shape[2], device=k.device) + length
    length.add_(k.shape[2])
    kc.index_copy_(2, pos, k)
    vc.index_copy_(2, pos, v)
    return kc * 2.0 + vc, length + 1


def test_a_static_cache_append_replays_as_one_kernel_and_writes_what_the_four_operators_write():
    """Issue #536: the positions, the length's increment and the two `index_copy_` are one kernel. Caches,
    length and results are `torch.equal` to eager's, for one row and several, from a strided source, over
    repeated appends. Past the end of the cache eager's own error is raised and eager's own state is left."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(8)

    def fresh(n, at=0, dtype=torch.float32):
        k, v = (torch.randn(1, n, 3, 16, dtype=dtype).transpose(1, 2) for _ in range(2))
        return [torch.tensor(at), torch.randn(1, 3, 10, 16, dtype=dtype), torch.randn(1, 3, 10, 16, dtype=dtype), k, v]

    def record(args):
        args = [a.clone() for a in args[:3]] + args[3:]
        torch._C._capture_begin(args, in_place=True)
        return torch._C._capture_end(list(_append(torch, *args)))

    with torch.no_grad():
        for n in (1, 4):
            trace = record(fresh(n))
            assert trace.fusion()["fused_kv_append"] == 1, trace.fusion()
            args = fresh(n, at=2)
            mine, eager = ([a.clone() for a in args[:3]] for _ in range(2))
            for _ in range(2):
                torch._C._capture_replay_counters(True)
                have = trace.replay(mine + args[3:])
                counters = torch._C._capture_replay_counters(True)
                assert counters["fused_kv_append"] == 1 and counters["fused_fallbacks"] == 0, counters
                want = _append(torch, *eager, *args[3:])
                assert all(torch.equal(h, e) for h, e in zip(have, want)), n
                assert all(torch.equal(h, e) for h, e in zip(mine, eager)), n
        # Row 9 of 10 has room for one more, not for four.
        args = fresh(4, at=9)
        mine, eager = ([a.clone() for a in args[:3]] for _ in range(2))
        said = []
        for run, state in ((lambda *a: trace.replay(list(a)), mine), (lambda *a: _append(torch, *a), eager)):
            try:
                run(*state, *args[3:])
            except IndexError as exc:
                said.append(str(exc))
        assert len(said) == 2 and said[0] == said[1], said
        assert all(torch.equal(h, e) for h, e in zip(mine, eager)), "the state after the error differs"
        # One tensor as both caches: the kernel declines and the four operators run.
        args = fresh(4)
        mine, eager = ([a.clone() for a in args[:2]] for _ in range(2))
        torch._C._capture_replay_counters(True)
        have = trace.replay([mine[0], mine[1], mine[1]] + args[3:])
        counters = torch._C._capture_replay_counters(True)
        assert counters["fused_kv_append"] == 0 and counters["fused_fallbacks"] == 1, counters
        want = _append(torch, eager[0], eager[1], eager[1], *args[3:])
        assert all(torch.equal(h, e) for h, e in zip(have + tuple(mine), want + tuple(eager)))
        # float64 is refused by name and replays unfused.
        args = fresh(1, dtype=torch.float64)
        trace = record(args)
        report = trace.fusion()
        assert report["fused_kv_append"] == 0 and any("float64" in r for r in report["refusals"]), report
        mine, eager = ([a.clone() for a in args[:3]] for _ in range(2))
        have, want = trace.replay(mine + args[3:]), _append(torch, *eager, *args[3:])
        assert all(torch.equal(h, e) for h, e in zip(have + tuple(mine), want + tuple(eager)))
    print("ok   compile_replay: a static cache append is one kernel, with eager's writes, results and errors")


def test_a_repeated_unsqueeze_is_made_once_unless_a_write_reaches_it():
    """Issue #536: every Llama layer unsqueezes the same cos and sin. The second view of one tensor along one
    dimension is the first; another dimension is another view, and a tensor written between them is left alone."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got

    def views(x, y):
        c = x * 2.0
        return c.unsqueeze(1) * y + c.unsqueeze(1), c.unsqueeze(0) + y

    def written(x, y):
        c = x * 2.0
        a = c.unsqueeze(1) * y
        c.add_(1.0)
        return a, c.unsqueeze(1) * y

    with torch.no_grad():
        for fn, merged in ((views, 1), (written, 0)):
            x, y = torch.randn(3, 4), torch.randn(3, 3, 4)
            torch._C._capture_begin([x, y], in_place=True)
            outs = fn(x, y)
            trace = torch._C._capture_end(list(outs))
            assert trace.fusion()["same"] == merged, (fn.__name__, trace.fusion())
            x, y = torch.randn(3, 4), torch.randn(3, 3, 4)
            have = trace.replay([x, y])
            assert all(torch.equal(h, e) for h, e in zip(have, fn(x, y))), fn.__name__
    print("ok   compile_replay: a repeated unsqueeze is made once, and not across a write")


def test_a_view_recorded_over_an_operator_s_layout_replays_over_a_fused_kernel_s():
    """Issue #586: attention lays its result out as its query is, and the fused rotary
    embedding makes that query row-major where the operators keep the transposed strides. A
    program that then took a `view` recorded one the replay's layout does not have, and the
    replay raised "view size is not compatible"."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    torch.manual_seed(0)

    def attend(x, k, v, cos, sin):
        q = _rope(torch, x.view(1, 14, 9, 64).transpose(1, 2), cos, sin)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return out.transpose(1, 2).view(1, 14, -1).view(14, -1) * 2.0

    args = [torch.randn(1, 14, 576), torch.randn(1, 9, 14, 64), torch.randn(1, 9, 14, 64),
            torch.randn(1, 1, 14, 64), torch.randn(1, 1, 14, 64)]
    with torch.no_grad():
        want = attend(*args)
        torch._C._capture_begin(args, in_place=True)
        trace = torch._C._capture_end([attend(*args)])
        torch._C._capture_replay_counters(reset=True)
        (have,) = trace.replay(args)
    counts = torch._C._capture_replay_counters()
    assert counts["fused_rope"] == 1 and counts["view_copies"] == 1, counts
    assert torch.equal(have, want)
    print("ok   compile_replay: a view recorded over an operator's layout replays over a fused kernel's")


def test_what_another_thread_traces_changes_nothing_that_is_recorded_here():
    """Issue #586: whether an operator is decomposed for an observer was read from process-wide
    state, so a graph recorded while another thread was inside a dispatch mode, or while any
    functional tensor was alive, became another program. And a mode's exit in one thread put
    back a flag that switched off the mode the other thread was still in."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    import threading
    from torch.utils._python_dispatch import TorchDispatchMode

    class Seen(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.ops.append(str(func))
            return func(*args, **(kwargs or {}))

    x, w = torch.randn(1, 5, 8), torch.randn(8, 8)

    def recorded():
        with torch.no_grad():
            torch._C._capture_begin([x, w], in_place=True)
            out = torch.matmul(x, w).transpose(0, 1).contiguous().reshape(5, -1)
            return [n["op"] for n in torch._C._capture_end([out]).nodes]

    alone = recorded()
    assert "aten.matmul.default" in alone, alone
    kept = torch._to_functional_tensor(torch.ones(2))
    assert recorded() == alone, "a functional tensor the program never touches changed the record"
    del kept

    entered, leave, left, seen, failed = (threading.Event(), threading.Event(), threading.Event(), Seen(), [])

    def other():
        try:
            with seen:
                entered.set()
                assert leave.wait(30)
                torch.ones(2).neg()
        except BaseException as exc:
            failed.append(exc)
        finally:
            entered.set()
            left.set()

    # This thread's mode is entered first and left while the other's is still on.
    first = Seen()
    first.__enter__()
    thread = threading.Thread(target=other)
    thread.start()
    assert entered.wait(30)
    first.__exit__(None, None, None)
    try:
        here = recorded()
    finally:
        leave.set()
        assert left.wait(30)
        thread.join(30)
    assert not failed, failed
    assert here == alone, (here, alone)
    assert "aten.neg.default" in seen.ops, "a mode left in one thread was switched off in the other: %s" % seen.ops
    assert recorded() == alone, "a mode that has ended still changes the record"
    print("ok   compile_replay: another thread's modes and functional tensors change nothing recorded here")


def test_a_static_cache_s_mask_is_made_as_wide_as_the_cache_is_filled_bit_equal():
    """A static cache's mask has a column for every token there is room for. Made whole, a
    turn of 1,000 tokens in a room of 40,960 cost 160 MB and 0.2 s, and each token a pass
    over the whole width in every layer."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    attend = torch.nn.functional.scaled_dot_product_attention
    torch.manual_seed(0)

    def two_layers(q, k, v, keep):
        out = attend(q, k, v, attn_mask=keep)
        return out + attend(q * 0.5, k, v, attn_mask=keep)

    def shown(q, k, v, keep):  # the additive mask is read by something else too
        mask = torch.where(keep, 0.0, torch.scalar_tensor(float("-inf")))
        return attend(q, k, v, attn_mask=mask) + mask[..., :1].exp()

    def counted(fn, args):
        with torch.no_grad():
            torch._C._capture_begin(args, in_place=True)
            trace = torch._C._capture_end([fn(*args)])
            want = fn(*args)
            torch._C._capture_replay_counters(reset=True)
            (have,) = trace.replay(args)
        nan = want.isnan()
        assert torch.equal(have.isnan(), nan)
        assert torch.equal(torch.where(nan, 0.0, have), torch.where(nan, 0.0, want))
        return torch._C._capture_replay_counters()["narrow_masks"]

    room = 200
    k, v = torch.randn(1, 4, room, 16), torch.randn(1, 4, room, 16)
    for rows, filled in ((1, 1), (1, 70), (5, 64), (40, 130), (3, room)):
        q = torch.randn(1, 4, rows, 16)
        ends = torch.arange(filled - rows, filled)[:, None] if filled >= rows else torch.zeros(rows, 1)
        keep = (torch.arange(room)[None] <= ends)[None, None]
        assert counted(two_layers, [q, k, v, keep]) == 1, (rows, filled)
        assert counted(shown, [q, k, v, keep]) == 0
        # One row that keeps nothing (NaN), and a mask that keeps nothing at all.
        holed = keep.clone()
        holed[..., 0, :] = False
        assert counted(two_layers, [q, k, v, holed]) == (rows > 1), (rows, filled)
    # A kernel that does not know the narrow mask gets it whole.
    was = torch._C._shim_sdpa_reference()
    torch._C._shim_sdpa_reference(True)
    try:
        assert counted(two_layers, [q, k, v, keep]) == 1
    finally:
        torch._C._shim_sdpa_reference(was)
    try:  # a program's own mask of another width stays an error
        attend(q, k, v, attn_mask=keep[..., :50])
    except RuntimeError:
        pass
    else:
        raise AssertionError("a mask narrower than the keys was taken")
    print("ok   compile_replay: a static cache's mask is made as wide as it is filled, bit-equal")


def test_without_the_mode_an_in_place_operator_is_still_refused():
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    cache, x, pos = torch.zeros(2, 4, 4), torch.ones(2, 1, 4), torch.tensor([1])
    with torch.no_grad():
        torch._C._capture_begin([cache, x, pos])
        out = _step(torch, cache, x, pos, torch.ones(8, 3))
        try:
            torch._C._capture_end([out])
        except NotImplementedError as exc:
            assert "writes in place" in str(exc), exc
        else:
            raise AssertionError("an in-place operator was recorded without in_place=True")
    print("ok   compile_replay: without in_place=True the recorder still refuses a write by name")


def test_an_in_place_trace_refuses_backward_by_name():
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, _ = got
    a = torch.ones(3)
    with torch.no_grad():
        torch._C._capture_begin([a], in_place=True)
        out = a.add_(1.0) * 2
        trace = torch._C._capture_end([out])
    try:
        trace.backward([torch.ones(3)])
    except NotImplementedError as exc:
        assert "in_place=True" in str(exc), exc
    else:
        raise AssertionError("backward over an in-place trace did not refuse")
    print("ok   compile_replay: an in-place trace refuses backward by name")


def test_the_replay_back_end_replays_and_agrees_with_eager():
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, C = got
    import torch.nn as nn

    class Cached(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.lin = nn.Linear(4, 4)
            self.register_buffer("cache", torch.zeros(1, 6, 4))

        def forward(self, x, pos):
            h = self.lin(x)
            self.cache.index_copy_(1, pos, h)
            return torch.nn.functional.silu(self.cache).sum(1) + h[:, 0]

    eager, compiled = Cached(), Cached()
    C.replay_stats(reset=True)
    C.attach_to_module(compiled, backend="replay")
    with torch.no_grad():
        for step in range(5):
            x, pos = torch.randn(1, 1, 4), torch.tensor([step])
            want, have = eager(x, pos), compiled(x, pos)
            assert torch.equal(have, want), (step, have, want)
            assert torch.equal(compiled.cache, eager.cache), step
    stats = C.replay_stats()
    assert stats["captured"] >= 1 and stats["refused"] == 0, stats
    assert stats["replayed"] >= 3, stats
    assert stats["eager"] == 0, stats
    print(f"ok   compile_replay: backend='replay' agrees with eager over 5 cache-writing steps ({stats['replayed']} replayed)")


def test_a_length_dynamo_left_symbolic_gets_one_record_per_value():
    """A module called at two sequence lengths gets its length as an integer graph input
    (Dynamo's automatic dynamic shapes). The replay back end used to refuse such a graph for
    good ("a graph input is not a tensor"), so a prompt of another length than the first ran
    eagerly ever after (#505). It keeps one record per value now: each length is captured
    once, replayed after, and equal to eager; nothing is refused."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, C = got
    import torch.nn as nn

    class Positional(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.lin = nn.Linear(4, 4)

        def forward(self, x):
            length = x.shape[1]
            pos = torch.arange(length).unsqueeze(-1).to(x.dtype)
            return self.lin(x) + pos, length

    eager, compiled = Positional(), Positional()
    C.replay_stats(reset=True)
    C.attach_to_module(compiled, backend="replay")
    with torch.no_grad():
        for length in (6, 6, 3, 3, 5, 5, 3, 6, 5):
            x = torch.randn(1, length, 4)
            (want, want_len), (have, have_len) = eager(x), compiled(x)
            assert have_len == want_len == length, (length, have_len)
            assert torch.equal(have, want), (length, have, want)
    stats = C.replay_stats()
    assert stats["refused"] == 0 and stats["eager"] == 0, stats
    assert stats["integer_records"] >= 2, f"no graph took its length as an integer input: {stats}"
    assert stats["replayed"] >= 4, stats
    print(f"ok   compile_replay: a symbolic length gets a record per value "
          f"({stats['integer_records']} integer records, {stats['replayed']} replayed, none refused)")


def test_a_new_length_replays_a_blend_of_two_records_and_records_nothing():
    """Recording costs what the eager graph costs, so a record per prompt length put that
    cost into each new prompt's first token (#536). Once a third length's record agrees
    with the blend of the first two (each differing integer fitted as p * n + q), every
    further length replays a blend: equal to eager, nothing captured."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, C = got
    import torch.nn as nn

    class Positional(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.lin = nn.Linear(4, 4)

        def forward(self, x):
            length = x.shape[1]
            pos = torch.arange(length).unsqueeze(-1).to(x.dtype)
            y = self.lin(x) + pos
            return y.reshape(length * 4)[: 2 * length - 1], length + 1

    eager, compiled = Positional(), Positional()
    C.replay_stats(reset=True)
    C.attach_to_module(compiled, backend="replay")
    with torch.no_grad():
        for length in (6, 3, 5, 7, 2, 11, 7, 40):
            x = torch.randn(1, length, 4)
            (want, want_len), (have, have_len) = eager(x), compiled(x)
            assert have_len == want_len == length + 1, (length, have_len)
            assert torch.equal(have, want), (length, have, want)
    stats = C.replay_stats()
    assert stats["refused"] == 0 and stats["eager"] == 0, stats
    assert stats["blended"] == 3, f"lengths 2, 11, 40 are blends (7 is the record that checks the blend): {stats}"
    assert stats["integer_records"] == 3 and stats["captured"] == 4, stats
    print(f"ok   compile_replay: new lengths replay blends of two records, equal to eager ({stats})")


def test_records_that_hold_nan_are_blended_and_a_zero_keeps_its_sign():
    """nan does not equal itself, so two records of one program looked different, and the
    graph kept a record per length until they were full and ran eagerly from then on. Google's
    Gemma 4 checkpoints have such a program (#623)."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, C = got
    import torch.nn as nn

    class Filled(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.lin = nn.Linear(4, 4)

        def forward(self, x):
            nan, zero = torch.full((1,), float("nan")), torch.full((1,), -0.0)
            y = self.lin(x)
            return torch.where(y > 0, y, nan), torch.where(y > 0, y, zero), x.shape[1]

    eager, compiled = Filled(), Filled()
    C.replay_stats(reset=True)
    C.attach_to_module(compiled, backend="replay")
    with torch.no_grad():
        for length in (6, 3, 5, 7, *range(8, 30)):
            x = torch.randn(1, length, 4)
            want, have = eager(x), compiled(x)
            assert torch.equal(have[0].isnan(), want[0].isnan()) and want[0].isnan().any(), length
            assert torch.equal(1 / have[1], 1 / want[1]) and (1 / want[1]).min() == float("-inf"), length
    stats = C.replay_stats()
    assert stats["eager"] == 0 and stats["integer_records"] == 3 and not stats["reasons"], stats
    print(f"ok   compile_replay: records that hold nan are blended ({stats})")


def test_a_cat_of_one_tensor_and_empties_hands_the_tensor_on_without_the_copy():
    """`DynamicCache` starts a layer's cache as `cat([empty, k])`: a copy of `k` (#536).
    When nothing writes to either, the replay hands `k` on; the value is the same, and a
    cat whose source the graph also returns still copies."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, C = got
    empty = torch.empty(1, 2, 0, 4)

    class G:
        @staticmethod
        def forward(x):
            k = x * 2
            return (torch.cat([empty, k], dim=2) + 1,)

    class Returned:
        @staticmethod
        def forward(x):
            k = x * 2
            return (torch.cat([empty, k], dim=2), k)

    with torch.no_grad():
        for graph, aliased in ((G, 1), (Returned, 0)):
            run = C._replay_backend(graph, None)
            x = torch.randn(1, 2, 3, 4)
            run(x)
            torch._C._capture_replay_counters(True)
            y = torch.randn(1, 2, 3, 4)
            have, want = run(y), graph.forward(y)
            n = torch._C._capture_replay_counters(True)
            assert all(torch.equal(a, b) for a, b in zip(have, want)), graph
            assert n["same"] == aliased, (graph, n)
    print("ok   compile_replay: cat([empty, k]) hands k on when nothing can tell, and copies when k is returned")


def test_a_recording_lets_go_of_what_the_program_let_go_of():
    """A prompt of 256 tokens recorded with every intermediate took 2.8 GB for Gemma 4 E4B."""
    import weakref

    import torch
    C = torch._C

    x = torch.randn(4, 8)
    C._capture_begin([x], in_place=True)
    first = x * 2
    kept = first + 1
    seen = weakref.ref(first)
    del first
    twice = kept.add_(1).mul_(2)  # one object three times
    assert seen() is None, "the recording holds a result nobody else does"
    many = [weakref.ref(t) for t in (twice.exp(), twice.sin(), twice.cos())]
    out = twice.view(8, 4) * twice.sum()
    assert [r() for r in many] == [None] * 3
    seen = weakref.ref(kept)
    del kept, twice
    out = out - 1
    out = out * 3
    assert seen() is None, "an object that in-place operators returned is held"
    trace = C._capture_end([out])
    for given in (x, torch.randn(4, 8)):
        want = (given * 2 + 1 + 1) * 2
        assert torch.equal(trace.replay([given])[0], (want.view(8, 4) * want.sum() - 1) * 3)


def test_a_graph_the_recorder_refuses_runs_eagerly_and_says_why():
    """The back end itself, handed a graph whose shape depends on data (`nonzero`):
    the recorder refuses it by name, every call runs the graph as it is, and the
    reason is kept."""
    got = _imports()
    if got is None:
        _skip.skip("vendored tree not built")
        return
    torch, C = got

    class Graph:
        @staticmethod
        def forward(x):
            return torch.nonzero(x).sum() + x.sum()

    C.replay_stats(reset=True)
    run = C._replay_backend(Graph, None)
    with torch.no_grad():
        for _ in range(3):
            x = torch.tensor([0.0, 2.0, 0.0, 5.0])
            assert torch.equal(run(x), Graph.forward(x))
    stats = C.replay_stats()
    assert stats["captured"] == 0 and stats["replayed"] == 0, stats
    assert stats["refused"] == 1 and stats["eager"] == 2, stats
    assert "aten.nonzero.default" in stats["reasons"][0], stats["reasons"]
    # An input that is neither a tensor nor an int is refused before the recorder opens.
    C.replay_stats(reset=True)
    run = C._replay_backend(type("G", (), {"forward": staticmethod(lambda x, n: x * n)}), None)
    with torch.no_grad():
        assert torch.equal(run(torch.ones(2), 3.0), torch.full((2,), 3.0))
        assert torch.equal(run(torch.ones(2), 3.0), torch.full((2,), 3.0))
    stats = C.replay_stats()
    assert "neither a tensor nor an int" in stats["reasons"][0], stats
    assert stats["refused"] == 1 and stats["eager"] == 2 and stats["captured"] == 0, stats
    assert torch._C._capture_active() is False
    # An int is a size: one record per value, and a value is never answered by another's record.
    C.replay_stats(reset=True)
    run = C._replay_backend(type("G", (), {"forward": staticmethod(lambda x, n: x * n)}), None)
    with torch.no_grad():
        for n in (3, 4, 3, 4, 3):
            assert torch.equal(run(torch.ones(2), n), torch.full((2,), float(n))), n
    stats = C.replay_stats()
    assert stats["integer_records"] == 2 and stats["captured"] == 2 and stats["replayed"] == 3, stats
    assert stats["refused"] == 0 and stats["eager"] == 0, stats
    # Past the bound the further values run eagerly and say so once; the held ones still replay.
    # (`n * n` is not p * n + q, so the third record refuses the blend and says why.)
    C.replay_stats(reset=True)
    run = C._replay_backend(type("G", (), {"forward": staticmethod(lambda x, n: x * (n * n))}), None)
    with torch.no_grad():
        for n in list(range(C._REPLAY_INT_RECORDS + 3)) + [0, 1]:
            assert torch.equal(run(torch.ones(2), n), torch.full((2,), float(n * n))), n
    stats = C.replay_stats()
    assert stats["captured"] == C._REPLAY_INT_RECORDS and stats["eager"] == 3 and stats["replayed"] == 2, stats
    assert stats["blended"] == 0, stats
    assert sum("combinations of integer graph inputs" in r for r in stats["reasons"]) == 1, stats["reasons"]
    assert sum("not one program with sizes in it" in r for r in stats["reasons"]) == 1, stats["reasons"]
    print("ok   compile_replay: a graph the recorder refuses runs eagerly, and replay_stats() carries the recorder's reason")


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
                print(f"SKIP test_compile_replay: {name} -- {_skip._state['skipped'][name]}")
        _skip._state["current"] = None
    raise SystemExit(1 if failures else 0)
