"""The decode-shaped CPU attention kernel (`sdpa_decode.rs`, docs/perf/SDPA_DECODE.md).

`aten._scaled_dot_product_flash_attention_for_cpu` at decode is a few query
rows per head against the whole key/value cache, thirty times per step. The
general path spells that out in about fifteen candle ops and two batched
GEMMs per call (about 220 us per call on the Xeon of Gemstone run
44874740472 for 340 thousand multiply-adds of work). The kernel reads the
operands in place and fuses the row, and this file pins:

  * *routing*: `_C._sdpa_decode_counters()` says whether the path is routed on
    this build, and the decode shapes take it exactly when claimed (`float32`,
    CPU, any number of query rows, a mask that is None or rank 4 with every axis 1 or
    full, or `is_causal` with no mask) and not otherwise, counted, never
    inferred from speed;
  * *the causal rule*: `is_causal` answers the same bits as the explicit
    upper-left `0.0`/`-inf` mask, so the eager prefill and the Dynamo-captured
    one (which carries that mask) agree bit for bit;
  * *agreement*: every claimed shape, tails and grouped-query heads and
    broadcast masks included, is within a stated float32 bound of a float64
    reference, output and logsumexp both;
  * *the arithmetic*: a row depends on its own query, its head's cache and its
    mask row only, so a batch-b call equals the b batch-1 calls bit for bit, a
    q_len-l call equals the l one-row calls, grouped-query heads equal the
    repeated cache, and the thread count cannot move a bit (subprocesses with
    `CANDLE_NUM_THREADS` and `TORCHNATIVE_SDPA_DECODE_THREAD_MADDS`);
  * *the off switch*: `TORCHNATIVE_SDPA_DECODE=0` routes nothing and the
    general path's answer is within the same bound of the kernel's;
  * *a fully masked row* answers zeros, as upstream does (issue #729).

The kernel is routed on every build, Accelerate and MKL included, and takes
any number of query rows (#466): it is the path whose rows do not depend on
what else shares the call, which a continuous-batching server needs.

What this file cannot find: speed. Whether the kernel is faster is the
bench's claim (`tests/bench/bench_sdpa_decode.py`), measured in CI, alone.
"""

import hashlib
import json
import math
import os
import struct
import subprocess
import sys

import _C
import _skip

_U32 = 2.0 ** -24
_OP = "aten._scaled_dot_product_flash_attention_for_cpu.default"


def _dense(values, shape, dtype=None):
    return _C._tensor_from_flat(list(values), list(shape), dtype=dtype or _C.float32)


def _flat(t):
    out, stack = [], [t.tolist()]
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(reversed(item))
        else:
            out.append(item)
    return out


def _bits(values):
    return struct.pack(f"<{len(values)}f", *values)


def _lcg(n, seed):
    """White noise in [-1, 1), exactly representable in float32, the same on
    every run so a failure can be bisected."""
    out = []
    x = seed
    for _ in range(n):
        x = (x * 1103515245 + 12345) % (1 << 31)
        out.append((x >> 7) / float(1 << 23) - 1.0)
    return out


def _counters():
    return _C._sdpa_decode_counters()


def _sdpa(q, k, v, mask=None, scale=None, causal=False):
    """The op, positionally: (query, key, value, dropout_p, is_causal, attn_mask, scale)."""
    return _C._aten_dispatch(_OP, q, k, v, 0.0, causal, mask, scale)


def _transpose12(t):
    return _C._aten_dispatch("aten.transpose.int", t, 1, 2)


# --- a float64 reference of the stated arithmetic -----------------------------


def _mask_index(mshape, b, h, i, j):
    idx = 0
    for axis, (extent, at) in enumerate(zip(mshape, (b, h, i, j))):
        idx = idx * extent + (at if extent != 1 else 0)
    return idx


def _reference(qf, kf, vf, shape, mask=None, mshape=None, scale=None):
    """`qf`, `kf`, `vf` are flat row-major lists for shapes (b, h, l, d),
    (b, hk, s, d), (b, hk, s, d). Returns (out flat, lse flat, |score| max)."""
    b, h, hk, l, s, d = shape
    n_rep = h // hk
    scale = (1.0 / math.sqrt(d)) if scale is None else scale
    out, lse, smax = [], [], 0.0
    for bi in range(b):
        for hi in range(h):
            kh = hi // n_rep
            for i in range(l):
                qo = ((bi * h + hi) * l + i) * d
                scores = []
                for j in range(s):
                    ko = ((bi * hk + kh) * s + j) * d
                    sc = sum(qf[qo + t] * kf[ko + t] for t in range(d)) * scale
                    if mask is not None:
                        sc += mask[_mask_index(mshape, bi, hi, i, j)]
                    scores.append(sc)
                finite = [x for x in scores if not math.isinf(x) and not math.isnan(x)]
                if finite:
                    smax = max(smax, max(abs(x) for x in finite))
                m = max(scores)
                if m == float("-inf"):  # no key for this row
                    out.extend([0.0] * d)
                    lse.append(0.0)
                    continue
                w = [math.exp(x - m) for x in scores]
                total = sum(w)
                row = [0.0] * d
                for j in range(s):
                    p = w[j] / total
                    vo = ((bi * hk + kh) * s + j) * d
                    for t in range(d):
                        row[t] += p * vf[vo + t]
                out.extend(row)
                lse.append(math.log(total) + m)
    return out, lse, smax


def _bound(smax, d, s, vmax, sides=1):
    """float32 error budget of the stated arithmetic against float64: the dot
    product's accumulation (sqrt(d) u, scaled by the score magnitude the
    softmax then amplifies), the exponentials and their sum (sqrt(s) u), the
    division and the weighted sum (sqrt(s) u), with a constant of 8. `sides=2`
    compares two float32 results, each within the budget of the reference."""
    return sides * 8.0 * _U32 * (math.sqrt(d) * max(1.0, smax) + 2.0 * math.sqrt(s) + 4.0) * max(1.0, vmax)


def _assert_close(got, ref, bound, what):
    assert len(got) == len(ref), (what, len(got), len(ref))
    worst, at = 0.0, -1
    for idx, (g, r) in enumerate(zip(got, ref)):
        if math.isnan(r) or math.isinf(r):
            assert (math.isnan(g) and math.isnan(r)) or g == r, (what, idx, g, r)
            continue
        diff = abs(g - r)
        if diff > worst:
            worst, at = diff, idx
    assert worst <= bound, (
        f"{what}: max|d|={worst:.4g} at element {at} exceeds the bound {bound:.4g}; "
        f"an arithmetic difference, not rounding")
    return worst


def _case(shape, seed=1, mask_kind=None, scale=None):
    """Tensors and flat lists for `shape` = (b, h, hk, l, s, d). `mask_kind`:
    None, 'bhls', 'b1ls', '11ls' (every seventh entry -inf), or 'row_masked'
    ((b,1,l,s) with the first row of every batch entirely -inf)."""
    b, h, hk, l, s, d = shape
    qf = _lcg(b * h * l * d, seed)
    kf = _lcg(b * hk * s * d, seed + 1)
    vf = _lcg(b * hk * s * d, seed + 2)
    mask, mshape, mt = None, None, None
    if mask_kind is not None:
        mshape = {"bhls": (b, h, l, s), "b1ls": (b, 1, l, s), "11ls": (1, 1, l, s),
                  "row_masked": (b, 1, l, s)}[mask_kind]
        n = 1
        for e in mshape:
            n *= e
        mask = _lcg(n, seed + 3)
        if mask_kind == "row_masked":
            for bi in range(b):
                for j in range(s):
                    mask[_mask_index(mshape, bi, 0, 0, j)] = float("-inf")
        else:
            for idx in range(0, n, 7):
                mask[idx] = float("-inf")
        mt = _dense(mask, mshape)
    return dict(shape=shape, qf=qf, kf=kf, vf=vf, mask=mask, mshape=mshape, scale=scale,
                q=_dense(qf, (b, h, l, d)), k=_dense(kf, (b, hk, s, d)), v=_dense(vf, (b, hk, s, d)),
                mt=mt)


def _run_case(c):
    return _sdpa(c["q"], c["k"], c["v"], c["mt"], c["scale"])


def _check_case(c, sides=1, got=None):
    out_t, lse_t = got if got is not None else _run_case(c)
    b, h, hk, l, s, d = c["shape"]
    assert tuple(out_t.shape) == (b, h, l, d), out_t.shape
    assert tuple(lse_t.shape) == (b, h, l), lse_t.shape
    ref_out, ref_lse, smax = _reference(c["qf"], c["kf"], c["vf"], c["shape"], c["mask"], c["mshape"], c["scale"])
    vmax = max(abs(x) for x in c["vf"])
    bound = _bound(smax, d, s, vmax, sides)
    w1 = _assert_close(_flat(out_t), ref_out, bound, f"{c['shape']} output")
    lmax = max((abs(x) for x in ref_lse if not math.isinf(x)), default=1.0)
    w2 = _assert_close(_flat(lse_t), ref_lse, bound * max(1.0, lmax), f"{c['shape']} logsumexp")
    return max(w1 / bound, w2 / (bound * max(1.0, lmax)))


# (b, h, hk, l, s, d): decode of SmolLM2-135M at batch 4 and 1 (9 query heads,
# 3 key/value heads, 64), the packed continuous batch, and tails on every axis.
_SHAPES = (
    (4, 9, 3, 1, 74, 64),
    (1, 9, 3, 1, 20, 64),
    (1, 9, 3, 4, 300, 64),
    (2, 4, 2, 8, 33, 80),
    (1, 1, 1, 1, 1, 5),
    (1, 2, 2, 3, 7, 13),
    (2, 3, 1, 2, 9, 8),
    (1, 4, 2, 100, 110, 16),  # a long prompt: BLAS's products on Apple
)


# --- routing ------------------------------------------------------------------


def test_counters_name_the_build():
    c = _counters()
    for key in ("built", "routed", "enabled", "calls", "threaded_calls", "threads",
                "thread_madds", "lanes", "simd", "prefill_rows", "tile_rows", "prefill_tiles", "prefill_blocks", "exp"):
        assert key in c, (key, c)
    assert c["built"] is True
    assert c["routed"] is True, "routed on every build (#466)"
    assert isinstance(c["enabled"], bool)
    assert "max_query_rows" not in c, "no row limit (#466)"
    assert c["calls"] >= c["threaded_calls"] >= 0
    assert c["threads"] >= 1
    assert c["lanes"] == 8
    assert isinstance(c["simd"], str) and c["simd"]
    print(f"    sdpa_decode: routed={c['routed']} enabled={c['enabled']} threads={c['threads']} "
          f"thread_madds={c['thread_madds']} simd={c['simd']}")


def _taken(fn):
    before = _counters()["calls"]
    result = fn()
    return _counters()["calls"] - before, result


def test_the_decode_shape_takes_the_kernel_exactly_when_claimed():
    c = _counters()
    claimed = [
        ("batch 4 decode, no mask", lambda: _run_case(_case((4, 9, 3, 1, 74, 64)))),
        ("packed batch, (1,1,l,s) mask", lambda: _run_case(_case((1, 9, 3, 4, 300, 64), mask_kind="11ls"))),
        ("nine query rows", lambda: _run_case(_case((1, 2, 2, 9, 16, 32)))),
        ("a 64-row prefill, (1,1,l,s) mask", lambda: _run_case(_case((1, 4, 2, 64, 64, 32), mask_kind="11ls"))),
        ("eight rows, full mask", lambda: _run_case(_case((2, 4, 4, 8, 16, 32), mask_kind="bhls"))),
        ("transposed query view", lambda: (lambda cc: _sdpa(
            _transpose12(_dense(cc["qf"], (1, 1, 9, 64))), cc["k"], cc["v"]))(_case((1, 9, 3, 1, 30, 64)))),
        ("explicit scale", lambda: _run_case(_case((1, 2, 2, 2, 11, 16), scale=0.3))),
        ("is_causal, no mask (the eager prefill)", lambda: (lambda cc: _sdpa(cc["q"], cc["k"], cc["v"], None, None, True))(
            _case((1, 2, 2, 4, 4, 16)))),
    ]
    not_claimed = [
        ("is_causal with a mask (upstream's error case)", lambda: (lambda cc: _sdpa(cc["q"], cc["k"], cc["v"], cc["mt"], None, True))(
            _case((1, 2, 2, 4, 4, 16), mask_kind="11ls"))),
        ("float64", lambda: (lambda cc: _sdpa(_dense(cc["qf"], (1, 2, 1, 8), _C.float64),
                                              _dense(cc["kf"], (1, 2, 5, 8), _C.float64),
                                              _dense(cc["vf"], (1, 2, 5, 8), _C.float64)))(
            _case((1, 2, 2, 1, 5, 8)))),
        ("rank-2 mask", lambda: (lambda cc: _sdpa(cc["q"], cc["k"], cc["v"], _dense(_lcg(2 * 5, 9), (2, 5))))(
            _case((1, 2, 2, 2, 5, 8)))),
    ]
    for what, fn in claimed:
        n, _ = _taken(fn)
        want = 1 if c["routed"] else 0
        assert n == want, f"{what}: {n} kernel calls, wanted {want} (routed={c['routed']})"
    for what, fn in not_claimed:
        n, _ = _taken(fn)
        assert n == 0, f"{what}: took the kernel ({n} calls); it is not a claimed shape"
    print(f"    sdpa_decode: {len(claimed)} claimed shapes took the kernel "
          f"{'once each' if c['routed'] else 'never (not routed)'}, {len(not_claimed)} others never")


def test_the_reduced_floats_take_the_kernel_and_equal_the_narrowed_float32_answer():
    """Issue #510. The general path computes bfloat16 and float16 in float32 and narrows the
    result; through the kernel the same holds, so the answer is the float32 kernel's answer on
    the widened operands, narrowed, bit for bit. Before, these dtypes never took the kernel."""
    c = _counters()
    to = lambda t, dtype: _C._aten_dispatch("aten._to_copy.default", t, dtype=dtype)
    for name, dtype in (("bfloat16", _C.bfloat16), ("float16", _C.float16)):
        for shape, mask_kind in (((4, 9, 3, 1, 74, 64), None), ((1, 9, 3, 1, 30, 64), None),
                                 ((1, 9, 3, 4, 300, 64), "11ls")):
            cc = _case(shape, mask_kind=mask_kind)
            q, k, v = (to(cc[key], dtype) for key in ("q", "k", "v"))
            masks = [None] if mask_kind is None else [cc["mt"], to(cc["mt"], dtype)]
            for mask in masks:
                n, pair = _taken(lambda: _sdpa(q, k, v, mask))
                want = 1 if c["routed"] else 0
                assert n == want, f"{name} {shape}: {n} kernel calls, wanted {want}"
                got = pair[0]
                assert str(got.dtype) == f"torch.{name}", (name, str(got.dtype))
                wide_mask = None if mask is None else to(mask, _C.float32)
                ref = to(_sdpa(to(q, _C.float32), to(k, _C.float32), to(v, _C.float32), wide_mask)[0], dtype)
                assert _bits(_flat(to(got, _C.float32))) == _bits(_flat(to(ref, _C.float32))), (
                    f"{name} {shape} mask={mask_kind}: not the narrowed float32 answer")
    print("    sdpa_decode: bfloat16 and float16 take the kernel"
          f"{'' if c['routed'] else ' (not routed here: general path)'} and equal the narrowed float32 answer")


def test_report_what_a_reduced_float_decode_call_costs_on_this_machine():
    """Issue #510, a report and not a bar: on an x86-64 runner a bfloat16 decode call still cost
    155 microseconds after it was routed to the kernel (Gemstone run 49113779445), on an M1 it
    costs 27. This prints, for the machine the gate runs on, the call in each dtype and the
    conversions around the kernel on their own, so the log of any CI job says which part it is."""
    import time

    to = lambda t, dtype: _C._aten_dispatch("aten._to_copy.default", t, dtype=dtype)

    def micros(fn, reps=200):
        for _ in range(20):
            fn()
        best = float("inf")
        for _ in range(5):
            t = time.perf_counter()
            for _ in range(reps):
                fn()
            best = min(best, (time.perf_counter() - t) / reps)
        return best * 1e6

    cc = _case((1, 9, 9, 1, 75, 64), mask_kind="11ls")
    rows = []
    for name, dtype in (("float32", _C.float32), ("bfloat16", _C.bfloat16), ("float16", _C.float16)):
        q, k, v, mask = (to(cc[key], dtype) for key in ("q", "k", "v", "mt"))
        n, _ = _taken(lambda: _sdpa(q, k, v, mask))
        call = micros(lambda: _sdpa(q, k, v, mask))
        widen = micros(lambda: to(k, _C.float32)) if name != "float32" else 0.0
        narrow = micros(lambda: to(cc["q"], dtype)) if name != "float32" else 0.0
        rows.append(f"{name}: call {call:.1f} us (kernel calls {n}), widen key {widen:.1f} us, narrow a row {narrow:.1f} us")
        assert call > 0
    import platform
    print(f"    sdpa_decode: decode call at 9 heads, 75 cached, on {platform.machine()}: " + "; ".join(rows))


# --- agreement ----------------------------------------------------------------


def _tril_mask(l, s):
    """Upstream's `is_causal` as an explicit additive mask, upper-left aligned:
    key `j` of row `i` is `-inf` when `j > i`, else `0.0`; shape (1, 1, l, s)."""
    return [0.0 if j <= i else float("-inf") for i in range(l) for j in range(s)], (1, 1, l, s)


def test_is_causal_equals_the_explicit_causal_mask_bit_for_bit():
    """The eager prefill passes `is_causal` with no mask; under Dynamo tracing
    transformers builds the explicit mask instead (`_ignore_causal_mask_sdpa`
    returns False when tracing). Run 44913474385 found the two one ulp apart
    when only the second took the kernel (`tests/export/test_compile_qwen3_decode.py`,
    bit-exact). Both take it now, and they must answer the same bits; the
    causal answer is also within the bound of the float64 reference."""
    c = _counters()
    if not c["routed"]:
        _skip.skip("the decode kernel is not routed on this build (BLAS matmul)")
        return
    n = 0
    for shape in ((1, 4, 2, 6, 6, 16), (1, 2, 2, 8, 8, 32), (2, 3, 1, 3, 9, 8), (1, 1, 1, 1, 1, 5), (1, 2, 1, 5, 12, 13),
                  (1, 2, 1, 130, 140, 16)):
        b, h, hk, l, s, d = shape
        cc = _case(shape, seed=500 + n)
        mask, mshape = _tril_mask(l, s)
        calls_before = _counters()["calls"]
        causal_out, causal_lse = _sdpa(cc["q"], cc["k"], cc["v"], None, None, True)
        masked_out, masked_lse = _sdpa(cc["q"], cc["k"], cc["v"], _dense(mask, mshape), None, False)
        assert _counters()["calls"] - calls_before == 2, f"{shape}: both calls must take the kernel"
        assert _bits(_flat(causal_out)) == _bits(_flat(masked_out)), f"{shape}: is_causal and the explicit mask differ in the output"
        assert _bits(_flat(causal_lse)) == _bits(_flat(masked_lse)), f"{shape}: is_causal and the explicit mask differ in the logsumexp"
        cc["mask"], cc["mshape"] = mask, mshape
        _check_case(cc, got=(causal_out, causal_lse))
        n += 1
    print(f"    sdpa_decode: is_causal == the explicit upper-left mask bit for bit on {n} shapes, within the bound of float64")


def test_every_claimed_shape_agrees_with_float64_within_the_bound():
    """Passes on the general path too: it is the agreement guard, and the
    bound is what the kernel promises, not what it changes."""
    worst = 0.0
    n = 0
    for shape in _SHAPES:
        for mask_kind in (None, "b1ls", "bhls", "11ls"):
            worst = max(worst, _check_case(_case(shape, seed=10 + n, mask_kind=mask_kind)))
            n += 1
    print(f"    sdpa_decode: {n} cases, worst error / bound = {worst:.3f}")


def test_a_fully_masked_row_answers_zeros_as_upstream_does():
    c = _case((2, 2, 2, 2, 6, 8), mask_kind="row_masked")
    out_t, lse_t = _run_case(c)
    out, lse = _flat(out_t), _flat(lse_t)
    b, h, hk, l, s, d = c["shape"]
    for bi in range(b):
        for hi in range(h):
            for i in range(l):
                r = (bi * h + hi) * l + i
                row = out[r * d:(r + 1) * d]
                if i == 0:
                    assert row == [0.0] * d, (bi, hi, i, row)
                    assert lse[r] == 0.0, (bi, hi, i, lse[r])
                else:
                    assert all(math.isfinite(x) for x in row), (bi, hi, i, row)
                    assert math.isfinite(lse[r]), (bi, hi, i, lse[r])
    _check_case(c)


# --- the arithmetic -----------------------------------------------------------


def test_rows_are_independent_bit_for_bit():
    c = _counters()
    if not c["routed"]:
        _skip.skip("the decode kernel is not routed on this build (BLAS matmul)")
        return
    shape = (3, 4, 2, 3, 23, 16)
    b, h, hk, l, s, d = shape
    whole = _case(shape, seed=40, mask_kind="b1ls")
    n, (out_t, lse_t) = _taken(lambda: _run_case(whole))
    assert n == 1
    out, lse = _flat(out_t), _flat(lse_t)

    # batch by batch
    for bi in range(b):
        q1 = _dense(whole["qf"][bi * h * l * d:(bi + 1) * h * l * d], (1, h, l, d))
        k1 = _dense(whole["kf"][bi * hk * s * d:(bi + 1) * hk * s * d], (1, hk, s, d))
        v1 = _dense(whole["vf"][bi * hk * s * d:(bi + 1) * hk * s * d], (1, hk, s, d))
        m1 = _dense(whole["mask"][bi * l * s:(bi + 1) * l * s], (1, 1, l, s))
        o1, l1 = _sdpa(q1, k1, v1, m1)
        assert _bits(_flat(o1)) == _bits(out[bi * h * l * d:(bi + 1) * h * l * d]), f"batch {bi} output"
        assert _bits(_flat(l1)) == _bits(lse[bi * h * l:(bi + 1) * h * l]), f"batch {bi} logsumexp"

    # row by row, one batch
    bi = 1
    for i in range(l):
        qrows = []
        for hi in range(h):
            base = ((bi * h + hi) * l + i) * d
            qrows.extend(whole["qf"][base:base + d])
        q1 = _dense(qrows, (1, h, 1, d))
        k1 = _dense(whole["kf"][bi * hk * s * d:(bi + 1) * hk * s * d], (1, hk, s, d))
        v1 = _dense(whole["vf"][bi * hk * s * d:(bi + 1) * hk * s * d], (1, hk, s, d))
        m1 = _dense(whole["mask"][(bi * l + i) * s:(bi * l + i + 1) * s], (1, 1, 1, s))
        o1, l1 = _sdpa(q1, k1, v1, m1)
        o1f, l1f = _flat(o1), _flat(l1)
        for hi in range(h):
            r = (bi * h + hi) * l + i
            assert _bits(o1f[hi * d:(hi + 1) * d]) == _bits(out[r * d:(r + 1) * d]), f"row {i} head {hi}"
            assert _bits([l1f[hi]]) == _bits([lse[r]]), f"row {i} head {hi} logsumexp"
    print(f"    sdpa_decode: batch-{b} call == {b} batch-1 calls, {l}-row call == {l} one-row calls, bit for bit")


def test_grouped_query_heads_equal_the_repeated_cache_bit_for_bit():
    c = _counters()
    if not c["routed"]:
        _skip.skip("the decode kernel is not routed on this build (BLAS matmul)")
        return
    shape = (2, 6, 2, 2, 17, 32)
    b, h, hk, l, s, d = shape
    grouped = _case(shape, seed=50, mask_kind="bhls")
    n_rep = h // hk
    kr, vr = [], []
    for bi in range(b):
        for hi in range(h):
            kh = hi // n_rep
            base = (bi * hk + kh) * s * d
            kr.extend(grouped["kf"][base:base + s * d])
            vr.extend(grouped["vf"][base:base + s * d])
    o_g, l_g = _run_case(grouped)
    o_r, l_r = _sdpa(grouped["q"], _dense(kr, (b, h, s, d)), _dense(vr, (b, h, s, d)), grouped["mt"])
    assert _bits(_flat(o_g)) == _bits(_flat(o_r)), "grouped heads differ from the repeated cache"
    assert _bits(_flat(l_g)) == _bits(_flat(l_r)), "grouped heads differ from the repeated cache (logsumexp)"
    print(f"    sdpa_decode: {h} query heads over {hk} key/value heads == the repeated cache, bit for bit")


def test_a_row_is_the_same_alone_and_in_a_tile_for_every_key_count_and_head_size():
    """Three query heads on one key/value head are computed together, four keys at a time, and the values in blocks of keys
    (#609). Each has to be the row it is alone, whatever is left over: keys past the last four, a head size that is no
    multiple of eight, more keys than one block of values holds."""
    c = _counters()
    if not c["routed"]:
        _skip.skip("the decode kernel is not routed on this build (BLAS matmul)")
        return
    shapes = [(1, 9, 3, 1, s, d) for s in (1, 3, 4, 5, 63, 64, 65, 131) for d in (8, 20, 64)] + [(1, 3, 1, 1, 600, 128)]
    for n, shape in enumerate(shapes):
        b, h, hk, l, s, d = shape
        grouped = _case(shape, seed=609 + n, mask_kind="b1ls")
        out, lse = _run_case(grouped)
        out, lse = _flat(out), _flat(lse)
        q, k, v = _flat(grouped["q"]), grouped["kf"], grouped["vf"]
        for hi in range(h):
            kh = hi // (h // hk)
            heads = [_dense(k[kh * s * d:(kh + 1) * s * d], (1, 1, s, d)), _dense(v[kh * s * d:(kh + 1) * s * d], (1, 1, s, d))]
            o, e = _sdpa(_dense(q[hi * d:(hi + 1) * d], (1, 1, 1, d)), *heads, grouped["mt"])
            assert _bits(_flat(o)) == _bits(out[hi * d:(hi + 1) * d]), f"{shape}: head {hi}"
            assert _bits(_flat(e)) == _bits(lse[hi:hi + 1]), f"{shape}: head {hi}, logsumexp"


# --- subprocess measurements: thread count and the off switch -----------------

# The one-row shapes are a decode step of Qwen3-0.6B (2 query heads to a key/value
# head), Gemma 4 E4B (4), SmolLM2-135M (3) and a model that shares no heads.
_WORKER_SHAPES = ((4, 9, 3, 1, 74, 64), (1, 9, 3, 4, 300, 64), (2, 4, 2, 8, 33, 80), (1, 2, 2, 3, 7, 13),
                  (1, 16, 8, 1, 61, 128), (1, 8, 2, 1, 61, 256), (1, 9, 3, 1, 61, 64), (1, 8, 8, 1, 61, 64),
                  (1, 4, 2, 100, 100, 16), (2, 4, 4, 130, 139, 64))


def _worker():
    digests, values, lses, layouts = {}, {}, {}, {}
    before = _counters()
    for n, shape in enumerate(_WORKER_SHAPES):
        c = _case(shape, seed=300 + n, mask_kind="b1ls")
        out_t, lse_t = _run_case(c)
        key = "x".join(str(x) for x in shape)
        got = _flat(out_t)
        digests[key] = hashlib.sha256(_bits(got) + _bits(_flat(lse_t))).hexdigest()
        values[key] = got
        lses[key] = _flat(lse_t)
        # The pair's layout, which upstream lays out by the query's layout
        # (`tests/ops/test_elemstride.py` holds that against upstream; here
        # the kernel is held to the general path).
        layouts[key] = [list(out_t.shape), list(out_t.stride()), list(lse_t.shape), list(lse_t.stride())]
    after = _counters()
    print("@@JSON@@" + json.dumps({
        "digests": digests, "values": values, "lses": lses, "layouts": layouts,
        "calls": after["calls"] - before["calls"],
        "threaded_calls": after["threaded_calls"] - before["threaded_calls"],
        "counters": after,
    }))


def _run_worker(extra_env):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")])
    env.update(extra_env)
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker"],
                       env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError(f"worker {extra_env} failed (exit {p.returncode}):\n"
                             f"{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    line = [l for l in p.stdout.splitlines() if l.startswith("@@JSON@@")]
    assert line, f"worker {extra_env} printed no result:\n{p.stdout[-2000:]}"
    return json.loads(line[-1][len("@@JSON@@"):])


def test_thread_count_cannot_move_a_bit_and_the_switch_falls_back():
    c = _counters()
    if not c["routed"]:
        base = _run_worker({})
        assert base["calls"] == 0, ("a BLAS build routed the decode kernel", base["counters"])
        _skip.skip("the decode kernel is not routed on this build (BLAS matmul)")
        return
    default = _run_worker({})
    one_thread = _run_worker({"CANDLE_NUM_THREADS": "1"})
    split_all = _run_worker({"TORCHNATIVE_SDPA_DECODE_THREAD_MADDS": "0"})
    # How many threads there are decides whether heads that share keys are computed
    # four, two or one at a time.
    splits = {n: _run_worker({"TORCHNATIVE_SDPA_DECODE_THREAD_MADDS": "0", "CANDLE_NUM_THREADS": str(n)})
              for n in (2, 3, 5, 9)}
    by_row = _run_worker({"TORCHNATIVE_SDPA_DECODE_GROUP_TILES": "0"})
    by_tile = _run_worker({"TORCHNATIVE_SDPA_BLOCK_ROWS": "4"})
    assert by_tile["counters"]["prefill_blocks"] == 0 < default["counters"]["prefill_blocks"], default["counters"]
    switched_off = _run_worker({"TORCHNATIVE_SDPA_DECODE": "0"})

    n_shapes = len(_WORKER_SHAPES)
    assert default["calls"] == n_shapes, default["counters"]
    assert one_thread["calls"] == n_shapes, one_thread["counters"]
    assert one_thread["counters"]["threads"] == 1, one_thread["counters"]
    assert one_thread["threaded_calls"] == 0, one_thread["counters"]
    assert split_all["calls"] == n_shapes, split_all["counters"]
    if split_all["counters"]["threads"] > 1:
        # Every worker shape has at least two rows, so with the floor at 0 every call splits.
        assert split_all["threaded_calls"] == n_shapes, split_all["counters"]
    assert switched_off["calls"] == 0, switched_off["counters"]
    assert switched_off["counters"]["enabled"] is False, switched_off["counters"]

    for key in default["digests"]:
        assert default["digests"][key] == one_thread["digests"][key], f"{key}: one thread moved a bit"
        assert default["digests"][key] == split_all["digests"][key], f"{key}: a forced split moved a bit"
        assert default["digests"][key] == by_row["digests"][key], f"{key}: heads computed together moved a bit"
        assert default["digests"][key] == by_tile["digests"][key], f"{key}: a block of tiles moved a bit"
        for n, split in splits.items():
            assert split["counters"]["threads"] == n and split["threaded_calls"] == n_shapes, split["counters"]
            assert default["digests"][key] == split["digests"][key], f"{key}: {n} threads moved a bit"
        assert default["layouts"][key] == switched_off["layouts"][key], (
            f"{key}: the kernel's pair is laid out differently from the general path's: "
            f"kernel {default['layouts'][key]}, general path {switched_off['layouts'][key]}")
    for n, shape in enumerate(_WORKER_SHAPES):
        key = "x".join(str(x) for x in shape)
        c2 = _case(shape, seed=300 + n, mask_kind="b1ls")
        b, h, hk, l, s, d = shape
        ref_out, ref_lse, smax = _reference(c2["qf"], c2["kf"], c2["vf"], shape, c2["mask"], c2["mshape"])
        vmax = max(abs(x) for x in c2["vf"])
        bound = _bound(smax, d, s, vmax, sides=2)
        _assert_close(switched_off["values"][key], default["values"][key], bound, f"{key}: general path vs kernel")
        lmax = max((abs(x) for x in ref_lse if not math.isinf(x)), default=1.0)
        _assert_close(switched_off["lses"][key], default["lses"][key], bound * max(1.0, lmax),
                      f"{key}: general path vs kernel (logsumexp)")
    print(f"    sdpa_decode: {n_shapes} shapes, bits identical across 1/{default['counters']['threads']} "
          f"threads and a forced split; general path within the bound and laid out the same; threaded by default: "
          f"{default['threaded_calls']}/{n_shapes}")


_SDPA_PUBLIC = "aten.scaled_dot_product_attention.default"
_NEG = -3.4028234663852886e38  # torch.finfo(torch.float32).min, what transformers' masks use


def _gemstone_case():
    """#466's shapes: 9 query heads over 3 key/value heads, head dim 64,
    request A of 13 rows and request B of 11, packed as 24."""
    H, KV, D, A, B = 9, 3, 64, 13, 11
    L = A + B
    qf, kf, vf = _lcg(H * L * D, 466), _lcg(KV * L * D, 467), _lcg(KV * L * D, 468)

    def rows(flat, heads, n):  # the first n rows of every head of a (1, heads, L, D) tensor
        return [x for h in range(heads) for x in flat[(h * L) * D:(h * L + n) * D]]

    def causal(n, cols=None, off=0):
        cols = n if cols is None else cols
        return [0.0 if off <= j <= off + i else _NEG for i in range(n) for j in range(cols)]

    return dict(H=H, KV=KV, D=D, A=A, B=B, L=L, qf=qf, kf=kf, vf=vf, rows=rows, causal=causal)


def _public_sdpa(q, k, v, mask):
    """F.scaled_dot_product_attention(q, k, v, mask, scale=0.125, enable_gqa=True),
    the call transformers' sdpa attention makes for SmolLM2."""
    return _C._aten_dispatch(_SDPA_PUBLIC, q, k, v, mask, scale=0.125, enable_gqa=True)


def _rows_of(out_flat, heads, l_have, l_take, d):
    return [x for h in range(heads) for x in out_flat[(h * l_have) * d:(h * l_have + l_take) * d]]


def test_a_request_s_rows_do_not_depend_on_what_shares_the_call():
    """#466 (Gemstone S1.11): continuous batching packs two prefills into one
    attention call with a block-diagonal mask (`finfo.min` off the blocks).
    Request A's rows must have the same bits as A alone, whatever else shares
    the call. Three comparisons, as the issue states them:

      1. A alone (13 rows, 13 keys) vs A packed with B (24 rows, 24 keys);
      2. 13 query rows against 13 keys vs against 24 keys (11 extra masked);
      3. 13 keys, 13 query rows vs 24 query rows.

    Measured before the fix on upstream torch 2.15 and torchnative 0.1.0b11
    (the issue): 7.15e-07, 2.98e-07 and not equal. Not arch-restricted:
    the kernel's row limit (8) sends both prefills to the general path on
    every build.

    What this cannot find: speed, and masks other than additive float."""
    g = _gemstone_case()
    H, KV, D, A, B, L = g["H"], g["KV"], g["D"], g["A"], g["B"], g["L"]
    rows, causal = g["rows"], g["causal"]
    qA = _dense(rows(g["qf"], H, A), (1, H, A, D))
    kA = _dense(rows(g["kf"], KV, A), (1, KV, A, D))
    vA = _dense(rows(g["vf"], KV, A), (1, KV, A, D))
    q = _dense(g["qf"], (1, H, L, D))
    k = _dense(g["kf"], (1, KV, L, D))
    v = _dense(g["vf"], (1, KV, L, D))

    alone = _flat(_public_sdpa(qA, kA, vA, _dense(causal(A), (1, 1, A, A))))

    blk = [_NEG] * (L * L)
    for i in range(A):
        for j in range(A):
            blk[i * L + j] = 0.0 if j <= i else _NEG
    for i in range(B):
        for j in range(B):
            blk[(A + i) * L + A + j] = 0.0 if j <= i else _NEG
    packed = _rows_of(_flat(_public_sdpa(q, k, v, _dense(blk, (1, 1, L, L)))), H, L, A, D)

    padded = _flat(_public_sdpa(qA, k, v, _dense(causal(A, L), (1, 1, A, L))))

    mask24 = causal(A) + [0.0] * (B * A)
    more_rows = _rows_of(_flat(_public_sdpa(q, kA, vA, _dense(mask24, (1, 1, L, A)))), H, L, A, D)

    failures = []
    for what, got in (("1. alone (L=13) vs packed (L=24)", packed),
                      ("2. 13 keys vs 24 keys (11 extra masked)", padded),
                      ("3. 13 vs 24 query rows", more_rows)):
        bad = sum(1 for x, y in zip(alone, got) if _bits([x]) != _bits([y]))
        if bad:
            worst = max(abs(x - y) for x, y in zip(alone, got))
            failures.append(f"{what}: {bad} of {len(alone)} differ, max |diff| {worst:.3g}")
    assert not failures, "request A's rows depend on what shares the call: " + "; ".join(failures)
    print(f"    sdpa: request A's {len(alone)} outputs equal bit for bit alone, packed, "
          f"with masked keys and with more query rows")

def _prefill_rows_equal_one_row_calls(shape, mask_kind, causal, seed):
    """A prefill call of `shape` against its rows called one at a time, bit for
    bit; returns how many prefill tiles the call took (counter delta)."""
    b, h, hk, l, s, d = shape
    whole = _case(shape, seed=seed, mask_kind=mask_kind)
    before = _counters()
    out_t, lse_t = _sdpa(whole["q"], whole["k"], whole["v"], whole["mt"], None, causal)
    after = _counters()
    assert after["calls"] - before["calls"] == 1
    out, lse = _flat(out_t), _flat(lse_t)
    for bi in range(b):
        k1 = _dense(whole["kf"][bi * hk * s * d:(bi + 1) * hk * s * d], (1, hk, s, d))
        v1 = _dense(whole["vf"][bi * hk * s * d:(bi + 1) * hk * s * d], (1, hk, s, d))
        for i in range(l):
            qrows = []
            for hi in range(h):
                base = ((bi * h + hi) * l + i) * d
                qrows.extend(whole["qf"][base:base + d])
            q1 = _dense(qrows, (1, h, 1, d))
            if causal:
                # row i of the causal rule as the explicit mask entry
                m1 = _dense([0.0 if j <= i else float("-inf") for j in range(s)], (1, 1, 1, s))
            else:
                m1 = _dense(whole["mask"][i * s:(i + 1) * s], (1, 1, 1, s))
            o1, l1 = _sdpa(q1, k1, v1, m1)
            o1f, l1f = _flat(o1), _flat(l1)
            for hi in range(h):
                r = (bi * h + hi) * l + i
                assert _bits(o1f[hi * d:(hi + 1) * d]) == _bits(out[r * d:(r + 1) * d]), \
                    f"{shape} batch {bi} row {i} head {hi}"
                assert _bits([l1f[hi]]) == _bits([lse[r]]), f"{shape} batch {bi} row {i} head {hi} lse"
    return after["prefill_tiles"] - before["prefill_tiles"]


def test_a_prefill_takes_row_tiles_and_each_row_equals_its_one_row_call():
    """#467: from `PREFILL_ROWS` query rows a call computes several rows of one
    head per pass over the cache (for speed), each row in the stated order, so
    every row still equals its one-row call bit for bit. 37 rows leave a tail
    tile; 31 rows of a head with its own key/value head stay on the one-row
    path. The query heads that share a key/value head share tiles, decode
    included (one row per head), so a grouped-query call takes
    `ceil(n_rep * l / tile_rows)` tiles per (batch, key/value head)."""
    c = _counters()
    assert c["prefill_rows"] == 32, c
    assert c["tile_rows"] >= 2, c
    tiles = _prefill_rows_equal_one_row_calls((2, 3, 1, 37, 41, 24), "11ls", False, 70)
    per_head = -(-37 // c["tile_rows"])
    assert tiles == 2 * -(-3 * 37 // c["tile_rows"]), (tiles, per_head)
    tiles = _prefill_rows_equal_one_row_calls((1, 2, 2, 37, 37, 19), None, True, 71)
    assert tiles == 2 * per_head, tiles
    assert _prefill_rows_equal_one_row_calls((1, 2, 2, 31, 31, 16), "11ls", False, 72) == 0
    # Decode, nine query heads over three key/value heads: one tile per group.
    tiles = _prefill_rows_equal_one_row_calls((1, 9, 3, 1, 144, 64), "11ls", False, 73)
    assert tiles == 3 * -(-3 // c["tile_rows"]), tiles
    print(f"    sdpa_decode: 37-row prefills and grouped-query decode took {c['tile_rows']}-row tiles, every row == its one-row call bit for bit; 31 rows of an ungrouped head took none")


def test_a_long_prompt_goes_over_its_keys_in_blocks_and_each_row_equals_its_one_row_call():
    """#663: the tiles of up to 64 rows go over one part of the keys and values before any goes on to the next, here
    3 parts of 64 keys, or of 68 for a head size that is no multiple of eight. Two sequences, so that Apple takes
    this way too."""
    blocks = lambda: _counters()["prefill_blocks"]
    for n, (shape, mask_kind, causal) in enumerate((((2, 4, 4, 130, 139, 64), None, True), ((2, 8, 4, 70, 139, 60), "11ls", False))):
        before = blocks()
        tiles = _prefill_rows_equal_one_row_calls(shape, mask_kind, causal, 80 + n)
        b, h, hk, l, _, _ = shape
        assert tiles == b * hk * -(-(h // hk) * l // 4), (shape, tiles)
        assert 0 < blocks() - before < tiles, (shape, blocks() - before)


def test_only_a_long_prompt_of_one_sequence_on_apple_is_not_its_rows_bit_for_bit():
    """95 rows, and two sequences of 96, equal their one-row calls; 96 rows of one sequence are BLAS's products on
    Apple, within the float32 bound of `_bound` against float64 as every other shape, and the rows' bits elsewhere.
    A row that masks every key answers zeros there too, and the rows beside it do not."""
    apple = sys.platform in ("darwin", "ios")
    calls = lambda: _counters()["blas_calls"]
    before = calls()
    _prefill_rows_equal_one_row_calls((1, 2, 1, 95, 99, 16), None, True, 74)
    _prefill_rows_equal_one_row_calls((2, 2, 1, 96, 99, 16), None, True, 75)
    assert calls() == before, "BLAS took a call whose rows are to keep their bits"
    if apple:
        _check_case(_case((1, 2, 1, 96, 99, 16), seed=76, mask_kind="11ls"))
        assert calls() == before + 1
    else:
        _prefill_rows_equal_one_row_calls((1, 2, 1, 96, 99, 16), None, True, 76)
        assert calls() == before
    out = _flat(_run_case(_case((1, 2, 1, 96, 99, 16), seed=77, mask_kind="row_masked"))[0])
    for head in range(2):
        rows = out[head * 96 * 16:(head + 1) * 96 * 16]
        assert rows[:16] == [0.0] * 16 and all(any(rows[i:i + 16]) for i in range(16, len(rows), 16)), rows[:32]
        assert all(map(math.isfinite, rows))


def test_one_vector_exp_serves_rows_and_tiles_and_a_masked_key_weighs_zero():
    """#467: both paths take the kernel's own polynomial exp (vector lanes and
    the scalar twin answer the same bits), so the row and tile paths still
    agree bit for bit; a masked key's weight is exactly zero, so a huge value
    row behind it cannot leak into the output."""
    c = _counters()
    assert c["exp"].startswith("polynomial"), c["exp"]
    for l in (1, 3, 40):
        b, h, hk, s, d = 1, 2, 1, 37, 16
        q = _dense(_lcg(b * h * l * d, 90), (b, h, l, d))
        k = _dense(_lcg(b * hk * s * d, 91), (b, hk, s, d))
        vf = _lcg(b * hk * s * d, 92)
        mask = [0.0] * (l * s)
        for i in range(l):
            mask[i * s + 5] = float("-inf")
        for e in range(d):
            vf[5 * d + e] = 1e30
        out, _ = _sdpa(q, k, _dense(vf, (b, hk, s, d)), _dense(mask, (1, 1, l, s)))
        worst = max(abs(x) for x in _flat(out))
        assert worst < 10.0, (l, worst)
    print(f"    sdpa_decode: exp = {c['exp']}; a masked key with value 1e30 leaks nothing at 1, 3 and 40 rows")


def _tail_case(l, h, hk, s, d, ends, seed, fill):
    """One call whose mask row i is 0 up to ends[i] keys and `fill` after."""
    q = _dense(_lcg(h * l * d, seed), (1, h, l, d))
    k = _dense(_lcg(hk * s * d, seed + 1), (1, hk, s, d))
    v = _dense(_lcg(hk * s * d, seed + 2), (1, hk, s, d))
    mask = []
    for i in range(l):
        mask += [0.0] * ends[i % len(ends)] + [fill] * (s - ends[i % len(ends)])
    out, lse = _sdpa(q, k, v, _dense(mask, (1, 1, l, s)))
    return _bits(_flat(out)) + _bits(_flat(lse))


def test_keys_past_a_minus_inf_mask_tail_are_skipped_bit_for_bit():
    """Issue #505: a static cache's unfilled tail is masked with -inf and not
    read. A tail of -1e30 is finite, so nothing is skipped, and its weights are
    exactly 0 too: the two calls must agree bit for bit. Rows that end at
    different keys keep the longest of their tile (issue #572: a causal prompt
    reads about half its keys); a -inf in the middle skips nothing."""
    for l, h, hk, ends in [(1, 9, 3, [70]), (1, 4, 4, [1]), (3, 6, 2, [10, 20, 15]), (40, 4, 2, [33, 7]),
                             (128, 9, 3, list(range(1, 129))), (37, 4, 4, list(range(100, 137)))]:
        s, d = 144, 16
        a = _tail_case(l, h, hk, s, d, ends, 70 + l, float("-inf"))
        b = _tail_case(l, h, hk, s, d, ends, 70 + l, -1e30)
        assert a == b, (l, h, hk, ends)
    q = _dense(_lcg(2 * 8, 80), (1, 2, 1, 8))
    k = _dense(_lcg(2 * 30 * 8, 81), (1, 2, 30, 8))
    v = _dense(_lcg(2 * 30 * 8, 82), (1, 2, 30, 8))
    for fill in (float("-inf"), -1e30):
        mask = [0.0] * 30
        mask[4] = mask[5] = fill
        got = _bits(_flat(_sdpa(q, k, v, _dense(mask, (1, 1, 1, 30)))[0]))
        if fill == -1e30:
            assert got == ref, "a -inf in the middle changed the answer"
        ref = got


def test_keys_a_sliding_window_left_behind_are_skipped_bit_for_bit():
    """In front of the first key some row keeps. -1e30 skips nothing and weighs 0 too; a NaN
    in a skipped value shows that it is not read. For a long prompt on Apple the two are near."""
    s, d = 144, 16
    apple = sys.platform in ("darwin", "ios")
    for l, h, hk, first in [(1, 9, 3, 70), (1, 4, 4, 143), (5, 6, 2, 20), (40, 4, 2, 90), (95, 9, 3, 3), (128, 9, 3, 3)]:
        q, k = _dense(_lcg(h * l * d, 90 + l), (1, h, l, d)), _dense(_lcg(hk * s * d, 91 + l), (1, hk, s, d))
        values = _lcg(hk * s * d, 92 + l)
        got, floats = [], []
        for fill in (float("-inf"), -1e30):
            mask = [fill if j < min(first + i, s - 1) else 0.0 for i in range(l) for j in range(s)]
            out, lse = _sdpa(q, k, _dense(values, (1, hk, s, d)), _dense(mask, (1, 1, l, s)))
            got.append((_bits(_flat(out)), _bits(_flat(lse))))
            floats.append((_flat(out), _flat(lse)))
            if fill == -1e30:
                break
            holed = [float("nan") if at // d % s < first else x for at, x in enumerate(values)]
            assert _bits(_flat(_sdpa(q, k, _dense(holed, (1, hk, s, d)), _dense(mask, (1, 1, l, s)))[0])) == got[0][0]
        if l < 96 or not apple:
            assert got[0] == got[1], (l, h, hk, first)
        else:  # BLAS's products over fewer keys: near, as with `_bound` everywhere. All operands are within 1.
            for skipped, read in zip(*floats):
                _assert_close(skipped, read, _bound(math.sqrt(d), d, s, 1.0, sides=2), (l, h, hk, first))


def test_an_all_minus_inf_mask_reads_every_key_and_answers_nan():
    q = _dense(_lcg(4 * 8, 83), (1, 4, 1, 8))
    k = _dense(_lcg(2 * 12 * 8, 84), (1, 2, 12, 8))
    v = _dense(_lcg(2 * 12 * 8, 85), (1, 2, 12, 8))
    out, lse = _sdpa(q, k, v, _dense([float("-inf")] * 12, (1, 1, 1, 12)))
    assert all(math.isnan(x) for x in _flat(out)), _flat(out)
    assert all(math.isnan(x) for x in _flat(lse)), _flat(lse)


def test_a_nan_in_a_skipped_value_row_is_not_read():
    """What `is_causal` does past the diagonal: a skipped row is never read."""
    q = _dense(_lcg(2 * 8, 86), (1, 2, 1, 8))
    k = _dense(_lcg(2 * 10 * 8, 87), (1, 2, 10, 8))
    vf = _lcg(2 * 10 * 8, 88)
    for hk in range(2):
        for e in range(8):
            vf[(hk * 10 + 9) * 8 + e] = float("nan")
    mask = [0.0] * 9 + [float("-inf")]
    out, _ = _sdpa(q, k, _dense(vf, (1, 2, 10, 8)), _dense(mask, (1, 1, 1, 10)))
    assert all(math.isfinite(x) for x in _flat(out)), _flat(out)


def _main():
    items = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    return _skip.run_tests(items, "ops/test_sdpa_decode")


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker()
    else:
        raise SystemExit(1 if _main() else 0)
