"""The decode-shaped `aten.mm` takes the skinny kernel, and the kernel computes
what `skinny_gemm.rs` says it computes (docs/perf/MM_DECODE.md).

`F.linear` at decode time is `(rows, k) @ t(weight)` with `rows` of 1 to 4
(`bootstrap.py::linear` lowers it to `t, view, mm, _unsafe_view`). On a
`gemm`-backed build that `mm` ran on one thread for every projection below the
GEMM threading threshold, and in a 16-row microkernel tile with 4 rows of
data. `torchnative/rust/torch_c/src/skinny_gemm.rs` streams the weight once,
split across candle's barrier pool by columns, and this file pins:

  * *routing*: the kernel is taken exactly for the operands it claims (rows
    1..8, depth >= 32, contiguous lhs rows, contiguous rhs columns, float32,
    CPU) and for nothing else, read from `_C._skinny_gemm_counters()` -- a
    counter, because a right answer is no evidence of which kernel gave it
    (AGENTS.md §16);
  * *agreement*: within the golden harness's scale-aware GEMM bound of a
    float64 reference (`tests/golden/cases.py`, `_gemm_scale_check`), the same
    grade upstream meets at these depths;
  * *the stated arithmetic*: an element depends on its row and column only, so
    an m-row call equals the m one-row calls bit for bit, and the thread count
    cannot move a bit (measured in subprocesses with `CANDLE_NUM_THREADS` and
    `TORCHNATIVE_SKINNY_GEMM_THREAD_BYTES`);
  * *the instruction set*: the AVX-512 body keeps the 8-partial-sum arithmetic
    (two columns per 512-bit register), so on a CPU that has it the digests of
    the default run and of a `TORCHNATIVE_SKINNY_GEMM_SIMD=avx2` run are equal,
    and the test prints which body each ran. On a CPU without AVX-512 the test
    skips by name: that path is then not exercised, and the skip says so;
  * *the thread policy*: `TORCHNATIVE_SKINNY_GEMM_THREADS` sets the pool size,
    `CANDLE_NUM_THREADS` is honoured, and the counters name the rule that
    chose the number;
  * *the off switch*: `TORCHNATIVE_SKINNY_GEMM=0` routes nothing and the
    general path's answer is within the same bound of the kernel's.

On an x86 BLAS build (MKL) the kernel is built but not routed; the routing
test then asserts that nothing was taken, and the tests that need the kernel
skip by name. aarch64 is routed on every build, Accelerate included (#464).

What this file cannot find: speed. Whether the kernel is faster is the
bench's claim (`tests/bench/bench_skinny_mm.py`), measured in CI, alone.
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

# Golden's float32 GEMM bound (`tests/golden/cases.py`): C * u_acc * sqrt(k)
# for the accumulation plus 2 * u_out for the final rounding, scaled by the
# largest reference magnitude.
_GEMM_ERROR_CONSTANT = 4.0
_U32 = 2.0 ** -24

_DECODE_K = 576


def _dense(values, shape):
    return _C._tensor_from_flat(list(values), list(shape), dtype=_C.float32)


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
    """White noise in [-1, 1), already representable in float32, the same on
    every run so a failure can be bisected (golden's `_gemm_lcg` shape)."""
    out = []
    x = seed
    for _ in range(n):
        x = (x * 1103515245 + 12345) % (1 << 31)
        v = (x >> 7) / float(1 << 23) - 1.0  # 24 significant bits: exact in f32
        out.append(v)
    return out


def _t(w):
    return _C._aten_dispatch("aten.t.default", w)


def _mm(a, b):
    return _C._aten_dispatch("aten.mm.default", a, b)


def _counters():
    return _C._skinny_gemm_counters()


def _reference(x, w, m, k, n):
    """`x` is m x k row-major, `w` is n x k row-major (the weight), both lists
    of floats; the product `x @ w.T` in float64, row-major."""
    out = []
    for i in range(m):
        xi = x[i * k:(i + 1) * k]
        for j in range(n):
            wj = w[j * k:(j + 1) * k]
            s = 0.0
            for a, b in zip(xi, wj):
                s += a * b
            out.append(s)
    return out


def _assert_within_gemm_bound(got, ref, k, what, sides=1):
    """`sides=1` compares a float32 result with the float64 reference; `sides=2`
    compares two float32 results, each within the bound of that reference, so
    their difference may reach twice it."""
    assert len(got) == len(ref), (what, len(got), len(ref))
    scale = max((abs(v) for v in ref), default=0.0)
    bound = sides * (_GEMM_ERROR_CONSTANT * _U32 * math.sqrt(k) + 2.0 * _U32) * scale
    worst = 0.0
    worst_at = -1
    for idx, (g, r) in enumerate(zip(got, ref)):
        d = abs(g - r)
        if d > worst:
            worst, worst_at = d, idx
    assert worst <= bound, (
        f"{what}: max|d|={worst:.4g} at element {worst_at} exceeds the GEMM bound "
        f"{bound:.4g} (k={k}, |ref|max={scale:.4g}); an accumulation difference, "
        f"not rounding"
    )
    return worst, bound


def _case(m, k, n, seed=1):
    x = _lcg(m * k, seed)
    w = _lcg(n * k, seed + 1)
    return x, w, _dense(x, [m, k]), _dense(w, [n, k])


# --- routing ------------------------------------------------------------------


def test_counters_name_the_build():
    c = _counters()
    for key in ("built", "routed", "enabled", "calls", "threaded_calls", "threads",
                "thread_bytes", "max_rows", "min_depth", "lanes", "simd",
                "threads_source", "share_bytes", "simd_best_available"):
        assert key in c, (key, c)
    assert c["built"] is True
    assert isinstance(c["routed"], bool) and isinstance(c["enabled"], bool)
    assert isinstance(c["calls"], int) and c["calls"] >= 0
    assert c["threaded_calls"] <= c["calls"]
    assert c["threads"] >= 1
    assert c["max_rows"] == 8 and c["min_depth"] == 32 and c["lanes"] == 8
    assert isinstance(c["simd"], str) and c["simd"]
    assert isinstance(c["threads_source"], str) and c["threads_source"]
    assert isinstance(c["simd_best_available"], str) and c["simd_best_available"]
    print(f"    skinny_gemm: routed={c['routed']} enabled={c['enabled']} "
          f"threads={c['threads']} ({c['threads_source']}) thread_bytes={c['thread_bytes']} "
          f"share_bytes={c['share_bytes']} simd={c['simd']} "
          f"(best this cpu: {c['simd_best_available']})")


def _taken(fn):
    before = _counters()["calls"]
    out = fn()
    return _counters()["calls"] - before, out


def test_the_decode_shape_takes_the_kernel_exactly_when_claimed():
    c = _counters()
    expect = 1 if (c["routed"] and c["enabled"]) else 0
    n = 192
    for m in range(1, 9):
        x, w, xt, wt = _case(m, _DECODE_K, n, seed=10 + m)
        taken, out = _taken(lambda: _mm(xt, _t(wt)))
        assert taken == expect, (f"rows={m}: the kernel was taken {taken} times, "
                                 f"expected {expect} (routed={c['routed']})")
        _assert_within_gemm_bound(_flat(out), _reference(x, w, m, _DECODE_K, n),
                                  _DECODE_K, f"rows={m}")

    # Not claimed: nine rows, a depth below MIN_DEPTH, a plain row-major rhs
    # (its columns are not contiguous), and an lhs whose rows are not
    # contiguous. Each still has to be right, through the general path.
    x, w, xt, wt = _case(9, _DECODE_K, n, seed=30)
    taken, out = _taken(lambda: _mm(xt, _t(wt)))
    assert taken == 0, f"nine rows took the kernel {taken} times"
    _assert_within_gemm_bound(_flat(out), _reference(x, w, 9, _DECODE_K, n), _DECODE_K, "rows=9")

    x, w, xt, wt = _case(4, 31, n, seed=31)
    taken, out = _taken(lambda: _mm(xt, _t(wt)))
    assert taken == 0, f"depth 31 took the kernel {taken} times"
    _assert_within_gemm_bound(_flat(out), _reference(x, w, 4, 31, n), 31, "k=31")

    x, w, xt, _ = _case(4, _DECODE_K, n, seed=32)
    # The same product with the weight stored (k, n) row-major: rhs_rs == n.
    w_kn = [0.0] * (_DECODE_K * n)
    for j in range(n):
        for t in range(_DECODE_K):
            w_kn[t * n + j] = w[j * _DECODE_K + t]
    taken, out = _taken(lambda: _mm(xt, _dense(w_kn, [_DECODE_K, n])))
    assert taken == 0, f"a row-major rhs took the kernel {taken} times"
    _assert_within_gemm_bound(_flat(out), _reference(x, w, 4, _DECODE_K, n), _DECODE_K, "rhs (k, n)")

    x, w, _, wt = _case(4, _DECODE_K, n, seed=33)
    # The lhs as a transposed view of its own transpose: rows have stride 1.
    x_km = [0.0] * (_DECODE_K * 4)
    for i in range(4):
        for t in range(_DECODE_K):
            x_km[t * 4 + i] = x[i * _DECODE_K + t]
    taken, out = _taken(lambda: _mm(_t(_dense(x_km, [_DECODE_K, 4])), _t(wt)))
    assert taken == 0, f"a column-strided lhs took the kernel {taken} times"
    _assert_within_gemm_bound(_flat(out), _reference(x, w, 4, _DECODE_K, n), _DECODE_K, "lhs t()")


def test_the_fold_path_of_linear_reaches_the_kernel():
    """`F.linear` does not call `mm` directly: `bootstrap.py::linear` emits
    `matmul(input, t(weight))` and `_cia_matmul` folds `(batch, 1, k)` into
    `(batch, k)` before `mm`. The counter has to move through that door too,
    or the decode path is not the one this kernel sits on."""
    c = _counters()
    expect = 1 if (c["routed"] and c["enabled"]) else 0
    batch, n = 4, 1536
    x, w, _, wt = _case(batch, _DECODE_K, n, seed=40)
    x3 = _dense(x, [batch, 1, _DECODE_K])
    taken, out = _taken(lambda: _C._aten_dispatch("aten.matmul.default", x3, _t(wt)))
    assert taken == expect, (f"matmul (batch, 1, k) x t(weight) took the kernel {taken} "
                             f"times, expected {expect}")
    assert list(out.shape) == [batch, 1, n], out.shape
    _assert_within_gemm_bound(_flat(out), _reference(x, w, batch, _DECODE_K, n),
                              _DECODE_K, "matmul fold")


# --- agreement ----------------------------------------------------------------


def _to(t, dtype):
    return _C._aten_dispatch("aten._to_copy.default", t, dtype=dtype)


def test_a_reduced_precision_decode_reads_its_weight_in_place():
    """#475: a `bfloat16` or `float16` decode `mm` against `t(weight)` takes the
    kernel on its own operands (the `reduced_calls` counter), widening one
    block of weight columns at a time, instead of first writing the whole
    weight out as `float32`. Widening is exact, so the answer is the old one bit
    for bit: the `float32` product of the widened operands, narrowed once."""
    c = _counters()
    if not (c["routed"] and c["enabled"]):
        _skip.skip("the skinny kernel is not routed on this build (BLAS matmul)")
        return
    n = 1536
    for dtype in (_C.bfloat16, _C.float16):
        for m in (1, 4):
            x, w, xt, wt = _case(m, _DECODE_K, n, seed=60 + m)
            xr, wr = _to(xt, dtype), _to(wt, dtype)
            want = _to(_mm(_to(xr, _C.float32), _t(_to(wr, _C.float32))), dtype)
            before = _counters()
            got = _mm(xr, _t(wr))
            after = _counters()
            assert after["reduced_calls"] - before["reduced_calls"] == 1, (dtype, m, before, after)
            assert after["calls"] - before["calls"] == 1, (dtype, m)
            assert got.dtype == dtype, got.dtype
            assert _flat(got) == _flat(want), f"{dtype} rows={m}: not the widened float32 product"
    # through F.linear's door: matmul((batch, 1, k), t(weight)) folds to mm
    x, w, _, wt = _case(4, _DECODE_K, n, seed=70)
    x3 = _to(_dense(x, [4, 1, _DECODE_K]), _C.bfloat16)
    before = _counters()["reduced_calls"]
    _C._aten_dispatch("aten.matmul.default", x3, _t(_to(wt, _C.bfloat16)))
    assert _counters()["reduced_calls"] - before == 1
    print("    skinny_gemm: bfloat16 and float16 decode mm read the weight in place, "
          "bit for bit the widened float32 product")


def test_x86_bfloat16_weight_is_widened_inside_the_simd_body():
    """#475: on x86 with the AVX2 or AVX-512 body, a `bfloat16` weight is read
    by the SIMD body itself (bf16 lanes widened in registers, no block buffer),
    which the `reduced_fused_calls` counter names. Widening is exact and the
    fused body keeps the f32 body's order, so the bits are still the widened
    float32 product, checked on ragged shapes: odd depths, and column counts
    that are not a multiple of the lane width or of the four-column group.
    `float16` keeps the block path, so it must not move the fused counter.
    Skips by name off x86 and where neither body is selected."""
    import platform

    c = _counters()
    if not (c["routed"] and c["enabled"]):
        _skip.skip("the skinny kernel is not routed on this build (BLAS matmul)")
        return
    if platform.machine().lower() not in ("x86_64", "amd64", "i686", "x86"):
        _skip.skip(f"not x86 ({platform.machine()}); the fused bf16 body is x86-only")
        return
    if not c["simd"].startswith(("avx2", "avx512")):
        _skip.skip(f"no AVX2/AVX-512 body selected (simd: {c['simd']!r})")
        return
    seed = 300
    shapes = 0
    for m in (1, 3, 8):
        for k in (_DECODE_K, 33, 577, 41):
            for n in (1, 5, 13, 1537):
                seed += 1
                x, w, xt, wt = _case(m, k, n, seed=seed)
                xr, wr = _to(xt, _C.bfloat16), _to(wt, _C.bfloat16)
                want = _to(_mm(_to(xr, _C.float32), _t(_to(wr, _C.float32))), _C.bfloat16)
                before = _counters()
                got = _mm(xr, _t(wr))
                after = _counters()
                assert after["calls"] - before["calls"] == 1, (m, k, n, "not routed")
                shapes += 1
                assert after["reduced_fused_calls"] - before["reduced_fused_calls"] == 1, (
                    m, k, n, before, after)
                assert _flat(got) == _flat(want), f"bf16 m={m} k={k} n={n}: fused body moved a bit"
    x, w, xt, wt = _case(4, _DECODE_K, 1536, seed=399)
    before = _counters()["reduced_fused_calls"]
    _mm(_to(xt, _C.float16), _t(_to(wt, _C.float16)))
    assert _counters()["reduced_fused_calls"] == before, "float16 claimed the fused bf16 body"
    print(f"    skinny_gemm: bfloat16 weight widened in the {c['simd']!r} body on {shapes} shapes, "
          f"bit for bit the widened float32 product")


def test_every_claimed_shape_agrees_with_float64_within_the_gemm_bound():
    """Depths that are and are not multiples of the 8-lane block, one column,
    a column count that leaves a tail after the thread split, and SmolLM2's
    real projections. This test passes on the general path too; it is the
    agreement guard, not the red test."""
    seed = 100
    worst_ratio = 0.0
    for m in (1, 4, 8):
        for k in (32, 33, 40, 577):
            for n in (1, 3, 11):
                seed += 1
                x, w, xt, wt = _case(m, k, n, seed)
                got = _flat(_mm(xt, _t(wt)))
                worst, bound = _assert_within_gemm_bound(got, _reference(x, w, m, k, n), k,
                                                         f"m={m} k={k} n={n}")
                worst_ratio = max(worst_ratio, worst / bound if bound else 0.0)
    for m, k, n, name in ((1, 576, 192, "k/v_proj"), (4, 576, 576, "q/o_proj"),
                          (4, 576, 1536, "gate/up_proj"), (4, 1536, 576, "down_proj")):
        seed += 1
        x, w, xt, wt = _case(m, k, n, seed)
        got = _flat(_mm(xt, _t(wt)))
        worst, bound = _assert_within_gemm_bound(got, _reference(x, w, m, k, n), k, name)
        worst_ratio = max(worst_ratio, worst / bound if bound else 0.0)
    print(f"    skinny_gemm: worst error / bound = {worst_ratio:.3f}")


def test_rows_are_independent_bit_for_bit():
    """The stated arithmetic: an element is one lane-split dot product of its
    row and column, whatever the other rows are. The general path does not
    promise this (`gemm` sends one row to a gemv kernel and more to the
    blocked GEMM), so this is asserted only where the kernel is routed."""
    c = _counters()
    if not (c["routed"] and c["enabled"]):
        _skip.skip("the skinny kernel is not routed on this build (BLAS matmul)")
        return
    checked = 0
    for k in (_DECODE_K, 577):
        for n in (192, 11):
            for m in (2, 3, 4, 8):
                x, w, xt, wt = _case(m, k, n, seed=200 + m + k + n)
                batched = _flat(_mm(xt, _t(wt)))
                rows = []
                for i in range(m):
                    rows += _flat(_mm(_dense(x[i * k:(i + 1) * k], [1, k]), _t(wt)))
                if _bits(batched) != _bits(rows):
                    bad = [j for j in range(m * n) if _bits([batched[j]]) != _bits([rows[j]])]
                    raise AssertionError(
                        f"m={m} k={k} n={n}: {len(bad)} of {m * n} elements differ between "
                        f"the m-row call and one-row calls; first at row {bad[0] // n}, "
                        f"col {bad[0] % n}: {batched[bad[0]]!r} vs {rows[bad[0]]!r}")
            checked += m * n
    print(f"    skinny_gemm: m-row call == one-row calls bit for bit, {checked} elements")



def test_arm64_decode_rows_are_batch_invariant_on_every_build():
    """arm64 float32 decode GEMM is batch-invariant: row i of an m-row
    `x @ t(W)` has the same bits as the one-row call on row i, for m up to
    MAX_ROWS (8), whatever the BLAS. This is the NEON counterpart of
    #419's x86 kernel: every row is reduced in one fixed order.

    The test above skips wherever the kernel is not routed. That skip is
    exactly the hole on Apple: with Accelerate, one row and m rows take
    different BLAS paths. Measured on this Mac (M-series, shim of 9984e867):
    15 of 15 decode shapes differed, in about 95% of their elements. So on
    aarch64 this test does not skip on routing. Other architectures skip by
    name, because x86 is covered by the test above.

    It cannot find a slow kernel. Speed is tests/bench/bench_skinny_mm.py."""
    import platform

    if platform.machine().lower() not in ("arm64", "aarch64"):
        _skip.skip(f"not arm64 ({platform.machine()}); x86 is covered by test_rows_are_independent_bit_for_bit")
        return
    checked, failures = 0, []
    # (k, n): issue #464's SmolLM2-135M projections and lm_head, plus 1024 x 192.
    shapes = ((576, 576), (576, 1536), (1536, 576), (576, 49152), (1024, 192))
    for k, n in shapes:
        for m in (2, 3, 4, 8):
            x, w, xt, wt = _case(m, k, n, seed=300 + m + k + n)
            batched = _flat(_mm(xt, _t(wt)))
            rows = []
            for i in range(m):
                rows += _flat(_mm(_dense(x[i * k:(i + 1) * k], [1, k]), _t(wt)))
            bad = sum(1 for j in range(m * n) if _bits([batched[j]]) != _bits([rows[j]]))
            if bad:
                failures.append(f"m={m} k={k} n={n}: {bad} of {m * n}")
            checked += m * n
    assert not failures, (f"{len(failures)} of {len(shapes) * 4} arm64 decode shapes are not batch-invariant "
                          f"(elements differing between the m-row call and one-row calls): "
                          + "; ".join(failures[:6]))
    print(f"    skinny_gemm: arm64 m-row call == one-row calls bit for bit, {checked} elements")

# --- subprocess measurements: thread count and the off switch -----------------

# The last four leave tails on purpose for the AVX-512 body: a column count that
# is not a multiple of its group of four (5, 7, 13, 2) and depths that are not
# a multiple of the 8-lane block (35, 33, 100: tails of 3, 1, 4).
_WORKER_SHAPES = ((1, 576, 192), (4, 576, 576), (4, 576, 1536), (3, 1536, 576), (8, 577, 11),
                  (1, 35, 2), (2, 40, 5), (5, 33, 7), (7, 100, 13))


def _worker():
    """Compute the worker shapes, print their bits' digest and the counters."""
    digests = {}
    values = {}
    before = _counters()
    for m, k, n in _WORKER_SHAPES:
        x, w, xt, wt = _case(m, k, n, seed=300 + m + k)
        got = _flat(_mm(xt, _t(wt)))
        digests[f"{m}x{k}x{n}"] = hashlib.sha256(_bits(got)).hexdigest()
        values[f"{m}x{k}x{n}"] = got
    after = _counters()
    print("@@JSON@@" + json.dumps({
        "digests": digests,
        "values": values,
        "calls": after["calls"] - before["calls"],
        "threaded_calls": after["threaded_calls"] - before["threaded_calls"],
        "counters": after,
    }))


def _run_worker(extra_env):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [p for p in sys.path if p] + [env.get("PYTHONPATH", "")])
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
        assert base["calls"] == 0, (
            "a BLAS build routed the skinny kernel", base["counters"])
        _skip.skip("the skinny kernel is not routed on this build (BLAS matmul)")
        return
    default = _run_worker({})
    one_thread = _run_worker({"CANDLE_NUM_THREADS": "1"})
    split_all = _run_worker({"TORCHNATIVE_SKINNY_GEMM_THREAD_BYTES": "0",
                             "TORCHNATIVE_SKINNY_GEMM_SHARE_BYTES": "0"})
    switched_off = _run_worker({"TORCHNATIVE_SKINNY_GEMM": "0"})

    n_shapes = len(_WORKER_SHAPES)
    assert default["calls"] == n_shapes, default["counters"]
    assert one_thread["calls"] == n_shapes, one_thread["counters"]
    assert one_thread["threaded_calls"] == 0, one_thread["counters"]
    assert one_thread["counters"]["threads"] == 1, one_thread["counters"]
    assert split_all["calls"] == n_shapes, split_all["counters"]
    if split_all["counters"]["threads"] > 1:
        # Every worker shape has at least `threads` columns on a hosted runner
        # (the fewest is 2), so with the byte floor and share at 0 every call splits.
        assert split_all["threaded_calls"] == n_shapes, split_all["counters"]
    assert switched_off["calls"] == 0, switched_off["counters"]
    assert switched_off["counters"]["enabled"] is False, switched_off["counters"]

    for key in default["digests"]:
        assert default["digests"][key] == one_thread["digests"][key], (
            f"{key}: one thread and {default['counters']['threads']} threads gave "
            f"different bits")
        assert default["digests"][key] == split_all["digests"][key], (
            f"{key}: splitting every call changed the bits")
    for m, k, n in _WORKER_SHAPES:
        key = f"{m}x{k}x{n}"
        _assert_within_gemm_bound(default["values"][key], switched_off["values"][key], k,
                                  f"{key}: kernel vs general path", sides=2)
    print(f"    skinny_gemm: {n_shapes} shapes, bits identical across 1/"
          f"{default['counters']['threads']} threads and a forced split; "
          f"general path within the bound; threaded by default: "
          f"{default['threaded_calls']}/{n_shapes}")


def test_avx512_path_is_bit_identical_to_avx2_when_the_cpu_has_it():
    """The AVX-512 body is a different instruction sequence for the same
    arithmetic, so the bits must be the AVX2 body's. Compared in subprocesses
    on the worker shapes, which include column and depth tails. Skips by name
    (and says what the CPU has) where AVX-512 is absent, because the path was
    then not run."""
    c = _counters()
    if not c["routed"]:
        _skip.skip("the skinny kernel is not routed on this build (BLAS matmul)")
        return
    best = c["simd_best_available"]
    if not best.startswith("avx512"):
        print(f"    skinny_gemm: AVX-512 path NOT exercised, this cpu's best body is {best!r}")
        _skip.skip(f"no AVX-512 on this cpu (best body: {best})")
        return
    default = _run_worker({})
    avx2 = _run_worker({"TORCHNATIVE_SKINNY_GEMM_SIMD": "avx2"})
    forced = _run_worker({"TORCHNATIVE_SKINNY_GEMM_SIMD": "avx512",
                          "TORCHNATIVE_SKINNY_GEMM_THREAD_BYTES": "0",
                          "TORCHNATIVE_SKINNY_GEMM_SHARE_BYTES": "0"})
    assert default["counters"]["simd"].startswith("avx512"), default["counters"]
    assert forced["counters"]["simd"].startswith("avx512"), forced["counters"]
    assert avx2["counters"]["simd"] == "avx2+fma", avx2["counters"]
    for key in default["digests"]:
        assert default["digests"][key] == avx2["digests"][key], (
            f"{key}: the AVX-512 body and the AVX2 body gave different bits")
        assert forced["digests"][key] == avx2["digests"][key], (
            f"{key}: the AVX-512 body with every call split gave different bits")
    print(f"    skinny_gemm: bodies {default['counters']['simd']!r} and "
          f"{avx2['counters']['simd']!r} agree bit for bit on {len(default['digests'])} shapes")


def test_neon_body_is_bit_identical_to_the_portable_fma_body():
    """#464: the explicit NEON body (vfmaq_f32, lanes 0-3 and 4-7 in two
    registers, several columns per pass) is a different instruction sequence
    for the portable body's arithmetic, so its bits must be the portable
    body's. TORCHNATIVE_SKINNY_GEMM_SIMD=portable selects the portable
    fused body on aarch64. Compared in subprocesses on the worker shapes,
    which include column and depth tails. Skips by name off arm64.

    It cannot find a slow body. Speed is tests/bench/bench_skinny_mm.py."""
    import platform

    if platform.machine().lower() not in ("arm64", "aarch64"):
        _skip.skip(f"not arm64 ({platform.machine()}); the NEON body is not built here")
        return
    default = _run_worker({})
    portable = _run_worker({"TORCHNATIVE_SKINNY_GEMM_SIMD": "portable"})
    split = _run_worker({"TORCHNATIVE_SKINNY_GEMM_THREAD_BYTES": "0",
                         "TORCHNATIVE_SKINNY_GEMM_SHARE_BYTES": "0"})
    assert default["counters"]["simd"] == "neon+fma", default["counters"]
    assert portable["counters"]["simd"] == "portable+fma", portable["counters"]
    assert default["calls"] > 0 and portable["calls"] > 0, (default["calls"], portable["calls"])
    for key in default["digests"]:
        assert default["digests"][key] == portable["digests"][key], (
            f"{key}: the NEON body and the portable fused body gave different bits")
        assert split["digests"][key] == portable["digests"][key], (
            f"{key}: the NEON body with every call split gave different bits")
    print(f"    skinny_gemm: bodies 'neon+fma' and 'portable+fma' agree bit for bit "
          f"on {len(default['digests'])} shapes")

def test_thread_policy_is_reported_and_cannot_move_a_bit():
    c = _counters()
    if not c["routed"]:
        _skip.skip("the skinny kernel is not routed on this build (BLAS matmul)")
        return
    base = _run_worker({"CANDLE_NUM_THREADS": "1"})
    assert base["counters"]["threads"] == 1, base["counters"]
    assert base["counters"]["threads_source"] == "CANDLE_NUM_THREADS", base["counters"]
    three = _run_worker({"TORCHNATIVE_SKINNY_GEMM_THREADS": "3",
                         "CANDLE_NUM_THREADS": "1",
                         "TORCHNATIVE_SKINNY_GEMM_THREAD_BYTES": "0",
                         "TORCHNATIVE_SKINNY_GEMM_SHARE_BYTES": "0"})
    # The explicit knob wins over candle's.
    assert three["counters"]["threads"] == 3, three["counters"]
    assert three["counters"]["threads_source"] == "TORCHNATIVE_SKINNY_GEMM_THREADS", three["counters"]
    assert three["threaded_calls"] == len(_WORKER_SHAPES), three["counters"]
    # A share floor above every worker weight keeps every call on the caller.
    floor = _run_worker({"TORCHNATIVE_SKINNY_GEMM_THREADS": "3",
                         "TORCHNATIVE_SKINNY_GEMM_THREAD_BYTES": "0",
                         "TORCHNATIVE_SKINNY_GEMM_SHARE_BYTES": str(1 << 40)})
    assert floor["threaded_calls"] == 0, floor["counters"]
    for key in base["digests"]:
        assert base["digests"][key] == three["digests"][key], f"{key}: 3 threads moved a bit"
        assert base["digests"][key] == floor["digests"][key], f"{key}: the share floor moved a bit"
    print(f"    skinny_gemm: threads 1/3 with sources "
          f"{base['counters']['threads_source']!r}/{three['counters']['threads_source']!r}; "
          f"bits identical")


def _main():
    items = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_")]
    return 1 if _skip.run_tests(items, suite="test_skinny_gemm") else 0


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker()
    else:
        raise SystemExit(_main())
