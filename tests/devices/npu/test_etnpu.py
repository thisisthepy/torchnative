"""`.to(device.npu)` on Android through ExecuTorch's XNNPACK delegate, in memory (issue #423, steps R5a and R5b).

Owner's direction (docs/devices/ETDEVICE.md section 2): ExecuTorch run on the device
at `.to(device.npu)` time, JIT, programs in memory only, never a `.pte` file; XNNPACK
first; the sequence length symbolic. The shape tested here is the agent proposal
(i) to (iv) of that section, relayed as standing by the leader (2026-11-21): the
resolution says "CPU (ExecuTorch XNNPACK delegate)"; the same module comes back with
its forward swapped; the first call captures, lowers through the vendored exir,
serialises in memory through the Rust serializer and loads into `executorch_rt`; R5a
is the forward without a KV cache, R5b the StaticCache in the program's mutable buffers. Tested on the macOS arm64 gate, where the runtime
is built, with `TORCHNATIVE_DEVICE_HOST=android`.

**Grade (AGENTS section 16): agrees.** A tiny Qwen3 (weights set by formula, the same
on both sides) is run by upstream torch and by the shim, each in its own subprocess.
The bound is docs/numerics/AGREE.md section 2, derived for this model as
`tests/models/test_qwen3.py` derives it: upstream re-run in float64, the p90 of its
float32 error relative to the logits' scale floored at 8 ulp, or 4x upstream's own
worst distance from float64. Greedy `generate`, with and without the cache, must give
upstream's tokens exactly; with the cache each step's logits are bounded the same way
against upstream's eager DynamicCache.

**What makes each test able to fail.**

* `test_android_resolves_to_executorch_where_the_runtime_is_built`: on macOS arm64
  the resolution must be `executorch` with the exact CPU unit (a build without the
  runtime, the XNNPACK backend, a serializer or the vendored exir fails here, never
  skips). Elsewhere `runtime_refusal()` must name what is missing and the composed
  refusal must carry it.
* `test_a_linear_runs_in_the_xnnpack_delegate`: the program's method must count one
  `XnnpackBackend` delegate call per execution and no portable `addmm`/`relu`; a
  lowering that left the graph on portable kernels, or a forward that ran eagerly,
  fails on the counters, whatever the values.
* `test_qwen3_logits_agree_with_upstream_at_two_lengths_from_one_program`: logits at
  lengths 7 and 11 against upstream within the derived bound, and both calls served
  by one compiled program (the symbolic length); a second compile fails.
* `test_greedy_generate_without_cache_gives_upstreams_tokens`: token for token, and
  the steps of one generate may not each compile (at most two programs for six
  steps).
* `test_a_length_past_the_range_compiles_once_more_with_a_wider_range`: a 20-token
  call with `max_seq_len=16` compiles exactly one more program, whose range is 32.
* `test_greedy_generate_with_the_cache_gives_upstreams_tokens_and_logits`: tokens of
  two cached generates (the second restarts the cache) and the 8 steps' logits.
* `test_the_cache_program_prefills_once_then_decodes_one_token_per_step`: one cache
  program; its calls (length, position) are the 7-token prefill then single tokens,
  for each generate; its mutated buffers were serialised initialised; XNNPACK ran. A
  cache recomputed by full forwards, or not restarted, fails here.
* `test_what_the_cache_path_does_not_do_is_refused_by_name`: batch 2, a padded mask,
  a generate past `max_seq_len`, and an option the backend does not take.
* `test_the_lowering_stages_are_released_before_the_method_is_loaded` (issue #443):
  `_lower` runs on stand-in stages that each hold a reference cycle; a stage still
  referenced when `load_method` runs (a kept local, a dropped `del`, a missing
  `gc.collect()`) fails, naming it.
* `test_the_program_is_serialised_into_the_runtime_and_never_copied` (issue #443):
  a real Linear is lowered with `_et_serialize_pte` and `_et_load` counted; either
  one running (the program as Python bytes, or copied a second time) fails.
* `test_the_partitions_are_deepcopied_one_at_a_time_for_preprocess` (issue #443):
  exir's `lower_all_submodules_to_backend` with a probe backend; upstream's eager list
  of deep copies keeps every earlier copy alive and fails, and handing `preprocess`
  the partition itself instead of a copy fails.

**What this suite cannot find.** Whether a real Android device runs it (R5-D, the
Galaxy Tab, #21). Real checkpoints (the tiny model has the real architecture, not
its size). Sliding-window caches (refused by name, untested here). Whether XNNPACK
used SIMD or threads. The decode speed-up itself (a measurement, CI's).
"""

import json
import os
import pathlib
import platform
import subprocess
import sys

_TESTS_DIR = pathlib.Path(__file__).resolve().parents[2]
_SUPPORT_DIR = _TESTS_DIR / "_support"
if str(_SUPPORT_DIR) not in sys.path:
    sys.path.insert(0, str(_SUPPORT_DIR))
_REPO_ROOT = _TESTS_DIR.parent
_VENDOR_DIR = str(_REPO_ROOT / "torchnative" / "python")
if _VENDOR_DIR not in sys.path:
    sys.path.insert(0, _VENDOR_DIR)
# The vendored tree has no lib/libtorch_global_deps; upstream's __init__ skips
# it only with this set (as test_devicens.py does; run 44973431737).
os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")

import _skip  # noqa: E402

UNIT = "CPU (ExecuTorch XNNPACK delegate)"
_EPS32 = 1.1920929e-07
_ORACLE_FACTOR = 4.0
_MARK = "ETNPU_JSON "
_cache = {}


def _on_macos_arm64():
    return sys.platform == "darwin" and platform.machine() == "arm64"


#: Run by upstream torch (no PYTHONPATH) and by the shim (vendored tree first).
_SIDE = r'''
import json, math, os, sys
args = json.loads(sys.argv[1])
out = {"shim": args["shim"]}
import torch
out["is_shim"] = hasattr(torch._C, "_aten_implemented")
from transformers import Qwen3Config, Qwen3ForCausalLM

dtype = getattr(torch, args["dtype"])
cfg = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                  max_position_embeddings=128, tie_word_embeddings=True, rope_theta=1e6,
                  bos_token_id=1, eos_token_id=None, pad_token_id=0)
cfg._attn_implementation = "sdpa"
model = Qwen3ForCausalLM(cfg).eval()
with torch.no_grad():
    for k, (name, p) in enumerate(sorted(model.named_parameters())):
        n = p.numel()
        w = torch.sin(torch.arange(n, dtype=torch.float64) * 0.37 + k)
        if name.endswith("norm.weight"):
            w = 1.0 + 0.1 * w
        else:
            w = w * (1.0 / math.sqrt(max(p.shape[-1], 1)))
        p.copy_(w.reshape(p.shape).to(p.dtype))
model = model.to(dtype)

def ids(n):
    return torch.tensor([[(5 * i + 3) % 120 + 2 for i in range(n)]], dtype=torch.long)

def logits(n):
    x = ids(n)
    with torch.no_grad():
        return model(input_ids=x, attention_mask=torch.ones_like(x)).logits

def gen():
    x = ids(7)
    with torch.no_grad():
        y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=6,
                           do_sample=False, use_cache=False)
    return y[0].tolist()

def gen_cache(m=None):
    """Greedy generate with the KV cache (R5b): tokens and each step's logits."""
    x = ids(7)
    with torch.no_grad():
        y = (m or model).generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=8,
                           do_sample=False, use_cache=True, output_logits=True,
                           return_dict_in_generate=True)
    return y.sequences[0].tolist(), [step[0].tolist() for step in y.logits]

if args["shim"]:
    import copy
    import torchnative.device as D
    from torchnative.export import et_device
    grow = copy.deepcopy(model)  # the same weights, for the growing cache below
    os.environ["TORCHNATIVE_DEVICE_HOST"] = "android"
    res = D.npu.resolve()
    out["resolution"] = res.as_dict()
    # A Linear first: the counters are the evidence of where it ran.
    lin = torch.nn.Sequential(torch.nn.Linear(8, 4), torch.nn.ReLU()).eval()
    with torch.no_grad():
        lin[0].weight.copy_(torch.arange(32, dtype=torch.float32).reshape(4, 8) / 32 - 0.5)
        lin[0].bias.copy_(torch.arange(4, dtype=torch.float32) / 4)
        xin = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 16 - 0.5
        want = lin(xin)
    back = lin.to(D.npu)
    out["linear_same_object"] = back is lin
    out["linear_compiles_before_call"] = lin.torchnative_offload["compiles"]
    with torch.no_grad():
        got = lin(xin)
        got2 = lin(xin)
    out["linear_max_abs_diff"] = float((got - want).abs().max())
    out["linear_report"] = lin.torchnative_offload
    # torch.export puts a copy of a plain-dict attribute back after tracing.
    out["linear_report_is_live"] = lin.torchnative_offload is lin.forward.report
    out["linear_counters"] = lin.forward.counters()

    back = model.to(D.npu, max_seq_len=16)
    out["same_object"] = back is model
    out["rmsnorm_leaves"] = model.torchnative_offload.get("rmsnorm_leaves")
    out["unit"] = model.torchnative_offload["unit"]
    out["logits7"] = logits(7).float().tolist()
    out["logits11"] = logits(11).float().tolist()
    out["compiles_after_forwards"] = model.torchnative_offload["compiles"]
    out["tokens"] = gen()
    out["compiles_after_generate"] = model.torchnative_offload["compiles"]
    logits(20)
    out["compiles_after_long"] = model.torchnative_offload["compiles"]
    out["programs"] = model.torchnative_offload["programs"]
    out["counters"] = model.forward.counters()
    # R5b: the KV cache in the program's mutable buffers. Twice, so the second
    # generate shows the cache restarting at position 0.
    out["cache_tokens"], out["cache_logits"] = gen_cache()
    out["cache_tokens_again"], _ = gen_cache()
    # A snapshot: the report is live, and the refusal calls below add to it.
    out["cache"] = json.loads(json.dumps(model.torchnative_offload["cache"]))
    out["compiles_after_cache"] = model.torchnative_offload["compiles"]
    refusals = {}
    with torch.no_grad():
        for key, call in (
            ("batch", lambda: model.generate(input_ids=torch.cat([ids(7), ids(7)]), max_new_tokens=2,
                                             do_sample=False, use_cache=True)),
            ("padding", lambda: model.generate(input_ids=ids(7), attention_mask=torch.tensor([[0] + [1] * 6]),
                                               max_new_tokens=2, do_sample=False, use_cache=True)),
            ("past_the_cache", lambda: model.generate(input_ids=ids(7), attention_mask=torch.ones_like(ids(7)),
                                                      max_new_tokens=12, do_sample=False, use_cache=True)),
        ):
            try:
                call()
            except et_device.ExecuTorchUnsupported as exc:
                refusals[key] = str(exc)
    other = Qwen3ForCausalLM(cfg).eval()
    try:
        other.to(D.npu, precision="float32")
    except TypeError as exc:
        refusals["precision"] = str(exc)
    out["refusals"] = refusals
    # Issue #443 step 4 (A2): the cache program starts small and, when a step
    # would go past it, is compiled at twice the length and refilled with the
    # sequence's tokens. Small knobs so a 15-token generate grows once and
    # refills in several chunks.
    et_device.INITIAL_CACHE_LEN = 8
    et_device.REFILL_CHUNK = 3
    grow.to(D.npu, max_seq_len=32)
    out["grow_tokens"], out["grow_logits"] = gen_cache(grow)
    out["grow_tokens_again"], _ = gen_cache(grow)
    off = grow.torchnative_offload
    out["grow_report"] = json.loads(json.dumps({k: off.get(k) for k in (
        "compiles", "cache_lens", "cache_refills", "cache")}))
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    out["sdpa_restored"] = ALL_ATTENTION_FUNCTIONS["sdpa"] is sdpa_attention_forward
else:
    out["logits7"] = logits(7).float().tolist() if dtype != torch.float64 else logits(7).tolist()
    out["logits11"] = logits(11).float().tolist() if dtype != torch.float64 else logits(11).tolist()
    if dtype == torch.float32:
        out["tokens"] = gen()
    out["cache_tokens"], out["cache_logits"] = gen_cache()
print("ETNPU_JSON " + json.dumps(out))
'''


def _side(shim, dtype):
    key = (shim, dtype)
    if key in _cache:
        return _cache[key]
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    scratch = _REPO_ROOT / ".scratch"
    scratch.mkdir(exist_ok=True)
    env["TMPDIR"] = str(scratch)
    env.pop("TORCHNATIVE_DEVICE_HOST", None)
    if shim:
        env["PYTHONPATH"] = os.pathsep.join([_VENDOR_DIR, str(_SUPPORT_DIR)])
        env["TORCH_USE_RTLD_GLOBAL"] = "1"
    else:
        env.pop("PYTHONPATH", None)
        env.pop("TORCH_USE_RTLD_GLOBAL", None)
    proc = subprocess.run([sys.executable, "-c", _SIDE, json.dumps({"shim": shim, "dtype": dtype})],
                          capture_output=True, text=True, env=env, timeout=1800)
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith(_MARK)), None)
    if proc.returncode != 0 or line is None:
        raise AssertionError(f"{'shim' if shim else 'upstream'} {dtype} side exited {proc.returncode}; "
                             f"stderr tail:\n" + "\n".join(proc.stderr.splitlines()[-30:]))
    rec = json.loads(line[len(_MARK):])
    assert rec["is_shim"] == shim, f"the {'shim' if shim else 'upstream'} side imported the wrong torch"
    _cache[key] = rec
    return rec


def _need_runtime():
    if not _on_macos_arm64():
        from torchnative.export import et_device  # noqa: F401 - importable everywhere

        _skip.skip("the ExecuTorch runtime is built on macOS arm64 and Android only "
                   "(torch_c/Cargo.toml); the refusal elsewhere is "
                   "test_android_resolves_to_executorch_where_the_runtime_is_built")
        return False
    if not os.path.isfile(os.path.join(_VENDOR_DIR, "torch", "__init__.py")):
        _skip.skip("no vendored torch tree")
        return False
    return True


def _flat(x):
    if isinstance(x, list):
        for y in x:
            yield from _flat(y)
    else:
        yield float(x)


def _bound(up, up64):
    """docs/numerics/AGREE.md section 2, as tests/models/test_qwen3.py derives it."""
    scale = max(abs(v) for v in up64)
    assert scale > 0, "degenerate output: every logit is zero"
    own = sorted(abs(a - b) / scale for a, b in zip(up, up64))
    p90 = own[int(0.9 * (len(own) - 1))]
    tol = max(p90, 8 * _EPS32)
    return max(tol, _ORACLE_FACTOR * own[-1]) * scale, tol, own[-1], scale


def test_android_resolves_to_executorch_where_the_runtime_is_built():
    import torch  # noqa: F401 - the shim, from _VENDOR_DIR

    import torchnative.device as D
    from torchnative.export import et_device

    old = os.environ.get("TORCHNATIVE_DEVICE_HOST")
    os.environ["TORCHNATIVE_DEVICE_HOST"] = "android"
    try:
        assert D.npu_candidates()[0] == ("executorch", UNIT), D.npu_candidates()
        why = et_device.runtime_refusal()
        try:
            res = D.npu.resolve()
        except D.NpuUnresolved as exc:
            res, err = None, str(exc)
    finally:
        if old is None:
            os.environ.pop("TORCHNATIVE_DEVICE_HOST", None)
        else:
            os.environ["TORCHNATIVE_DEVICE_HOST"] = old
    if _on_macos_arm64():
        assert why is None, f"macOS arm64 builds the runtime, yet: {why}"
        assert res is not None and res.backend == "executorch" and res.unit == UNIT, res
        assert res.detail["delegate"] == "XnnpackBackend", res.detail
        print(f"ok   etnpu: android resolves to {res.unit} via {res.source}")
        return
    assert why, "runtime_refusal() answered None on a platform that does not build the runtime"
    if res is None:
        assert why in err, (why, err)
    else:
        assert res.backend != "executorch", res
    print(f"ok   etnpu: no runtime here, executorch refuses by name: {why}")


def test_a_linear_runs_in_the_xnnpack_delegate():
    if not _need_runtime():
        return
    rec = _side(True, "float32")
    assert rec["linear_same_object"], "to(npu) did not return the same module"
    assert rec["linear_compiles_before_call"] == 0, "lowering happened at .to(), not at the first call"
    rep = rec["linear_report"]
    assert rec["linear_report_is_live"], "after a compile, .torchnative_offload is not the forward's report"
    assert rep["compiles"] == 1 and rep["fully_delegated"], rep
    assert rec["linear_max_abs_diff"] <= 1e-6, rec["linear_max_abs_diff"]
    (c,) = rec["linear_counters"]
    assert c["executions"] == 2, c
    assert c["delegate_calls"] == {"XnnpackBackend": 2}, c
    portable = {k: v for k, v in c["operator_calls"].items() if "addmm" in k or "relu" in k or "linear" in k}
    assert not portable, f"the Linear ran on portable kernels: {portable}"
    assert "XnnpackBackend" in rep["programs"][0]["method_backends"], rep["programs"][0]
    print(f"ok   etnpu: Linear+ReLU ran in the delegate ({c['delegate_calls']}), "
          f"max |diff| {rec['linear_max_abs_diff']:.3g}")


def _check_logits(name):
    shim, up, up64 = _side(True, "float32"), _side(False, "float32"), _side(False, "float64")
    a, u, u64 = list(_flat(shim[name])), list(_flat(up[name])), list(_flat(up64[name]))
    assert len(a) == len(u) == len(u64), (len(a), len(u), len(u64))
    bound, tol, own, scale = _bound(u, u64)
    dist = max(abs(x - y) for x, y in zip(a, u))
    assert dist <= bound, (f"{name}: ExecuTorch logits differ from upstream by {dist:.3e}; the derived "
                           f"bound is {bound:.3e} (p90 {tol:.3e}, upstream's own worst {own:.3e}, "
                           f"scale {scale:.3e})")
    return dist, bound


def test_qwen3_logits_agree_with_upstream_at_two_lengths_from_one_program():
    if not _need_runtime():
        return
    rec = _side(True, "float32")
    assert rec["same_object"] and rec["unit"] == UNIT, rec
    d7, b7 = _check_logits("logits7")
    d11, b11 = _check_logits("logits11")
    assert rec["compiles_after_forwards"] == 1, (
        f"lengths 7 and 11 took {rec['compiles_after_forwards']} programs; the sequence length "
        f"is symbolic, so one: {rec['programs'][:2]}")
    first = rec["programs"][0]
    assert first["shapes"] == "symbolic-seq", first
    assert first["delegated_subgraphs"] >= 1, first
    print(f"ok   etnpu: qwen3 logits agree at 7 ({d7:.2e} <= {b7:.2e}) and 11 ({d11:.2e} <= {b11:.2e}) "
          f"from one program; left outside the delegate: {first['left_outside_delegate']}")


def test_greedy_generate_without_cache_gives_upstreams_tokens():
    if not _need_runtime():
        return
    rec, up = _side(True, "float32"), _side(False, "float32")
    assert rec["tokens"] == up["tokens"], (rec["tokens"], up["tokens"])
    grew = rec["compiles_after_generate"] - rec["compiles_after_forwards"]
    assert grew <= 2, f"six generate steps compiled {grew} programs"
    print(f"ok   etnpu: generate(use_cache=False) gives upstream's tokens {rec['tokens'][7:]} "
          f"with {grew} more program(s)")


def test_a_length_past_the_range_compiles_once_more_with_a_wider_range():
    if not _need_runtime():
        return
    rec = _side(True, "float32")
    assert rec["compiles_after_long"] == rec["compiles_after_generate"] + 1, rec["programs"]
    last = rec["programs"][-1]
    assert last["shapes"] == "symbolic-seq" and last["max_seq_len"] == 32, last
    print("ok   etnpu: a 20-token call past max_seq_len=16 compiled one more program, range 32")


def test_greedy_generate_with_the_cache_gives_upstreams_tokens_and_logits():
    """R5b: `generate(use_cache=True)` runs the cache program, the StaticCache
    held in the ExecuTorch program's mutable buffers. Upstream runs its own
    DynamicCache eagerly. Tokens are equal; every step's logits are within the
    AGREE bound derived from upstream float32 vs float64 at that step."""
    if not _need_runtime():
        return
    shim, up, up64 = _side(True, "float32"), _side(False, "float32"), _side(False, "float64")
    assert shim["cache_tokens"] == up["cache_tokens"], (shim["cache_tokens"], up["cache_tokens"])
    assert shim["cache_tokens_again"] == up["cache_tokens"], shim["cache_tokens_again"]
    assert len(shim["cache_logits"]) == len(up["cache_logits"]) == 8, len(shim["cache_logits"])
    worst = 0.0
    for step, (a, u, u64) in enumerate(zip(shim["cache_logits"], up["cache_logits"], up64["cache_logits"])):
        bound, tol, own, scale = _bound(u, u64)
        dist = max(abs(x - y) for x, y in zip(a, u))
        assert dist <= bound, f"step {step}: {dist:.3e} > bound {bound:.3e} (p90 {tol:.3e}, scale {scale:.3e})"
        worst = max(worst, dist / bound)
    print(f"ok   etnpu: generate(use_cache=True) gives upstream's tokens {shim['cache_tokens'][7:]} twice; "
          f"8 steps' logits within the derived bound (worst {worst:.2f} of it)")


def test_the_cache_program_prefills_once_then_decodes_one_token_per_step():
    """The evidence that the cache is used, not recomputed: one cache program
    for both generates, its calls are the 7-token prefill then single tokens,
    the second generate restarts at position 0, the mutated buffers were
    serialised with their initial data (`et_init_buffer`), and XNNPACK ran."""
    if not _need_runtime():
        return
    rec = _side(True, "float32")
    cache = rec["cache"]
    assert rec["compiles_after_cache"] == rec["compiles_after_long"] + 1, (rec["compiles_after_cache"], cache)
    assert cache["calls"] == [[7, 0]] + [[1, 7 + k] for k in range(7)] + [[7, 0]] + [[1, 7 + k] for k in range(7)], \
        cache["calls"]
    assert cache["max_cache_len"] == 16, cache
    names = cache["initialized_buffers"]
    assert len(names) == 3 * 2 and any("key" in n for n in names) and any("value" in n for n in names), names
    assert cache["delegated_subgraphs"] >= 1, cache
    assert (cache["counters"]["delegate_calls"] or {}).get("XnnpackBackend", 0) > 0, cache["counters"]
    print(f"ok   etnpu: one cache program; calls (length, position) {cache['calls'][:3]}...; "
          f"{len(names)} buffers initialised; XnnpackBackend calls "
          f"{cache['counters']['delegate_calls']['XnnpackBackend']}")


def test_the_cache_starts_small_and_grows_by_recompiling_and_refilling():
    """Issue #443 step 4, option A2 (leader, 2026-12-11): a cache as long as
    `max_position_embeddings` (8192 in SmolLM2-135M) made every decode step
    attend over all of it; 512 positions measured 2.42 -> 28.24 tok/s on the
    host. The cache program now starts at `INITIAL_CACHE_LEN` (or the first
    doubling that fits the prefill) and, when a step would pass its end, is
    compiled at twice the length (up to `max_seq_len`) and refilled by running
    the sequence's earlier tokens through it in `REFILL_CHUNK`-token calls.
    Here 8 -> 16 at position 8: tokens and every step's logits still agree
    with upstream, and the second generate reuses the grown program."""
    if not _need_runtime():
        return
    shim, up, up64 = _side(True, "float32"), _side(False, "float32"), _side(False, "float64")
    assert shim["grow_tokens"] == up["cache_tokens"], (shim["grow_tokens"], up["cache_tokens"])
    assert shim["grow_tokens_again"] == up["cache_tokens"], shim["grow_tokens_again"]
    assert len(shim["grow_logits"]) == len(up["cache_logits"]) == 8, len(shim["grow_logits"])
    worst = 0.0
    for step, (a, u, u64) in enumerate(zip(shim["grow_logits"], up["cache_logits"], up64["cache_logits"])):
        bound, tol, own, scale = _bound(u, u64)
        dist = max(abs(x - y) for x, y in zip(a, u))
        assert dist <= bound, f"step {step}: {dist:.3e} > bound {bound:.3e} (p90 {tol:.3e}, scale {scale:.3e})"
        worst = max(worst, dist / bound)
    rep = shim["grow_report"]
    assert rep["cache_lens"] == [8, 16], rep["cache_lens"]
    assert rep["compiles"] == 2, rep["compiles"]
    # positions 0..7 refilled in calls of 3, 3 and 2 tokens before position 8 ran
    assert rep["cache_refills"] == [[8, 3]], rep["cache_refills"]
    cache = rep["cache"]
    assert cache["max_cache_len"] == 16, cache
    assert cache["calls"] == ([[1, 8 + k] for k in range(6)] + [[7, 0]]
                              + [[1, 7 + k] for k in range(7)]), cache["calls"]
    print(f"ok   etnpu: the cache grew 8 -> 16 at position 8, refilled 8 tokens in 3 calls; tokens "
          f"agree twice, 8 steps' logits within the derived bound (worst {worst:.2f} of it)")


def test_attention_runs_in_delegable_ops_in_the_cache_program():
    """Issue #443 step 4, option B (leader, 2026-12-11). transformers' sdpa
    attention reached the program as repeat_kv's `expand_copy` (in SmolLM2-135M
    180 copies of 18.9 MB per step), the bool mask's `where` per layer, and
    `_safe_softmax`'s guard (`eq`, `any`, `logical_not`, `full_like`, `where`),
    none of which XNNPACK takes. While exporting, `.to(npu)` uses one written in
    ops it takes: the KV heads expanded by a `linear` with a one-hot weight,
    the mask made additive once per program, a plain softmax (a causal row
    always sees its own position, so the guard cannot fire). Logit agreement
    is the other cache tests' job; this checks the ops and the count.

    What B cannot remove: `torch.matmul` on rank 4 still decomposes into a
    broadcast `expand_copy` of each operand and reshapes to the 3-D `bmm`
    XNNPACK takes, refused under a symbolic length. Those expands are
    query-sized (one token while decoding), not cache-sized: 4 per layer, plus
    4 outside the layers (rotary and mask) in this model. Before B there were
    16 here, repeat_kv's 2 per layer among them (measured 2026-12-11)."""
    if not _need_runtime():
        return
    cache = _side(True, "float32")["cache"]
    left = cache["left_outside_delegate"]
    for op in ("aten.any.dim", "aten.eq.Scalar", "aten.full_like.default", "aten.logical_not.default"):
        assert op not in left, f"{op} left outside the delegate: {left}"
    assert left.get("aten.expand_copy.default", 0) <= 4 * 2 + 4, f"repeat_kv's expand is back: {left}"
    assert left.get("aten.where.self", 0) <= 1, f"more than the one mask conversion: {left}"
    att = cache["attention"]
    assert att == {"delegable": 2, "fallback": {}}, att
    assert _side(True, "float32")["sdpa_restored"], "the attention override outlived the export"
    print(f"ok   etnpu: both layers' attention in delegable ops; outside the delegate: {left}")


def test_the_rotary_embedding_runs_in_delegable_ops_in_the_cache_program():
    """Issue #443 step 4, option C (leader, 2026-12-11). transformers'
    `apply_rotary_pos_emb` reached the program as `rotate_half`'s two
    `slice_copy` per tensor (refused under a symbolic length) and the
    non-trailing `unsqueeze` of cos and sin: 120 slices and 60 unsqueezes in
    SmolLM2-135M. While exporting, the modeling module's function is one whose
    `rotate_half` is a `linear` with a signed permutation and whose cos and sin
    broadcast without the unsqueeze (batch 1), after a probe shows it computes
    what the original does. Here the cache program keeps only the logits
    slice, and both layers took the delegable form."""
    if not _need_runtime():
        return
    cache = _side(True, "float32")["cache"]
    left = cache["left_outside_delegate"]
    assert left.get("aten.slice_copy.Tensor", 0) <= 1, f"rotate_half's slices are back: {left}"
    rope = cache["rope"]
    assert rope["delegable"] == 2 and rope["fallback"] == {}, rope
    assert rope["swapped"] == ["transformers.models.qwen3.modeling_qwen3"] and rope["refused"] == {}, rope
    print(f"ok   etnpu: both layers' rotary embedding in delegable ops; outside the delegate: {left}")


def test_reshapes_over_the_symbolic_length_run_in_the_delegate():
    """Issue #443, partial delegation. With a symbolic sequence length each
    layer's reshapes named the length (`view_copy(x, (1, seq, -1, 64))`), which
    XNNPACK's partitioner refuses, and `torch.matmul` left an `expand_copy` of
    each operand to the shape it already had. Both stayed on portable kernels
    and cut every layer into seven delegates (SmolLM2-135M: 213 delegates, 240
    `view_copy`, 120 `expand_copy` outside). A pass before the partitioner
    writes the one symbolic dimension as the inferred one and removes the
    expands that change nothing. Here: none of either is left, the report
    counts them, and two layers are at most six delegates (they were 16)."""
    if not _need_runtime():
        return
    cache = _side(True, "float32")["cache"]
    left = cache["left_outside_delegate"]
    assert left.get("aten.view_copy.default", 0) == 0, f"symbolic reshapes are outside the delegate: {left}"
    assert left.get("aten.expand_copy.default", 0) == 0, f"expands to the same shape are back: {left}"
    reshaped = cache["reshaped"]
    assert reshaped.get("view_copy", 0) >= 2 * 8 and reshaped.get("expand_copy", 0) >= 2 * 4, reshaped
    assert cache["delegated_subgraphs"] <= 6, cache["delegated_subgraphs"]
    print(f"ok   etnpu: reshapes over the symbolic length in the delegate ({reshaped}); "
          f"{cache['delegated_subgraphs']} delegates for two layers")


def test_every_rmsnorm_mean_runs_in_the_delegate():
    """Issue #443: an RMSNorm's `pow(2).mean(-1) + eps` stayed on ExecuTorch's
    portable kernels (XNNPACK takes `mean.dim` only on rank 4 over dims (2, 3),
    and `add.Scalar` has no config), cutting every layer's delegate chain: 61
    cuts in SmolLM2-135M. `.to(npu)` swaps each RMSNorm leaf, after a probe
    shows it is one, for the same arithmetic as a `linear` with a `1/H` weight
    and a tensor eps. Logit agreement is the other tests' job."""
    if not _need_runtime():
        return
    rec = _side(True, "float32")
    first, cache = rec["programs"][0], rec["cache"]
    assert rec["rmsnorm_leaves"] == 2 * 4 + 1, rec["rmsnorm_leaves"]
    for name, info in (("forward", first), ("cache", cache)):
        left = info["left_outside_delegate"]
        assert "aten.mean.dim" not in left, f"{name}: mean.dim left outside the delegate: {left}"
        assert "aten.rsqrt.default" not in left, f"{name}: rsqrt left outside the delegate: {left}"
    print(f"ok   etnpu: {rec['rmsnorm_leaves']} RMSNorm leaves swapped; no mean.dim outside the "
          f"delegate ({first['delegated_subgraphs']} / {cache['delegated_subgraphs']} subgraphs)")


def test_what_the_cache_path_does_not_do_is_refused_by_name():
    if not _need_runtime():
        return
    ref = _side(True, "float32")["refusals"]
    assert "batch" in ref and "batch size 1" in ref["batch"], ref
    assert "padding" in ref and "padding" in ref["padding"], ref
    assert "past_the_cache" in ref and "max_seq_len" in ref["past_the_cache"], ref
    assert "precision" in ref and "executorch" in ref["precision"], ref
    print("ok   etnpu: batch 2, a padded mask, a generate past the cache and precision= refuse by name")


def _need_vendored_tree():
    if not os.path.isfile(os.path.join(_VENDOR_DIR, "torch", "__init__.py")):
        _skip.skip("no vendored torch tree")
        return False
    return True


def test_the_lowering_stages_are_released_before_the_method_is_loaded():
    """Issue #443: on the Flip4 the load went 1926 -> 2554 MB with the exported,
    edge and executorch programs still referenced by `_lower`'s frame. Each stage
    here is a stand-in holding a reference cycle, so only `del` plus a collection
    frees it. The program is serialised into the runtime inside `to_executorch`
    (`et_serialize.loading_into_runtime`), so the next large allocation is
    `load_method` (the delegate packs its weights there); none may be alive then."""
    if not _need_vendored_tree():
        return
    import weakref

    import torch

    from torchnative._vendor.executorch import exir
    from torchnative.export import et_device, et_serialize

    assert hasattr(torch._C, "_aten_implemented"), "the shim, not upstream"
    refs, seen = {}, {}

    def executorch_call_delegate():
        pass

    class _Node:
        op = "call_function"
        target = executorch_call_delegate

    class _Graph:
        nodes = [_Node()]

    class _Stage:
        def __init__(self, name):
            self.cycle = self   # only the cycle collector frees this
            refs[name] = weakref.ref(self)

    class _EP(_Stage):
        class graph:  # noqa: N801 - ExportedProgram's attribute names
            nodes = []

        class graph_signature:  # noqa: N801
            user_inputs = []

        range_constraints = {}

    class _ET(_Stage):
        @property
        def buffer(self):
            raise AssertionError("the program was asked for as Python bytes (issue #443)")

    class _Prog:
        nbytes = 64
        released_bytes = 0

        def load_method(self, name):
            # No collection here: freeing the cycles is `_lower`'s job, and a
            # collection in the probe would hide a missing one there.
            seen.update({name: r() is not None for name, r in refs.items()})
            return object()

        def method_meta(self, name):
            return {"backends": ["XnnpackBackend"]}

    class _Edge(_Stage):
        def exported_program(self):
            return type("_Lowered", (), {"graph": _Graph()})()

        def to_executorch(self):
            # What exir's serializer step does under the context: hand over
            # the loaded program.
            sink = et_serialize._sink.active
            assert sink is not None, "to_executorch ran outside loading_into_runtime"
            assert sink.take(_Prog()) == b""
            return _ET("executorch")

    def fake_export(mod, args, **kwargs):
        mod(*args)   # fills the output record `_bound_module` keeps
        return _EP("exported")

    def fake_lower(ep, partitioner=None, transform_passes=None, compile_config=None):
        return _Edge("edge")

    def no_load(buf):
        raise AssertionError("torch._C._et_load was called: a second copy of the program (issue #443)")

    old_export, old_lower = torch.export.export, exir.to_edge_transform_and_lower
    old_load = getattr(torch._C, "_et_load", None)
    torch.export.export, exir.to_edge_transform_and_lower = fake_export, fake_lower
    torch._C._et_load = no_load
    try:
        model = torch.nn.Linear(3, 2)
        x = torch.ones(2, 3)
        leaves, spec, tensor_pos, consts = et_device._flatten_call((x,), {})
        with torch.no_grad():
            prog = et_device._lower(model, model.forward, leaves, spec, tensor_pos, consts, 16)
    finally:
        torch.export.export, exir.to_edge_transform_and_lower = old_export, old_lower
        if old_load is None:
            del torch._C._et_load
        else:
            torch._C._et_load = old_load
    assert set(seen) == {"exported", "edge", "executorch"}, seen
    alive = sorted(k for k in ("exported", "edge", "executorch") if seen[k])
    assert not alive, f"still referenced when load_method ran: {alive}"
    assert prog.info["program_bytes"] == 64, prog.info
    assert et_serialize._sink.active is None, "the context was left active"
    print("ok   etnpu: the exported, edge and executorch programs are released before load_method")


_DIRECT_SIDE = r'''
import json
import torch
assert hasattr(torch._C, "_aten_implemented"), "the shim, not upstream"
from torchnative.export import et_device, et_serialize

calls = {"bytes": 0, "load": 0, "direct": 0, "nbytes": [], "release": None}
programs = []
real_bytes, real_load, real_direct = (torch._C._et_serialize_pte, torch._C._et_load,
                                      torch._C._et_serialize_pte_load)

def count_bytes(*a, **k):
    calls["bytes"] += 1
    return real_bytes(*a, **k)

def count_load(buf):
    calls["load"] += 1
    return real_load(buf)

def count_direct(*a, **k):
    calls["direct"] += 1
    calls["release"] = k.get("release_loaded_data")
    calls["consume"] = k.get("consume_named_buffers")
    own = ("release_loaded_data", "consume_named_buffers")
    calls["nbytes"].append(len(real_bytes(*a, **{n: v for n, v in k.items() if n not in own})))
    named = list(a[2] or [])
    calls["named_types"] = sorted({type(b).__name__ for b in named})
    calls["named_len_before"] = sum(len(b) for b in named)
    programs.append(real_direct(*a, **k))
    calls["named_len_after"] = sum(len(b) for b in named)
    return programs[-1]

torch._C._et_serialize_pte, torch._C._et_load = count_bytes, count_load
torch._C._et_serialize_pte_load = count_direct
torch.manual_seed(0)
model = torch.nn.Linear(512, 512).eval()   # a 1 MiB weight: whole pages to give back
x = torch.randn(2, 512)
with torch.no_grad():
    want = model(x)
    compiled, report = et_device._compile_model(model)
    got = compiled(x)
    again = compiled(x)
(program,) = compiled.forward.programs
out = {"calls": calls, "info": {k: program.info[k] for k in ("program_bytes", "released_bytes", "counters")},
       "max_abs_diff": float((got - want).abs().max()), "again_equal": bool(torch.equal(again, got)),
       "sink_idle": et_serialize._sink.active is None}
try:
    programs[0].load_method("forward")
    out["second_load"] = None
except torch._C.EtError as exc:
    out["second_load"] = f"{type(exc).__name__}: {exc}"
with et_serialize.loading_into_runtime() as sink:
    assert sink.take(object()) == b""
    try:
        sink.take(object())
        out["second_program"] = None
    except RuntimeError as exc:
        out["second_program"] = str(exc)
print("ETNPU_JSON " + json.dumps(out))
'''


def test_the_program_is_serialised_into_the_runtime_and_never_copied():
    """Issue #443: the lowered program is written once, into the buffer the loaded
    program owns (`torch._C._et_serialize_pte_load`). As a Python `bytes` it stayed
    resident after it was freed (the free-threaded build's allocator; 600 MB on the
    Flip4), under the copy `torch._C._et_load` made. A real Linear is lowered here:
    neither `_et_serialize_pte` nor `_et_load` may run, the program's byte count is
    the one `_et_serialize_pte` gives for the same program, and it computes eager's
    result in the delegate. It is loaded with `release_loaded_data`: the weight's
    pages go back to the system once XNNPACK packed them (427 MB for SmolLM2-135M on
    the Flip4, held twice until then), counted by `EtProgram.released_bytes`; a
    second `load_method` is refused by name. The weights reach the serializer as
    `et_serialize.TensorBytes` (the tensors' storage, read in place) and are
    released as they are copied."""
    if not _need_runtime():
        return
    env = dict(os.environ)
    scratch = _REPO_ROOT / ".scratch"
    scratch.mkdir(exist_ok=True)
    env["TMPDIR"] = str(scratch)
    env.pop("TORCHNATIVE_DEVICE_HOST", None)
    env["PYTHONPATH"] = os.pathsep.join([_VENDOR_DIR, str(_SUPPORT_DIR)])
    env["TORCH_USE_RTLD_GLOBAL"] = "1"
    proc = subprocess.run([sys.executable, "-c", _DIRECT_SIDE], capture_output=True, text=True,
                          env=env, timeout=900)
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith(_MARK)), None)
    assert proc.returncode == 0 and line is not None, (
        f"the side exited {proc.returncode}; stderr tail:\n" + "\n".join(proc.stderr.splitlines()[-30:]))
    rec = json.loads(line[len(_MARK):])
    calls, info = rec["calls"], rec["info"]
    assert (calls["bytes"], calls["load"], calls["direct"]) == (0, 0, 1), calls
    assert rec["max_abs_diff"] <= 1e-4, rec["max_abs_diff"]
    assert info["program_bytes"] == calls["nbytes"][0], (info["program_bytes"], calls)
    assert rec["sink_idle"], "the context was left active"

    # The delegate's unpacked weight went back to the system once it was packed
    # (the loader counts what madvise took), and the packed copy still computes.
    weight_bytes = 512 * 512 * 4
    assert calls["release"] is True, calls
    assert weight_bytes - 2 * 65536 <= info["released_bytes"] <= info["program_bytes"], info
    assert rec["again_equal"], "the second execution differs once the weights were released"
    assert info["counters"]["delegate_calls"] == {"XnnpackBackend": 2}, info["counters"]
    # A released range reads as zeros, so loading the method again is refused by name.
    assert rec["second_load"] and "released" in rec["second_load"] and "443" in rec["second_load"], (
        f"a method was loaded a second time from released program data: {rec['second_load']}")
    # The delegate's weights reach the serializer as the tensors' own storage, not
    # as Python bytes (540 MB of them for SmolLM2-135M, which the free-threaded
    # build's allocator kept resident), and each is let go once it is copied.
    assert calls["named_types"] == ["TensorBytes"], calls["named_types"]
    assert calls["consume"] is True and calls["named_len_before"] >= weight_bytes, calls
    assert calls["named_len_after"] == 0, f"named buffers still held after the copy: {calls}"
    # A second program inside one context is refused by name, not loaded over the first.
    assert rec["second_program"] and "second program" in rec["second_program"], rec["second_program"]
    print(f"ok   etnpu: the program is serialised into the runtime's buffer, with no bytes and no "
          f"_et_load; {info['released_bytes']} of {info['program_bytes']} bytes released after packing")


def test_the_partitions_are_deepcopied_one_at_a_time_for_preprocess():
    """Issue #443: exir's `lower_all_submodules_to_backend` built a list of deep
    copies of every partition (weights included) before preprocessing any, so
    all 333 copies of SmolLM2's partitions were alive at once. Each must be a
    deep copy (a backend may change the graph) made when it is read."""
    if not _need_vendored_tree():
        return
    import weakref

    import torch

    from torchnative._vendor.executorch.exir.backend import backend_api
    from torchnative._vendor.executorch.exir.backend.backend_details import BackendDetails

    assert hasattr(torch._C, "_aten_implemented"), "the shim, not upstream"
    n = 4
    got = []

    class _Payload:
        def __init__(self, k):
            self.k = k
            self.weights = bytes(1024)

    class _CallNode:
        def __init__(self, k):
            self.meta = {"submodule_program": _Payload(k), "compile_spec": []}

    class _Done(Exception):
        pass

    class A443ProbeBackend(BackendDetails):
        @staticmethod
        def preprocess(edge_program, compile_specs):
            got.append({"ref": weakref.ref(edge_program), "k": edge_program.k,
                        "original": edge_program is nodes[len(got)].meta["submodule_program"],
                        "earlier_alive": sum(1 for r in got if r["ref"]() is not None)})
            if len(got) == n:
                raise _Done()
            return None

    nodes = [_CallNode(k) for k in range(n)]
    try:
        backend_api.lower_all_submodules_to_backend("A443ProbeBackend", {"forward": nodes},
                                                    {"forward": None})
    except _Done:
        pass
    assert [r["k"] for r in got] == list(range(n)), [r["k"] for r in got]
    assert not any(r["original"] for r in got), "preprocess received the partition itself, not a copy"
    worst = max(r["earlier_alive"] for r in got)
    assert worst <= 1, f"{worst} earlier partition copies alive while preprocessing the last"
    print(f"ok   etnpu: {n} partitions deepcopied one at a time (at most {worst} earlier copy alive)")


def test_the_partition_merge_check_does_not_walk_each_closure_in_python():
    """Issue #443: XNNPACK's group partitioner asked, for every external user of
    two candidate partitions, `any(n in combined for n in downstreams_of(user))`,
    a Python walk over each transitive closure: 57 of 354 profiled seconds of
    SmolLM2-135M's lowering (host, 2026-12-09). The check is `isdisjoint`, which
    reads two exact sets in C with their stored hashes. Sentinels in each
    closure count Python-level hashing, which only the walk does; the merge
    answers themselves must not change."""
    if not _need_vendored_tree():
        return
    import torch
    import torch.fx as fx

    from torchnative._vendor.executorch.exir.backend.canonical_partitioners import (
        group_partitioner as gp,
    )

    assert hasattr(torch._C, "_aten_implemented"), "the shim, not upstream"
    hashed = [0]

    class _Counted:
        def __hash__(self):
            hashed[0] += 1
            return id(self)

    g = fx.Graph()
    x = g.placeholder("x")
    a = g.call_function(torch.neg, (x,))
    b = g.call_function(torch.relu, (a,))
    c = g.call_function(torch.abs, (b,))
    out = g.output(c)
    pad = [_Counted() for _ in range(8)]
    downstream = {n: set(ds) | set(pad) for n, ds in
                  {x: {a, b, c, out}, a: {b, c, out}, b: {c, out}, c: {out}, out: set()}.items()}

    class _Viewer:
        def downstreams_of(self, node):
            return downstream[node]

    class _Partition:
        def __init__(self, *nodes):
            self.nodes = dict.fromkeys(nodes)

    part = object.__new__(gp.GroupBasedPartitioner)
    part.dependency_viewer = _Viewer()
    by_id = {0: _Partition(a), 1: _Partition(c), 2: _Partition(b)}
    # a and c around b: merging them would make b both after and before the merge.
    assert part._can_merge_partitions(0, 1, by_id) is False
    assert part._can_merge_partitions(0, 2, by_id) is True
    hashed[0] = 0
    part._can_merge_partitions(0, 1, by_id)
    part._can_merge_partitions(0, 2, by_id)
    assert hashed[0] == 0, f"each closure was walked in Python ({hashed[0]} element hashes)"
    print("ok   etnpu: partition merge check reads each closure as a set (cycle still refused)")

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
                print(f"SKIP test_etnpu: {name} -- {_skip._state['skipped'][name]}")
        _skip._state["current"] = None
    raise SystemExit(1 if failures else 0)
