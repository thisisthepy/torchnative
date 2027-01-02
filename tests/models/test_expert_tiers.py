"""MoE expert tiers (issue #531, stage 2, SPEC S6.13).

A tiny random-weight Qwen3-MoE (8 experts, top-2, 3 layers) is written once by
upstream `from_config` under a fixed seed; the token reference is transformers'
own greedy `generate` on cpu in float32 (default experts implementation), the
logit reference is its eager expert loop (bit equality holds against the eager
loop; `grouped_mm` sums in another order, 2e-7 apart). Then:

* an explicit expert_map with hot and cold banks both on cpu: the routing and
  gather code runs, and the tokens and the logits (bit for bit) must equal the
  reference (CI, cpu only);
* hot experts on mps, cold on cpu, with a spy proving cold rows were routed: greedy
  tokens equal the reference (skipped without mps);
* `overlap=True` equals the reference tokens;
* the policies (`hot_experts`, `expert_budget` with hotness, explicit ids), the
  `device_map="auto"` budget that counts only hot experts, and the refusals by name.

What can fail (AGENTS.md section 17.5): sending cold rows to the wrong expert
slot changes the tokens in every variant; dropping the cold branch (treating a
cold expert as hot) raises an index error on the empty hot bank; not moving the
rows back raises "Expected all tensors to be on the same device" on mps. The
cpu-only variant does not observe the device errors, only the slot errors.

Runs on torchnative's `torch`, the vendored tree of this checkout; loads the modules under test by file path.
"""

import atexit
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path.insert(0, str(ROOT / "torchnative" / "python"))  # without it this is upstream's torch (#682)

import _skip
import torch

assert hasattr(torch._C, "_aten_implemented"), "not torchnative's torch: " + torch.__file__
_PKG = ROOT / "torchnative" / "python" / "torchnative" / "transformers"


def _load(name, path, package=False):
    kw = {"submodule_search_locations": [str(path.parent)]} if package else {}
    spec = importlib.util.spec_from_file_location(name, path, **kw)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tf = _load("_tn_transformers_under_test", _PKG / "__init__.py", package=True)
dm = _load("_tn_transformers_under_test.device_map", _PKG / "device_map.py")
et = _load("_tn_transformers_under_test.expert_tiers", _PKG / "expert_tiers.py")

_CFG = dict(vocab_size=97, hidden_size=32, intermediate_size=64, moe_intermediate_size=24,
            num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            max_position_embeddings=64, tie_word_embeddings=False, num_experts=8,
            num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True)
_IDS = [[5, 17, 3, 29, 8, 41, 2, 60]]
_NEW = 10
_state = {}
_EXP = "model.layers.{}.mlp.experts"


def _ckpt():
    if "path" not in _state:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoModelForCausalLM, Qwen3MoeConfig
        torch.manual_seed(0)
        m = AutoModelForCausalLM.from_config(Qwen3MoeConfig(**_CFG)).eval()
        with torch.no_grad():
            for p in m.parameters():
                p.normal_(0.0, 0.3)
        d = tempfile.mkdtemp(prefix="experttiers-", dir=os.environ.get("TMPDIR"))
        atexit.register(shutil.rmtree, d, ignore_errors=True)
        m.save_pretrained(d)
        _state["path"] = d
        ids = torch.tensor(_IDS)
        with torch.no_grad():
            _state["ref"] = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=_NEW,
                                       min_new_tokens=_NEW, do_sample=False)
        # upstream's default experts implementation on cpu is grouped_mm, a different
        # summation order; the eager loop is the one whose math this module reproduces
        eager = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, experts_implementation="eager").eval()
        with torch.no_grad():
            _state["logits"] = eager(ids).logits.clone()
    return _state["path"]


def _model():
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(_ckpt(), dtype=torch.float32).eval()


def _gen(model):
    ids = torch.tensor(_IDS)
    with torch.no_grad():
        return model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=_NEW,
                              min_new_tokens=_NEW, do_sample=False).cpu()


def _refused(fn, *needles):
    try:
        fn()
    except dm.DeviceMapRefused as e:
        for n in needles:
            assert n in str(e), f"{n!r} not in {e}"
        return
    raise AssertionError("expected DeviceMapRefused")


def _accel():
    return "mps" if torch.backends.mps.is_available() else None


def test_cpu_auto_leaves_blocks_on_the_cold_device_whole():
    _ckpt()
    m = _model()
    dm.dispatch_model(m, "cpu", hot_experts=3)
    assert m.torchnative_expert_map == {}
    assert hasattr(m.model.layers[0].mlp.experts, "gate_up_proj")
    assert torch.equal(_gen(m), _state["ref"])


def _tiered_on_cpu(ids_by_layer, **kw):
    m = _model()
    dm.dispatch_model(m, "cpu", expert_map={_EXP.format(i): ids for i, ids in enumerate(ids_by_layer)}, **kw)
    return m


def test_explicit_map_on_cpu_is_bit_equal_and_slots_are_right():
    """Hot and cold banks both on cpu: the tiered forward must be the reference, bit for bit."""
    _ckpt()
    base = _model()
    m = _tiered_on_cpu([[1, 4, 6], [], [0, 1, 2, 3, 4, 5, 6, 7]])
    for i, layer in enumerate(m.model.layers):
        ex = layer.mlp.experts
        ref_w = base.model.layers[i].mlp.experts.gate_up_proj
        assert not hasattr(ex, "gate_up_proj") and ex.hot_gate_up.shape[0] + ex.cold_gate_up.shape[0] == 8
        for e in range(8):
            w = ex.hot_gate_up[ex._tn_hot_slot[e]] if e in ex._tn_hot_slot else ex.cold_gate_up[ex._tn_cold_slot[e]]
            assert torch.equal(w, ref_w[e])
    assert m.torchnative_expert_map[_EXP.format(0)]["cold"] == [0, 2, 3, 5, 7]
    assert torch.equal(_gen(m), _state["ref"])
    ids = torch.tensor(_IDS)
    with torch.no_grad():
        assert torch.equal(m(ids).logits, _state["logits"])


def test_a_wrong_slot_changes_the_tokens():
    _ckpt()
    m = _tiered_on_cpu([[1, 4, 6]] * 3)
    ex = m.model.layers[0].mlp.experts
    ex._tn_cold_slot = {e: (s + 1) % len(ex._tn_cold_slot) for e, s in ex._tn_cold_slot.items()}
    ids = torch.tensor(_IDS)
    with torch.no_grad():
        assert not torch.equal(m(ids).logits, _state["logits"])


def test_overlap_variant_equals_the_reference_tokens_on_cpu():
    _ckpt()
    m = _tiered_on_cpu([[0, 7], [3], [1, 2]], overlap=True)
    assert all(l.mlp.experts._tn_overlap for l in m.model.layers)
    assert torch.equal(_gen(m), _state["ref"])


def test_policies_pick_hot_sets_by_count_budget_and_explicit_ids():
    _ckpt()
    m = _model()
    found, _ = et._experts_modules(m)
    cpu = torch.device("cpu")
    far = {n: torch.device("meta") for n in found}   # pretend every block sits on an accelerator
    hot = et._choose(found, "auto", 2, None, None, far, cpu)
    assert hot[_EXP.format(0)] == [0, 1]
    counts = {n: torch.tensor([0, 0, 5, 0, 9, 0, 1, 0]) for n in found}
    hot = et._choose(found, "auto", 2, None, counts, far, cpu)
    assert hot[_EXP.format(2)] == [2, 4]
    per = et._per_expert_bytes(found[_EXP.format(0)])
    hot = et._choose(found, "auto", None, 4 * per, counts, far, cpu)
    assert sum(len(v) for v in hot.values()) == 4
    assert all(set(v) <= {4, 2} for v in hot.values()) and 4 in hot[_EXP.format(0)]
    hot = et._choose(found, {"model.layers.1.mlp": [3, 5]}, None, None, None, far, cpu)
    assert hot[_EXP.format(1)] == [3, 5] and hot[_EXP.format(0)] == []
    # "auto" leaves a block already on the cold device whole
    assert et._choose(found, "auto", 2, None, None, {n: cpu for n in found}, cpu) == {}


def test_auto_leaves_a_mixture_of_experts_on_the_cpu_unless_mps_is_named():
    _ckpt()
    m, dense = _model(), torch.nn.Sequential(torch.nn.Linear(4, 4))
    real = dm._accelerators
    try:
        dm._accelerators = lambda mm: [(torch.device("mps"), 1 << 30)]
        assert set(dm.infer_device_map(m).values()) == {"cpu"}
        assert "mps" in dm.infer_device_map(m, {"mps": 1 << 30}).values()
        assert "mps" in dm.infer_device_map(dense).values()
        # the experts are what turns it away, and only from mps
        dm._accelerators = lambda mm: [(torch.device("meta"), 1 << 30)]
        assert "meta" in dm.infer_device_map(m).values()
    finally:
        dm._accelerators = real


def test_auto_counts_only_hot_experts_in_the_budget():
    _ckpt()
    m = _model()
    real = dm._accelerators
    try:
        dm._accelerators = lambda mm: [(torch.device("meta"), 90_000)]
        full = dm.infer_device_map(m)
        found, _ = et._experts_modules(m)
        shrink = {n + "." + p: 2 / 8 for n in found for p in ("gate_up_proj", "down_proj")}
        small = dm.infer_device_map(m, size_of=lambda n, t: int(dm._nbytes(t) * shrink.get(n, 1.0)))
    finally:
        dm._accelerators = real
    on = lambda t: sum(1 for k, v in t.items() if k.startswith("model.layers.") and v == "meta")
    assert on(small) > on(full), (full, small)


def test_refusals_by_name():
    _ckpt()
    m = _model()
    _refused(lambda: et.tier_experts(m, "auto"), "hot_experts=N or expert_budget")
    _refused(lambda: et.tier_experts(m, "auto", hot_experts=1, expert_budget=5), "two policies")
    _refused(lambda: et.tier_experts(m, "balanced"), "balanced")
    _refused(lambda: et.tier_experts(m, {"model.nope": [0]}), "model.nope")
    _refused(lambda: et.tier_experts(m, {_EXP.format(0): [0, 0]}), "repeats")
    _refused(lambda: et.tier_experts(m, {_EXP.format(0): [9]}), "outside 0..7")
    _refused(lambda: dm.dispatch_model(m, "auto", expert_budget=100), "hot_experts=N")
    _refused(lambda: dm.dispatch_model(m, "auto", expert_map={_EXP.format(0): [1]}), "hot_experts=N")
    # a dense model has no experts
    from transformers import AutoModelForCausalLM, Qwen3Config
    dense = AutoModelForCausalLM.from_config(Qwen3Config(vocab_size=11, hidden_size=16, intermediate_size=32,
                                                         num_hidden_layers=1, num_attention_heads=2,
                                                         num_key_value_heads=1, head_dim=8))
    _refused(lambda: et.tier_experts(dense, "auto", hot_experts=1), "no experts module")
    # an unknown experts class, and a ModuleList of experts
    import torch.nn as nn

    class FooExperts(nn.Module):
        pass
    blk = nn.Module()
    blk.experts = FooExperts()
    root = nn.Module()
    root.block = blk
    _refused(lambda: et.tier_experts(root, "auto", hot_experts=1), "FooExperts", "Mixtral")
    root = nn.Module()
    root.mlp = nn.Module()
    root.mlp.experts = nn.ModuleList([nn.Linear(2, 2)])
    _refused(lambda: et.tier_experts(root, "auto", hot_experts=1), "ModuleList")
    # tiering twice
    m2 = _tiered_on_cpu([[0]] * 3)
    _refused(lambda: et.tier_experts(m2, "auto", hot_experts=1), "already tiered")
    try:
        tf.AutoModelForCausalLM.from_pretrained(_ckpt(), hot_experts=2)
        raise AssertionError("expected UnsupportedArgument")
    except tf.UnsupportedArgument as e:
        assert "device_map" in str(e)


def test_calibration_counts_every_routed_token():
    _ckpt()
    m = _model()
    ids = torch.tensor(_IDS)
    counts = et.expert_hotness(m, ids)
    assert set(counts) == {_EXP.format(i) for i in range(3)}
    for c in counts.values():
        assert int(c.sum()) == ids.numel() * 2 and c.numel() == 8


def test_mps_hot_and_cpu_cold_tokens_equal_cpu_reference():
    if not torch.backends.mps.is_available():
        _skip.skip("no mps on this host")
        return
    _ckpt()
    from torch import nn  # noqa: F401
    for kw in ({"hot_experts": 3}, {"hot_experts": 0}, {"hot_experts": 8}, {"hot_experts": 3, "overlap": True},
               {"expert_map": {_EXP.format(0): [0, 1], _EXP.format(1): [6], _EXP.format(2): [2, 3, 4]}}):
        m = _model()
        seen = {"cold_rows": 0}
        dm.dispatch_model(m, {"": "cpu", "model.layers": "mps", "model.norm": "mps"}, **kw)
        for layer in m.model.layers:
            ex = layer.mlp.experts
            assert ex.hot_gate_up.device.type == "mps" and ex.cold_gate_up.device.type == "cpu"
            real = ex.forward

            def spy(h, i, w, _real=real, _ex=ex):
                seen["cold_rows"] += sum(1 for e in i.reshape(-1).tolist() if e in _ex._tn_cold_slot)
                return _real(h, i, w)
            ex.forward = spy
        out = _gen(m)
        assert torch.equal(out, _state["ref"]), (kw, out, _state["ref"])
        if kw.get("hot_experts") != 8:
            assert seen["cold_rows"] > 0, kw
        else:
            assert seen["cold_rows"] == 0
        assert {p.device.type for p in m.parameters()} == {"cpu", "mps"}
    # from_pretrained route with device_map="auto": only hot experts count against the budget
    from transformers import AutoModelForCausalLM  # noqa: F401
    m = tf.AutoModelForCausalLM.from_pretrained(_ckpt(), dtype=torch.float32, device_map="auto",
                                                max_memory={"mps": 400_000}, hot_experts=2).eval()
    assert m.torchnative_expert_map, m.torchnative_device_map
    assert torch.equal(_gen(m), _state["ref"])


def test_a_small_mixtral_and_a_small_qwen3_moe_generate_on_mps():
    """Whole models on mps (#685), with transformers' eager expert loop: the
    tokens of the cpu, and its logits up to the last bits of float32."""
    if not torch.backends.mps.is_available():
        _skip.skip("no mps on this host")
        return
    from transformers import AutoModelForCausalLM, MixtralConfig, Qwen3MoeConfig
    shared = {k: v for k, v in _CFG.items() if k in (
        "vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "max_position_embeddings", "tie_word_embeddings", "num_experts_per_tok")}
    ids = torch.tensor(_IDS)
    for config in (Qwen3MoeConfig(**_CFG), MixtralConfig(num_local_experts=8, intermediate_size=48, **shared)):
        torch.manual_seed(0)
        config._experts_implementation = "eager"
        model = AutoModelForCausalLM.from_config(config).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(0.0, 0.3)
            logits, tokens = model(ids).logits, _gen(model)
            model.to("mps")
            there = model(ids.to("mps")).logits
            answer = model.generate(ids.to("mps"), attention_mask=torch.ones_like(ids).to("mps"),
                                    max_new_tokens=_NEW, min_new_tokens=_NEW, do_sample=False)
        assert there.device.type == answer.device.type == "mps"
        gap = (there.cpu() - logits).abs().max().item()
        assert gap < 1e-4 * logits.abs().max().item(), (config.model_type, gap)
        assert torch.equal(answer.cpu(), tokens), (config.model_type, answer, tokens)


# ---- disk tier: cold experts read from the checkpoint on demand (issue #531, stage 2b) ----

_EXPERT_BYTES = (2 * 24 * 32 + 32 * 24) * 4  # gate_up (2I, H) + down (H, I), float32


def _disk(budget_experts, hot=2, **kw):
    """Load the checkpoint with `hot` experts resident per block, the rest on disk, an LRU of `budget_experts`."""
    _ckpt()
    return tf.AutoModelForCausalLM.from_pretrained(
        _state["path"], dtype=torch.float32, device_map="cpu", hot_experts=hot, cold_device="disk",
        cold_cache_bytes=budget_experts * _EXPERT_BYTES, **kw).eval()


def test_disk_tier_tokens_and_logits_equal_the_reference_and_evict():
    m = _disk(2)
    cache = m.torchnative_expert_cache
    for blk in m.model.layers:
        ex = blk.mlp.experts
        assert not hasattr(ex, "cold_gate_up") and not hasattr(ex, "gate_up_proj")
        assert ex.hot_gate_up.shape[0] == 2
    assert m.torchnative_expert_map[_EXP.format(0)]["cold_device"] == "disk"
    assert cache.stats()["loads"] == 0, "nothing is read before the first forward"
    ids = torch.tensor(_IDS)
    with torch.no_grad():
        logits = m(ids).logits
    assert torch.equal(logits, _state["logits"]), "disk tier logits must be bit-equal to the eager reference"
    cache.reset_stats()
    assert torch.equal(_gen(m), _state["ref"])
    st = cache.stats()
    assert st["evictions"] > 0 and st["loads"] >= st["evictions"], st
    assert st["resident_bytes"] <= 2 * _EXPERT_BYTES and st["resident_experts"] <= 2, st
    assert st["bytes_read"] == st["loads"] * _EXPERT_BYTES, st


def test_a_large_cache_loads_each_cold_expert_once_and_never_evicts():
    m = _disk(3 * 8)
    cache = m.torchnative_expert_cache
    assert torch.equal(_gen(m), _state["ref"])
    first = cache.stats()
    assert first["evictions"] == 0 and 0 < first["loads"] <= 3 * 6, first
    assert torch.equal(_gen(m), _state["ref"])
    second = cache.stats()
    assert second["loads"] == first["loads"] and second["hits"] > first["hits"], (first, second)


def test_a_tiny_cache_reads_more_than_a_large_one():
    small, large = _disk(1), _disk(24)
    for m in (small, large):
        assert torch.equal(_gen(m), _state["ref"])
    a, b = small.torchnative_expert_cache.stats(), large.torchnative_expert_cache.stats()
    assert a["loads"] > b["loads"] and a["evictions"] > 0 == b["evictions"], (a, b)


def test_overlap_with_the_disk_tier_equals_the_reference_tokens():
    assert torch.equal(_gen(_disk(2, overlap=True)), _state["ref"])


def test_lru_evicts_the_least_recently_used_expert():
    _ckpt()
    c = et.ExpertDiskCache(_state["path"], 2 * _EXPERT_BYTES)
    c.plan(_EXP.format(0), None, 8, (48, 32), (32, 24))
    n = _EXP.format(0)
    for e in (0, 1, 0, 2):  # 0 loaded, 1 loaded, 0 hit (now newest), 2 loaded and evicts 1
        c.get(n, e, torch.float32)
    assert (c.loads, c.hits, c.evictions) == (3, 1, 1)
    c.get(n, 0, torch.float32)
    assert c.hits == 2, "expert 0 stayed resident"
    c.get(n, 1, torch.float32)
    assert c.loads == 4 and c.evictions == 2, "expert 1 was evicted and is read again"
    base = _model().model.layers[0].mlp.experts
    for e in (0, 1, 5, 7):
        gu, dn = c.get(n, e, torch.float32)
        assert torch.equal(gu, base.gate_up_proj[e]) and torch.equal(dn, base.down_proj[e])


def test_fused_checkpoint_layout_is_sliced_too():
    _ckpt()
    from safetensors import safe_open
    from safetensors.torch import save_file
    base = _model().model.layers[0].mlp.experts
    d = tempfile.mkdtemp(prefix="experttiers-fused-", dir=os.environ.get("TMPDIR"))
    try:
        save_file({"model.layers.0.mlp.experts.gate_up_proj": base.gate_up_proj.detach().contiguous(),
                   "model.layers.0.mlp.experts.down_proj": base.down_proj.detach().contiguous()},
                  os.path.join(d, "model.safetensors"))
        c = et.ExpertDiskCache(d, 2 * _EXPERT_BYTES)
        c.plan(_EXP.format(0), None, 8, (48, 32), (32, 24))
        for e in (0, 3, 7):
            gu, dn = c.get(_EXP.format(0), e, torch.float32)
            assert torch.equal(gu, base.gate_up_proj[e]) and torch.equal(dn, base.down_proj[e])
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


def test_disk_tier_refusals_by_name():
    _ckpt()
    path = _state["path"]
    _refused(lambda: tf.AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, device_map="cpu", hot_experts=2, cold_device="disk"), "cold_cache_bytes")
    _refused(lambda: tf.AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, device_map="cpu", hot_experts=2, cold_device="disk",
        cold_cache_bytes=_EXPERT_BYTES - 1), "does not hold one expert")
    _refused(lambda: dm.dispatch_model(_model(), "cpu", hot_experts=2, cold_device="disk",
                                       cold_cache_bytes=_EXPERT_BYTES), "checkpoint")
    _refused(lambda: dm.dispatch_model(_model(), "cpu", hot_experts=2, cold_cache_bytes=_EXPERT_BYTES),
             "only apply with")
    _refused(lambda: dm.dispatch_model(_model(), "cpu", hot_experts=2, cold_device="disk",
                                       cold_cache_bytes=_EXPERT_BYTES, checkpoint=path + "-missing"),
             "local checkpoint directory")
    # a checkpoint that lacks one expert tensor cannot be sliced
    from safetensors.torch import load_file, save_file
    d = tempfile.mkdtemp(prefix="experttiers-broken-", dir=os.environ.get("TMPDIR"))
    try:
        sd = load_file(os.path.join(path, "model.safetensors"))
        del sd["model.layers.1.mlp.experts.3.up_proj.weight"]
        save_file(sd, os.path.join(d, "model.safetensors"))
        m = _model()
        _refused(lambda: dm.dispatch_model(m, "cpu", hot_experts=2, cold_device="disk",
                                           cold_cache_bytes=_EXPERT_BYTES, checkpoint=d),
                 "model.layers.1.mlp.experts.3.up_proj.weight", "cannot be sliced")
        assert hasattr(m.model.layers[1].mlp.experts, "gate_up_proj"), "a refusal leaves the model untouched"
        sd = load_file(os.path.join(path, "model.safetensors"))
        sd = {k: v for k, v in sd.items() if ".mlp.experts." not in k}
        save_file(sd, os.path.join(d, "model.safetensors"))
        _refused(lambda: dm.dispatch_model(_model(), "cpu", hot_experts=2, cold_device="disk",
                                           cold_cache_bytes=_EXPERT_BYTES, checkpoint=d), "cannot slice")
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items(), key=lambda kv: kv[1].__code__.co_firstlineno
                                       if callable(kv[1]) and hasattr(kv[1], "__code__") else 0)
             if n.startswith("test_")]
    fails = _skip.run_tests(tests, suite="test_expert_tiers")
    raise SystemExit(1 if fails else 0)
