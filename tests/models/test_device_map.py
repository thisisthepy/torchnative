"""`device_map` single-process layer split (issue #531, SPEC S6.13).

A tiny Qwen3 (the project's test model family) is written once by upstream
`from_config` under a fixed seed. The reference is transformers' own greedy
`generate` on cpu. Then:

* a map that puts every layer on its own unit but all on cpu: the hooks run
  and the tokens must equal the reference (this is what CI exercises);
* `device_map=` through `torchnative.transformers.AutoModelForCausalLM.from_pretrained`;
* a split cpu+mps, skipped without mps: tokens equal, the parameters really are
  on both devices, and each layer's cache lives with its layer;
* the resolver: longest prefix wins, a tied pair is kept together, and the
  refusals are named;
* `"auto"` with a faked accelerator and a byte budget fills it in order and puts
  the rest on cpu.

What can fail (AGENTS.md section 17.5): removing the pre-hooks makes the mps
test raise "Expected all tensors to be on the same device"; replacing the
output hook makes `generate` concatenate an mps token onto cpu ids. This
file does not observe those nullifications on CI (cpu only).

Runs on torchnative's `torch`, the vendored tree of this checkout; it loads the
module under test by file path so it needs nothing installed.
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

_CFG = dict(vocab_size=97, hidden_size=48, intermediate_size=96, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=12,
            max_position_embeddings=64, tie_word_embeddings=True)
_IDS = [[5, 17, 3, 29, 8]]
_NEW = 8
_state = {}


def _ckpt():
    if "path" not in _state:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoModelForCausalLM, Qwen3Config
        torch.manual_seed(0)
        m = AutoModelForCausalLM.from_config(Qwen3Config(**_CFG)).eval()
        with torch.no_grad():
            for p in m.parameters():
                p.normal_(0.0, 0.3)
        d = tempfile.mkdtemp(prefix="devmap-", dir=os.environ.get("TMPDIR"))
        atexit.register(shutil.rmtree, d, ignore_errors=True)
        m.save_pretrained(d)
        _state["path"] = d
        _state["dir"] = d
        ids = torch.tensor(_IDS)
        with torch.no_grad():
            _state["ref"] = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=_NEW,
                                       min_new_tokens=_NEW, do_sample=False)
    return _state["path"]


def _load_model(**kw):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(_ckpt(), dtype=torch.float32, **kw).eval()


def _gen(model):
    ids = torch.tensor(_IDS)
    with torch.no_grad():
        return model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=_NEW,
                              min_new_tokens=_NEW, do_sample=False)


def _refused(fn, *needles):
    try:
        fn()
    except dm.DeviceMapRefused as e:
        for n in needles:
            assert n in str(e), f"{n!r} not in {e}"
        return
    raise AssertionError("expected DeviceMapRefused")


def test_cpu_only_split_runs_hooks_and_equals_reference():
    ref = _state["ref"] if "ref" in _state else (_ckpt() and _state["ref"])
    m = _load_model()
    dm.dispatch_model(m, {"": "cpu", "model.layers.2": "cpu", "model.layers.3": "cpu"})
    units = m.torchnative_device_map
    assert "model.layers.2" not in units or units["model.layers.2"] == "cpu"
    assert len(m._torchnative_dm_handles) == len(units) + 1
    assert torch.equal(_gen(m), _state["ref"])


def test_from_pretrained_device_map_dict_and_device_string():
    _ckpt()
    from transformers import AutoModelForCausalLM  # noqa: F401  (upstream must be importable)
    cls = tf.AutoModelForCausalLM
    m = cls.from_pretrained(_state["path"], dtype=torch.float32,
                            device_map={"": "cpu", "model.layers": "cpu"}).eval()
    assert type(m).__name__ == "Qwen3ForCausalLM" and hasattr(m, "torchnative_device_map")
    assert torch.equal(_gen(m), _state["ref"])
    m = cls.from_pretrained(_state["path"], dtype=torch.float32, device_map="cpu").eval()
    assert torch.equal(_gen(m), _state["ref"])
    m = cls.from_pretrained(_state["path"], dtype=torch.float32, device_map="auto").eval()
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        assert set(m.torchnative_device_map.values()) == {"cpu"}
    assert torch.equal(_gen(m).cpu(), _state["ref"])


def test_longest_prefix_wins_and_layer_list_key_covers_each_layer():
    m = _load_model()
    table = dm._expand(m, {"": "cpu", "model.layers": "cpu", "model.layers.1": "cpu"})
    assign = dm._assignment(m, table)
    assert assign["model.layers.1.mlp.up_proj.weight"] == torch.device("cpu")
    units = dm._units(m, assign)
    assert all(not k.endswith("layers") for k in units), units


def test_tied_pair_kept_together_and_refused_when_split():
    m = _load_model()
    assert m.lm_head.weight is m.model.embed_tokens.weight
    # a second, fake device: the resolver only compares, it moves nothing
    table = {"": torch.device("cpu"), "lm_head": torch.device("meta")}
    _refused(lambda: dm._assignment(m, table), "tied parameters", "one tensor")


def test_unknown_key_and_bad_strings_refuse_by_name():
    m = _load_model()
    _refused(lambda: dm.dispatch_model(m, {"": "cpu", "model.nonsense": "cpu"}), "model.nonsense")
    _refused(lambda: dm.dispatch_model(m, {"model.layers": "cpu"}), "covered by no device_map key")
    _refused(lambda: dm.dispatch_model(m, 3.5), "must be")
    _refused(lambda: tf.AutoModelForCausalLM.from_pretrained(_ckpt(), device_map="balanced"), "balanced")


def test_auto_fills_the_accelerator_by_budget_then_cpu():
    m = _load_model()
    real = dm._accelerators
    try:
        dm._accelerators = lambda mm: [(torch.device("meta"), 330_000)]
        table = dm.infer_device_map(m)
    finally:
        dm._accelerators = real
    layers = [table[f"model.layers.{i}"] for i in range(4)]
    assert layers[0] == "meta" and layers[-1] == "cpu", table
    first_cpu = layers.index("cpu")
    assert all(d == "meta" for d in layers[:first_cpu]) and all(d == "cpu" for d in layers[first_cpu:])
    # embedding and head are one tensor: same device
    assert table["model.embed_tokens"] == table["lm_head"]
    # no accelerator: everything on cpu
    try:
        dm._accelerators = lambda mm: []
        assert dm.infer_device_map(m) == {"": "cpu"}
    finally:
        dm._accelerators = real


def test_mps_split_tokens_equal_cpu_reference():
    if not torch.backends.mps.is_available():
        _skip.skip("no mps on this host")
        return
    _ckpt()
    for mp in ({"": "cpu", "model.layers.2": "mps", "model.layers.3": "mps", "model.norm": "mps"},
               {"": "cpu", "model.layers": "mps"}):
        m = _load_model()
        dm.dispatch_model(m, mp)
        devs = {p.device.type for p in m.parameters()}
        assert devs == {"cpu", "mps"}, devs
        out = _gen(m)
        assert torch.equal(out.cpu(), _state["ref"]), (out, _state["ref"])
        cache_devs = {}
        ids = torch.tensor(_IDS)
        with torch.no_grad():
            o = m(ids, use_cache=True)
        for i, layer in enumerate(o.past_key_values.layers):
            cache_devs[i] = layer.keys.device.type
            assert layer.keys.device == m.model.layers[i].self_attn.q_proj.weight.device
        assert o.logits.device == m.device
    m = _load_model()
    dm.dispatch_model(m, "auto", max_memory={"mps": 330_000})
    assert {"mps", "cpu"} <= set(m.torchnative_device_map.values())
    assert torch.equal(_gen(m).cpu(), _state["ref"])


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items(), key=lambda kv: kv[1].__code__.co_firstlineno
                                       if callable(kv[1]) and hasattr(kv[1], "__code__") else 0)
             if n.startswith("test_")]
    fails = _skip.run_tests(tests, suite="test_device_map")
    raise SystemExit(1 if fails else 0)
