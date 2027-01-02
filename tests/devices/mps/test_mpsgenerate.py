"""`generate()` with the options of transformers, on mps, on the CPU and by upstream (issue #730).

A model that loads on mps and refuses at the first token is worth nothing, and which operators an option
needs is not to be seen from the option. So each option is run on a tiny Qwen3, in three processes:

* upstream's torch on the CPU;
* this build on the CPU, whose tokens must be upstream's, sampled ones too: one seed, one stream;
* this build on mps, as it is and through `torchnative.compile.in_background`, whose tokens must be the
  CPU's. `multinomial` draws from the CPU's generator on every device.

The operators that moved onto the device for it are compared with upstream's on their own: types, axes,
equal elements, NaN, empty and 0-d tensors. An index out of range must raise and must write nothing.

What this cannot find: speed, and a difference between the logits of the devices that changes no token.
"""

import json
import os
import pathlib
import subprocess
import sys

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")

_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "tests" / "_support")]

import _skip
import test_shim as _shim
from test_shim import _C

_VENDOR = str(_REPO_ROOT / "torchnative" / "python")

_GENERATE = r'''
import json, sys
import torch
from transformers import (LogitsProcessor, LogitsProcessorList, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM,
                          StoppingCriteria, StoppingCriteriaList, WatermarkingConfig)
mode = sys.argv[1]
assert hasattr(torch._C, "_aten_implemented") == (mode != "upstream")
torch.manual_seed(0)
model = Qwen3ForCausalLM(Qwen3Config(
    vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, head_dim=32, max_position_embeddings=512)).eval()
device = "mps" if "mps" in mode else "cpu"
model = model.to(device)
if mode == "mps in background":
    from torchnative.compile import in_background
    model = in_background(model)
one = (torch.arange(12) * 7 % 100 + 3)[None]
two = torch.cat([one, one.flip(1)])
seen = torch.ones_like(two)
two[1, :4] = 0
seen[1, :4] = 0

class Mine(LogitsProcessor):
    def __call__(self, ids, scores):
        scores = scores.clone()
        scores[:, ids[0, -1]] = -1e9
        return scores

class Stop(StoppingCriteria):
    def __call__(self, ids, scores, **kw):
        return torch.full((ids.shape[0],), ids.shape[1] >= 15, device=ids.device)

def letters():
    "one letter a token; transformers finds a token's letters behind the word abcdef"
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    t = Tokenizer(models.WordLevel({"abcdef"[i] if i < 6 else chr(0x100 + i): i for i in range(128)}, unk_token="a"))
    t.pre_tokenizer = pre_tokenizers.Split(Regex("."), "isolated")
    t.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=t, pad_token="a")

def drawn(**kw):
    return dict(do_sample=True, **kw)

CASES = {
    "greedy": {}, "one eos": dict(eos_token_id=77), "several eos": dict(eos_token_id=[5, 77, 11]),
    "min_new_tokens": dict(min_new_tokens=6, eos_token_id=[77, 66]), "min_length": dict(min_length=18, eos_token_id=[85, 66]),
    "repetition_penalty": dict(repetition_penalty=1.3), "no_repeat_ngram": dict(no_repeat_ngram_size=2),
    "bad words": dict(bad_words_ids=[[77], [85, 85]]), "suppress": dict(suppress_tokens=[77, 2]),
    "begin_suppress": dict(begin_suppress_tokens=[100, 2]), "forced eos": dict(forced_eos_token_id=5),
    "forced bos": dict(forced_bos_token_id=5), "sequence_bias": dict(sequence_bias=[[[4], 2.0], [[7, 8], -3.0]]),
    "exponential decay": dict(exponential_decay_length_penalty=(3, 1.9), eos_token_id=5),
    "guidance": dict(guidance_scale=1.5), "encoder repetition": dict(encoder_repetition_penalty=3.0),
    "encoder ngram": dict(encoder_no_repeat_ngram_size=1), "renormalize": dict(renormalize_logits=True),
    "remove invalid": dict(remove_invalid_values=True), "stop string": dict(stop_strings=[chr(0x100 + 85) + chr(0x100 + 77)], tokenizer=letters()),
    "two stop strings, a batch": dict(stop_strings=[chr(0x100 + 77), chr(0x100 + 117)], tokenizer=letters(), batch=True),
    "own processor": dict(logits_processor=LogitsProcessorList([Mine()])),
    "own criterion": dict(stopping_criteria=StoppingCriteriaList([Stop()])),
    "scores": dict(return_dict_in_generate=True, output_scores=True, output_logits=True),
    "batch": dict(batch=True), "batch, eos": dict(batch=True, eos_token_id=[77, 117]),
    "batch, penalty, ngram": dict(batch=True, repetition_penalty=1.2, no_repeat_ngram_size=3),
    "static cache": dict(cache_implementation="static"), "static cache, batch": dict(cache_implementation="static", batch=True),
    "no cache": dict(use_cache=False), "prompt lookup": dict(prompt_lookup_num_tokens=3),
    "beams": dict(num_beams=2), "beams, batch": dict(num_beams=2, batch=True), "beams, ngram": dict(num_beams=2, no_repeat_ngram_size=2),
    "beams, eos": dict(num_beams=3, eos_token_id=118, length_penalty=1.2, early_stopping=True, num_return_sequences=2),
    "sampled": drawn(), "top_k": drawn(top_k=5), "top_k 1": drawn(top_k=1), "top_p": drawn(top_p=0.8, top_k=0), "min_p": drawn(min_p=0.1),
    "typical_p": drawn(typical_p=0.8), "epsilon": drawn(epsilon_cutoff=0.001), "eta": drawn(eta_cutoff=0.001), "top_h": drawn(top_h=0.5),
    "sampled, all": drawn(temperature=0.7, top_k=20, top_p=0.9, min_p=0.02, repetition_penalty=1.1, no_repeat_ngram_size=3),
    "sampled, batch": drawn(batch=True, top_p=0.9), "sampled, three answers": drawn(num_return_sequences=3),
    "sampled, beams": drawn(num_beams=2), "sampled, renormalize": drawn(renormalize_logits=True, temperature=0.7),
    "watermark": dict(watermarking_config=WatermarkingConfig(bias=2.5, seeding_scheme="lefthash")),
}
out = {}
for name, kw in CASES.items():
    kw = dict(kw)
    ids, mask = (two, seen) if kw.pop("batch", False) else (one, torch.ones_like(one))
    torch.manual_seed(1)
    try:
        with torch.no_grad():
            got = model.generate(ids.to(device), attention_mask=mask.to(device), **{
                **dict(max_new_tokens=10, pad_token_id=0, do_sample=False), **kw})
        out[name] = getattr(got, "sequences", got)[:, ids.shape[1]:].tolist()
    except Exception as e:
        import traceback
        out[name] = "%s: %s" % (type(e).__name__, str(e)[:300])
        if len(sys.argv) > 2: traceback.print_exc()
print("RESULT " + json.dumps(out))
'''

_OPS = r'''
import json, sys
import torch
mode = sys.argv[1]
assert hasattr(torch._C, "_aten_implemented") == (mode != "upstream")
D = "mps" if mode == "mps" else "cpu"
nan, inf = float("nan"), float("inf")
F = [[3.0, -1.0, nan, 3.0, 0.5], [-inf, 2.0, inf, 2.0, -0.0]]
I = [[3, -1, 7, 3, 0], [-9, 2, 2**40, 2, -(2**62)]]
S = [[3, -1, 7, 3, 0], [-9, 2, 100, 2, -100]]
B = [[1, 0, 1, 1, 0], [0, 0, 1, 1, 1]]
types = {"float32": F, "float16": F, "bfloat16": F, "int64": I, "int32": S, "int8": S, "bool": B}
T = lambda v, t: torch.tensor(v, dtype=getattr(torch, t) if isinstance(t, str) else t).to(D)
L = lambda v: T(v, torch.int64)
out = {}
def put(name, f):
    try:
        r = f()
        r = r if isinstance(r, (tuple, list)) else (r,)
        out[name] = [[str(x.dtype), list(x.shape), x.cpu().to(torch.float64 if x.is_floating_point() else torch.int64).flatten().tolist()] for x in r]
    except Exception as e:
        out[name] = type(e).__name__
for t, v in types.items():
    x = T(v, t); real = x.is_floating_point()
    for dim in (0, 1, -1):
        for down in (False, True):
            put("sort %s %d %s" % (t, dim, down), lambda: torch.sort(x, dim=dim, descending=down, stable=True))
            put("argsort %s %d %s" % (t, dim, down), lambda: torch.argsort(x, dim=dim, descending=down, stable=True))
    other = T([[2.0, nan, 1.0, 4.0, -3.0]], t) if real else T([[2, 0, 1, 1, -3 if t != "bool" else 1]], t)
    for f in (torch.max, torch.min, torch.maximum, torch.minimum): put("%s %s" % (f.__name__, t), lambda: f(x, other))
    at = L([[1, 1, 0], [4, 0, 4]])
    put("scatter src %s" % t, lambda: x.scatter(1, at, x.flip(1)[:, :3].contiguous()))
    put("scatter src 0 %s" % t, lambda: x.scatter(0, L([[1, 0, 1], [0, 0, 1]]), x))
    put("scatter value %s" % t, lambda: x.scatter(1, at, 1))
    put("scatter_ src view %s" % t, lambda: (lambda y: (y.t().scatter_(0, L([[2], [0]]), x.t()[:2, :1]), y)[1])(x.clone()))
    put("scatter_ value int32 %s" % t, lambda: x.clone().scatter_(1, at.to(torch.int32), 2.0 if real else 2))
    if not (t == "float16" or t == "bfloat16"):
        small = T([[1, 2, 3], [4, 5, 6]] if t != "bool" else [[1, 1, 0], [1, 1, 1]], t)
        for dim in (0, 1): put("prod %s %d" % (t, dim), lambda: small.prod(dim=dim))
        put("prod keep %s" % t, lambda: small.prod(dim=1, keepdim=True)); put("prod all %s" % t, lambda: small.prod())
        put("prod to int32 %s" % t, lambda: small.prod(dim=1, dtype=torch.int32))
    if not real:
        for n in (0, 1, 2, -3):
            put("and %s %d" % (t, n), lambda: x & n); put("or %s %d" % (t, n), lambda: x | n); put("xor %s %d" % (t, n), lambda: x ^ n)
        for n in (1, 2, -3, -1): put("floor %s %d" % (t, n), lambda: torch.floor_divide(x, n))
        if t != "bool":
            for n in (1, 2, -3, -1): put("rest %s %d" % (t, n), lambda: x % n)
        put("or a bool %s" % t, lambda: x | True)
        put("and tensor %s" % t, lambda: x & other); put("xor tensor %s" % t, lambda: x ^ other)
put("floor of the smallest", lambda: torch.floor_divide(T([-2**63, -7, 7], "int64"), -1)); put("rest of the smallest", lambda: T([-2**63, -7, 7], "int64") % -1); put("floor by 0", lambda: torch.floor_divide(T([1], "int64"), 0))
for t in types: put("to bool %s" % t, lambda: T(types[t], t).bool())
put("numpy names", lambda: (torch.any(T(B, "bool"), axis=1), T(B, "bool").all(axis=0, keepdims=True), torch.sum(T(S, "int64"), axis=1)))
for t in ("int64", "bool"): put("flip %s" % t, lambda: (T(I if t == "int64" else B, t).flip(1), T(B, t).t().flip([0, 1])))
put("wrap", lambda: T([2**62, 3, 5, 7], "int64").prod()); put("wrap8", lambda: T([100, 3], "int8").prod(dim=0, dtype=torch.int8))
put("prod none", lambda: torch.zeros(2, 0).to(D).prod(dim=1)); put("prod 0-d", lambda: T(3.0, "float32").prod(dim=0))
put("sort 0-d", lambda: T(3.0, "float32").sort()); put("sort none", lambda: torch.zeros(2, 0).to(D).sort(dim=1))
long = (torch.arange(70001) * 7919 % 70001).to(D)
put("sort long", lambda: (lambda v, i: (v[:5], i[-5:], (v[1:] - v[:-1]).min()))(*long.sort(descending=False)))
put("scatter 0-d index", lambda: T([1.0, 2.0], "float32").scatter(0, L(1), 5.0))
put("scatter nothing", lambda: T([1.0, 2.0], "float32").scatter(0, torch.zeros(0, dtype=torch.int64).to(D), 5.0))
put("scatter last stays", lambda: torch.zeros(3).to(D).scatter(0, torch.zeros(5000, dtype=torch.int64).to(D), torch.arange(5000.0).to(D)))
if True:
    x = T([[1.0, 2.0, 3.0]], "float32")
    def wide():
        y = x.clone(); y.scatter_(1, L([[3]]), 9.0); y.cpu()
    put("scatter past the end", wide); put("scatter before the start", lambda: x.scatter(1, L([[-1]]), x))
p = T([[0.1, 0.2, 0.7], [0.5, 0.5, 0.0]], "float32")
for s in (0, 1): torch.manual_seed(s); put("multinomial %d" % s, lambda: (torch.multinomial(p, 1), torch.multinomial(p, 2), torch.multinomial(p, 9, replacement=True)))
put("multinomial NaN", lambda: torch.multinomial(T([0.5, nan], "float32"), 1))
x = T([[1.0, 2.0, -3.0], [50.0, -inf, 0.0], [-inf, -inf, -inf]], "float32")
for dim in (0, 1): out["log_softmax %d" % dim] = torch.log_softmax(x, dim).cpu().tolist()
out["log_softmax 0-d"] = torch.log_softmax(T(3.0, "float32"), 0).cpu().tolist()
a = torch.arange(24.0).reshape(2, 3, 4).to(D)
put("take_along", lambda: (torch.take_along_dim(a, L([[[3]], [[0]]]), 2), a.take_along_dim(L([[[1, 0, 2, 2]]]), dim=-2), a.take_along_dim(L([5, 1]))))
put("take_along rank", lambda: a.take_along_dim(L([0]), 1)); put("gather by name", lambda: torch.gather(input=a, dim=2, index=L([[[3]], [[0]]])))
def write(at, v):
    y = a.clone(); y[at] = v; return y
for n, (at, v) in enumerate([((1, [2, 0]), 7.0), ((slice(0, 1), L([0, 2])), torch.arange(4.0).to(D)), ((1, [2, 0], slice(1, 3)), torch.arange(4.0).reshape(2, 2).to(D)), ((None, 0, L([1])), 3.0), ((L([0, 1]), Ellipsis, 1), 9.0), ((0, L([9])), 1.0)]):
    put("write %d" % n, lambda: write(at, v))
print("RESULT " + json.dumps(out))
'''


def _run(script, mode):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "TORCH_C_ARTEFACT")}
    if mode != "upstream":
        env["PYTHONPATH"] = _VENDOR
    done = subprocess.run([sys.executable, "-c", script, mode], capture_output=True, text=True, timeout=900, env=env)
    lines = [l for l in done.stdout.splitlines() if l.startswith("RESULT ")]
    assert done.returncode == 0 and lines, (mode, done.stdout[-500:], done.stderr[-3000:])
    return json.loads(lines[-1][len("RESULT "):])


def _mps():
    if not _C._metal_counters()["built"]:
        return False
    try:
        _C._aten_dispatch("aten.ones.default", [1], device=_C.device("mps"))
    except (NotImplementedError, RuntimeError):
        return False
    return True


def _ready():
    if not (pathlib.Path(_VENDOR) / "torch" / "_C.abi3.so").is_file():
        _skip.skip("no vendored shim installed")
        return False
    probe = subprocess.run([sys.executable, "-c", "import torch, transformers; assert not hasattr(torch._C, '_aten_implemented')"],
                           capture_output=True, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    if probe.returncode:
        _skip.skip("upstream torch or transformers is not installed")
        return False
    return True


def test_every_option_of_generate_answers_as_upstream_and_as_the_cpu():
    if not _ready():
        return
    want = _run(_GENERATE, "upstream")
    failed = [n for n, v in want.items() if isinstance(v, str)]
    assert not failed, "upstream refuses these, so they compare nothing: %r" % {n: want[n] for n in failed}
    assert want["greedy"] != want["repetition_penalty"] and want["greedy"] != want["sampled"] and len(want) > 45
    bad = []
    for mode in ["cpu"] + (["mps", "mps in background"] if _mps() else []):
        got = _run(_GENERATE, mode)
        if mode == "mps":  # its processor asks for a generator on mps, and there is none here
            assert "only cpu generators exist here" in got.pop("watermark")
        bad += ["%s, %s: %s, upstream %s" % (mode, n, got[n], want[n]) for n in got if got[n] != want[n]]
    assert not bad, "\n".join(bad)


def _same(a, b):
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (a != a and b != b) or abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))
    return a == b


def test_the_operators_it_needs_answer_as_upstream():
    if not _ready():
        return
    want = _run(_OPS, "upstream")
    bad = []
    for mode in ["cpu"] + (["mps"] if _mps() else []):
        got = _run(_OPS, mode)
        assert set(got) == set(want)
        for n in want:
            if mode == "mps" and n in ("max int32", "min int32", "maximum int32", "minimum int32"):
                assert got[n] == "NotImplementedError", (n, got[n])  # no int32 kernel, refused by name
                continue
            # An index that no row has: the CPU raises at once, the device at its next wait.
            if n.startswith("scatter") and ("past" in n or "before" in n) and mode == "mps":
                ok = got[n] in ("IndexError", "RuntimeError")
            else:
                ok = _same(got[n], want[n])
            if not ok:
                bad.append("%s, %s: %s, upstream %s" % (mode, n, str(got[n])[:300], str(want[n])[:300]))
    assert not bad, "\n".join(bad)
    print("   %d comparisons a device" % len(want))


def test_the_operators_compute_on_the_device():
    """Encoders and no download, apart from `multinomial`'s one; and only routers reach the CPU halves."""
    refused = set(_C._shim_mps_host_readback_ops())
    moved = {"aten." + n for n in (
        "sort.default sort.stable argsort.default argsort.stable scatter.src scatter.value scatter_.src scatter_.value "
        "prod.default prod.dim_int _log_softmax.default max.other min.other maximum.default minimum.default "
        "bitwise_and.Scalar bitwise_or.Scalar bitwise_xor.Scalar floor_divide.Scalar remainder.Scalar multinomial.default").split()}
    assert not refused & moved, sorted(refused & moved)
    mods = _shim._all_rs_modules()
    if mods is not None:
        bodies = mods["aten"][0]
        for half, routers in {"sort_on_host": {"sort_default", "sort_stable"}, "argsort_on_host": {"argsort_core"},
                              "bitwise_scalar_on_host": {"bitwise_scalar"}, "floor_divide_scalar_on_host": {"floor_divide_scalar"},
                              "remainder_scalar_on_host": {"remainder_scalar"}, "extremum_other_on_host": {"extremum_other"},
                              "log_softmax_on_host": {"log_softmax_default"}, "prod_on_host": {"prod"},
                              "scatter_src_on_host": {"scatter_src"}, "scatter_value_on_host": {"scatter_value"}}.items():
            callers = {fn for fn, body in bodies.items() if half in _shim._CALL_IN_MODULE.findall(body)}
            assert callers == routers, (half, callers)
            assert all("is_cpu()" in bodies[r] for r in routers), routers
    if not _mps():
        _skip.skip("no mps device")
        return
    mps = _C.device("mps")
    x = _C._tensor_from_flat([3.0, 1.0, 2.0, 0.0], [2, 2], _C.float32, mps)
    i = _C._tensor_from_flat([0, 1, 1, 0], [2, 2], _C.int64, mps)
    for op, args in (("sort.default", (x, 1)), ("argsort.default", (x, 1)), ("scatter.src", (x, 1, i, x)), ("scatter.value", (x, 1, i, 2.0)),
                     ("prod.dim_int", (x, 1)), ("_log_softmax.default", (x, 1, False)), ("max.other", (x, x)), ("minimum.default", (x, x)),
                     ("bitwise_or.Scalar", (i, 4)), ("floor_divide.Scalar", (i, 2)), ("remainder.Scalar", (i, 2)), ("multinomial.default", (x, 1))):
        before = dict(_C._metal_counters())
        _C._aten_dispatch("aten." + op, *args)
        after = _C._metal_counters()
        assert after["host_downloads"] - before["host_downloads"] == int(op.startswith("multinomial")), op
        assert op.startswith("multinomial") or after["compute_encoders"] > before["compute_encoders"], op


if __name__ == "__main__":
    sys.exit(_skip.run_tests([(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")], suite="test_mpsgenerate"))
