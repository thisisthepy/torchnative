"""A whole decoder layer replayed as one kernel (`decoder_layer.rs`, #505, #572).

Every comparison but one (a long prompt on Apple, below) is `torch.equal` against the same model replayed with
`TORCHNATIVE_REPLAY_LAYERS=0`, which issues the layer's parts as separate
kernels: the logits of a prompt and of every later step, and the key/value
caches with their lengths.

Nullifications this file is meant to catch: a residual taken from the wrong
operand, the caches not written or written twice, the length not advanced, the
key and value projections swapped, one norm's epsilon used for the other, or a
layer the kernel does not know (a bias on the output projection) taken anyway.
"""

import os
import pathlib
import platform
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

LAYERS = 2


def _torch():
    if not os.path.isfile(os.path.join(_VENDOR_DIR, "torch", "__init__.py")):
        _skip.skip("vendored tree not built")
        return None
    import torch

    assert hasattr(torch._C, "_aten_implemented"), "upstream torch, not the shim"
    return torch


# The architectures whose decoder layer is to run whole, with what their configuration needs here.
# SmolLM2 is a Llama. Add an architecture here when the kernel learns it.
FAMILIES = {
    "Llama": {},
    "Mistral": {"sliding_window": None},
    "Qwen2": {},  # biases on the q, k and v projections
    "Qwen3": {"head_dim": 48},  # norms on the heads of q and k; heads that are not hidden size / heads wide
}


def _run(torch, layers, fmt, prompt, kv_heads=2, family="Llama", batch=1, step=1, **config):
    """Logits of `prompt` tokens and six decode steps of `step` tokens, the caches, and the replay's counters
    after the first two calls (which record)."""
    import torchnative.compile as C
    from torchnative.quant import quantize_
    import transformers
    from transformers.cache_utils import StaticCache

    os.environ["TORCHNATIVE_REPLAY_LAYERS"] = "1" if layers else "0"
    try:
        torch.manual_seed(3)
        cfg = getattr(transformers, family + "Config")(
            vocab_size=96, hidden_size=128, intermediate_size=1536, num_hidden_layers=LAYERS,
            num_attention_heads=4, num_key_value_heads=kv_heads,
            max_position_embeddings=256, **FAMILIES[family], **config)
        cfg._attn_implementation = "sdpa"
        model = getattr(transformers, family + "ForCausalLM")(cfg).eval()
        with torch.no_grad():
            # Weights that tell the norms, and the norms from no norm, apart; biases that count.
            for name, p in model.named_parameters():
                if "norm" in name:
                    p.mul_(torch.rand(p.shape) + 0.5)
                elif name.endswith("bias"):
                    p.copy_(torch.randn(p.shape))
        quantize_(model, fmt)
        C.attach_to_module(model, backend="replay")
        ids = torch.randint(0, 96, (batch, prompt + 6 * step))
        got = []
        with torch.no_grad():
            for _ in range(2):  # the first pass records, the second replays every shape
                cache = StaticCache(config=cfg, max_cache_len=64 if prompt + 6 * step <= 64 else 160)
                torch._C._capture_replay_counters(True)
                got = [model(ids[:, :prompt], past_key_values=cache, use_cache=True).logits.clone()]
                for k in range(prompt, prompt + 6 * step, step):
                    got.append(model(ids[:, k : k + step], past_key_values=cache, use_cache=True).logits.clone())
                counters = torch._C._capture_replay_counters(True)
        for layer in cache.layers:
            got += [layer.keys.clone(), layer.values.clone(), torch.tensor(int(layer.get_seq_length()))]
        return got, counters
    finally:
        os.environ.pop("TORCHNATIVE_REPLAY_LAYERS", None)


def _same(torch, have, want, what):
    assert len(have) == len(want)
    for k, (h, w) in enumerate(zip(have, want)):
        assert torch.equal(h, w), f"{what}: value {k} of {len(have)} differs"


def _one_token(counters, steps):
    """The calls of one token went through the layer's kept memory (#609) where weights are interleaved, which
    is on 64-bit Arm only: without this check a kernel that always took the general steps would pass here."""
    want = steps * LAYERS if platform.machine() in ("arm64", "aarch64") else 0
    assert counters["one_token_layers"] == want, counters


def test_a_layer_run_whole_equals_its_parts_bit_for_bit():
    """Grouped and ungrouped heads, q4_0 and q8_0, a short prompt, a prompt long enough for the attention's
    row tiles, and six decode steps: seven calls of two layers each run as `decoder_layers`, and the
    counters of the parts are what they are without it."""
    torch = _torch()
    if torch is None:
        return
    for fmt, kv_heads, prompt in (("q4_0", 2, 5), ("q8_0", 2, 40), ("q4_0", 4, 40), ("q8_0", 1, 1)):
        want, apart = _run(torch, False, fmt, prompt, kv_heads)
        have, whole = _run(torch, True, fmt, prompt, kv_heads)
        assert apart["decoder_layers"] == 0, apart
        assert whole["decoder_layers"] == 7 * LAYERS and whole["fused_fallbacks"] == 0, whole
        _one_token(whole, 6 + (prompt == 1))
        for part in ("fused_rms_norm", "fused_rope", "fused_silu_mul", "fused_kv_append", "quantized_linear", "gqa_sdpa"):
            assert whole[part] == apart[part], (part, whole, apart)
        _same(torch, have, want, f"{fmt}, {kv_heads} key/value heads, prompt {prompt}")
        assert len({float(t.sum()) for t in want[:7]}) == 7, "the steps' logits do not differ, so equality says little"


def test_the_layer_of_every_supported_architecture_runs_whole():
    """Fails when transformers' layer of one of `FAMILIES` stops being matched, for a prompt or for one token,
    or when it does not equal its parts. Qwen3's was not matched for as long as this kernel existed (#619)."""
    torch = _torch()
    if torch is None:
        return
    for family in FAMILIES:
        for fmt, prompt in (("q4_0", 5), ("q8_0", 40)):
            want, apart = _run(torch, False, fmt, prompt, family=family)
            have, whole = _run(torch, True, fmt, prompt, family=family)
            assert apart["decoder_layers"] == 0, (family, apart)
            assert whole["decoder_layers"] == 7 * LAYERS and whole["fused_fallbacks"] == 0, (family, whole)
            _one_token(whole, 6)
            for part in ("fused_rms_norm", "fused_rope", "fused_silu_mul", "fused_kv_append", "quantized_linear", "gqa_sdpa"):
                assert whole[part] == apart[part], (family, part, whole, apart)
            _same(torch, have, want, f"{family}, {fmt}, prompt {prompt}")


def test_a_layer_the_kernel_does_not_know_runs_as_its_parts():
    """A bias on the output projection is not matched: no layer runs whole and the values are the parts'."""
    torch = _torch()
    if torch is None:
        return
    want, _ = _run(torch, False, "q4_0", 5, attention_bias=True)
    have, counters = _run(torch, True, "q4_0", 5, attention_bias=True)
    assert counters["decoder_layers"] == 0 and counters["fused_rms_norm"] > 0, counters
    _same(torch, have, want, "biased projections")


def _layer(torch, x, w, q, cos, sin, length, key, value, mask, leak=False):
    """One layer by hand, as transformers' Llama and `StaticCache` issue it."""
    b, l, _ = x.shape
    d = key.shape[-1]

    def rms(h, weight, eps):
        return weight * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps))

    def linear(h, k):
        return torch._C._quantized_linear(h, q[k], None)

    def rope(h):
        half = d // 2
        return h * cos + torch.cat((-h[..., half:], h[..., :half]), dim=-1) * sin

    n = rms(x, w[0], 1e-5)
    qs, ks, vs = (linear(n, k).view(b, l, -1, d).transpose(1, 2) for k in range(3))
    qs, ks = rope(qs), rope(ks)
    at = torch.arange(l) + length
    length.add_(l)
    keys, values = key.index_copy_(2, at, ks), value.index_copy_(2, at, vs)
    out = torch.nn.functional.scaled_dot_product_attention(qs, keys, values, attn_mask=mask, scale=d**-0.5,
                                                           enable_gqa=qs.shape[1] != keys.shape[1])
    o = linear(out.transpose(1, 2).contiguous().reshape(b, l, -1).contiguous(), 3)
    h = x + o
    m = rms(h, w[1], 1e-2)
    y = h + linear(torch.nn.functional.silu(linear(m, 4)) * linear(m, 5), 6)
    y = rms(y, w[0], 1e-5)
    return (y, o) if leak else (y,)


# From this many rows of one sequence the attention is made of float GEMMs on Apple (#505).
PROMPT_ROWS = 96


def _blas_calls(torch):
    return torch._C._sdpa_decode_counters()["blas_calls"]


def test_only_a_long_prompt_of_one_sequence_may_differ_from_its_parts():
    """The longest prompt below the limit, two sequences of more rows than that, drafted steps of five tokens
    and the single tokens after each: every bit is the parts', and no attention was a float GEMM."""
    torch = _torch()
    if torch is None:
        return
    for what, prompt, more in (
        ("95 rows", PROMPT_ROWS - 1, {}),
        ("two sequences of 100 rows", 100, {"batch": 2}),
        ("drafted steps", 40, {"step": 5}),
    ):
        before = _blas_calls(torch)
        want, apart = _run(torch, False, "q4_0", prompt, **more)
        have, whole = _run(torch, True, "q4_0", prompt, **more)
        assert apart["decoder_layers"] == 0 and whole["decoder_layers"] == 7 * LAYERS, (what, whole, apart)
        assert _blas_calls(torch) == before, what
        _same(torch, have, want, what)


def _long(torch, seed, kv_heads):
    """A layer's operands for 150 new rows behind 20 kept ones: two whole blocks of 64 rows and a part of one.
    The projections keep the size of their input, so the attention's scores are about 5, as the tolerance's origin
    has them: at 300 float32 itself is 2e-5 from float64, the separate operators as much as the layer."""
    torch.manual_seed(seed)
    dim, d, hidden, rows, kept, room = 64, 16, 128, 150, 20, 192
    shapes = [(dim, dim), (kv_heads * d, dim), (kv_heads * d, dim), (dim, dim), (hidden, dim), (hidden, dim), (dim, hidden)]
    angle = torch.rand(1, 1, rows, d)
    mask = torch.triu(torch.full((rows, room), float("-inf")), kept + 1)[None, None]
    return dict(
        x=torch.randn(1, rows, dim), w=[torch.rand(dim) + 0.5 for _ in range(2)],
        q=[torch._C._quantize(torch.randn(*s) / dim**0.5, "q4_0") for s in shapes],
        cos=angle.cos(), sin=angle.sin(), length=torch.tensor(kept), key=torch.randn(1, kv_heads, room, d),
        value=torch.randn(1, kv_heads, room, d), mask=mask)


def _long_layers(torch):
    """For four and two key/value heads: the operands, the replayed layer's answer, and how many of its
    attentions were float GEMMs."""
    for kv_heads in (4, 2):
        o = _long(torch, 5, kv_heads)
        torch._C._capture_begin(_flat(o), in_place=True)
        outs = _layer(torch, **o)
        trace = torch._C._capture_end(list(outs))
        assert trace.fusion()["decoder_layers"] == 1, trace.fusion()
        mine = _long(torch, 6, kv_heads)
        before = _blas_calls(torch)
        have = trace.replay(_flat(mine))[0].clone()
        calls = _blas_calls(torch) - before
        again = trace.replay(_flat(_long(torch, 6, kv_heads)))[0]
        assert torch.equal(have, again), "the same prompt twice gave other bits"
        yield kv_heads, mine, have, calls


def test_a_long_prompt_is_within_the_attention_bound_of_its_parts():
    """The tolerance is the golden suite's for `scaled_dot_product_attention` in float32, 1e-5
    (`tests/golden/cases.py::_sdpa_pair_check`), carried through the rest of the layer: how far the parts' own
    answer moves when every element of their attention is moved by that much."""
    torch = _torch()
    if torch is None:
        return
    real = torch.nn.functional.scaled_dot_product_attention

    def moved(*args, **kwargs):
        out = real(*args, **kwargs)
        return out + 1e-5 * (torch.randint(0, 2, out.shape) * 2 - 1)

    apple = sys.platform in ("darwin", "ios")
    with torch.no_grad():
        for kv_heads, mine, have, calls in _long_layers(torch):
            assert calls == int(apple), (kv_heads, calls)
            eager = _long(torch, 6, kv_heads)
            want = _layer(torch, **eager)[0]
            torch.nn.functional.scaled_dot_product_attention = moved
            try:
                tolerance = (_layer(torch, **_long(torch, 6, kv_heads))[0] - want).abs().max()
            finally:
                torch.nn.functional.scaled_dot_product_attention = real
            worst = (have - want).abs().max()
            print(f"  {kv_heads} key/value heads: {float(worst):.2e} from the parts, tolerance {float(tolerance):.2e}")
            assert worst <= tolerance if apple else worst == 0, (kv_heads, float(worst), float(tolerance))
            # The cache is written before the attention: it keeps the parts' bits.
            _same(torch, [mine[k] for k in ("key", "value", "length")], [eager[k] for k in ("key", "value", "length")], "the cache")


def _digest():
    import hashlib

    torch = _torch()
    with torch.no_grad():
        for _, _, have, _ in _long_layers(torch):
            print("digest", hashlib.sha256(have.contiguous().numpy().tobytes()).hexdigest())


def test_a_long_prompt_has_the_same_bits_on_one_thread_and_on_four():
    import subprocess

    if _torch() is None:
        return
    seen = {}
    for threads in ("1", "4"):
        env = dict(os.environ, CANDLE_NUM_THREADS=threads, RAYON_NUM_THREADS=threads)
        done = subprocess.run([sys.executable, __file__, "--digest"], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
        seen[threads] = [line for line in done.stdout.splitlines() if line.startswith("digest")]
    assert len(seen["1"]) == 2 and seen["1"] == seen["4"], seen


def _operands(torch, seed):
    torch.manual_seed(seed)
    dim, d, hidden = 64, 16, 128
    shapes = [(dim, dim), (dim, dim), (dim, dim), (dim, dim), (hidden, dim), (hidden, dim), (dim, hidden)]
    angle = torch.rand(1, 1, 3, d)
    mask = torch.zeros(1, 1, 3, 32)
    mask[..., 7:] = float("-inf")
    return dict(
        x=torch.randn(1, 3, dim), w=[torch.rand(dim) + 0.5 for _ in range(2)],
        q=[torch._C._quantize(torch.randn(*s), "q8_0") for s in shapes],
        cos=angle.cos(), sin=angle.sin(), length=torch.tensor(4), key=torch.randn(1, 4, 32, d),
        value=torch.randn(1, 4, 32, d), mask=mask)


def _flat(o):
    return [o["x"], *o["w"], *o["q"], o["cos"], o["sin"], o["length"], o["key"], o["value"], o["mask"]]


def test_a_declined_layer_writes_its_cache_once_and_a_leaking_one_is_not_taken():
    """Operands the kernel declines at run time (a full cache, a strided input) run the recorded parts,
    which raise or answer as before, with nothing written by the attempt. A layer whose inner value is
    returned is refused by name."""
    torch = _torch()
    if torch is None:
        return
    with torch.no_grad():
        o = _operands(torch, 1)
        torch._C._capture_begin(_flat(o), in_place=True)
        outs = _layer(torch, **o)
        trace = torch._C._capture_end(list(outs))
        report = trace.fusion()
        assert report["decoder_layers"] == 1 and report["layer_refusals"] == [], report

        def both(change):
            mine, eager = _operands(torch, 2), _operands(torch, 2)
            change(mine), change(eager)
            torch._C._capture_replay_counters(True)
            have = trace.replay(_flat(mine))[0]
            counters = torch._C._capture_replay_counters(True)
            want = _layer(torch, **eager)[0]
            _same(torch, [have, mine["key"], mine["value"], mine["length"]],
                  [want, eager["key"], eager["value"], eager["length"]], "a layer by hand")
            assert int(mine["length"]) == int(eager["length"]) == 7
            return counters

        assert both(lambda o: None)["decoder_layers"] == 1

        def strided(o):
            o["x"] = torch.stack((o["x"], o["x"]), dim=-1)[..., 0]
            assert not o["x"].is_contiguous()

        counters = both(strided)
        assert counters["decoder_layers"] == 0 and any("contiguous" in r for r in counters["fallback_reasons"]), counters

        # Positions past the cache's end: `index_copy_`'s own error, no row written.
        full = _operands(torch, 2)
        full["length"].fill_(31)
        before = full["key"].clone()
        try:
            trace.replay(_flat(full))
        except (IndexError, RuntimeError):
            pass
        else:
            raise AssertionError("an append past the end of the cache did not raise")
        assert torch.equal(full["key"], before), "a refused append wrote to the cache"

        o = _operands(torch, 1)
        torch._C._capture_begin(_flat(o), in_place=True)
        outs = _layer(torch, leak=True, **o)
        report = torch._C._capture_end(list(outs)).fusion()
        assert report["decoder_layers"] == 0, report
        assert any("read outside the layer" in r for r in report["layer_refusals"]), report


def _main():
    tests = [
        test_a_layer_run_whole_equals_its_parts_bit_for_bit,
        test_the_layer_of_every_supported_architecture_runs_whole,
        test_a_layer_the_kernel_does_not_know_runs_as_its_parts,
        test_a_declined_layer_writes_its_cache_once_and_a_leaking_one_is_not_taken,
        test_only_a_long_prompt_of_one_sequence_may_differ_from_its_parts,
        test_a_long_prompt_is_within_the_attention_bound_of_its_parts,
        test_a_long_prompt_has_the_same_bits_on_one_thread_and_on_four,
    ]
    return _skip.run_tests([(t.__name__, t) for t in tests], suite="test_decoder_layer")


if __name__ == "__main__":
    sys.exit(_digest() if "--digest" in sys.argv else _main())
