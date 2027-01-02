"""A static cache that keeps float16 (issue #638).

Only the storing rounds: a compiled answer must have the bits of the uncompiled one on the same kind of
cache, whichever steps of a layer run fused. A graph made for one type must never run on a cache of the
other. And the ends of float16 must not turn an answer into NaN.
"""

import contextlib
import os
import pathlib
import platform
import sys
from unittest import mock

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "torchnative" / "python"), str(_REPO_ROOT / "tests" / "_support"),
                str(_REPO_ROOT / "tests" / "export")]

import torch

import _skip
import torchnative.compile as C
from test_compile_drafting import _llama
from test_kept_graphs import _ask, _log, _place, _start
from torchnative.compile import static_cache
from torchnative.compile.half import MOST, half_layer, kept_type
from torchnative.quant import quantize_
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.cache_utils import StaticCache, StaticLayer

LAYERS = 2


@contextlib.contextmanager
def _set(**names):
    """Environment variables for a while; None takes one away."""
    before = {name: os.environ.get(name) for name in names}
    try:
        for name, value in names.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value
        yield
    finally:
        for name, value in before.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value


def _qwen(quantised=True):
    torch.manual_seed(3)
    cfg = Qwen3Config(vocab_size=96, hidden_size=128, intermediate_size=1536, num_hidden_layers=LAYERS, head_dim=48,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    cfg._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(cfg).eval()
    if quantised:
        quantize_(model, "q8_0")
    return model


def _talk(model, dtype, prompt=9, steps=5):
    """The logits of a prompt and of single tokens after it, and the cache."""
    ids = (torch.arange(prompt + steps) * 7 % 96)[None]
    cache, got = static_cache(model.config, 64, dtype=dtype), []
    with torch.no_grad():
        for start, end in [(0, prompt), *((k, k + 1) for k in range(prompt, prompt + steps))]:
            got.append(model(ids[:, start:end], past_key_values=cache, use_cache=True).logits.clone())
    return got, cache


@contextlib.contextmanager
def _queries_in_float16():
    """What a replay does on a cache in float16, for an uncompiled model: it rounds the query as the keys are."""
    functional = torch.nn.functional
    attend = functional.scaled_dot_product_attention
    rounded = lambda query, *a, **k: attend(query.clamp(-MOST, MOST).to(torch.float16).to(query.dtype), *a, **k)
    with mock.patch.object(functional, "scaled_dot_product_attention", rounded):
        yield


def _equal(have, want):
    return len(have) == len(want) and all(torch.equal(h, w) for h, w in zip(have, want))


def test_a_compiled_answer_has_the_bits_of_the_uncompiled_one():
    for quantised, whole in ((True, "1"), (True, "0"), (False, "0")):
        with _set(TORCHNATIVE_REPLAY_LAYERS=whole):
            with _queries_in_float16():
                want, plain = _talk(_qwen(quantised), torch.float16)
            model = C.attach_to_module(_qwen(quantised), backend="replay")
            _talk(model, torch.float16)  # records
            torch._C._capture_replay_counters(True)
            got, cache = _talk(model, torch.float16)
            counters = torch._C._capture_replay_counters(True)
        assert _equal(got, want), (quantised, whole)
        for a, b in zip(cache.layers, plain.layers):
            assert a.keys.dtype == a.values.dtype == torch.float16
            assert torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
            assert int(a.cumulative_length) == int(b.cumulative_length) == 14
        # Nothing was widened as a whole, which would cost more than it saves.
        assert counters["fused_kv_append"] == counters["gqa_sdpa"] == 6 * LAYERS, counters
        if whole == "1" and platform.machine() in ("arm64", "aarch64"):
            assert counters["one_token_layers"] == 5 * LAYERS, counters


def test_a_graph_for_one_type_is_not_run_on_a_cache_of_the_other():
    with _queries_in_float16():
        want = {torch.float16: _talk(_qwen(), torch.float16)[0]}
    want[torch.float32] = _talk(_qwen(), torch.float32)[0]
    assert not _equal(*want.values()), "the types cannot be told apart here"
    model = C.attach_to_module(_qwen(), backend="replay")
    _talk(model, torch.float16)  # records, which rounds no query
    for dtype in (torch.float32, torch.float16, torch.float32, torch.float16):
        got, cache = _talk(model, dtype)
        assert _equal(got, want[dtype]) and cache.layers[0].keys.dtype == dtype, dtype


def _ran(background, call):
    """What `call` gives, and whether all of it ran from graphs."""
    stats = background.engine.stats
    hit, missed = stats["hit"], stats.get("missed", 0)
    return call(), stats["hit"] > hit and stats.get("missed", 0) == missed


def _runs(background, call, want, where):
    """`call` gives `want`, and all of it runs from graphs."""
    stats = background.engine.stats
    hit, missed = stats["hit"], stats.get("missed", 0)
    got = call()
    assert torch.equal(got, want), f"{where}: another answer, {got.tolist()} and not {want.tolist()}"
    assert stats["hit"] > hit and stats.get("missed", 0) == missed, (
        f"{where}: {stats['hit'] - hit} calls from graphs, {stats.get('missed', 0) - missed} without")


def test_a_static_cache_of_transformers_ends_on_graphs():
    """In the first process they are compiled when it comes, in the second they are read. Beside it, the set for
    float16 stays only if it is used."""
    model = _llama(0)
    want, room = _ask(model, 9), lambda: StaticCache(config=model.config, max_cache_len=64)
    with _set(TORCHNATIVE_KV_FLOAT16="1"), _place(model) as (_, graphs), _log() as said:
        for start, uses_both in ((1, True), (2, True), (3, False), (4, False)):
            fast, background = _start(model, graphs)
            made = background.engine.stats["translate"]
            if uses_both:
                _runs(background, lambda: _ask(fast, 9), want, f"start {start}, float16")
            # The first call is answered at once, without graphs.
            cache = room()
            answer = _ask(fast, 9, past_key_values=cache)
            assert torch.equal(answer, want), (start, answer, want)
            assert cache.layers[0].keys.dtype == torch.float32, (start, cache.layers[0].keys.dtype)
            assert background.ready, "the set for float16 is lost meanwhile"
            assert background.wait(300) and background._done.is_set(), (start, background.error)
            translated = background.engine.stats["translate"] - made
            assert (translated > 0) == (start == 1), (start, translated)
            _runs(background, lambda: _ask(fast, 9, past_key_values=room()), want, f"start {start}, float32")
            assert set(background.sets) == ({StaticLayer, half_layer()} if uses_both else {StaticLayer}), (start, background.sets)
            if not uses_both:  # it comes back when it is wanted after all
                answer = _ask(fast, 9)
                assert torch.equal(answer, want), (start, answer, want)
                assert background.wait(300), (start, background.error)
            _runs(background, lambda: _ask(fast, 9), want, f"start {start}, float16 at the end")
            background.stop()
        assert not said and len(list(graphs.iterdir())) == 2, (said, list(graphs.iterdir()))


def test_kept_graphs_that_arrive_in_the_middle_of_a_call_serve_the_next():
    """Such a call has its cache in float32 still, so they are not for it. That was remembered for its sizes
    alone, and no later answer of these sizes ran from graphs."""
    model = _llama(0)
    want = _ask(model, 9)
    with _set(TORCHNATIVE_KV_FLOAT16="1"), _place(model) as (_, graphs), _log() as said:
        for start in (1, 2):
            fast, background = _start(model, graphs)
            assert background.kept == (start == 2)
            with mock.patch.object(background, "serves", lambda cache: False):  # as before they were there
                cache = static_cache(model.config, 64)
                answer = _ask(fast, 9, past_key_values=cache)
                assert torch.equal(answer, want) and cache.layers[0].keys.dtype == torch.float32, (start, answer)
            for time in (1, 2):
                _runs(background, lambda: _ask(fast, 9, past_key_values=static_cache(model.config, 64)), want, f"start {start}, time {time}")
            background.stop()
        assert not said, said


def test_a_cache_waits_in_float32_for_the_graphs():
    """Uncompiled, a layer in float16 widens its whole room for each token. So the cache turns when the graphs are
    there, in the middle of a session, and the answers are those of the plain model."""
    model, second = _llama(0), torch.arange(5)[None] + 30
    want_first = _ask(model, 9)
    want = _ask(model, 9, past_key_values=(plain := StaticCache(config=model.config, max_cache_len=256))), plain
    with _set(TORCHNATIVE_KV_FLOAT16="1"):
        fast = C.in_background(model)
        background = fast.torchnative_compile["background"]
        with background.busy():  # the compile rests, so there are no graphs yet
            cache, chosen = static_cache(model.config, 256), static_cache(model.config, 256, dtype=torch.float16)
            first = _ask(fast, 9, past_key_values=cache)
            assert torch.equal(first, want_first) and cache.layers[0].keys.dtype == torch.float32
            _ask(fast, 9, past_key_values=chosen)
            assert chosen.layers[0].keys.dtype == torch.float16, "a type that was asked for is not kept"
            assert not background.ready
        assert background.wait(300), background.error
        held = cache.layers[0].keys[:, :, :int(cache.get_seq_length())].clone()
        turn = torch.cat([first, second], 1)
        ask = lambda model, cache: model.generate(  # noqa: E731
            turn, attention_mask=torch.ones_like(turn), past_key_values=cache, max_new_tokens=6, do_sample=False, pad_token_id=0)
        got, compiled = _ran(background, lambda: ask(fast, cache))
        assert compiled and torch.equal(got, ask(model, want[1]))
        assert cache.layers[0].keys.dtype == torch.float16
        assert torch.equal(cache.layers[0].keys[:, :, :held.shape[2]], held.to(torch.float16))
        # Several sequences have no graphs, so their cache stays as it is fast.
        both, many = torch.arange(8).reshape(2, 4) + 3, static_cache(model.config, 64)
        fast.generate(both, attention_mask=torch.ones_like(both), past_key_values=many, max_new_tokens=3, do_sample=False, pad_token_id=0)
        assert many.layers[0].keys.dtype == torch.float32
        background.stop()


def test_an_unused_set_is_let_go_after_a_compile_too():
    model = _llama(0)
    with _set(TORCHNATIVE_KV_FLOAT16="1"):
        fast = C.in_background(model)
        background = fast.torchnative_compile["background"]
        assert background.wait(300), background.error
        first = background._entries()
        _ask(fast, 9, past_key_values=StaticCache(config=model.config, max_cache_len=64))
        assert background.wait(300) and set(background.sets) == {StaticLayer}, background.sets
        left = background._entries()
        assert left and not {id(x) for x in left} & {id(x) for x in first}
        background.stop()


def test_numbers_beyond_float16_become_its_largest_and_not_infinite():
    layer = half_layer()(4)
    given = torch.tensor([1.0, 65504.0, 65519.0, 70000.0, -1e30, float("inf"), 1e-9, 1 / 3]).reshape(1, 1, 1, 8)
    keys, values = layer.update(given, -given)
    want = torch.tensor([1.0, MOST, MOST, MOST, -MOST, MOST, 0.0, float(torch.tensor(1 / 3).half())])
    assert keys.dtype == values.dtype == torch.float32
    assert torch.equal(keys[0, 0, 0], want) and torch.equal(values[0, 0, 0], -want), keys[0, 0, 0]
    nan = half_layer()(4).update(torch.full((1, 1, 1, 8), float("nan")), given)[0]
    assert nan[0, 0, 0].isnan().all(), "a NaN is hidden"


def test_the_fused_append_has_the_same_ends():
    """Values of 1e6: the cache holds 65,504 for them with every way to append, and no answer is NaN."""
    def big():
        model = _qwen(False)
        with torch.no_grad():
            for layer in model.model.layers:
                layer.self_attn.v_proj.weight.mul_(1e7)
        quantize_(model, "q8_0")
        return model

    with _queries_in_float16():
        want, _ = _talk(big(), torch.float16)
    for whole in ("1", "0"):
        with _set(TORCHNATIVE_REPLAY_LAYERS=whole):
            model = C.attach_to_module(big(), backend="replay")
            _talk(model, torch.float16)
            got, cache = _talk(model, torch.float16)
        assert float(cache.layers[0].values.float().abs().max()) == MOST
        assert _equal(got, want) and all(bool((x.abs() < float('inf')).all()) for x in got), whole


def test_who_decides_the_type():
    config, fast = _qwen(False).config, torch._C._sdpa_decode_counters()["multiplies_float16"]
    with _set(TORCHNATIVE_KV_FLOAT16=None):
        assert kept_type(config) == (torch.float16 if fast else torch.float32)
        config.model_type = "gemma4_text"
        assert kept_type(config) == torch.float32
        config.model_type = "qwen3"
    for asked, dtype in (("0", torch.float32), ("1", torch.float16)):
        with _set(TORCHNATIVE_KV_FLOAT16=asked):
            assert kept_type(config) == dtype
            assert kept_type(config, torch.float32) == torch.float32 and kept_type(config, torch.float16) == torch.float16
    try:
        static_cache(config, 8, dtype=torch.bfloat16)
        raise AssertionError("bfloat16 was taken")
    except ValueError as error:
        assert "float16 or torch.float32" in str(error)


def test_a_processor_without_the_instruction_keeps_float32():
    """There `float16` numbers are widened first, which is slower than `float32` where the clock is low."""
    model = _qwen(False)
    for fast, dtype in ((False, torch.float32), (True, torch.float16)):
        with _set(TORCHNATIVE_KV_FLOAT16=None), mock.patch.object(torch._C, "_sdpa_decode_counters", lambda: {"multiplies_float16": fast}):
            assert kept_type(model.config) == dtype
            cache = static_cache(model.config, 32)
            assert (type(cache.layers[0]) is half_layer()) == fast


def test_a_cache_the_caller_chose_keeps_its_type():
    model = C.attach_to_module(_qwen(), backend="replay")
    with _set(TORCHNATIVE_KV_FLOAT16="1"):
        cache = StaticCache(config=model.config, max_cache_len=64)
        _ask(model, 9, past_key_values=cache)
        assert all(type(layer) is StaticLayer and layer.keys.dtype == torch.float32 for layer in cache.layers)
        # A model that computes in another type keeps that type as well.
        layer = half_layer()(4)
        layer.update(*[torch.ones(1, 1, 1, 8, dtype=torch.bfloat16)] * 2)
        assert layer.keys.dtype == torch.bfloat16


def test_room_that_is_not_used_takes_no_memory():
    """As in float32. The room of a cache is up to twice what it holds."""
    if sys.platform not in ("darwin", "linux", "android"):
        _skip.skip(f"no reading of the process's own memory on {sys.platform}")
        return
    from _memory import charged

    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        start = charged()
        x = torch.zeros(1, 8, 1 << 20, 8, dtype=dtype)
        assert charged() - start < 8 << 20, f"{dtype}: {(charged() - start) >> 20} MB for zeros nobody wrote"
        x[0, 0, 0, 0] = 1
        assert float(x[0, 0, :4].sum()) == 1
        # Another size next, so that it does not take the memory of this one.
        del x


def test_the_cache_grows_and_is_cut_back_in_its_type():
    model = _qwen()
    cache = static_cache(model.config, 256, dtype=torch.float16)
    for layer in cache.layers:
        layer.max_cache_len = 16
    got = _ask(C.attach_to_module(_qwen(), backend="replay"), 9, past_key_values=static_cache(model.config, 256, dtype=torch.float16))
    from torchnative.compile.background import _make_room

    with torch.no_grad():
        model(torch.arange(9)[None], past_key_values=cache, use_cache=True)
    held = cache.layers[0].keys[:, :, :9].clone()
    _make_room(cache, 40)
    assert cache.layers[0].keys.dtype == torch.float16 and cache.layers[0].keys.shape[2] == 64
    assert torch.equal(cache.layers[0].keys[:, :, :9], held) and got.shape[1] == 21
    cache.crop(-4)
    assert int(cache.get_seq_length()) == 5


if __name__ == "__main__":
    only = sys.argv[1:]
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and (not only or any(o in n for o in only))]
    raise SystemExit(1 if _skip.run_tests(tests, suite="test_half_cache") else 0)
