"""`torchnative.compile.in_background`: answers at once, faster when the graphs are ready (issue #582).

A request must never wait for a compile and must never get another answer because
of one: not while the thread is tracing, not with its graphs, not for a call it did
not foresee.
"""

import contextlib
import ctypes
import gc
import os
import pathlib
import subprocess
import sys
import threading
import time
import weakref

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "torchnative" / "python"), str(_REPO_ROOT / "tests" / "_support")]

import torch

import _skip
from _memory import charged
from torchnative.compile import _all_engines, attach_to_module, in_background, replay_stats, static_cache
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache, StaticCache


def _model(fmt=None):
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=512)).eval()
    if fmt:
        from torchnative.quant import quantize_

        quantize_(model, fmt)
    return model


def _ask(model, ids, new=8, cache=None, sampled=False, **kw):
    if cache is None:
        cache = static_cache(model.config, ids.shape[1] + new)
        for layer in cache.layers:  # `in_background` lets it grow, a plain model does not
            layer.max_cache_len = max(layer.max_cache_len, ids.shape[1] + new)
    return model.generate(ids, attention_mask=torch.ones_like(ids), past_key_values=cache, max_new_tokens=new,
                          do_sample=sampled, eos_token_id=None, pad_token_id=0, **kw)


def _state(model):
    background = model.torchnative_compile["background"]
    return background, background.engine


def _prompts():
    torch.manual_seed(3)
    return [torch.randint(0, 128, (1, n)) for n in (3, 8, 21, 40)]


def test_answers_before_during_and_after_are_those_of_the_plain_model():
    """With float32 throughout. A cache that turns to float16 when the graphs are there (#638) rounds from then on, so
    before that an answer is the one of either type: they part in q4_0 here, at two tokens 0.000007 apart."""
    for asked in ("0", "1"):
        with _float16(asked):
            _before_during_and_after(both=asked == "1")


def _before_during_and_after(both):
    for fmt in (None, "q4_0"):
        plain = _model(fmt)
        prompts = _prompts()
        want = [_ask(plain, ids) for ids in prompts]
        with _float16("0"):
            also = [_ask(plain, ids) for ids in prompts] if both else want
        with _patience(2.0):
            fast = in_background(plain)
        background, engine = _state(fast)
        asked = 0
        while not background._done.is_set() or not asked:
            answer = _ask(fast, prompts[asked % 4])
            assert any(torch.equal(answer, x[asked % 4]) for x in (want, also)), f"{fmt}: another answer during the compile"
            asked += 1
        assert background.ready, background.error
        made, hits = engine.stats["translate"], engine.stats["hit"]
        missed = engine.stats.get("missed", 0)
        for ids, answer in zip(prompts, want):
            assert torch.equal(_ask(fast, ids), answer), f"{fmt}: another answer with the graphs"
        assert engine.stats["translate"] == made and engine.stats.get("missed", 0) == missed, engine.stats
        assert engine.stats["hit"] == hits + 8 * len(prompts), "a step did not use a graph"
        background.stop()


def test_a_quantised_model_is_compiled_though_the_original_is_gone():
    """`model = in_background(model)`. The copy's layers used to find their weights through the original's (#741)."""
    with _float16("0"):
        for fmt in ("q4_0", "q8_0"):
            model, ids = _model(fmt), _prompts()[1]
            want = _ask(model, ids)
            model = in_background(model)
            gc.collect()
            assert torch.equal(_ask(model, ids), want)
            background, engine = _state(model)
            assert background.wait(300), background.error
            hits = engine.stats["hit"]
            assert torch.equal(_ask(model, ids), want) and engine.stats["hit"] == hits + 8, engine.stats
            background.stop()


def test_the_readmes_call_compiles_every_format():
    """The README's own lines, run as they stand: a model that stays uncompiled there is a fault (#741)."""
    for readme in ("README.md", "docs/locale/README_ko.md"):
        blocks = (_REPO_ROOT / readme).read_text(encoding="utf-8").split("```python\n")[1:]
        (code,) = [block.split("```")[0] for block in blocks if "in_background(" in block]
        for fmt in (None, "q8_0", "q4_0"):
            call = code.replace('"q8_0")', f'"{fmt}")') if fmt else code.replace("quantize_(model,", "print(")
            ids = _prompts()[1]
            names = {"model": _model(), "inputs": {"input_ids": ids, "attention_mask": torch.ones_like(ids)}}
            names["model"].generation_config.eos_token_id = None
            exec(call, names)
            gc.collect()
            background, engine = _state(names["model"])
            assert background.wait(300), (readme, fmt, background.error)
            hits = engine.stats["hit"]
            _ask(names["model"], ids)
            assert engine.stats["hit"] == hits + 8, (readme, fmt, engine.stats)
            background.stop()


def test_a_restored_quantised_layer_never_finds_another_layers_weight():
    """A layer from a file brings a number that may be another layer's in this process. A copy on the same tensors shares it."""
    from torchnative.quant import _layer

    model = _model("q4_0")
    first, second = (layer.mlp.up_proj for layer in model.model.layers)
    copies = []
    for number in (first._handle, second._handle):
        copies.append(type(first).__new__(type(first)))
        copies[-1].__setstate__({**vars(first), "_handle": number})
    twin, loaded = copies
    assert twin._handle == first._handle and _layer(twin._handle) is first
    assert loaded._handle not in (first._handle, second._handle) and _layer(loaded._handle) is loaded
    assert _layer(second._handle) is second


def test_only_the_compiling_thread_is_compiling():
    """`torch.compiler.is_compiling()` is false for a caller during the compile: what transformers' layers are
    wrapped in since 5.24 would take the way of a trace there, and spoil the trace."""
    seen = {True: set(), False: set()}  # for another thread, and for the compiling one
    plain = _model()

    def backend(gm, example_inputs):
        seen[False].add(bool(torch.compiler.is_compiling()))
        asked = threading.Thread(target=lambda: seen[True].add(bool(torch.compiler.is_compiling())))
        asked.start(), asked.join()
        return gm.forward

    fast = in_background(plain, backend=backend)
    background, _ = _state(fast)
    assert background.wait(300), background.error
    assert seen == {True: {False}, False: {True}}, seen
    assert not torch.compiler.is_compiling()
    background.stop()


def test_a_seed_set_during_the_compile_stays(seconds=90):
    """Dynamo saves torch's random state before each trace and puts it back after it. A trace beside a caller undid the
    caller's `torch.manual_seed` and the numbers it had drawn (#688)."""
    def sampled():
        torch.manual_seed(5)
        return _ask(model, ids, sampled=True).tolist()

    plain = _model()
    ids = _prompts()[1]
    torch.manual_seed(5)
    first, second = torch.rand(4), torch.rand(4)
    model = plain
    want = sampled()
    model = in_background(plain)
    background, _ = _state(model)
    looks, undone, answers, other = 0, 0, 0, 0
    until = time.monotonic() + seconds
    try:
        while not background._done.is_set() and time.monotonic() < until:
            for _ in range(40):  # a call would make the compile rest: these only draw
                torch.manual_seed(5)
                time.sleep(0.003)
                one = torch.rand(4)
                time.sleep(0.003)
                undone += not (torch.equal(one, first) and torch.equal(torch.rand(4), second))
                looks += 1
            other += sampled() != want
            answers += 1
        assert background.ready, background.error
    finally:
        background.stop()
    assert looks >= 40 and answers, (looks, answers)
    assert (undone, other) == (0, 0), f"{undone} of {looks} looks, {other} of {answers} answers"


def test_a_torch_without_the_private_name_still_compiles():
    """The mark of the compiling thread hangs on a private name of torch. This fails when the name disappears,
    and shows that a model is then compiled as before, with a line in the log."""
    assert hasattr(torch.compiler, "_compile_session_context"), "torch renamed it: mark the thread another way"
    source = "\n".join((
        "from test_background_compile import _ask, _model, _state  # first: it puts our torch on the path",
        "import torch",
        "from torchnative.compile import background, in_background",
        "session = torch.compiler._compile_session_context",
        "del torch.compiler._compile_session_context",
        "background._compiling_for_itself()",
        "torch.compiler._compile_session_context = session  # Dynamo's own calls need it",
        "plain = _model()",
        "fast = in_background(plain)",
        "work, engine = _state(fast)",
        "assert work.wait(300), work.error",
        "assert torch.compiler._compile_session_context is session",
        "assert engine.stats['translate'] == 3, engine.stats",
        "ids = torch.arange(3, 12)[None]",
        "assert torch.equal(_ask(fast, ids), _ask(plain, ids))",
        "work.stop()",
    ))
    done = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True, timeout=400,
                          cwd=pathlib.Path(__file__).parent)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "not known here" in done.stderr, done.stderr[-2000:]


def test_each_graph_is_compiled_once():
    """One graph for a prompt of any length that starts a cache, which transformers calls without a mask, one for a
    prompt that goes on in it, and one for a single token, each for a cache of any room. Dynamo made each for the
    first sizes only, and all three again when it saw them change (#611)."""
    plain = _model()
    fast = in_background(plain)
    background, engine = _state(fast)
    assert background.wait(300), background.error
    assert engine.stats["translate"] == 3 and not engine.dynamic_refusals, (engine.stats, engine.dynamic_refusals)
    before = dict(engine.stats)
    for length in (2, 5, 9, 31, 70):  # 5 and 9 are the compile's own
        ids = torch.arange(3, 3 + length)[None]
        assert torch.equal(_ask(fast, ids), _ask(plain, ids)), length
    assert engine.stats["translate"] == 3 and engine.stats.get("missed", 0) == before.get("missed", 0), engine.stats
    # Two sequences at once are no call of these: uncompiled, and not begun with the shapes of one.
    ids = torch.arange(3, 13).view(2, 5)
    assert torch.equal(_ask(fast, ids), _ask(plain, ids)) and engine.stats["missed"] > before.get("missed", 0)
    background.stop()


def _kept_by_the_c_library():
    """How much of the memory is freed blocks that glibc has not given back."""
    try:
        trim = ctypes.CDLL(None).malloc_trim
    except AttributeError:
        return "no malloc_trim here"
    held = charged()
    trim(0)
    return f"{(held - charged()) / 2**20:.0f} MB of the process went with malloc_trim"


@contextlib.contextmanager
def _float16(asked):
    before = os.environ.get("TORCHNATIVE_KV_FLOAT16")
    os.environ["TORCHNATIVE_KV_FLOAT16"] = asked
    try:
        yield
    finally:
        os.environ.pop("TORCHNATIVE_KV_FLOAT16")
        if before is not None:
            os.environ["TORCHNATIVE_KV_FLOAT16"] = before


def _refusal(call):
    try:
        call()
    except ValueError as error:
        return str(error)
    raise AssertionError("taken")


def test_a_prompt_longer_than_its_cache_is_refused_in_words():
    """It was `index_copy_(): index 1024 is out of bounds for dimension 2 with size 1024`."""
    long = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
                       num_key_value_heads=2, max_position_embeddings=4096)
    torch.manual_seed(3)
    ids = torch.randint(0, 128, (1, 1100))
    with torch.no_grad():
        model = attach_to_module(LlamaForCausalLM(long).eval(), backend="replay")
        cache = static_cache(long, 2048)
        said = _refusal(lambda: model(ids, past_key_values=cache, use_cache=True))
        assert said.startswith("1100 tokens do not fit into this cache: it has room for 1024 now and may grow to 2048"), said
        assert cache.get_seq_length() == 0, "something was written"
        model(ids[:, :1000], past_key_values=cache, use_cache=True)
        said = _refusal(lambda: model(ids[:, 1000:], past_key_values=cache, use_cache=True))
        assert said.startswith("1100 tokens do not fit into this cache, which holds 1000:"), said
        model(ids[:, 1000:1024], past_key_values=cache, use_cache=True)  # exactly full
        assert cache.get_seq_length() == 1024
        small = StaticCache(config=long, max_cache_len=32)
        said = _refusal(lambda: model(ids[:, :33], past_key_values=small, use_cache=True))
        assert "`max_cache_len` of at least 33" in said, said
    plain = _model()
    fast = in_background(plain)
    background, _ = _state(fast)
    try:
        said = _refusal(lambda: fast.generate(ids[:, :60], past_key_values=static_cache(plain.config, 40), max_new_tokens=2, do_sample=False))
        assert said.startswith("60 tokens do not fit into this cache: it has room for 40"), said
    finally:
        background.stop()


def test_a_large_room_costs_nothing_and_no_size_is_recorded_for_a_caller():
    with _float16("0"):  # with the caches of transformers, which have all their room from the start
        _a_large_room()


def _a_large_room():
    # A session without a token limit has room for the whole context. When such a call
    # was recorded, it took a copy of the room for every layer: 18 GB in Qwen3-0.6B (#586).
    if sys.platform not in ("darwin", "linux", "android"):
        _skip.skip(f"no reading of the process's own memory on {sys.platform}")
        return
    mb = 1024 * 1024
    plain = _model("q4_0")
    prompts = _prompts()[:2]  # short ones: the mask is prompt times room, once for all layers
    want = {ids.shape[1]: _ask(plain, ids) for ids in prompts}
    fast = in_background(plain)
    assert _state(fast)[0].wait(300), _state(fast)[0].error
    before = replay_stats()
    # Two layers of 24 MB; the second room fits in the memory of the first. The first may
    # leave the C library with the freed masks, 40 MB; with records it was 165.
    for room, most in ((200_000, 100), (190_000, 24), (333, 24), (200_000, 24)):
        for ids in prompts:
            start = charged()
            cache = StaticCache(config=plain.config, max_cache_len=room)
            answer = _ask(fast, ids, cache=cache)
            assert torch.equal(answer, want[ids.shape[1]]), f"another answer in a room of {room}"
            more = torch.cat([answer, ids], dim=1)
            _ask(fast, more, cache=cache)
            grown = charged() - start
            assert grown < most * mb, f"{grown / mb:.0f} MB more in a room of {room}; {_kept_by_the_c_library()}"
            del cache
    after = replay_stats()
    assert after["captured"] == before["captured"] and after["eager"] == before["eager"], (before, after)
    assert after["blended"] > before["blended"] and not after["reasons"], after["reasons"]


def test_a_cache_that_grows_stays_compiled():
    """No call runs uncompiled when the room doubles: in the prompt, at once after it, some tokens later or
    twice, nor for a prompt exactly as long as the room (#622). The answers are the plain model's."""
    from torchnative.compile import background as module

    plain = _model("q4_0")
    fast = in_background(plain)
    background, engine = _state(fast)
    assert background.wait(300) and background.ready, background.error
    first, module._FIRST_ROOM = module._FIRST_ROOM, 32
    try:
        for prompt, new, rooms in ((10, 8, 32), (20, 30, 64), (31, 8, 64), (32, 8, 64), (33, 8, 64), (64, 8, 128), (20, 60, 128)):
            torch.manual_seed(prompt)
            ids = torch.randint(0, 128, (1, prompt))
            cache = module.static_cache(plain.config, 400)
            missed = engine.stats.get("missed", 0)
            answer = _ask(fast, ids, new, cache)
            assert engine.stats.get("missed", 0) == missed, f"prompt {prompt}, {new} new: a call ran uncompiled"
            assert cache.layers[0].keys.shape[2] == rooms, (prompt, new, cache.layers[0].keys.shape)
            assert torch.equal(answer, _ask(plain, ids, new)), f"prompt {prompt}, {new} new: another answer"
    finally:
        module._FIRST_ROOM = first


def test_the_given_model_is_not_changed_and_shares_the_weights():
    plain = _model()
    before = {name: id(p) for name, p in plain.named_parameters()}
    fast = in_background(plain)
    background, engine = _state(fast)
    assert "forward" not in vars(plain) and "generate" not in vars(plain) and not hasattr(plain, "torchnative_compile")
    assert {name: id(p) for name, p in fast.named_parameters()} == before
    # Another user of the model switches its attention meanwhile.
    plain.config._attn_implementation = "eager"
    assert background.wait(120), background.error
    assert fast.config._attn_implementation == "sdpa"
    background.stop()


def test_a_call_nobody_foresaw_runs_uncompiled_and_compiles_nothing():
    plain = _model()
    fast = in_background(plain)
    background, engine = _state(fast)
    assert background.wait(120), background.error
    made = engine.stats["translate"]
    ids = _prompts()[1]
    assert torch.equal(_ask(fast, ids, cache=DynamicCache(config=plain.config)), _ask(plain, ids, cache=DynamicCache(config=plain.config)))
    pair = torch.cat([ids, ids.flip(1)])
    assert torch.equal(_ask(fast, pair), _ask(plain, pair))
    assert engine.stats["translate"] == made
    assert engine.stats["missed"] > 0
    background.stop()


def test_a_failed_compile_leaves_a_model_that_answers():
    plain = _model()

    def refuse(gm, example_inputs):
        raise RuntimeError("no such back end")

    fast = in_background(plain, backend=refuse)
    background, engine = _state(fast)
    assert not background.wait(120) and background.error is not None
    ids = _prompts()[0]
    assert torch.equal(_ask(fast, ids), _ask(plain, ids))


@contextlib.contextmanager
def _patience(seconds):
    """These tests ask without a pause, which the compile gives way to for a minute."""
    import torchnative.compile.background as B

    was, B._PATIENCE = B._PATIENCE, seconds
    try:
        yield B
    finally:
        B._PATIENCE = was


def test_the_compile_rests_while_a_call_runs_and_finishes_under_calls_that_never_end():
    with _patience(2.0) as B:
        fast = in_background(_model())
        background, engine = _state(fast)
        steps, thread = [], background._thread.ident
        rest = background._gate.rest
        background._gate.rest = lambda: (rest(), steps.append(time.monotonic()))
        while len(steps) < 100:
            time.sleep(0.003)
        with background.busy():
            time.sleep(0.5)  # what was going on between two rests ends
            seen = len(steps)
            time.sleep(1.0)
            assert len(steps) == seen, f"{len(steps) - seen} steps while a call ran"
            assert background.wait(120), background.error  # the patience is over: it goes on
        assert engine.gate is None and thread not in B._resting
        background.stop()


def test_models_of_one_class_compiled_after_and_beside_each_other_do_not_disturb_each_other():
    """Issue #586: what Dynamo had seen change was kept per code object, so a model compiled
    after one of the same class with another head size had its `scaling` for a changing float,
    and every graph of it was refused and ran eagerly for good."""
    def model(hidden, heads):
        torch.manual_seed(hidden)
        return LlamaForCausalLM(LlamaConfig(
            vocab_size=64, hidden_size=hidden, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=heads, num_key_value_heads=2, max_position_embeddings=512)).eval()

    before = replay_stats()
    first, *both = (model(*shape) for shape in ((64, 4), (48, 4), (80, 4)))
    ready = []
    for models in ([first], both):
        made = [in_background(m) for m in models]
        for m, fast in zip(models, made):
            assert _state(fast)[0].wait(240), _state(fast)[0].error
            ready.append((m, fast))
    ids = torch.arange(1, 12)[None]
    for m, fast in ready:
        room = lambda: static_cache(m.config, 40)  # noqa: E731
        torch._C._capture_replay_counters(reset=True)
        assert torch.equal(_ask(fast, ids, cache=room()), _ask(m, ids))
        counts = torch._C._capture_replay_counters()
        assert counts["fused_rope"] and not counts["view_copies"], f"a view is copied for each token: {counts}"
    after = replay_stats()
    assert after["refused"] == before["refused"], after["reasons"]
    assert after["eager"] == before["eager"], "a graph ran without its record"
    for _, fast in ready:
        _state(fast)[0].stop()


def test_two_compiles_trace_one_after_the_other():
    """Dynamo reads guard values through names in one dict of the process. Two traces at once
    took each other's: a compile failed, `'StaticCache' object has no attribute '_parameters'`."""
    from torch._dynamo.convert_frame import compile_lock

    traced = threading.Event()

    def backend(gm, example_inputs):
        traced.set()
        return gm.forward

    with compile_lock:  # another model is being traced
        fast = in_background(_model(), backend=backend)
        early = traced.wait(5)
    background, _ = _state(fast)
    assert background.wait(240), background.error
    assert not early, "a trace went on beside another"
    assert traced.is_set()
    background.stop()


def test_a_resting_compile_does_not_hold_up_a_compile_in_the_foreground():
    """The thread rests with the one lock of all traces in its hand. An answer that has to
    compile something else would wait for it, and it for the answer, a whole patience long."""
    from torch._dynamo.convert_frame import compile_lock

    fast = in_background(_model())
    background, _ = _state(fast)
    with background.busy():  # an answer is running
        limit = time.monotonic() + 60
        while compile_lock.acquire(blocking=False):  # until the thread rests inside a trace
            compile_lock.release()
            assert time.monotonic() < limit and not background._done.is_set()
            time.sleep(0.003)
        time.sleep(0.2)
        assert not compile_lock.acquire(blocking=False), "the thread did not rest inside a trace"
        started = time.monotonic()
        other = attach_to_module(_model())
        _ask(other, _prompts()[0], new=2)
        took = time.monotonic() - started
        assert other.torchnative_compile["engine"].stats["translate"], "nothing was compiled"
        assert not background._done.is_set() and background._gate._left > 0
    assert took < 30, f"a foreground compile waited: {took:.0f} s"
    assert background.wait(240), background.error
    background.stop()


def test_the_first_prompt_has_a_mask_where_layers_borrow_their_keys():
    """Gemma 4's last layers take only the last row of a prompt, which transformers does where there is a mask;
    on an empty static cache it leaves the mask out. The mask we add is the causal one, the first and a later
    prompt have the same rows in every layer, and the answers are those of the model on its own cache."""
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    from torchnative.compile import static_cache

    torch.manual_seed(0)
    config = Gemma4TextConfig(
        vocab_size=96, vocab_size_per_layer_input=96, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32, global_head_dim=32, hidden_size_per_layer_input=16,
        num_kv_shared_layers=2, sliding_window=32, layer_types=["sliding_attention", "full_attention"] * 3,
        eos_token_id=None)
    config._attn_implementation = "sdpa"
    plain = Gemma4ForCausalLM(config).eval()
    slices = hasattr(type(plain.model), "_maybe_slice_kv_shared_inputs")  # transformers 5.23 has it, 5.15 has not
    prompt = torch.randint(1, 96, (1, 50))
    still = in_background(plain)  # stopped, so that every call runs the layers' own code
    _state(still)[0].stop()
    _state(still)[0]._thread.join(120)
    given = still.prepare_inputs_for_generation(
        prompt, past_key_values=static_cache(config, 256), attention_mask=torch.ones_like(prompt), use_cache=True,
        is_first_iteration=True)["attention_mask"]
    mask = given["full_attention"]
    assert mask.shape[:3] == (1, 1, 50) and mask.shape[3] > 50, mask.shape
    seen = mask if mask.dtype == torch.bool else mask == 0
    assert torch.equal(seen[0, 0], torch.arange(mask.shape[3]) <= torch.arange(50)[:, None]), "not the causal mask"

    rows = []
    hooks = [layer.register_forward_pre_hook(lambda _, args: rows.append(args[0].shape[1])) for layer in still.model.layers]
    cache = static_cache(config, 256)
    first = _ask(still, prompt, new=1, cache=cache)
    _ask(still, torch.cat([first, prompt[:, :9]], dim=-1), new=1, cache=cache)
    for hook in hooks:
        hook.remove()
    assert rows == [50] * 4 + [1 if slices else 50] * 2 + [10] * 4 + [1 if slices else 10] * 2, rows

    fast = in_background(plain)
    background, engine = _state(fast)
    assert background.wait(240), background.error
    missed = engine.stats.get("missed", 0)
    for n in (7, 50):
        want = plain.generate(prompt[:, :n], attention_mask=torch.ones(1, n, dtype=torch.long), max_new_tokens=12,
                              do_sample=False, pad_token_id=0)
        assert torch.equal(_ask(fast, prompt[:, :n], new=12, cache=static_cache(config, 256)), want), n
    assert engine.stats.get("missed", 0) == missed, engine.stats
    background.stop()


def test_a_new_graph_can_be_run_first_by_two_threads_at_once():
    """torch.fx writes a graph's code at its first run, and two threads that write it at once mix up its names."""
    from torch.fx._lazy_graph_module import _LazyGraphModule
    from torchnative.compile import _replay_backend

    inputs, steps, wrong = [torch.ones(1) for _ in range(40)], 400, []
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-4)  # both threads get to work within one run
    try:
        for _ in range(25):
            graph = torch.fx.Graph()
            given = [graph.placeholder(f"l_in_{i}_") for i in range(len(inputs))]
            total = given[0]
            for i in range(steps):
                total = graph.call_function(torch.add, (total, given[i % len(given)]))
            graph.output((total,))
            run, both = _replay_backend(_LazyGraphModule(torch.nn.Module(), graph), None), threading.Barrier(2)

            def first():
                both.wait()
                try:
                    out = run(*inputs)[0].item()
                    if out != steps + 1:
                        wrong.append(out)
                except Exception as error:  # noqa: BLE001 (any error is the finding)
                    wrong.append(repr(error))

            threads = [threading.Thread(target=first) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
    finally:
        sys.setswitchinterval(interval)
    assert not wrong, f"{len(wrong)} first runs failed, such as {wrong[0]}"


def test_threads_that_record_one_graph_at_many_sizes_get_their_own_answers(kept=3):
    """The records of a graph and what is worked out from them are shared, also while one is being added."""
    import torchnative.compile as compiled

    wrong, interval, most = [], sys.getswitchinterval(), compiled._REPLAY_BLENDED
    compiled._REPLAY_BLENDED = kept  # the table is full at once, and each thread drops from it
    sys.setswitchinterval(1e-5)
    try:
        for _ in range(60):
            graph = type("G", (), {"forward": staticmethod(lambda x, n, m: (x * n + m,))})
            run, all_there = compiled._replay_backend(graph, None), threading.Barrier(4)

            def ask(k):
                all_there.wait()
                for i in range(60):
                    n, m = 2 + (i * 7 + k * 5) % 23, 3 + i * (k + 3) % 19
                    try:
                        out = run(torch.ones(1, 4), n, m)[0].tolist()
                        if out != [[float(n + m)] * 4]:
                            wrong.append((n, m, out))
                    except Exception as error:  # noqa: BLE001 (any error is the finding)
                        wrong.append(repr(error))

            threads = [threading.Thread(target=ask, args=(k,)) for k in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
    finally:
        sys.setswitchinterval(interval)
        compiled._REPLAY_BLENDED = most
    assert not wrong, f"{len(wrong)} calls failed, such as {wrong[0]}"


def test_stopping_frees_the_weights():
    plain = _model()
    weight = weakref.ref(plain.model.layers[0].mlp.up_proj)
    fast = in_background(plain)
    background, engine = _state(fast)
    background.stop()
    assert not background.ready
    background._done.wait(120)
    ids = _prompts()[0]
    _ask(fast, ids)  # still answers
    background._thread.join(10)
    assert engine not in _all_engines
    held = weakref.ref(fast)
    del plain, fast, background, engine
    gc.collect()
    assert weight() is None and held() is None, "a stopped model is still held"


if __name__ == "__main__":
    only = sys.argv[1:]
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and (not only or any(o in n for o in only))]
    raise SystemExit(1 if _skip.run_tests(tests, suite="test_background_compile") else 0)
