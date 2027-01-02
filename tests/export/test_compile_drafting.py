"""`generate(assistant_model=...)` on a compiled model (issue #623).

transformers refuses to draft with a `StaticCache`, which a compiled model runs on.
Claims, all against `generate` of the plain model without a drafter:

* the tokens are the same, whatever number is drafted, with a drafter that is always
  right, one that is mostly wrong, and with prompt lookup;
* from `in_background(model, assistant_model=...)` every check runs from the graphs, and
  replays them, in caches of any size;
* a cache that already holds a part of the prompt is read on from there, where
  transformers alone reads that part twice and gives other tokens;
* `crop` takes tokens back, and the caller's cache is a `StaticCache` again afterwards;
* Gemma 4's drafter, which reads the model's own keys and values, never sees one that
  was not accepted;
* a call of another thread is left as it is meanwhile.

What this cannot find: whether drafting is faster. That is measured with real models.
"""

import copy
import gc
import os
import pathlib
import sys
import tempfile
import threading
import weakref
from unittest import mock

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "torchnative" / "python"), str(_REPO_ROOT / "tests" / "_support")]

import torch

import _skip
from torchnative.compile import attach_to_module, in_background, replay_stats, static_cache
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache, StaticCache

_VOCAB = 48


def _llama(seed, layers=2):
    torch.manual_seed(seed)
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=_VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=layers, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=2048, eos_token_id=None)).eval()


def _gemma(ordered=False):
    """A small Gemma 4 and its kind of drafter, or None where transformers cannot build one."""
    try:
        from transformers import (
            Gemma4AssistantConfig, Gemma4AssistantForCausalLM, Gemma4ForCausalLM, Gemma4TextConfig)

        both = dict(
            vocab_size=_VOCAB, head_dim=16, global_head_dim=32, num_attention_heads=2, num_key_value_heads=1,
            sliding_window=16, pad_token_id=0, bos_token_id=2, eos_token_id=None)
        kinds = ["sliding_attention", "full_attention"]
        torch.manual_seed(0)
        model = Gemma4ForCausalLM(Gemma4TextConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=6, num_kv_shared_layers=2, layer_types=kinds * 3,
            vocab_size_per_layer_input=_VOCAB, hidden_size_per_layer_input=8, **both)).eval()
        drafter = Gemma4AssistantForCausalLM(Gemma4AssistantConfig(
            text_config=dict(
                hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_kv_shared_layers=2, layer_types=kinds,
                vocab_size_per_layer_input=0, hidden_size_per_layer_input=0, **both),
            backbone_hidden_size=32, use_ordered_embeddings=ordered, num_centroids=8, centroid_intermediate_top_k=2)).eval()
    except (ImportError, ValueError) as error:  # 5.23.0: "The set of layer types producing a cache is different"
        _skip.skip(f"this transformers builds no Gemma 4 drafter: {error}")
        return None
    return model, drafter


def _ids(n=9):
    torch.manual_seed(3)
    return torch.randint(3, _VOCAB, (1, n))


def _ask(model, ids, new=24, **kw):
    return model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=new, do_sample=False,
                          pad_token_id=0, **kw)


def _drafting(drafter, n):
    drafter.generation_config.num_assistant_tokens = n
    drafter.generation_config.num_assistant_tokens_schedule = "constant"
    drafter.generation_config.assistant_confidence_threshold = 0
    return drafter


def _compiled(model, drafter):
    fast = in_background(model, assistant_model=drafter)
    background = fast.torchnative_compile["background"]
    assert background.wait(300), background.error
    return fast, background.engine


def _check_from_the_graphs(model, drafter, drafted):
    ids = _ids()
    want = _ask(model, ids)
    fast, engine = _compiled(model, _drafting(drafter, 3))
    made, calls = engine.stats["translate"], 0
    for n in drafted:
        for cache in (None, static_cache(model.config, 512)):
            got = _ask(fast, ids, assistant_model=_drafting(drafter, n), past_key_values=cache)
            assert torch.equal(got, want), f"{n} drafted: other tokens"
            calls += 1
    # Every combination of drafted tokens and room replays: a record for each would fill the
    # few there are, and from then on every check would run operator by operator.
    # A prompt read together with its first drafted tokens has three sizes, one too many for
    # that: one call of each `generate`, with drafters that draft before the prompt is read.
    replay_stats(reset=True)
    asked = [(room, n) for room in (512, 640, 768, 1024, 1536, 2048) for n in drafted]
    for room, n in asked:
        _ask(fast, ids, assistant_model=_drafting(drafter, n), past_key_values=static_cache(model.config, room))
    calls += len(asked)
    stats = replay_stats()
    assert stats["eager"] + stats["integer_records"] <= len(asked) < stats["replayed"] / 4, stats
    # The prompt, one call of each `generate`, may miss the graphs; the checks do not.
    assert engine.stats["translate"] == made and engine.stats.get("missed", 0) <= calls, engine.stats
    got = _ask(fast, ids, past_key_values=static_cache(model.config, 512))
    assert torch.equal(got, want), "other tokens without a drafter"
    fast.torchnative_compile["background"].stop()


def test_every_check_runs_from_the_graphs_and_the_tokens_are_the_same():
    model = _llama(0)
    # A drafter that is mostly wrong. Not more than 3 tokens: when 4 are wrong, transformers
    # 5.15.1 fails in the drafter's own `generate`, with upstream torch and without a compile
    # too ("cannot reshape tensor of 0 elements"); 5.23.0 does not.
    _check_from_the_graphs(model, _llama(1, layers=1), (1, 2, 3))


def test_the_drafter_itself_runs_from_two_graphs():
    """Gemma 4's drafter: one graph up to the sliding window and one past it, for any number of tokens
    held in a cache of any size, and the numbers of the uncompiled drafter."""
    pair = _gemma()
    if pair is None:
        return
    model, drafter = pair
    before, inside = dict(vars(drafter.model)), drafter.model
    fast = in_background(model, assistant_model=_drafting(drafter, 3))
    background = fast.torchnative_compile["background"]
    assert background.wait(300), background.error
    compiled = background.compiled_drafter
    engine = compiled.engine
    assert engine.stats["translate"] == 2 and engine.stats["fail"] == 0, engine.stats
    replay_stats(reset=True)
    made = 0
    for n in (2, 9, 15, 16, 17, 40):  # the window is 16
        for room in (256, 512, 1024):
            hit, missed = engine.stats["hit"], engine.stats.get("missed", 0)
            got = _ask(fast, _ids(n), assistant_model=drafter, past_key_values=static_cache(model.config, room))
            assert torch.equal(got, _ask(model, _ids(n))), (n, room)
            assert engine.stats["hit"] > hit and engine.stats.get("missed", 0) == missed, (n, room, engine.stats)
            made += 1
    # No size is recorded for a caller. The model's own checks may record one, once for each call.
    stats, own = replay_stats(), engine.stats["hit"]
    assert stats["eager"] == 0 and stats["integer_records"] <= made and own > 4 * made, stats
    replay_stats(reset=True)
    states = {kind: tuple(torch.randn(1, 1, 64, width) for _ in range(2)) for kind, width in
              (("sliding_attention", 16), ("full_attention", 32))}
    for held in (3, 16, 17, 50):
        call = dict(inputs_embeds=torch.randn(1, 1, 64), position_ids=torch.tensor([[held]]), use_cache=False,
                    shared_kv_states={kind: tuple(x[:, :, :held] for x in pair) for kind, pair in states.items()})
        hit = engine.stats["hit"]
        with torch.no_grad():
            got, want = compiled.view()(**call), drafter(**call)
        assert got.logits.equal(want.logits) and got.last_hidden_state.equal(want.last_hidden_state), held
        assert engine.stats["hit"] == hit + 1
    assert replay_stats()["integer_records"] == 0, replay_stats()
    assert drafter.model is inside and vars(inside).keys() == before.keys() and "forward" not in vars(inside)
    background.stop()
    assert not engine.entries
    got = _ask(fast, _ids(), assistant_model=drafter)
    assert torch.equal(got, _ask(model, _ids())), "after stop"


def test_a_drafter_that_is_always_right_needs_fewer_calls():
    model = _llama(0)
    ids, calls = _ids(), []
    want = _ask(model, ids)
    fast, _ = _compiled(model, _drafting(_llama(0), 3))
    fast.register_forward_hook(lambda *a: calls.append(1))
    assert torch.equal(_ask(fast, ids, assistant_model=_drafting(_llama(0), 3)), want)
    assert len(calls) <= 24 / 4 + 2, f"{len(calls)} calls for 24 tokens"


def test_a_drafter_that_reads_the_models_keys():
    pair = _gemma()
    if pair is None:
        return
    model, drafter = pair
    seen = []

    def read(_, args, kwargs):
        held = int(kwargs["position_ids"].flatten()[-1])
        seen.append(all(state.shape[2] == held for pair in kwargs["shared_kv_states"].values() for state in pair))

    _check_from_the_graphs(model, drafter, (1, 3, 4, 6))
    fast, _ = _compiled(model, _drafting(drafter, 3))
    forward = drafter.forward
    drafter.forward = lambda *a, **k: (read(drafter, a, k), forward(*a, **k))[1]
    _ask(fast, _ids(), assistant_model=drafter)
    assert seen and all(seen), "the drafter saw a key of a token that was not accepted"


def test_a_drafters_table_stays_in_its_file():
    """`table_in_file`: the same logits and drafts, and the table is no weight of the drafter any more."""
    from safetensors.torch import save_file

    from torchnative.compile import drafter as compiled_drafter
    from torchnative.compile.drafter import table_in_file

    pair = _gemma(ordered=True)
    if pair is None:
        return
    model, drafter = pair
    drafter.masked_embedding.token_ordering.copy_(torch.randperm(_VOCAB))
    with tempfile.TemporaryDirectory() as folder:
        # Not `save_pretrained`: transformers 5.15 asks a tied weight for `nelement`, which is not implemented.
        drafter.to(torch.bfloat16).config.save_pretrained(folder)
        weights = {name: held for name, held in drafter.state_dict().items() if name != "lm_head.weight"}
        save_file(weights, os.path.join(folder, "model.safetensors"), metadata={"format": "pt"})
        load = lambda dtype: type(drafter).from_pretrained(folder, dtype=dtype).eval()
        wide, lean, trained = load(torch.float32), load(torch.bfloat16), load(torch.bfloat16)
        # `table_in_file` names the file without symbolic links, and macOS's temporary folder lies behind one.
        path, offset, _, (rows, width) = compiled_drafter._table_of(os.path.realpath(folder))
        read = []
        with mock.patch.object(compiled_drafter, "_read_once", lambda *a: read.append(a)):
            assert table_in_file(lean, torch.float32)
            for thread in threading.enumerate():
                if thread.name == "torchnative-table":
                    thread.join()
        assert read == [(path, offset, 2 * rows * width)], f"the table is read once, and nothing else of the file: {read}"
        compiled_drafter._read_once(path, offset, 1 << 40)  # ends with the file
        compiled_drafter._read_once(path + ".gone", offset, 1)
        assert not any(p.shape == wide.lm_head.weight.shape for p in lean.parameters())
        assert {p.dtype for p in lean.parameters()} == {torch.float32}
        cache = static_cache(model.config, 64)
        held = model(_ids(), past_key_values=cache, return_shared_kv_states=True).shared_kv_states
        call = dict(inputs_embeds=torch.randn(1, 1, 64), position_ids=torch.tensor([[8]]), shared_kv_states=held)
        for got, want in zip(*((o.logits, o.last_hidden_state) for o in (lean(**call), wide(**call)))):
            assert torch.equal(got, want)
        _check_from_the_graphs(model, lean, (1, 3))
        with torch.no_grad():
            trained.lm_head.weight.mul_(2)
        assert not table_in_file(trained, torch.float32), "the file has other values"
        assert trained.lm_head.weight.dtype == torch.float32
        del lean


def test_a_prompt_is_read_before_the_rows_a_drafter_needs():
    """Gemma 4's last layers borrow their keys and values and are needed for the last rows of a prompt only.
    With a drafter those rows are a call of their own, so transformers (5.23, not 5.15) can leave the others
    out of these layers. A drafter that wants all hidden states gets one call as before."""
    pair = _gemma()
    if pair is None:
        return
    model, drafter = pair
    slices = hasattr(type(model.model), "_maybe_slice_kv_shared_inputs")
    fast = in_background(model, assistant_model=drafter)
    fast.torchnative_compile["background"].stop()  # every call runs the layers' own code
    fast.torchnative_compile["background"]._thread.join(120)
    rows = []
    for layer in fast.model.layers:
        layer.register_forward_pre_hook(lambda _, args: rows.append(args[0].shape[1]))
    ids, want = _ids(40), _ask(model, _ids(40))
    for kw, last in ((dict(assistant_model=_drafting(drafter, 3)), 1), (dict(assistant_model=_drafting(_llama(1, layers=1), 3)), 4)):
        rows.clear()
        cache = static_cache(model.config, 512)
        assert torch.equal(_ask(fast, ids, past_key_values=cache, **kw), want), "other tokens"
        # The first call of the second one has three drafted tokens behind the prompt already.
        assert rows[:12] == [39] * 4 + [1 if slices else 39] * 2 + [last] * 6, rows[:12]


def test_a_call_of_another_thread_is_not_changed_while_one_drafts():
    """The background compile drafts with the model and the drafter that a request uses at the same time."""
    from torchnative.compile import drafting

    class Drafter(torch.nn.Module):
        def forward(self, **kwargs):
            return kwargs["shared_kv_states"]["full_attention"][0].shape[2]

    model, drafter = _llama(0), Drafter()
    call = dict(position_ids=torch.tensor([[3]]), shared_kv_states={"full_attention": (torch.ones(1, 1, 5, 2),) * 2})
    seen = []

    def elsewhere():
        try:
            seen.append(drafter(**call))
        except Exception as error:
            seen.append(error)

    def ask():
        thread = threading.Thread(target=elsewhere)
        thread.start()
        thread.join()

    with drafting.drafting(model, static_cache(model.config, 32), drafter):
        assert drafter(**call) == 3  # this thread drafts
        ask()
        flags = dict(drafter._forward_pre_hooks_with_kwargs)
        drafter._forward_pre_hooks_with_kwargs.clear()  # as torch leaves it for a moment while a hook is registered
        ask()
        drafter._forward_pre_hooks_with_kwargs.update(flags)
    assert seen == [5, 5], seen


def test_each_graph_is_compiled_once():
    """Plain calls take three graphs (`test_background_compile`), and a drafter four: a prompt, a prompt that
    goes on in a cache, one token, and the tokens of a check. It was up to eleven, and a call that Dynamo
    could not take whole (#611). Gemma 4 takes two and three: its first prompt has
    a mask as every other (`_spell_out`), and the drafter's prompt is a plain one (`_prompt_first`).
    Its masks are one for each kind of layer."""
    pair = _gemma()
    model, drafter = pair if pair else (_llama(0), _llama(1, layers=1))
    graphs = 5 if pair else 7
    fast, engine = _compiled(model, _drafting(drafter, 3))
    assert engine.stats["translate"] == graphs and engine.stats["resume_wrapped"] == 0, engine.stats
    assert not engine.dynamic_refusals and engine.stats.get("missed", 0) == 0, engine.stats
    want = _ask(model, _ids())
    assert torch.equal(_ask(fast, _ids(), assistant_model=_drafting(drafter, 3), past_key_values=static_cache(model.config, 512)), want)
    assert engine.stats["translate"] == graphs and engine.stats.get("missed", 0) == 0, engine.stats
    fast.torchnative_compile["background"].stop()


def test_a_cache_that_holds_a_part_of_the_prompt_is_read_on():
    model, drafter = _llama(0), _drafting(_llama(1, layers=1), 3)
    ids = _ids()
    want = _ask(model, ids)
    fast, _ = _compiled(model, drafter)
    for held in (1, 5, 8):
        cache = static_cache(model.config, 512)
        with torch.no_grad():
            model(input_ids=ids[:, :held], past_key_values=cache, use_cache=True)
        assert torch.equal(_ask(fast, ids, assistant_model=drafter, past_key_values=cache), want), held
    # A second turn on the same cache.
    cache = static_cache(model.config, 512)
    first = _ask(fast, ids, assistant_model=drafter, past_key_values=cache)
    more = torch.cat([first, _ids(4)], dim=1)
    assert torch.equal(_ask(fast, more, assistant_model=drafter, past_key_values=cache), _ask(model, more))


def test_the_cache_stays_the_callers():
    model, drafter = _llama(0), _drafting(_llama(1, layers=1), 3)
    model = attach_to_module(model, backend="eager")
    ids = _ids()
    cache = StaticCache(config=model.config, max_cache_len=64)
    got = _ask(model, ids, assistant_model=drafter, past_key_values=cache)
    assert type(cache) is StaticCache
    assert int(cache.get_seq_length()) == got.shape[1] - 1
    cache.crop(-5)
    assert int(cache.get_seq_length()) == got.shape[1] - 6
    cache.crop(0)
    assert int(cache.get_seq_length()) == got.shape[1] - 6
    assert torch.equal(_ask(model, got[:, :-3], new=3, past_key_values=cache), got)


def test_a_finished_answers_cache_is_freed_at_once():
    """Not when Python's collector next looks for cycles: an answer's cache is tens of megabytes."""
    model = _llama(0)
    fast, _ = _compiled(model, model)
    gc.collect()
    gc.disable()
    try:
        for kw in ({}, {"assistant_model": model}):
            cache = static_cache(model.config, 64)
            gone = weakref.ref(cache)
            _ask(fast, _ids(), past_key_values=cache, **kw)
            copied = copy.deepcopy(cache)
            held = int(cache.get_seq_length())
            copied.crop(-3)
            assert int(copied.get_seq_length()) == held - 3 and int(cache.get_seq_length()) == held, "a copy cut back another cache"
            del cache
            assert gone() is None, [type(x).__name__ for x in gc.get_referrers(gone())]
            copied.crop(-2)
            assert int(copied.get_seq_length()) == held - 5
    finally:
        gc.enable()
        fast.torchnative_compile["background"].stop()


def test_a_cache_of_another_kind_is_left_to_transformers():
    model, drafter = _llama(0), _drafting(_llama(1, layers=1), 3)
    ids = _ids()
    fast, _ = _compiled(model, None)
    cache = DynamicCache(config=model.config)
    assert torch.equal(_ask(fast, ids, assistant_model=drafter, past_key_values=cache), _ask(model, ids))


def test_prompt_lookup():
    model = _llama(0)
    ids = _ids().repeat(1, 3)
    want = _ask(model, ids)
    fast, _ = _compiled(model, None)
    assert torch.equal(_ask(fast, ids, prompt_lookup_num_tokens=3), want)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    raise SystemExit(1 if _skip.run_tests(tests, suite="test_compile_drafting") else 0)
