"""A model with sliding-window layers (Gemma 4) runs from its graphs, past the window (issue #595).

transformers' `StaticCache` counts the tokens of a sliding layer with a Python integer, so
that each token was another graph and nearly all of them ran uncompiled. `static_cache`
keeps all tokens of such a layer and starts small. What it must not change is a single bit
of the answer.

The answer is that on transformers' default cache. On its `StaticCache` transformers from 5.23 on
computes the layers that borrow their keys for all rows of a first prompt, and for the last row
alone otherwise, here and on the default cache: the same up to a float32 rounding (issue #505).
"""

import functools
import os
import pathlib
import sys

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "torchnative" / "python"), str(_REPO_ROOT / "tests" / "_support")]

import torch

import _skip
from torchnative.compile import background, in_background, replay_stats, static_cache
from transformers import LogitsProcessor
from transformers.cache_utils import DynamicCache, StaticCache

try:
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
except ImportError:
    Gemma4ForCausalLM = None

WINDOW = 16


def _model(window=WINDOW):
    torch.manual_seed(0)
    return Gemma4ForCausalLM(Gemma4TextConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=6, num_kv_shared_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, global_head_dim=16, hidden_size_per_layer_input=8,
        vocab_size_per_layer_input=128, sliding_window=window, max_position_embeddings=512, initializer_range=0.5,
        tie_word_embeddings=False, layer_types=["sliding_attention", "full_attention"] * 3)).eval()


class _Forced(LogitsProcessor):
    """Keeps the logits of each token and makes the next one that of `ids`, whatever the model says."""

    def __init__(self, ids):
        self.ids, self.seen = ids, []

    def __call__(self, input_ids, scores):
        self.seen.append(scores.clone())
        forced = torch.full_like(scores, -1e9)
        forced[0, int(self.ids[0, input_ids.shape[1]])] = 0
        return forced


def _logits(model, cache, ids, turns):
    forced = _Forced(ids)
    for length, new in turns:
        model.generate(ids[:, :length], attention_mask=torch.ones(1, length, dtype=torch.long), past_key_values=cache,
                       max_new_tokens=new, do_sample=False, eos_token_id=None, pad_token_id=0, logits_processor=[forced])
    return torch.cat(forced.seen)


def _ids():
    torch.manual_seed(9)
    return torch.randint(0, 128, (1, 200))


def _counted(call):
    before = replay_stats()
    out = call()
    after = replay_stats()
    return out, {k: after[k] - before[k] for k in ("replayed", "eager", "captured")}


def test_every_token_past_the_window_runs_from_the_graphs_with_the_same_logits():
    plain, ids = _model(), _ids()
    # A prompt inside the window that grows out of it, a second turn, and a prompt longer than the window.
    for turns in (((6, 40), (52, 20)), ((50, 20),), ((1, 1), (50, 20))):
        room = turns[-1][0] + turns[-1][1]
        want = _logits(plain, DynamicCache(config=plain.config), ids, turns)
        static = _logits(plain, StaticCache(config=plain.config, max_cache_len=room), ids, turns)
        assert not torch.equal(static, _logits(_model(400), StaticCache(config=plain.config, max_cache_len=room), ids, turns)), "the window changes nothing here"
        assert torch.equal(static, _logits(plain, static_cache(plain.config, room), ids, turns)), "the cache changes the answer"
        fast = in_background(plain)
        compiled = fast.torchnative_compile["background"]
        assert compiled.wait(300), compiled.error
        got, ran = _counted(lambda: _logits(fast, static_cache(plain.config, room), ids, turns))
        assert torch.equal(got, want), turns
        # One token into an empty cache too: the cache gets its keys and values before that call (#611).
        graphs = sum(new for _, new in turns)
        assert ran == {"replayed": graphs, "eager": 0, "captured": 0}, (ran, replay_stats()["reasons"])
        compiled.stop()


def test_the_room_grows_with_the_tokens_and_not_past_its_limit():
    plain, ids, turns = _model(), _ids(), ((6, 60), (70, 50))
    want = _logits(plain, DynamicCache(config=plain.config), ids, turns)
    fast = in_background(plain)
    compiled = fast.torchnative_compile["background"]
    assert compiled.wait(300), compiled.error
    first, background._FIRST_ROOM = background._FIRST_ROOM, 32
    try:
        cache = static_cache(plain.config, 130)
        rooms, seen = [], fast.prepare_inputs_for_generation

        @functools.wraps(seen)
        def prepare(*args, **kwargs):
            out = seen(*args, **kwargs)
            rooms.append(cache.layers[0].max_cache_len)
            return out

        fast.prepare_inputs_for_generation = prepare
        got, ran = _counted(lambda: _logits(fast, cache, ids, turns))
        assert torch.equal(got, want), "another answer in a room that grows"
        assert sorted(set(rooms)) == [32, 64, 128] and cache.layers[0].keys.shape[2] == 128, rooms
        assert ran["replayed"] == 110 and ran["eager"] == 0, ran
        small = static_cache(plain.config, 40)
        background._make_room(small, 39)
        assert small.layers[0].max_cache_len == 40
        assert static_cache(plain.config, 4).layers[0].max_cache_len == WINDOW
    finally:
        background._FIRST_ROOM = first
        compiled.stop()


def test_it_can_be_cut_back_after_the_window_is_full():
    """What drafting needs: read some tokens, drop the wrong ones, go on."""
    plain, ids = _model(), _ids()
    want = _logits(plain, static_cache(plain.config, 100), ids, ((45, 1), (50, 20)))[1:]
    cache = static_cache(plain.config, 100)
    other = ids.clone()
    other[0, 45:] = 7
    _logits(plain, cache, other, ((45, 1), (60, 4)))
    for layer in cache.layers:
        if hasattr(layer, "cumulative_length"):
            layer.cumulative_length.fill_(45)
    assert torch.equal(_logits(plain, cache, ids, ((50, 20),)), want)


if __name__ == "__main__":
    only = sys.argv[1:]
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and (not only or any(o in n for o in only))]
    if Gemma4ForCausalLM is None:
        _skip.skip("this transformers has no Gemma 4")
        tests = []
    raise SystemExit(1 if _skip.run_tests(tests, suite="test_sliding_window") else 0)
