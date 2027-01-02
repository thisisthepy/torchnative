"""`in_background(cache_dir=...)`: the graphs of one start serve the next (issue #639).

A second start must reach compiled speed without a compile and give the tokens of the
model that is not compiled. A file that is damaged, or was made for something else, must
end in a compile, never in a crash or in another answer; and a kept graph must not take a
call that it was not made for.
"""

import contextlib
import functools
import json
import logging
import os
import pathlib
import subprocess
import sys
import tempfile
import zlib

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "torchnative" / "python"), str(_REPO_ROOT / "tests" / "_support"),
                str(_REPO_ROOT / "tests" / "export")]

import torch

import _skip
from test_compile_drafting import _drafting, _gemma, _llama
from torchnative.compile import in_background, kept, static_cache
from transformers.cache_utils import DynamicCache


@contextlib.contextmanager
def _place(model):
    """A folder that is the model's own, as `from_pretrained` leaves it known, and one for the graphs."""
    with tempfile.TemporaryDirectory() as folder:
        files = pathlib.Path(folder) / "model"
        files.mkdir()
        (files / "model.safetensors").write_bytes(b"the weights")
        model.config._name_or_path = str(files)
        yield files, pathlib.Path(folder) / "graphs"


@contextlib.contextmanager
def _log():
    """The warnings of the compile, as text."""
    lines, handler = [], logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    logger = logging.getLogger("torchnative.compile")
    logger.addHandler(handler)
    try:
        yield lines
    finally:
        logger.removeHandler(handler)


def _start(model, graphs, drafter=None):
    fast = in_background(model, assistant_model=drafter, cache_dir=graphs)
    background = fast.torchnative_compile["background"]
    assert background.wait(300), background.error
    return fast, background


def _ask(model, n, **kw):
    ids = (torch.arange(n) % 40 + 3)[None]
    return model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=12, do_sample=False, pad_token_id=0, **kw)


def _check(model, fast, **kw):
    for n in (1, 2, 5, 9, 31, 70):
        got = _ask(fast, n, past_key_values=static_cache(model.config, 128), **kw)
        assert torch.equal(got, _ask(model, n)), f"{n} tokens: another answer"


def _second_start(model, drafter=None):
    with _place(model) as (_, graphs), _log() as said:
        for start in (1, 2):
            fast, background = _start(model, graphs, drafter)
            engine = background.engine
            assert background.kept == (start == 2) and not said, said
            missed = engine.stats.get("missed", 0)
            _check(model, fast)
            assert engine.stats.get("missed", 0) == missed, "a call ran uncompiled"
            if drafter is not None:
                _check(model, fast, assistant_model=drafter)
            if start == 2:
                assert engine.stats["translate"] == 0 and not engine.entries, engine.stats
            if (own := background.compiled_drafter) is not None:
                assert own.engine.stats["translate"] == (2 if start == 1 else 0), own.engine.stats
                assert own.engine.stats["hit"] > 0, "the drafter ran uncompiled"
            background.stop()
        # After `stop` the model answers uncompiled, as without a folder.
        assert engine.kept is None
        _check(model, fast)
        assert len(list(graphs.iterdir())) == 1, list(graphs.iterdir())


def test_a_second_start_compiles_nothing_and_gives_the_same_tokens():
    _second_start(_llama(0))


def _two_kinds_of_masks():
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig

    torch.manual_seed(0)
    return Gemma4ForCausalLM(Gemma4TextConfig(
        vocab_size=96, vocab_size_per_layer_input=96, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, global_head_dim=16, hidden_size_per_layer_input=8,
        num_kv_shared_layers=2, sliding_window=16, layer_types=["sliding_attention", "full_attention"] * 3,
        pad_token_id=0, bos_token_id=2, eos_token_id=None)).eval()


def test_layers_that_borrow_their_keys_make_no_graph_that_is_not_met_again():
    """Gemma 4: a prompt that starts a cache has a mask from us, one that goes on in it transformers' own. Both
    take one graph. With a graph for the first alone nothing was kept, and each start compiled again."""
    model = _two_kinds_of_masks()
    _second_start(model)
    fast, background = _start(model, None)
    assert background.engine.stats["translate"] == 2, background.engine.stats  # a prompt and one token
    background.stop()


def test_packed_weights_are_found_by_name():
    from torchnative.quant import quantize_

    model = _llama(0)
    quantize_(model, "q4_0")
    _second_start(model)


def test_no_module_is_looked_up_by_its_path_for_every_token():
    """A quantised weight has a condition on its number. Read as an expression, it went from the model down to
    the module again for each token and each weight: half of the time that a kept graph took to say yes."""
    from torchnative.quant import quantize_

    model = _llama(0)
    quantize_(model, "q4_0")
    with _place(model) as (_, graphs):
        _start(model, graphs)[1].stop()
        read, texts = kept._Reader.read, []
        kept._Reader.read = lambda self, text: texts.append(text) or read(self, text)
        try:
            fast, background = _start(model, graphs)
        finally:
            kept._Reader.read = read
        assert background.kept and texts
        assert not [text for text in texts if text.count("._modules[") > 2], "a condition walks down to a module"
        numbers = [name for graph in next(iter(background.engine.kept.sets.values())).graphs for _, name, _ in graph.equal if name == "_handle"]
        assert numbers, "no condition on the number of a weight: this test sees nothing"

        # And it still holds the graph back.
        layer = fast.model.layers[1].mlp.up_proj
        seen, fits = [], kept.KeptGraph.look
        kept.KeptGraph.look = lambda self, loc: seen.append(fits(self, loc)) or seen[-1]
        try:
            _ask(fast, 5)
            assert any(type(found) is tuple for found in seen), seen
            seen.clear()
            number, layer._handle = layer._handle, model.model.layers[0].mlp.up_proj._handle
            try:
                _ask(fast, 5)
            finally:
                layer._handle = number
            assert seen and all(type(found) is str for found in seen), "a graph answered for another weight"
        finally:
            kept.KeptGraph.look = fits
        background.stop()


def test_graphs_are_met_in_a_process_that_orders_a_set_another_way():
    """transformers gives the masks as a dict made from a set of names, so their order is another one in about
    every second process. The graphs were then read, and none of them ever ran."""
    order = "print(*{'sliding_attention', 'full_attention'})"
    code = ("import sys, pathlib, torch, test_kept_graphs as T; pair = T._gemma() if sys.argv[3] == 'drafter' else None; "
            "model, own = (pair[0], T._drafting(pair[1], 2)) if pair else (T._two_kinds_of_masks(), None); files, graphs = sys.argv[1:3]; "
            "model.config._name_or_path = files; fast, b = T._start(model, graphs, own); missed = b.engine.stats.get('missed', 0); "
            "T._check(model, fast); plain = b.engine.stats.get('missed', 0) - missed; "
            "own is None or T._check(model, fast, assistant_model=own); engine = own and b.compiled_drafter.engine; "
            "print('RAN', b.kept, plain, b.engine.stats.get('missed', 0) - missed, len(b.engine.entries), "
            "engine is None or engine.stats['hit'] > 0 and engine.stats['translate'] == (0 if b.kept else 2))")

    def run(seed, *args):
        done = subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=str(_REPO_ROOT / "tests" / "export"),
                              env={**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": os.pathsep.join(sys.path[:3])})
        assert done.returncode == 0, done.stderr[-2000:]
        return done.stdout.strip().splitlines()[-1]

    seeds = {}
    for seed in range(20):
        seeds.setdefault(run(seed, "-c", order), seed)
        if len(seeds) == 2:
            break
    assert len(seeds) == 2, seeds
    for kind in ("plain", "drafter"):
        with tempfile.TemporaryDirectory() as folder:
            files = pathlib.Path(folder) / "model"
            files.mkdir()
            (files / "model.safetensors").write_bytes(b"the weights")
            said = [run(seed, "-c", code, str(files), str(pathlib.Path(folder) / "graphs"), kind) for seed in seeds.values()]
        # After RAN: kept, calls without a graph, those and the ones with a drafter, graphs compiled, the drafter's graphs ran.
        first, second = (line.split() for line in said)
        assert first[1:3] == ["False", "0"] and first[5] == "True", (kind, said)
        # With a drafter a call may be without a graph, but in the second process no more than after a compile.
        assert second == ["RAN", "True", "0", first[3], "0", "True"], (kind, said)


def test_a_forward_in_a_wrapper_of_any_arguments_is_kept():
    """transformers' outermost wrapper of `forward` has taken `*args, **kwargs` since 5.24, without a `self`."""
    from transformers import LlamaForCausalLM

    def wrapped(func):  # the name in transformers
        @functools.wraps(func)
        def any_arguments(*args, **kwargs):
            return func(*args, **kwargs)
        return any_arguments

    model = _llama(0)
    model.__class__ = type("Wrapped", (LlamaForCausalLM,), {"forward": wrapped(LlamaForCausalLM.forward), "__module__": __name__})
    _second_start(model)


def test_a_replaced_kernel_is_not_answered_by_a_kept_graph():
    """`kernels` puts another `forward` on a wrapper that a layer holds. Built by hand, so without that package too."""
    model = _llama(0)
    layer = model.model.layers[0].self_attn
    if "_kernel_funcs" not in vars(layer):
        vars(layer)["_kernel_funcs"] = {"rotary": torch.nn.Identity()}
    with _place(model) as (_, graphs), _log() as said:
        _start(model, graphs)[1].stop()
        fast, background = _start(model, graphs)
        assert background.kept and not said, said
        engine, missed = background.engine, background.engine.stats.get("missed", 0)
        _check(model, fast)
        assert engine.stats.get("missed", 0) == missed
        kernel = next(iter(vars(fast.model.layers[0].self_attn)["_kernel_funcs"].values()))
        kernel.forward = kernel.forward
        _check(model, fast)
        assert engine.stats["missed"] > missed, "a kept graph answered for another kernel"
        background.stop()


def test_graphs_that_take_no_call_end_in_a_compile():
    """`refused`: the model or its drafter, of which all graphs are refused. Never a session without graphs."""
    pair, fits = _gemma(), kept.KeptGraph.fits
    cases = [(_llama(0), None, "a prompt")]
    if pair is not None:
        drafter = _drafting(pair[1], 2)
        cases += [(pair[0], drafter, "a prompt"), (pair[0], drafter, "a call of the drafter")]
    for model, drafter, what in cases:
        with _place(model) as (_, graphs), _log() as said:
            _start(model, graphs, drafter)[1].stop()
            kind = type(model) if what == "a prompt" else type(drafter.model)
            kept.KeptGraph.fits = lambda self, loc: None if isinstance(self.model, kind) else fits(self, loc)
            try:
                fast, background = _start(model, graphs, drafter)
            finally:
                kept.KeptGraph.fits = fits
            assert not background.kept and background.engine.stats["translate"] > 0 and any(f"takes {what}" in line for line in said), said
            assert sum("takes" in line for line in said) == 1, said
            _check(model, fast)
            if drafter is not None:
                _check(model, fast, assistant_model=drafter)
                assert background.compiled_drafter.engine.stats["hit"] > 0, "the drafter ran uncompiled"
            background.stop()


def test_a_drafters_checks_and_windows_are_kept_too():
    pair = _gemma()
    if pair is not None:
        # Two at a time: a check has two or three tokens, too few lengths to know that a record holds for all.
        drafter = _drafting(pair[1], 2)
        _second_start(pair[0], drafter)
        assert drafter.generation_config.num_assistant_tokens == 2


def test_a_kept_drafter_takes_slices_of_a_cache_and_nothing_else():
    pair = _gemma()
    if pair is None:
        return
    model, drafter = pair
    with _place(model) as (_, graphs):
        for start in (1, 2):
            _, background = _start(model, graphs, _drafting(drafter, 3))
            if start == 1:
                background.stop()
    own = background.compiled_drafter
    assert background.kept and own.engine.kept is not None
    states = {kind: tuple(torch.randn(1, 1, 64, width) for _ in range(2)) for kind, width in
              (("sliding_attention", 16), ("full_attention", 32))}

    def ask(which, cut):
        with torch.no_grad():
            return which(inputs_embeds=torch.ones(1, 1, 64), position_ids=torch.tensor([[9]]), use_cache=False,
                         shared_kv_states={kind: tuple(map(cut, pair)) for kind, pair in states.items()})

    # Lengths and rooms of the cache that were never seen, on both sides of the window of 16.
    for room in (64, 200, 512):
        states = {kind: tuple(torch.randn(1, 1, room, x.shape[3]) for x in pair) for kind, pair in states.items()}
        for held in (2, 7, 14, 17, 60):
            hit = own.engine.stats["hit"]
            got, want = ask(own.view(), lambda x: x[:, :, :held]), ask(drafter, lambda x: x[:, :, :held])
            assert got.logits.equal(want.logits) and own.engine.stats["hit"] == hit + 1, (held, room)
    contiguous = torch.contiguous_format
    for cut, taken in (
            (lambda x: x[:, :, :9], True),
            (lambda x: x[:, :, :9].clone(memory_format=contiguous), False),  # a tensor of its own
            (lambda x: x[:, :, 3:12], False),  # not from the start
            (lambda x: x[:, :, ::2][:, :, :9], False)):  # not one next to the other
        hit = own.engine.stats["hit"]
        got, want = ask(own.view(), cut), ask(drafter, cut)
        assert got.logits.equal(want.logits), taken
        assert (own.engine.stats["hit"] > hit) == taken, own.engine.stats
    background.stop()


def _rewrite(path, change):
    """The file with other data in it and a checksum that is right."""
    head = len(kept._MAGIC) + 32
    data = json.loads(zlib.decompress(path.read_bytes()[head:]))
    graphs = data["graphs"]
    for graph in graphs:  # each record is text of its own
        graph["records"] = [json.loads(text) for text in graph["records"]]
    change(data)
    for graph in graphs:
        graph["records"] = [json.dumps(record) for record in graph["records"]]
    body = zlib.compress(json.dumps(data).encode())
    path.write_bytes(kept._MAGIC + kept.hashlib.sha256(body).digest() + body)


def test_a_file_that_does_not_hold_ends_in_a_compile():
    model = _llama(0)
    with _place(model) as (files, graphs):
        _start(model, graphs)[1].stop()
        (path,) = graphs.iterdir()
        whole = path.read_bytes()
        flipped = bytearray(whole)
        flipped[len(whole) // 2] ^= 1

        def node(data):
            return data["graphs"][0]["records"][0]["trace"]["nodes"]

        changes = {
            "empty": lambda: path.write_bytes(b""),
            "cut off": lambda: path.write_bytes(whole[:-7]),
            "one bit": lambda: path.write_bytes(bytes(flipped)),
            "not ours": lambda: path.write_bytes(b"x" * 200),
            "for something else": lambda: _rewrite(path, lambda d: d.update(key="0")),
            "no graphs": lambda: _rewrite(path, lambda d: d.pop("graphs")),
            "an operator nobody has": lambda: _rewrite(path, lambda d: node(d)[0].__setitem__(0, "aten.rm.rf")),
            "a value that is not there": lambda: _rewrite(path, lambda d: node(d)[0].__setitem__(1, [["n", 10**6]])),
            "a weight that is not there": lambda: _rewrite(
                path, lambda d: d["graphs"][0].update(places=["L['self']._modules['no']._parameters['weight']"])),
            "code in a condition": lambda: _rewrite(
                path, lambda d: d["graphs"][0]["conditions"].append("__import__('os').getpid() > 0")),
            "a class that is no answer": lambda: _rewrite(
                path, lambda d: d["graphs"][0].update(answer=["class", "subprocess", "Popen", {}])),
        }
        for what, change in changes.items():
            change()
            with _log() as said:
                fast, background = _start(model, graphs)
            assert not background.kept and any("not used" in line for line in said), (what, said)
            assert torch.equal(_ask(fast, 9), _ask(model, 9)), what
            background.stop()
            assert path.read_bytes() == whole, f"{what}: the new compile did not replace the file"


def test_another_model_file_is_another_model():
    model = _llama(0)
    with _place(model) as (files, graphs):
        _start(model, graphs)[1].stop()
        (old,) = graphs.iterdir()
        beside = graphs / "notes.txt"
        beside.write_text("the app's own")
        other = graphs / (kept._PREFIX + "0" * 12 + "-" + "0" * 24 + ".bin")
        other.write_bytes(b"of another model")
        (files / "model.safetensors").write_bytes(b"the weighty")
        fast, background = _start(model, graphs)
        assert not background.kept
        # The file of the old weights is gone; what is not of this model stays.
        assert not old.exists() and beside.exists() and other.exists() and len(list(graphs.iterdir())) == 3
        background.stop()
        # A weight of another kind is another model as well, whatever its file says.
        model.half()
        assert not _start(model, graphs)[1].kept


def test_a_call_it_was_not_made_for_runs_uncompiled():
    model = _llama(0)
    with _place(model) as (_, graphs):
        _start(model, graphs)[1].stop()
        fast, background = _start(model, graphs)
        assert background.kept
        stats, layer = background.engine.stats, fast.model.layers[0]

        def ran(expect, n=9, **kw):
            hits, missed = stats["hit"], stats.get("missed", 0)
            cache = kw.pop("cache", lambda: static_cache(model.config, 128))()
            got = _ask(fast, n, past_key_values=cache, **kw)
            taken = stats["hit"] - hits, stats.get("missed", 0) - missed
            assert (taken[0] == 0 and taken[1] > 0) if expect == "uncompiled" else taken == (12, 0), (expect, taken)
            return got

        want = _ask(model, 9)
        assert torch.equal(ran("graphs"), want)
        assert torch.equal(ran("uncompiled", cache=lambda: DynamicCache(config=model.config)), want)

        layer.mlp.train()
        assert torch.equal(ran("uncompiled"), want)
        layer.mlp.eval()

        calls = []
        hook = layer.mlp.register_forward_hook(lambda *a: calls.append(1))
        assert torch.equal(ran("uncompiled"), want) and calls, "a hook of the user's was passed over"
        hook.remove()

        norms = layer.input_layernorm, model.model.layers[0].input_layernorm
        scale = norms[0].variance_epsilon
        for norm in norms:
            norm.variance_epsilon = 50.0
        assert torch.equal(ran("uncompiled"), _ask(model, 9))
        for norm in norms:
            norm.variance_epsilon = scale

        mlp, layer.mlp = layer.mlp, fast.model.layers[1].mlp
        ran("uncompiled")
        layer.mlp = mlp

        with torch.no_grad():
            weight = layer.mlp.up_proj.weight
            layer.mlp.up_proj.weight = torch.nn.Parameter(weight * 2)
            ids, cache = torch.arange(3, 9)[None], static_cache(model.config, 128)
            other = fast(ids, past_key_values=cache, logits_to_keep=1).logits
            layer.mlp.up_proj.weight = weight
            assert not torch.equal(other, model(ids, logits_to_keep=1).logits), "weights are read at each call"
        assert torch.equal(ran("graphs"), want)
        background.stop()


def test_a_chat_of_many_lengths_holds_few_records():
    model = _llama(0)
    with _place(model) as (_, graphs):
        _start(model, graphs)[1].stop()
        fast, background = _start(model, graphs)
        assert background.kept
        for n in range(5, 45):
            _ask(fast, n, past_key_values=static_cache(model.config, 128))
        held = [len(graph.known) for graph in next(iter(background.engine.kept.sets.values())).graphs]
        assert max(held) == 16, held
        assert torch.equal(_ask(fast, 5, past_key_values=static_cache(model.config, 128)), _ask(model, 5))  # dropped, made again
        background.stop()


def test_the_weights_are_read_before_the_first_answer():
    model = _llama(0)
    with _place(model) as (_, graphs):
        _start(model, graphs)[1].stop()
        read, run = [], kept.KeptGraph.run
        kept.KeptGraph.run = lambda self, *a: (read.append(self), run(self, *a))[1]
        try:
            _, background = _start(model, graphs)
            assert background.kept and read, "no graph has run when the model is ready"
            background.stop()

            def fail(self, *a):
                raise RuntimeError("a kernel that is missing")

            kept.KeptGraph.run = fail
            with _log() as said:
                fast, background = _start(model, graphs)
            # The check before writing fails as well: compiled, and nothing kept.
            assert not background.kept and any("not used" in line for line in said), said
        finally:
            kept.KeptGraph.run = run
        assert torch.equal(_ask(fast, 9), _ask(model, 9))
        background.stop()


def test_a_condition_is_read_and_never_run():
    read = kept._Reader().read
    loc = {"kwargs": {"x": torch.zeros(3, 8)}}
    assert read("L['kwargs']['x'].size()[1] == 2*4")(loc) and not read("9 <= L['kwargs']['x'].size()[1]")(loc)
    assert read("not hasattr(L['kwargs']['x'], 'nothing')")(loc)
    assert read("L['seen'] == set()")({"seen": set()}) and not read("L['seen'] == set()")({"seen": {1}})
    for text in ("__import__('os')", "L['kwargs']['x'].__reduce__()", "L.__init__", "open('x')", "(lambda: 1)()",
                 "[a for a in L]", "set(L)", "torch.load", "L['kwargs']['x'].numpy()", "L[L]", "1 if L else 2", "x", "1 +", "f'{L}'"):
        try:
            read(text)
        except kept.NotKept:
            continue
        raise AssertionError(f"{text!r} was read")


def test_nothing_is_kept_that_answers_otherwise_or_cannot_be_written():
    model = _llama(0)
    with _place(model) as (files, graphs):
        answer, kept.KeptGraph.run = kept.KeptGraph.run, lambda self, found, cache: None
        try:
            with _log() as said:
                fast, background = _start(model, graphs)
        finally:
            kept.KeptGraph.run = answer
        assert any("another answer" in line for line in said) and not graphs.exists(), said
        _check(model, fast)
        background.stop()

        graphs.write_text("a file where the folder should be")
        with _log() as said:
            fast, background = _start(model, graphs)
        assert said and torch.equal(_ask(fast, 9), _ask(model, 9))
        background.stop()

        (files / "model.safetensors").unlink()
        with _log() as said:
            background = _start(model, files / "graphs")[1]
        assert any("not known" in line for line in said) and not (files / "graphs").exists(), said
        background.stop()


if __name__ == "__main__":
    only = sys.argv[1:]
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and (not only or any(o in n for o in only))]
    raise SystemExit(1 if _skip.run_tests(tests, suite="test_kept_graphs") else 0)
