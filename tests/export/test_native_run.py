"""A whole model answers without Python (issue #710, step 2): the plan and the weights files of a small Qwen3, run by
`tn-kernels run`, give the logits of the same model in Python, bit for bit, at the prompt and at every token after it.

`TORCHNATIVE_NATIVE_KERNELS` names the program, as in `test_native_kernels.py`.
"""

import ctypes
import mmap
import os
import pathlib
import subprocess
import sys
import tempfile

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
# A cache in float32, as the graphs of this test have it on every processor.
os.environ["TORCHNATIVE_KV_FLOAT16"] = "0"
_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "torchnative" / "python"), str(_REPO_ROOT / "tests" / "_support"),
                str(_REPO_ROOT / "tests" / "export")]

import torch

import _skip
from test_kept_graphs import _place, _start
from torchnative.compile import plan, program, static_cache, weights
from torchnative.quant import TorchnativeConfig, quantize_
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

PROGRAM = os.environ.get("TORCHNATIVE_NATIVE_KERNELS")
STEPS = 12
#: The room of the cache and the tokens of the calls before the single ones. The graphs are recorded for prompts of 8 to
#: 13 tokens and rooms of 64 to 128; Python uses them for every size their conditions allow, and so must the program.
TALKS = ((96, (10,)), (64, (2,)), (120, (100,)), (400, (150, 7, 1, 200)), (64, (1, 5)))


def _qwen(tied):
    torch.manual_seed(3)
    return Qwen3ForCausalLM(Qwen3Config(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, max_position_embeddings=2048, tie_word_embeddings=tied, eos_token_id=None)).eval()


def _python(model, room, calls):
    """The tokens and the logits of each call, without a compiler."""
    cache, said, logits = static_cache(model.config, room, dtype=torch.float32), [], []
    with torch.no_grad():
        for at in range(len(calls) + STEPS - 1):
            tokens = calls[at] if at < len(calls) else tokens
            row = model(torch.tensor([tokens]), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
            logits.append(row.contiguous().numpy().tobytes())
            tokens = [int(row.argmax())]
            said += tokens
    return said, logits


def _program(files, room, calls, out, packed):
    done = subprocess.run([PROGRAM, "run", str(files / "m.tnplan"), str(files / packed), str(room), str(STEPS),
                           "/".join(",".join(map(str, call)) for call in calls), str(out)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return [int(t) for t in done.stdout.split()], out.read_bytes()


def _compare(tied, name):
    model = _qwen(tied)
    quantize_(model, name, predicate=None if not tied else lambda path, _: "lm_head" not in path)
    talks = [(room, [[(7 * i + 3 + n) % 96 for i in range(n)] for n in calls]) for room, calls in TALKS]
    answers = [_python(model, *talk) for talk in talks]
    with _place(model) as (files, graphs):
        _start(model, graphs)
        kept = max(graphs.rglob("*.bin"), key=lambda p: p.stat().st_size)
        plan.write_plan(kept, files / "m.tnplan")
        needs = weights.requirements(plan.describe(plan.read_kept(kept)))
        for packed in (False, True):
            weights.write_weights(model, needs, files / f"{packed}.w", packed=packed)
            for (room, calls), (said, logits) in zip(talks, answers):
                tokens, got = _program(files, room, calls, files / "out", f"{packed}.w")
                size, where = len(logits[0]), f"{name}, packed {packed}, room {room}, {[len(c) for c in calls]}"
                assert len(got) == size * len(logits)
                for step, want in enumerate(logits):
                    assert got[step * size:][:size] == want, f"{where}: call {step} differs"
                assert tokens == said


def _needs_program(test):
    def run():
        if PROGRAM is None:
            _skip.skip("TORCHNATIVE_NATIVE_KERNELS does not name the program tn-kernels")
            return
        test()
    return run


@_needs_program
def test_q8_0_with_a_tied_head():
    _compare(True, "q8_0")


@_needs_program
def test_q4_0_with_a_quantised_head():
    _compare(False, "q4_0")


_HELD = []      # memory that a library may still read


class _Talk:
    """The functions of `src/c.rs` as a caller without Rust sees them."""

    def load(self):
        name = {"darwin": "libtn_native.dylib", "win32": "tn_native.dll"}.get(sys.platform, "libtn_native.so")
        self.library = ctypes.CDLL(str(pathlib.Path(PROGRAM).with_name(name)))
        for function in ("tn_native_length", "tn_native_most"):
            getattr(self.library, function).restype = ctypes.c_int64

    def __init__(self, files, room, mapped=None):
        self.load()
        self.pointer = ctypes.c_void_p()
        given = [x for path in files for x in (str(path).encode(), ctypes.c_int64(len(str(path).encode())))]
        if mapped is not None:      # the bytes of both, which the caller holds
            given = [x for m in mapped for x in (ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(m))), ctypes.c_int64(len(m)))]
        opened = self.library.tn_native_open if mapped is None else self.library.tn_native_open_data
        self._check(opened(*given, ctypes.c_int64(room), ctypes.byref(self.pointer)))

    def _check(self, status):
        if status != 0:
            which, message = ctypes.c_char_p(), ctypes.c_char_p()
            assert self.library.tn_native_last_error(ctypes.byref(which), ctypes.byref(message)) == 0
            assert which.value == b"ValueError"
            raise ValueError(message.value.decode())

    def next(self, tokens):
        out = ctypes.c_int64(-1)
        given = (ctypes.c_int64 * len(tokens))(*tokens)
        self._check(self.library.tn_native_next(self.pointer, given, ctypes.c_int64(len(tokens)), ctypes.byref(out)))
        return out.value

    def count(self, name):
        return getattr(self.library, f"tn_native_{name}")(self.pointer)

    def close(self):
        self.library.tn_native_close(self.pointer)


@_needs_program
def test_the_c_functions():
    """The tokens of Python through the library that a TypedPython program links; its errors by their text."""
    model = _qwen(True)
    quantize_(model, "q8_0", predicate=lambda path, _: "lm_head" not in path)
    prompt = [(7 * i + 13) % 96 for i in range(10)]
    said, _ = _python(model, 96, [prompt])
    with _place(model) as (files, graphs):
        _start(model, graphs)
        kept = max(graphs.rglob("*.bin"), key=lambda p: p.stat().st_size)
        both = files / "m.tnplan", files / "é.w"
        plan.write_plan(kept, both[0])
        weights.write_weights(model, weights.requirements(plan.describe(plan.read_kept(kept))), both[1])
        talk, other = _Talk(both, 96), _Talk(both, 96)
        assert talk.count("length") == 0 and talk.count("most") >= len(prompt)
        tokens, got = prompt, []
        for _ in range(STEPS):
            tokens = [talk.next(tokens)]
            got += tokens
        assert got == said and talk.count("length") == len(prompt) + STEPS - 1
        assert other.next(prompt) == said[0] and other.count("length") == len(prompt)      # a conversation of its own
        for wrong, why in (([], "0 tokens after"), ([1] * 97, "do not fit into a cache of 96"), ([96], "token 96 is not in a table")):
            try:
                other.next(wrong)
                raise AssertionError(f"{len(wrong)} tokens were taken")
            except ValueError as e:
                assert why in str(e), e
        talk.close()
        other.close()
        held = [mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) for f in map(open, both)]
        _HELD.extend(held)
        talk = _Talk(both, 96, held)
        assert [talk.next(prompt), talk.next(said[:1])] == said[:2]
        talk.close()
        for files_, room, why in (((files / "no", both[1]), 96, "there is no file"), (both, 0, "a cache with room for 0 tokens"),
                                  ((both[1], both[0]), 96, "")):
            try:
                _Talk(files_, room)
                raise AssertionError("it was opened")
            except ValueError as e:
                assert why in str(e), e


@_needs_program
def test_text_and_tokens():
    """`tn_native_encode` and `tn_native_add` against the tokenizer's own `encode` and `decode`; a special token only where it is asked for."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    words = Tokenizer(models.BPE())
    words.pre_tokenizer, words.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    words.train_from_iterator(["the cat sat on the mat", "a hat"] * 3, trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<|end|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    library, i64 = _Talk.__new__(_Talk), ctypes.c_int64
    library.load()
    native, data = library.library, words.to_str().encode()
    handle = ctypes.c_void_p()
    library._check(native.tn_native_words_open(data, i64(len(data)), ctypes.byref(handle)))

    def result(function, *given):
        out, count = ctypes.c_void_p(), i64(-1)
        library._check(function(handle, *given, ctypes.byref(out), ctypes.byref(count)))
        found = ctypes.string_at(out, count.value * (8 if function is native.tn_native_encode else 1)) if count.value else b""
        native.tn_native_free(out)
        return found

    def encode(text, special):
        found = result(native.tn_native_encode, text.encode(), i64(len(text.encode())), ctypes.c_uint8(special))
        return list(memoryview(found).cast("q")) if found else []

    end = words.token_to_id("<|end|>")
    for text in ("the cat", "", " a  hat\n", "고양이 🐈 mat", "the<|end|> mat"):
        assert encode(text, True) == words.encode(text, add_special_tokens=False).ids, text
        plain = encode(text, False)
        assert end not in plain
        native.tn_native_begin(handle)
        pieces = [result(native.tn_native_add, i64(t)) for t in plain]
        assert b"".join(pieces).decode() == text and all(p.decode() is not None for p in pieces)      # each piece is whole characters
    found = i64(-1)
    library._check(native.tn_native_token(handle, b"<|end|>", i64(7), ctypes.byref(found)))
    assert found.value == end and result(native.tn_native_add, i64(end)) == b""
    for call, why in ((lambda: library._check(native.tn_native_token(handle, b"<|no|>", i64(6), ctypes.byref(found))), "no token"),
                      (lambda: result(native.tn_native_add, i64(-1)), "-1 is no token"), (lambda: result(native.tn_native_add, i64(1 << 40)), "is no token"),
                      (lambda: result(native.tn_native_encode, b"\xff", i64(1), ctypes.c_uint8(0)), "not UTF-8"),
                      (lambda: library._check(native.tn_native_words_open(b"{}", i64(2), ctypes.byref(ctypes.c_void_p()))), "no tokenizer.json")):
        try:
            call()
            raise AssertionError(f"no error about {why!r}")
        except ValueError as e:
            assert why in str(e), e
    native.tn_native_words_close(handle)


@_needs_program
def test_the_command_writes_both_files():
    """`python -m torchnative.compile.program` from a checkpoint to the files of a program, with the tokens of Python."""
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        _qwen(True).save_pretrained(folder / "checkpoint")
        before = os.environ.pop("TORCHNATIVE_KV_FLOAT16")
        try:
            assert program.main([str(folder / "checkpoint"), "--quantize", "q8_0", "-o", str(folder / "out")]) == 0
            assert "TORCHNATIVE_KV_FLOAT16" not in os.environ
        finally:
            os.environ["TORCHNATIVE_KV_FLOAT16"] = before
        assert sorted(p.name for p in (folder / "out").iterdir()) == ["model.tnplan", "model.tnweights"]
        model = AutoModelForCausalLM.from_pretrained(folder / "checkpoint", dtype=torch.float32, quantization_config=TorchnativeConfig("q8_0"))
        prompt = [(7 * i + 13) % 96 for i in range(10)]
        said, _ = _python(model.eval(), 96, [prompt])
        talk = _Talk((folder / "out" / "model.tnplan", folder / "out" / "model.tnweights"), 96)
        got = [talk.next(prompt)]
        while len(got) < STEPS:
            got.append(talk.next(got[-1:]))
        talk.close()
        assert got == said


if __name__ == "__main__":
    sys.exit(_skip.run_tests(
        [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")],
        suite="test_native_run",
    ))
