"""The weights file of issue #710, step 2: what `compile/weights.py` writes beside a plan file.

The format is an agent proposal (S1.21). The file holds every weight and buffer that a plan names, each
aligned so that a program can map the file read-only and hand a kernel a pointer into it. The Rust reader is
`torchnative/rust/plan/src/weights.rs`; it reads the file `rust/plan/tests/tiny.tnweights`, which this suite
holds byte for byte equal to what the writer writes from made-up bytes (`--write-fixture` writes it again).

The format tests need nothing but the standard library. The tests of the writer that take a model need torch
(the one of torchnative, for the quantised blocks) and say so when they skip.
"""

import hashlib
import importlib.util
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "tests" / "_support"), str(pathlib.Path(__file__).resolve().parent)]

import _skip

_COMPILE = _REPO_ROOT / "torchnative" / "python" / "torchnative" / "compile"
_CRATE = _REPO_ROOT / "torchnative" / "rust" / "plan"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# `weights.py` reads the table of `plan.py` (dtype codes) and nothing else of torchnative: both load by path.
plan = _load("tn_plan_writer", _COMPILE / "plan.py")
weights = _load("tn_weights_writer", _COMPILE / "weights.py")

PAGE, ALIGN = 16384, 64


def _torch():
    try:
        import torch
        torch._C._quantize, torch._C._quantized_blob
    except (ImportError, AttributeError):
        return None
    return torch


def _refused(cls, fn, word=""):
    try:
        fn()
    except cls as e:
        assert word in str(e), (word, str(e))
        return e
    raise AssertionError(f"{cls.__name__} not raised")


def _entries():
    """Made-up bytes of every encoding; no torch."""
    E = weights.Entry
    return [
        E("a.f32", "float32", "float32", (2, 3), bytes(range(24))),
        E("b.f16", "float16", "float16", (5,), bytes(range(10))),
        E("c.bf16", "bfloat16", "bfloat16", (3,), bytes(range(6))),
        E("d.widened", "bfloat16", "float32", (3,), bytes(range(10, 16))),
        E("e.i64", "int64", "int64", (2,), bytes(range(16))),
        E("f.bool", "bool", "bool", (3,), b"\x01\x00\x01"),
        E("g.q8", "q8_0", "float32", (2, 32), bytes(range(68)), layout="plain"),
        E("h.q4", "q4_0", "float32", (2, 32), bytes(range(36)), layout="plain"),
        E("i.q4packed", "q4_0", "float32", (4, 32), bytes(range(72)), layout="packed", pack="arm-sdot"),
        E("j.same", "float32", "float32", (6,), bytes(range(24))),      # the bytes of a.f32 again
    ]


def _build(entries, **kw):
    with tempfile.TemporaryDirectory(dir=_scratch()) as d:
        path = pathlib.Path(d) / "w.tnweights"
        weights.write_entries(path, entries, **kw)
        return path.read_bytes()


def _scratch():
    folder = _REPO_ROOT / ".scratch"
    folder.mkdir(exist_ok=True)
    return folder


# ---------------------------------------------------------------------------
# The format
# ---------------------------------------------------------------------------

def test_the_header_the_table_and_the_alignments_are_what_the_format_says():
    blob = _build(_entries())
    assert blob[:8] == b"TNWGHT\r\n"
    format_, minimum, table_len = struct.unpack_from("<IIQ", blob, 8)
    assert (format_, minimum) == (1, 1) == (weights.FORMAT, weights.MIN_READER)
    assert blob[24:56] == hashlib.sha256(blob[72:72 + table_len]).digest()
    data_offset, data_len = struct.unpack_from("<QQ", blob, 56)
    assert data_offset % PAGE == 0 and data_offset >= 72 + table_len and data_offset - (72 + table_len) < PAGE
    assert len(blob) == data_offset + data_len
    assert set(blob[72 + table_len:data_offset]) <= {0}
    table = weights.read(blob)
    assert table.data_offset == data_offset and len(table.entries) == 10
    for e in table.entries:
        assert e.offset % ALIGN == 0, e.name
        assert hashlib.sha256(blob[data_offset + e.offset:data_offset + e.offset + e.length]).digest() == e.sha256


def test_every_encoding_keeps_its_bytes_and_the_table_says_what_the_graph_sees():
    entries = _entries()
    blob = _build(entries)
    table = weights.read(blob)
    by_name = {e.name: e for e in table.entries}
    for want in entries:
        got = by_name[want.name]
        assert got.data_bytes(blob) == bytes(want.data), want.name
        assert (got.encoding, got.seen, got.shape, got.layout, got.pack) == (
            want.encoding, want.seen, tuple(want.shape), want.layout, want.pack)
    widened = by_name["d.widened"]
    assert (widened.encoding, widened.seen) == ("bfloat16", "float32") and widened.length == 6
    assert by_name["g.q8"].length == 2 * 34 and by_name["h.q4"].length == 2 * 18


def test_identical_tensors_are_stored_once_and_the_names_share_the_place():
    table = weights.read(_build(_entries()))
    by_name = {e.name: e for e in table.entries}
    assert (by_name["a.f32"].offset, by_name["a.f32"].length) == (by_name["j.same"].offset, by_name["j.same"].length)
    assert by_name["a.f32"].shape != by_name["j.same"].shape     # another view of the same bytes
    assert len({(e.offset, e.length) for e in table.entries}) == 9


def test_the_file_is_deterministic_and_has_no_part_file_left():
    with tempfile.TemporaryDirectory(dir=_scratch()) as d:
        path = pathlib.Path(d) / "w.tnweights"
        weights.write_entries(path, _entries())
        first = path.read_bytes()
        assert sorted(os.listdir(d)) == ["w.tnweights"]
        weights.write_entries(path, _entries())
        assert path.read_bytes() == first


def test_a_write_that_is_refused_leaves_neither_the_file_nor_a_part_file():
    E = weights.Entry
    with tempfile.TemporaryDirectory(dir=_scratch()) as d:
        path = pathlib.Path(d) / "w.tnweights"
        path.write_bytes(b"the old file")
        bad = [E("x", "float32", "float32", (2,), b"12345678"), E("y", "float32", "float32", (3,), b"short")]
        _refused(weights.WeightsRefused, lambda: weights.write_entries(path, bad), "y")
        assert path.read_bytes() == b"the old file" and sorted(os.listdir(d)) == ["w.tnweights"]


def test_an_entry_that_does_not_agree_with_itself_is_refused_by_name():
    E = weights.Entry
    ok = b"\x00" * 8
    for entry, word in (
        (E("a", "float32", "float32", (3,), ok), "length"),                        # 12 bytes wanted
        (E("a", "float32", "float64", (2,), ok), "float64"),                       # a dtype outside the list
        (E("a", "float64", "float64", (1,), ok), "float64"),
        (E("a", "float16", "float32", (4,), ok), "seen"),                          # only bfloat16 widens
        (E("a", "q8_0", "float32", (1, 33), b"\x00" * 34), "32"),                  # not whole blocks
        (E("a", "q4_0", "float32", (64,), b"\x00" * 36), "rank"),                  # quantised is a matrix
        (E("a", "float32", "float32", (2,), ok, layout="packed", pack="arm-sdot"), "packed"),
        (E("a", "q4_0", "float32", (4, 32), b"\x00" * 72, layout="packed"), "pack"),
        (E("a", "q4_0", "float32", (4, 32), b"\x00" * 72, layout="plain", pack="arm-sdot"), "plain"),
        (E("", "float32", "float32", (2,), ok), "name"),
    ):
        _refused(weights.WeightsRefused, lambda: _build([entry]), word)
    _refused(weights.WeightsRefused, lambda: _build([E("a", "int64", "int64", (1,), ok), E("a", "int64", "int64", (1,), ok)]), "twice")


def test_the_reader_in_python_refuses_a_damaged_file():
    blob = _build(_entries())
    for cut in (0, 7, 40, 71, 100, len(blob) - 1):
        _refused(weights.WeightsRefused, lambda: weights.read(blob[:cut]))
    _refused(weights.WeightsRefused, lambda: weights.read(b"x" + blob[1:]), "magic")
    newer = bytearray(blob)
    struct.pack_into("<I", newer, 12, weights.FORMAT + 1)          # a file that needs a newer reader
    _refused(weights.WeightsRefused, lambda: weights.read(bytes(newer)), "reader")
    newer = bytearray(blob)
    struct.pack_into("<I", newer, 8, weights.FORMAT + 1)           # a newer file that an old reader still reads
    assert weights.read(bytes(newer)).entries
    flipped = bytearray(blob)
    flipped[80] ^= 1                                                # the table
    _refused(weights.WeightsRefused, lambda: weights.read(bytes(flipped)), "table")
    table = weights.read(blob)
    flipped = bytearray(blob)
    flipped[table.data_offset + table.entries[0].offset] ^= 1      # the data: read() does not look, verify() does
    weights.read(bytes(flipped))
    _refused(weights.WeightsRefused, lambda: weights.verify(bytes(flipped)), table.entries[0].name)
    weights.verify(blob)


def test_the_writer_imports_no_torch():
    code = ("import importlib.util, sys\n"
            f"for n, p in (('tn_plan_writer', {str(_COMPILE / 'plan.py')!r}), ('tn_weights_writer', {str(_COMPILE / 'weights.py')!r})):\n"
            "    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m)\n"
            "assert 'torch' not in sys.modules and 'torchnative' not in sys.modules\n")
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_fixture_of_the_crate_is_what_the_writer_writes():
    assert (_CRATE / "tests" / "tiny.tnweights").read_bytes() == _build(_entries()), (
        "run: python tests/export/test_weights_file.py --write-fixture")


# ---------------------------------------------------------------------------
# The writer, from a loaded model and a plan
# ---------------------------------------------------------------------------

def _model(torch, big_embedding_bf16=True):
    nn = torch.nn

    class Model(nn.Module):
        pass

    root = Model()
    root.model = Model()
    root.model.embed_tokens = nn.Module()
    table = torch.randn(10, 8).to(torch.bfloat16).to(torch.float32) if big_embedding_bf16 else torch.randn(10, 8)
    root.model.embed_tokens.weight = nn.Parameter(table, requires_grad=False)
    root.model.norm = nn.Module()
    root.model.norm.weight = nn.Parameter(torch.randn(8), requires_grad=False)
    root.model.rotary_emb = nn.Module()
    root.model.rotary_emb.register_buffer("inv_freq", torch.arange(4, dtype=torch.float32))
    root.model.mlp = nn.Module()
    root.model.mlp.qweight = torch._C._quantize(torch.randn(4, 64), "q8_0")
    root.model.mlp.up = nn.Module()
    root.model.mlp.up.qweight = torch._C._quantize(torch.randn(8, 64), "q4_0")
    root.model.ids = nn.Module()
    root.model.ids.register_buffer("table", torch.arange(5, dtype=torch.int64))
    root.model.ids.register_buffer("flags", torch.tensor([True, False, True]))
    root.model.ids.register_buffer("halves", torch.randn(3).to(torch.float16))
    root.lm_head = nn.Module()
    root.lm_head.weight = root.model.embed_tokens.weight           # tied
    return root


_NEEDS = [
    ("model.embed_tokens.weight", (10, 8), "float32", False),
    ("model.norm.weight", (8,), "float32", False),
    ("model.rotary_emb.inv_freq", (4,), "float32", False),
    ("model.mlp.qweight", (4, 64), "float32", True),
    ("model.mlp.up.qweight", (8, 64), "float32", True),
    ("model.ids.table", (5,), "int64", False),
    ("model.ids.flags", (3,), "bool", False),
    ("model.ids.halves", (3,), "float16", False),
    ("lm_head.weight", (10, 8), "float32", False),
]


def _needs(drop=(), edit=None):
    out = [weights.Need(*n) for n in _NEEDS if n[0] not in drop]
    return [edit(n) if edit else n for n in out]


def _write(model, needs, **kw):
    with tempfile.TemporaryDirectory(dir=_scratch()) as d:
        path = pathlib.Path(d) / "w.tnweights"
        report = weights.write_weights(model, needs, path, **kw)
        return path.read_bytes(), report


def test_a_model_is_written_tensor_by_tensor_and_the_blocks_are_the_kernels_own():
    torch = _torch()
    if torch is None:
        return _skip.skip("no torch with the quantised kernels")
    model = _model(torch)
    blob, report = _write(model, _needs())
    table = weights.read(blob)
    by_name = {e.name: e for e in table.entries}
    assert set(by_name) == {n[0] for n in _NEEDS}
    q = model.model.mlp.qweight
    e = by_name["model.mlp.qweight"]
    assert (e.encoding, e.seen, e.shape, e.layout, e.pack) == ("q8_0", "float32", (4, 64), "plain", None)
    assert e.data_bytes(blob) == torch._C._quantized_blob(q)
    e = by_name["model.mlp.up.qweight"]
    assert e.encoding == "q4_0" and e.data_bytes(blob) == torch._C._quantized_blob(model.model.mlp.up.qweight)
    assert by_name["model.ids.table"].data_bytes(blob) == model.model.ids.table.numpy().tobytes()
    assert by_name["model.ids.flags"].data_bytes(blob) == b"\x01\x00\x01"
    assert by_name["model.ids.halves"].data_bytes(blob) == model.model.ids.halves.numpy().tobytes()
    assert by_name["model.norm.weight"].encoding == "float32"
    weights.verify(blob)
    assert report["tensors"] == 9 and report["stored_once"] == 1      # the tied head
    # the bytes of the blocks are what a mapped read of the written file multiplies from
    with tempfile.TemporaryDirectory(dir=_scratch()) as d:
        path = pathlib.Path(d) / "w.tnweights"
        path.write_bytes(blob)
        e = by_name["model.mlp.qweight"]
        mapped = torch._C._quantized_mapped(str(path), table.data_offset + e.offset, (4, 64), "q8_0", False)
        assert torch.equal(torch._C._dequantize(mapped), torch._C._dequantize(q))


def test_bfloat16_that_the_graph_sees_as_float32_is_stored_as_bfloat16_when_it_is_exact():
    torch = _torch()
    if torch is None:
        return _skip.skip("no torch")
    model = _model(torch, big_embedding_bf16=True)
    blob, report = _write(model, _needs())
    e = {x.name: x for x in weights.read(blob).entries}["model.embed_tokens.weight"]
    assert (e.encoding, e.seen, e.length) == ("bfloat16", "float32", 10 * 8 * 2)
    back = torch.frombuffer(bytearray(e.data_bytes(blob)), dtype=torch.bfloat16).to(torch.float32).reshape(10, 8)
    assert back.view(torch.int32).tolist() == model.model.embed_tokens.weight.view(torch.int32).tolist()
    assert "model.embed_tokens.weight" in report["narrowed"] and "model.norm.weight" not in report["narrowed"]
    # one number that bfloat16 cannot hold: the whole tensor is float32
    model2 = _model(torch, big_embedding_bf16=True)
    with torch.no_grad():
        w2 = model2.model.embed_tokens.weight
        bits = struct.unpack("<I", struct.pack("<f", float(w2[3, 3])))[0] | 1
        w2[3, 3] = struct.unpack("<f", struct.pack("<I", bits))[0]             # the lowest bit of the float32
        assert w2.to(torch.bfloat16).to(torch.float32)[3, 3] != w2[3, 3]
    blob2, report2 = _write(model2, _needs())
    e = {x.name: x for x in weights.read(blob2).entries}["model.embed_tokens.weight"]
    assert (e.encoding, e.seen, e.length) == ("float32", "float32", 10 * 8 * 4) and "model.embed_tokens.weight" not in report2["narrowed"]
    assert e.data_bytes(blob2) == model2.model.embed_tokens.weight.numpy().tobytes()
    # -0.0, infinities and NaN are bits like the others
    model3 = _model(torch)
    with torch.no_grad():
        w = model3.model.embed_tokens.weight
        w[0, 0], w[0, 1], w[0, 2], w[0, 3] = -0.0, float("inf"), float("-inf"), float("nan")
    blob3, _ = _write(model3, _needs())
    e = {x.name: x for x in weights.read(blob3).entries}["model.embed_tokens.weight"]
    assert e.encoding == "bfloat16"
    assert _write(model3, _needs(), narrow=False)[1]["narrowed"] == []


def test_a_tied_tensor_and_two_equal_ones_are_stored_once():
    torch = _torch()
    if torch is None:
        return _skip.skip("no torch")
    model = _model(torch)
    model.lm_head.weight = torch.nn.Parameter(model.model.embed_tokens.weight.detach().clone(), requires_grad=False)   # equal, not tied
    blob, report = _write(model, _needs())
    table = weights.read(blob)
    by_name = {e.name: e for e in table.entries}
    assert by_name["lm_head.weight"].offset == by_name["model.embed_tokens.weight"].offset
    assert by_name["lm_head.weight"].shape == (10, 8) and by_name["model.norm.weight"].shape == (8,)
    assert len({e.offset for e in table.entries}) == len(table.entries) - report["stored_once"]
    assert report["stored_once"] >= 1


def test_what_cannot_be_represented_is_refused_by_name_and_nothing_is_written():
    torch = _torch()
    if torch is None:
        return _skip.skip("no torch")
    model = _model(torch)
    with tempfile.TemporaryDirectory(dir=_scratch()) as d:
        path = pathlib.Path(d) / "w.tnweights"

        def refuse(cls, needs, word, model=model):
            _refused(cls, lambda: weights.write_weights(model, needs, path), word)
            assert os.listdir(d) == [], os.listdir(d)

        refuse(weights.WeightMissing, _needs() + [weights.Need("model.nowhere.weight", (1,), "float32", False)], "model.nowhere.weight")
        refuse(weights.WeightMissing, _needs() + [weights.Need("model.norm.nothing", (1,), "float32", False)], "model.norm.nothing")
        refuse(weights.ShapeDiffers, _needs(edit=lambda n: weights.Need(n.name, (9, 8) if n.name == "model.embed_tokens.weight" else n.shape, n.dtype, n.quantised)), "model.embed_tokens.weight")
        refuse(weights.DtypeDiffers, _needs(edit=lambda n: weights.Need(n.name, n.shape, "float16" if n.name == "model.norm.weight" else n.dtype, n.quantised)), "model.norm.weight")
        refuse(weights.NotQuantised, _needs(edit=lambda n: weights.Need(n.name, n.shape, n.dtype, True) if n.name == "model.norm.weight" else n), "model.norm.weight")
        refuse(weights.NotQuantised, _needs(edit=lambda n: weights.Need(n.name, n.shape, n.dtype, False) if n.name == "model.mlp.qweight" else n), "model.mlp.qweight")
        for dtype in (torch.float64, torch.int32, torch.int8, torch.uint8):
            other = _model(torch)
            other.model.norm.weight = torch.nn.Parameter(torch.ones(8).to(dtype), requires_grad=False)
            refuse(weights.DtypeNotInWeights, [weights.Need("model.norm.weight", (8,), str(dtype).removeprefix("torch."), False)], str(dtype).removeprefix("torch."), model=other)
        other = _model(torch)
        other.model.mlp.qweight = torch._C._quantize(torch.randn(4, 256), "q6_k")
        refuse(weights.FormatNotInWeights, [weights.Need("model.mlp.qweight", (4, 256), "float32", True)], "q6_k", model=other)
        other = _model(torch)
        other.model.norm.weight = torch.nn.Parameter(torch.ones(2, 2, 2).transpose(0, 2)[:, :, :1], requires_grad=False)
        weights.write_weights(other, [weights.Need("model.norm.weight", (2, 2, 1), "float32", False)], path)   # a view is written as it reads
        path.unlink()
        # names alone: whatever the tensors are is what is stored
        weights.write_weights(model, ["model.norm.weight", "model.mlp.qweight"], path)
        assert {e.name for e in weights.read(path.read_bytes()).entries} == {"model.norm.weight", "model.mlp.qweight"}


def test_a_packed_order_is_written_only_when_asked_and_says_for_which_processor():
    torch = _torch()
    if torch is None:
        return _skip.skip("no torch")
    model = _model(torch)
    plain, _ = _write(model, _needs())
    assert {e.layout for e in weights.read(plain).entries} == {"plain"}
    blob, report = _write(model, _needs(), packed=True)
    by_name = {e.name: e for e in weights.read(blob).entries}
    packed = torch._C._quantized_packed(model.model.mlp.qweight)
    if packed is None:
        return _skip.skip("this processor does not pack blocks")
    e = by_name["model.mlp.qweight"]
    kernel = torch._C._quantized_rows_kernel()
    assert e.layout == "packed" and e.pack == {"smmla": "arm-smmla", "sdot": "arm-sdot"}[kernel]
    assert e.data_bytes(blob) == packed and report["packed"] >= 1
    # the dense tensors do not change, and the plain order is always possible
    assert by_name["model.norm.weight"].layout == "plain"
    with tempfile.TemporaryDirectory(dir=_scratch()) as d:
        path = pathlib.Path(d) / "w.tnweights"
        path.write_bytes(blob)
        table = weights.read(blob)
        mapped = torch._C._quantized_mapped(str(path), table.data_offset + e.offset, (4, 64), "q8_0", False, True)
        assert torch.equal(torch._C._dequantize(mapped), torch._C._dequantize(model.model.mlp.qweight))


def test_the_names_of_a_plan_become_the_needs_of_the_writer():
    import test_plan_file as kept

    graphs = kept.plan.describe(kept._data("plane"))
    needs = {n.name: n for n in weights.requirements(graphs)}
    assert set(needs) == {"model.embed_tokens.weight", "model.norm.weight", "model.rotary_emb.inv_freq", "model.mlp.qweight"}
    assert needs["model.embed_tokens.weight"] == weights.Need("model.embed_tokens.weight", (10, 4), "float32", False)
    assert needs["model.mlp.qweight"].quantised and needs["model.mlp.qweight"].shape == (4, 4)
    # the same weight in two graphs is one need; a weight whose shape depends on the length is refused
    assert [n.name for n in weights.requirements(graphs + graphs)] == [n.name for n in weights.requirements(graphs)]
    varying = kept.plan.describe(kept._data("plane"))
    kind, layer, name, dtype, shape = varying[0].inputs[1]
    varying[0].inputs[1] = (kind, layer, name, dtype, [(10, 1, 0), (4, 0, 0)])
    _refused(weights.WeightsRefused, lambda: weights.requirements(varying), "model.embed_tokens.weight")
    assert weights.DTYPES == kept.plan.DTYPES


if __name__ == "__main__":
    if "--write-fixture" in sys.argv:
        (_CRATE / "tests").mkdir(exist_ok=True)
        (_CRATE / "tests" / "tiny.tnweights").write_bytes(_build(_entries()))
        raise SystemExit(0)
    only = sys.argv[1:]
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and (not only or any(o in n for o in only))]
    raise SystemExit(1 if _skip.run_tests(tests, suite="test_weights_file") else 0)
