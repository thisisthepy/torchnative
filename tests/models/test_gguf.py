"""GGUF: the reader, the block mapping, and the `from_pretrained` door.

docs/graph/GGUF.md is the design record; this file is its measurement. Issue
#17's four completion criteria map onto it like this:

  1. *A GGUF checkpoint loads into a real transformers model through
     torchnative* -> `test_from_pretrained_gguf_loads_qwen3_with_the_reference_weights`.
  2. *Weights match the reference reader bit for bit; quantised blocks
     dequantise to the reference values* -> the `real_file` tests and
     `test_random_blocks_dequantise_like_gguf_py_bit_for_bit`.
  3. *Unsupported quantisation types refuse by name* ->
     `test_every_unsupported_type_refuses_by_name`.
  4. *Gate green* -> not claimable from this file.

**The reference.** llama.cpp's own Python package, `gguf` (0.17.1), run in a
**separate interpreter** -- `.caches/gguf-venv/bin/python`, a venv that holds
`gguf` and numpy and no torch -- through `gguf_ref.py`. It is never imported
here and never installed into the gate's interpreter (AGENTS.md §15.2). Its
reader and its numpy dequantisers share no code with candle or with
`torchnative.gguf`, which is what makes agreement mean something (AGENTS.md
§16). When that venv is absent, the tests that need it **skip by name**;
`ggml_ref.py` (in-process) still covers Q8_0, Q4_0 and Q4_K as a third,
independent spelling.

**The real files.** `.caches/gguf/Qwen3-0.6B-Q8_0.gguf` (Qwen's own, F32 +
Q8_0) and `.caches/gguf/Qwen3-0.6B-Q4_K_M.gguf` (unsloth's, F32 + Q4_K +
Q6_K), fetched once at pinned revisions with their LFS sha256 checked
(docs/graph/GGUF.md §4). **Nothing is downloaded here**; a missing file is a
skip by name. In a worktree `.caches/` lives in the main checkout and is found
there; `TORCHNATIVE_CACHES` overrides.

**No tolerance appears in this file.** Every comparison is equality of bytes:
the GGML blocks, the dequantised `float32`, the dense tensors. A tolerance
wide enough to admit a lossy format's error is wide enough to admit a wrong
kernel (ggml_ref.py's docstring), and for weights it is not acceptable at all.

**What these checks cannot find.** NaN and infinite block scales are excluded
from the random fixtures -- NaN payload propagation is allowed to differ
between `half`'s conversion and numpy's without either being wrong, so a
NaN-bearing block would test the float environment, not the format. No
checkpoint carries one. And agreement with `gguf.quants` is agreement with
llama.cpp's *Python* dequantiser; its C kernels are not run here.

Nullifications this file catches (each was reasoned through, none has been
run -- the round that wrote this could not build or gate):

* shape not reversed (`ne` handed to candle as-is) -> `real_file_*`, the
  linear test, and `test_the_comparisons_fail_when_the_bytes_or_layout_are_wrong`
* a block byte altered on the way in -> `test_blocks_reach_candle_unchanged`
* a refused type mapped to a neighbour -> `test_every_unsupported_type_refuses_by_name`
* the door dequantising differently from gguf-py -> the `from_pretrained` test
"""

import glob
import hashlib
import json
import os
import random
import shutil
import struct
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = str(next(p for p in __import__("pathlib").Path(_HERE).parents
                 if (p / "AGENTS.md").is_file()))
_VENDOR_DIR = os.path.join(_ROOT, "torchnative", "python")
sys.path.insert(0, _VENDOR_DIR)
sys.path.insert(0, _HERE)

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")

import torch  # noqa: E402

import _skip  # noqa: E402
import ggml_ref  # noqa: E402

_C = torch._C
_SUITE = "test_gguf"


def _caches_dir():
    env = os.environ.get("TORCHNATIVE_CACHES")
    if env:
        return env
    here = os.path.join(_ROOT, ".caches")
    if os.path.isdir(here):
        return here
    parts = _ROOT.split(os.sep)
    if ".worktrees" in parts:
        return os.path.join(os.sep.join(parts[: parts.index(".worktrees")]), ".caches")
    return here


_CACHES = _caches_dir()
_GGUF_PY = os.environ.get(
    "TORCHNATIVE_GGUF_PYTHON", os.path.join(_CACHES, "gguf-venv", "bin", "python")
)
_GGUF_DIR = os.environ.get("TORCHNATIVE_GGUF_DIR", os.path.join(_CACHES, "gguf"))
_REAL_FILES = {
    # name -> (file, the GGML types it is expected to carry)
    "Q8_0": ("Qwen3-0.6B-Q8_0.gguf", {"F32", "Q8_0"}),
    "Q4_K_M": ("Qwen3-0.6B-Q4_K_M.gguf", {"F32", "Q4_K", "Q6_K"}),
    # The bench's Q4_0 file: unlike Q8_0, it stores its own untied output.weight.
    "Q4_0": ("Qwen3-0.6B-Q4_0.gguf", {"F32", "Q4_0"}),
}
_TMP = os.path.join(_ROOT, ".cache", f"test_gguf.{os.getpid()}")

# Byte offsets of every f16 field in each block type's block, from ggml's
# struct layouts (`ggml-common.h`). Used only to keep random fixtures finite.
_F16_FIELDS = {
    "q4_0": (0,), "q4_1": (0, 2), "q5_0": (0,), "q5_1": (0, 2), "q8_0": (0,),
    "q2_k": (80, 82), "q3_k": (108,), "q4_k": (0, 2), "q5_k": (0, 2), "q6_k": (208,),
}

_LOADABLE = {"F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0",
             "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"}
_REFUSED = {"Q8_1", "Q8_K", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL",
            "IQ3_S", "IQ2_S", "IQ4_XS", "I8", "I16", "I32", "I64", "F64", "IQ1_M",
            "Q4_0_4_4", "Q4_0_4_8", "Q4_0_8_8", "TQ1_0", "TQ2_0", "IQ4_NL_4_4",
            "IQ4_NL_4_8", "IQ4_NL_8_8", "MXFP4"}


def _shim():
    assert hasattr(torch._C, "_aten_implemented"), (
        "not the torchnative shim -- torch._C has no _aten_implemented"
    )


def _gguf():
    import torchnative.gguf as g

    return g


# -- a GGUF writer, for fixtures ------------------------------------------------
#
# Written from the GGUF spec, independently of `reader.py`, so a misreading has
# to be made twice -- and the real-file tests compare the reader against
# gguf-py on files llama.cpp wrote, which closes that.

_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
        10: "<Q", 11: "<q", 12: "<d"}


def _s(text):
    raw = text.encode("utf-8", "surrogateescape") if isinstance(text, str) else text
    return struct.pack("<Q", len(raw)) + raw


def _val(vtype, value):
    if vtype in _FMT:
        return struct.pack(_FMT[vtype], value)
    if vtype == 8:
        return _s(value)
    if vtype == 9:
        etype, items = value
        return struct.pack("<IQ", etype, len(items)) + b"".join(_val(etype, v) for v in items)
    raise ValueError(vtype)


def _gguf_bytes(kv, tensors, alignment=32, version_bytes=None, magic=b"GGUF", rel=None):
    """kv: [(key, vtype, value)]; tensors: [(name, ggml_type, ne, raw)]."""
    out = bytearray(magic)
    out += version_bytes if version_bytes is not None else struct.pack("<I", 3)
    if alignment != 32:
        kv = list(kv) + [("general.alignment", 4, alignment)]
    out += struct.pack("<QQ", len(tensors), len(kv))
    for key, vtype, value in kv:
        out += _s(key) + struct.pack("<I", vtype) + _val(vtype, value)
    data = bytearray()
    for name, gtype, ne, raw in tensors:
        data += b"\0" * (-len(data) % alignment)
        offset = (rel or {}).get(name, len(data))
        out += _s(name) + struct.pack("<I", len(ne))
        out += b"".join(struct.pack("<Q", d) for d in ne)
        out += struct.pack("<IQ", gtype, offset)
        data += raw
    out += b"\0" * (-len(out) % alignment)
    return bytes(out + data)


def _write(name, blob):
    os.makedirs(_TMP, exist_ok=True)
    path = os.path.join(_TMP, name)
    with open(path, "wb") as fh:
        fh.write(blob)
    return path


def _type_id(name):
    g = _gguf()
    return next(i for i, e in g.GGML_TYPES.items() if e[0] == name)


def _random_blocks(fmt, n_blocks, seed):
    """Random GGML blocks with every f16 field forced finite (module docstring)."""
    g = _gguf()
    tid = next(i for i, e in g.GGML_TYPES.items() if e[4] == fmt and e[3] == "block")
    size = g.GGML_TYPES[tid][2]
    blob = bytearray(random.Random(seed).randbytes(size * n_blocks))
    for b in range(n_blocks):
        for off in _F16_FIELDS[fmt]:
            hi = b * size + off + 1
            if blob[hi] & 0x7C == 0x7C:  # exponent all ones: inf or NaN
                blob[hi] &= ~0x40 & 0xFF
    return bytes(blob)


def _random_dense(gtype_name, n, seed):
    """Random F32/F16/BF16 bit patterns, NaN and inf excluded."""
    rnd = random.Random(seed)
    if gtype_name == "F32":
        out = bytearray(rnd.randbytes(4 * n))
        for i in range(n):
            if out[4 * i + 3] & 0x7F == 0x7F and out[4 * i + 2] & 0x80:
                out[4 * i + 3] &= 0xBF
        return bytes(out)
    out = bytearray(rnd.randbytes(2 * n))
    for i in range(n):
        hi = 2 * i + 1
        if gtype_name == "F16" and out[hi] & 0x7C == 0x7C:
            out[hi] &= 0xBF
        if gtype_name == "BF16" and out[hi] & 0x7F == 0x7F and out[hi - 1] & 0x80:
            out[hi] &= 0xBF
    return bytes(out)


def _f32_bytes(t):
    """A dense float32 tensor's bytes, exactly: candle's F32 `QTensor` is a copy
    (`k_quants.rs`, `impl GgmlType for f32`: `copy_from_slice`)."""
    return bytes(_C._quantized_blob(_C._quantize(t.contiguous(), "f32")))


def _dense_bytes(t, gtype_name):
    """A dense tensor's bytes in its own dtype. f16/bf16 go through candle's
    F16/BF16 `QTensor`, which widens to f32 and narrows back -- exact for a
    value that started in that dtype."""
    fmt = {"F32": "f32", "F16": "f16", "BF16": "bf16"}[gtype_name]
    return bytes(_C._quantized_blob(_C._quantize(t.contiguous(), fmt)))


def _first_difference(a, b, width=4):
    if len(a) != len(b):
        return f"lengths differ: {len(a)} vs {len(b)}"
    for i in range(0, len(a), width):
        if a[i : i + width] != b[i : i + width]:
            return f"first differing {width}-byte word at offset {i}: {a[i:i+width].hex()} vs {b[i:i+width].hex()}"
    return None


# -- the reference subprocess -------------------------------------------------

_REF_CACHE = {}


def _ref_env():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _ref(args, stdin=None, timeout=3600):
    """Run gguf_ref.py under the gguf venv, or raise `_skip.Skip` naming why not."""
    if not os.path.isfile(_GGUF_PY):
        raise _skip.Skip(
            f"no reference interpreter at {_GGUF_PY} (a venv with llama.cpp's `gguf` "
            "package; docs/graph/GGUF.md §3 says how it was made)"
        )
    key = (tuple(args), stdin)
    if key in _REF_CACHE:
        return _REF_CACHE[key]
    proc = subprocess.run(
        [_GGUF_PY, "-B", os.path.join(_HERE, "..", "_support", "gguf_ref.py"), *args],
        input=stdin, capture_output=True, text=True, env=_ref_env(), timeout=timeout,
    )
    assert proc.returncode == 0, f"gguf_ref.py {args[0]} failed:\n{proc.stderr[-3000:]}"
    out = json.loads(proc.stdout)
    _REF_CACHE[key] = out
    return out


def _real_file(label):
    fname, _ = _REAL_FILES[label]
    path = os.path.join(_GGUF_DIR, fname)
    if not os.path.isfile(path):
        raise _skip.Skip(f"{fname} is not cached at {_GGUF_DIR} (no download in the gate)")
    return path


# =============================================================================
# The container
# =============================================================================


def test_a_written_file_reads_back_header_metadata_and_descriptors():
    """Every metadata value type, a non-default alignment, and two tensors.

    The values are read back by equality, the shape comes back reversed (torch
    order), and every tensor offset is absolute and aligned.
    """
    g = _gguf()
    kv = [
        ("general.architecture", 8, "qwen3"),
        ("t.u8", 0, 250), ("t.i8", 1, -7), ("t.u16", 2, 65000), ("t.i16", 3, -30000),
        ("t.u32", 4, 4000000000), ("t.i32", 5, -2000000000), ("t.f32", 6, 0.1),
        ("t.bool", 7, True), ("t.u64", 10, 2**63 + 5), ("t.i64", 11, -(2**62)),
        ("t.f64", 12, 0.1),
        ("t.astr", 9, (8, ["a", "", "é中", "x" * 300])),
        ("t.ai32", 9, (5, [1, -2, 3])),
        ("t.empty", 9, (4, [])),
    ]
    q8 = _random_blocks("q8_0", 2 * 3, seed=1)
    f32 = struct.pack("<5f", 1.0, -2.5, 0.0, 3.25, -0.0)
    path = _write("container.gguf", _gguf_bytes(
        kv, [("norm", 0, [5], f32), ("w", 8, [64, 3], q8)], alignment=64,
    ))
    with g.GGUFFile(path) as f:
        assert f.version == 3 and f.alignment == 64, (f.version, f.alignment)
        assert f.data_offset % 64 == 0, f.data_offset
        md = f.metadata
        assert md["general.architecture"] == "qwen3"
        for key, _, value in kv:
            if key in ("t.f32",):
                assert md[key] == struct.unpack("<f", struct.pack("<f", value))[0], md[key]
            elif key.startswith("t.a") or key == "t.empty":
                assert list(md[key]) == value[1], (key, md[key])
                assert md[key].element_type == value[0], key
            else:
                assert md[key] == value, (key, md[key], value)
        assert f.metadata_types["t.astr"] == 9 and f.metadata_types["t.u8"] == 0
        assert list(f.tensors) == ["norm", "w"]
        norm, w = f.tensors["norm"], f.tensors["w"]
        assert norm.shape == (5,) and norm.nbytes == 20, norm
        assert w.ne == (64, 3) and w.shape == (3, 64), w
        assert w.nbytes == 6 * 34 and w.format == "q8_0" and w.kind == "block", w
        assert w.offset % 64 == 0 and w.offset >= f.data_offset, w
        assert f.raw("w") == q8, "the block bytes did not come back as written"
        assert f.raw("norm") == f32
    print(f"    gguf: header, {len(kv)} metadata types and 2 descriptors read back exactly")


def test_malformed_files_refuse_by_name():
    g = _gguf()
    q8 = _random_blocks("q8_0", 1, seed=2)
    good = [("w", 8, [32, 1], q8)]
    cases = [
        ("magic", _gguf_bytes([], good, magic=b"GGML"), g.GGUFFormatError, "not a GGUF file"),
        ("bigendian", _gguf_bytes([], good, version_bytes=struct.pack(">I", 3)), g.UnsupportedGGUF, "big-endian"),
        ("v1", _gguf_bytes([], good, version_bytes=struct.pack("<I", 1)), g.UnsupportedGGUF, "version 1"),
        ("v9", _gguf_bytes([], good, version_bytes=struct.pack("<I", 9)), g.UnsupportedGGUF, "version 9"),
        ("truncated", _gguf_bytes([], good)[:-5], g.GGUFFormatError, "truncated"),
        ("misaligned", _gguf_bytes([], good, rel={"w": 4}), g.GGUFFormatError, "not a multiple of the alignment"),
        ("partialblock", _gguf_bytes([], [("w", 8, [48, 1], q8 + q8[:17])]), g.GGUFFormatError, "block size 32"),
        ("duplicate", _gguf_bytes([], good + good), g.GGUFFormatError, "appears twice"),
        ("alignment", _gguf_bytes([], good, alignment=48), g.GGUFFormatError, "power of two"),
        ("dims", _gguf_bytes([], [("w", 8, [32, 1, 1, 1, 1], q8)]), g.GGUFFormatError, "dimensions"),
    ]
    for label, blob, exc_type, needle in cases:
        path = _write(f"bad_{label}.gguf", blob)
        try:
            g.GGUFFile(path)
        except exc_type as exc:
            assert needle in str(exc), (label, str(exc))
        else:
            raise AssertionError(f"{label}: a malformed file was accepted")
    print(f"    gguf: {len(cases)} malformed files each refused with their own reason")


def test_every_unsupported_type_refuses_by_name():
    """Refused types are named, not mapped onto a neighbour; the split is pinned.

    The two sets are written out here rather than read from `GGML_TYPES`, so
    moving a type from refused to loadable is an edit to this test as well --
    a deliberate act, not a side effect of a table change.
    """
    _shim()
    g = _gguf()
    names = {e[0]: (i, e) for i, e in g.GGML_TYPES.items()}
    loadable = {n for n, (_, e) in names.items() if e[3] in ("dense", "block")}
    refused = {n for n, (_, e) in names.items() if e[3] == "refused"}
    assert loadable == _LOADABLE, (sorted(loadable ^ _LOADABLE))
    assert refused == _REFUSED, (sorted(refused ^ _REFUSED))

    tensors = []
    for n in sorted(refused):
        tid, e = names[n]
        if e[1] is None:
            tensors.append((f"t.{n}", tid, [32, 1], b""))
        else:
            tensors.append((f"t.{n}", tid, [e[1], 1], b"\0" * e[2]))
    tensors.append(("t.unknown", 99, [32, 1], b""))
    path = _write("refused.gguf", _gguf_bytes([], tensors))
    with g.GGUFFile(path) as f:
        for name, tid, _, _ in tensors:
            label = name[2:]
            for attempt in (
                lambda: g.load_tensor(f, name),
                lambda: g.load_tensor(f, name, keep_blocks=True),
                lambda: g.quantized_linear(f, name),
                lambda: f.raw(name),
            ):
                try:
                    attempt()
                except g.UnsupportedGGUF as exc:
                    want = "99" if label == "unknown" else label
                    assert want in str(exc), (label, str(exc))
                else:
                    raise AssertionError(f"{label} (id {tid}) was not refused")
    print(f"    gguf: {len(refused)} named types and one unknown id refuse by name, four ways each")


# =============================================================================
# Blocks into candle
# =============================================================================


def _block_formats():
    g = _gguf()
    return sorted(e[4] for e in g.GGML_TYPES.values() if e[3] == "block")


def test_quantize_of_an_offset_view_reads_the_view_not_its_buffer():
    """`_C._quantize` on a contiguous slice that does not start at its buffer
    (`rows[2:4]`) used to hand candle the whole buffer, and candle panicked in
    `copy_from_slice` (the 2.4 GB from_pretrained test reached it). The view
    must quantise exactly like a fresh copy of the same rows."""
    rows = torch.arange(6 * 32, dtype=torch.float32).reshape(6, 32) * 0.01
    for view in (rows[2:4], rows[0:2]):
        for fmt in ("f32", "q8_0"):
            got = bytes(_C._quantized_blob(_C._quantize(view.contiguous(), fmt)))
            want = bytes(_C._quantized_blob(_C._quantize(view.clone(), fmt)))
            assert got == want, fmt
            assert len(got) < rows.numel() * 4, (fmt, len(got))


def test_the_type_table_matches_candle():
    """Block and byte sizes as candle reports them, not as anyone restated them:
    a block-sized row quantises to exactly one block, one element short is refused.
    """
    _shim()
    g = _gguf()
    formats = set(_C._quantized_formats())
    for tid, (name, block, size, kind, fmt) in sorted(g.GGML_TYPES.items()):
        if kind != "block":
            continue
        assert fmt in formats, f"{name} maps to {fmt!r}, which this build does not have"
        q = _C._quantize(torch.zeros(1, block), fmt)
        assert _C._quantized_nbytes(q) == size, (name, _C._quantized_nbytes(q), size)
        if block > 1:
            try:
                _C._quantize(torch.zeros(1, block - 1), fmt)
            except NotImplementedError:
                pass
            else:
                raise AssertionError(f"candle took {block - 1} elements as {name}")
    print("    gguf: every block type's sizes are candle's")


def test_the_type_table_matches_gguf_py():
    """Type ids and sizes against llama.cpp's own table (`gguf.GGML_QUANT_SIZES`)."""
    g = _gguf()
    table = _ref(["table"])
    known_disagreement = {"Q8_1"}  # reader.py: gguf 0.17.1 says 40, ggml/candle 36
    for tid, (name, block, size, kind, _) in sorted(g.GGML_TYPES.items()):
        ref = table.get(name)
        if ref is None:
            continue  # removed or newer than gguf 0.17.1 (MXFP4); refused either way
        assert ref["id"] == tid, (name, ref["id"], tid)
        if name in known_disagreement:
            assert (ref["block"], ref["size"]) != (block, size), (
                f"gguf now agrees on {name}'s size -- drop it from known_disagreement "
                "and from reader.py's note"
            )
            continue
        assert (ref["block"], ref["size"]) == (block, size), (name, ref, block, size)
    print(f"    gguf: ids and block/type sizes agree with gguf-py ({len(table)} gguf types)")


def test_blocks_reach_candle_unchanged():
    """The file's bytes are candle's bytes: `_quantized_blob(load_tensor(keep_blocks=True))`
    returns exactly what the file holds, for every block type, through the reader.
    """
    _shim()
    g = _gguf()
    tensors = []
    for k, fmt in enumerate(_block_formats()):
        tid = _type_id(fmt.upper())
        block = g.GGML_TYPES[tid][1]
        tensors.append((f"w.{fmt}", tid, [block * 2, 3], _random_blocks(fmt, 6, seed=100 + k)))
    path = _write("blocks.gguf", _gguf_bytes([], tensors))
    with g.GGUFFile(path) as f:
        for name, tid, ne, raw in tensors:
            q = g.load_tensor(f, name, keep_blocks=True)
            assert _C._quantized_format(q) == f.tensors[name].format, name
            assert tuple(q.shape) == (ne[1], ne[0]), (name, tuple(q.shape))
            got = bytes(_C._quantized_blob(q))
            why = _first_difference(got, raw)
            assert why is None, f"{name}: {why}"
    print(f"    gguf: {len(tensors)} block types reach candle byte for byte")


def test_dense_types_read_back_exactly_in_their_own_dtype():
    _shim()
    g = _gguf()
    tensors = []
    for k, name in enumerate(("F32", "F16", "BF16")):
        width = {"F32": 4, "F16": 2, "BF16": 2}[name]
        raw = _random_dense(name, 7 * 5, seed=200 + k)
        assert len(raw) == 7 * 5 * width
        tensors.append((f"d.{name}", _type_id(name), [5, 7], raw))
    path = _write("dense.gguf", _gguf_bytes([], tensors))
    with g.GGUFFile(path) as f:
        for name, _, _, raw in tensors:
            kind = name[2:]
            t = g.load_tensor(f, name)
            want = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}[kind]
            assert t.dtype == want, (name, t.dtype)
            assert tuple(t.shape) == (7, 5), (name, tuple(t.shape))
            why = _first_difference(_dense_bytes(t, kind), raw, width=2)
            assert why is None, f"{name}: {why}"
    print("    gguf: F32/F16/BF16 come back in their own dtype, bit for bit")


def test_random_blocks_dequantise_like_gguf_py_bit_for_bit():
    """candle's dequantisation of a block against gguf-py's, as float32 bytes.

    Random blocks rather than quantised weights: a dequantiser is a function of
    arbitrary bytes, and random bytes reach every scale, sign and nibble
    pattern a quantiser might not produce. The in-process `ggml_ref` spelling
    is checked first and does not need the reference venv.
    """
    _shim()
    rows = 3
    fixtures = {}
    for k, fmt in enumerate(_block_formats()):
        g = _gguf()
        tid = _type_id(fmt.upper())
        block = g.GGML_TYPES[tid][1]
        cols = block * 4
        blob = _random_blocks(fmt, rows * 4, seed=300 + k)
        got = _f32_bytes(_C._dequantize(_C._quantized_from_blob(blob, [rows, cols], fmt)))
        fixtures[fmt] = (blob, got)
        if fmt in ggml_ref.DEQUANTIZERS:
            want = struct.pack(f"<{rows * cols}f", *ggml_ref.DEQUANTIZERS[fmt](blob, rows * cols))
            why = _first_difference(got, want)
            assert why is None, f"{fmt} vs ggml_ref: {why}"

    items = [{"type": fmt.upper(), "rows": rows, "hex": blob.hex()} for fmt, (blob, _) in sorted(fixtures.items())]
    ref = _ref(["dequant"], stdin=json.dumps(items))
    for item, out in zip(items, ref):
        fmt = item["type"].lower()
        assert "error" not in out, (fmt, out)
        why = _first_difference(fixtures[fmt][1], bytes.fromhex(out["f32_hex"]))
        assert why is None, f"{fmt} vs gguf.quants.dequantize: {why}"
    print(f"    gguf: {len(items)} block types dequantise bit for bit like gguf-py")


def test_a_gguf_linear_holds_the_file_bytes_and_multiplies_exactly():
    """`quantized_linear` is the mapping onto torchnative's module, and it runs.

    Q8_0 with scale 1.0 and integer weights is lossless, and an activation whose
    every 32-block has absmax 127 quantises losslessly too, so the matmul is
    exact (test_shim.py's `_exactly_representable` argument). The output is then
    compared to a dense `linear` **bit for bit**. Non-square on purpose: a weight
    read transposed cannot multiply a 64-wide input into 5 outputs.

    **Refuses to run under `CANDLE_DEQUANTIZE_ALL` / `_F16`.** Either switch
    makes `QMatMul::from_arc` dequantise every weight and take a dense matmul
    (`vendor/candle-core/src/quantized/mod.rs`), and on these lossless operands
    the dense answer is the same bits -- so the test would pass while measuring
    a path that never touches the blocks. The Q4-quality round (#16) found this
    and refuses the same way (`tools/q4quality/measure.py`).
    """
    _shim()
    for var in ("CANDLE_DEQUANTIZE_ALL", "CANDLE_DEQUANTIZE_ALL_F16"):
        assert os.environ.get(var, "") in ("", "0"), (
            f"{var} is set: candle would multiply by dequantised weights, so this "
            "test cannot measure the quantised matmul. Refusing rather than passing."
        )
    g = _gguf()
    out_f, in_f = 5, 64
    rnd = random.Random(400)
    blob = bytearray()
    dense = []
    for _ in range(out_f):
        row = []
        for _ in range(in_f // 32):
            qs = [rnd.randint(-126, 126) for _ in range(32)]
            qs[rnd.randrange(32)] = 127
            blob += struct.pack("<e", 1.0) + struct.pack("<32b", *qs)
            row += [float(v) for v in qs]
        dense.append(row)
    path = _write("linear.gguf", _gguf_bytes([], [("blk.0.ffn_up.weight", 8, [in_f, out_f], bytes(blob))]))
    with g.GGUFFile(path) as f:
        layer = g.quantized_linear(f, "blk.0.ffn_up.weight")
    assert (layer.in_features, layer.out_features, layer.format) == (in_f, out_f, "q8_0"), layer
    assert bytes(_C._quantized_blob(layer.qweight)) == bytes(blob)

    xs = []
    for _ in range(2):
        row = [float(rnd.randint(-126, 126)) for _ in range(in_f)]
        row[0], row[32] = 127.0, -127.0
        xs.append(row)
    x = torch.tensor(xs)
    want = torch.nn.functional.linear(x, torch.tensor(dense))
    got = layer(x)
    assert _f32_bytes(got) == _f32_bytes(want), (got.tolist(), want.tolist())
    print("    gguf: a Q8_0 tensor becomes a QuantizedLinear holding its bytes and multiplies exactly")


def test_a_kept_block_answers_transformers_auto_dtype_probe():
    """`dtype="auto"` reads the first floating state-dict entry, and that may be a kept block.

    transformers 5's `from_pretrained` defaults to `dtype="auto"`, which calls
    `get_state_dict_dtype`: `t.is_floating_point()` on each value until one
    answers. Qwen3-0.6B-Q4_0.gguf keeps its embedding as Q4_0, so the first
    value is a `_GGUFBlockCarrier`, and `keep_blocks=True` died with
    `'_GGUFBlockCarrier' object has no attribute 'is_floating_point'` (issue
    #175). The carrier already reports `dtype == float32` (the activation
    dtype `_quantized_linear` requires), so the probe has to agree with it.
    """
    _shim()
    from transformers.modeling_utils import get_state_dict_dtype
    from torchnative.gguf.hf import _GGUFBlockCarrier

    blob = struct.pack("<e", 1.0) + bytes(32)
    carrier = _GGUFBlockCarrier(_C._quantized_from_blob(blob, [1, 32], "q8_0"), "q8_0")
    assert carrier.is_floating_point() is True
    assert get_state_dict_dtype({"model.embed_tokens.weight": carrier}) == torch.float32
    print("    gguf: a kept block answers transformers' dtype='auto' probe as float32")


def test_the_comparisons_fail_when_the_bytes_or_layout_are_wrong():
    """AGENTS.md §17.5: the comparisons above must be able to fail.

    Four faults shaped like real reader bugs, each fed to the same comparison
    the tests use: one scale bit altered, a square weight read transposed, a
    non-square weight handed over with GGUF's `ne` un-reversed, and a refused
    type smuggled in as a neighbour with the same block size.

    **What the flat digest cannot see, and what sees it instead.** An
    un-reversed shape keeps the same flat bytes, so the dequantised-bytes
    digest alone is blind to it. The real-file tests compare each shape with
    gguf-py's, and a non-square linear cannot multiply -- (c) below.
    """
    _shim()
    g = _gguf()
    # (a) one bit of block 0's super-scale `d`
    blob = _random_blocks("q4_k", 6, seed=500)
    good = _f32_bytes(_C._dequantize(_C._quantized_from_blob(blob, [3, 512], "q4_k")))
    bad_scale = bytearray(blob)
    bad_scale[0] ^= 0x01
    got = _f32_bytes(_C._dequantize(_C._quantized_from_blob(bytes(bad_scale), [3, 512], "q4_k")))
    assert _first_difference(got, good) is not None, "a scale bit flip went unseen"

    # (b) a square Q8_0 tensor read transposed: same bytes, values moved
    sq = _random_blocks("q8_0", 32, seed=501)  # 32 x 32
    a = _C._dequantize(_C._quantized_from_blob(sq, [32, 32], "q8_0"))
    assert _first_difference(_f32_bytes(a), _f32_bytes(a.t().contiguous())) is not None

    # (c) a 5 x 64 linear weight given as ne = [64, 5] un-reversed. Measured:
    # candle refuses it already at construction (`QTensor::new`: "last dim
    # divisible by block size [64, 5] 32"), so it cannot even reach a matmul.
    lin = _random_blocks("q8_0", 10, seed=502)
    try:
        wrong = _C._quantized_from_blob(lin, [64, 5], "q8_0")
        _C._quantized_linear(torch.ones(2, 64), wrong, None)
    except (RuntimeError, NotImplementedError) as exc:
        assert "block size" in str(exc) or "cannot be multiplied" in str(exc), str(exc)
    else:
        raise AssertionError("a weight with GGUF's ne order multiplied a 64-wide input")

    # (d) IQ4_NL is 18 bytes per 32 elements, like Q4_0
    iq = _gguf_bytes([], [("t", _type_id("IQ4_NL"), [32, 1], b"\0" * 18)])
    with g.GGUFFile(_write("smuggle.gguf", iq)) as f:
        raw = f.raw("t", refuse=False)
        # The same bytes read as Q4_0 (same 18-byte layout size) give numbers --
        # which is exactly why the reader refuses rather than mapping by size.
        _C._quantized_from_blob(raw, [1, 32], "q4_0")
        try:
            g.load_tensor(f, "t")
        except g.UnsupportedGGUF:
            pass
        else:
            raise AssertionError("IQ4_NL was loaded")
    print("    gguf: a flipped scale bit, a transposed read and a smuggled type are all visible")


# =============================================================================
# Real files, against the reference reader
# =============================================================================


def _canonical_kv(f, key):
    """The spelling gguf_ref.py `_kv_digest` hashes, built from our parse."""
    h = hashlib.sha256()
    vtype = f.metadata_types[key]
    value = f.metadata[key]
    h.update(struct.pack("<I", vtype))

    def one(t, v):
        if t == 8:
            raw = v.encode("utf-8", "surrogateescape")
            h.update(struct.pack("<Q", len(raw)))
            h.update(raw)
        else:
            h.update(struct.pack(_FMT[t], v))

    if vtype == 9:
        h.update(struct.pack("<IQ", value.element_type, len(value)))
        for v in value:
            one(value.element_type, v)
    else:
        one(vtype, value)
    return h.hexdigest()


def _real_checks(label):
    _shim()
    g = _gguf()
    path = _real_file(label)
    ref = _ref(["file", path])
    with g.GGUFFile(path) as f:
        assert (f.version, f.alignment, f.data_offset) == (
            ref["version"], ref["alignment"], ref["data_offset"]
        ), (f.version, f.alignment, f.data_offset, ref["version"], ref["alignment"], ref["data_offset"])
        assert sorted(f.metadata) == sorted(ref["kv"]), sorted(set(f.metadata) ^ set(ref["kv"]))
        bad_kv = [k for k in f.metadata if _canonical_kv(f, k) != ref["kv"][k]]
        assert not bad_kv, f"metadata values differ from gguf-py's: {bad_kv[:5]}"

        assert list(f.tensors) == [t["name"] for t in ref["tensors"]]
        seen = set()
        for t in ref["tensors"]:
            info = f.tensors[t["name"]]
            assert (info.type_name, list(info.shape), info.offset, info.nbytes) == (
                t["type"], t["shape"], t["offset"], t["nbytes"]
            ), (t["name"], info, t)
            seen.add(info.type_name)
            raw = f.raw(t["name"])
            assert hashlib.sha256(raw).hexdigest() == t["raw_sha256"], t["name"]
            assert t["f32_sha256"] is not None, (t["name"], t.get("f32_error"))

            # The blocks, as candle holds them.
            if info.kind == "block":
                q = g.load_tensor(f, t["name"], keep_blocks=True)
                assert hashlib.sha256(bytes(_C._quantized_blob(q))).hexdigest() == t["raw_sha256"], (
                    f"{t['name']}: candle does not hold the file's bytes"
                )
                del q

            # The dequantised values, row-chunked as the reference chunks them.
            cols = info.shape[-1]
            n_rows = info.n_elements // cols
            row_bytes = info.nbytes // n_rows
            h = hashlib.sha256()
            for start in range(0, n_rows, 4096):
                stop = min(n_rows, start + 4096)
                chunk = raw[start * row_bytes : stop * row_bytes]
                if info.kind == "block":
                    piece = _C._dequantize(_C._quantized_from_blob(chunk, [stop - start, cols], info.format))
                else:
                    # gguf-py's F16/BF16 "dequantisation" is a widening to
                    # float32, which is exact; F32 is the bytes themselves.
                    dtype = getattr(torch, g.GGML_TYPES[info.ggml_type][4])
                    piece = torch.frombuffer(chunk, dtype=dtype).reshape(stop - start, cols)
                    piece = piece.to(torch.float32)
                h.update(_f32_bytes(piece))
            assert h.hexdigest() == t["f32_sha256"], (
                f"{t['name']} ({info.type_name}): candle's dequantisation is not gguf-py's"
            )
        want_types = _REAL_FILES[label][1]
        assert seen == want_types, (label, seen, want_types)
    print(
        f"    gguf: {os.path.basename(path)}: {len(ref['tensors'])} tensors, "
        f"{len(ref['kv'])} metadata keys, types {sorted(seen)} -- blocks byte-exact, "
        "dequantisation bit-exact against gguf-py"
    )


def test_real_file_q8_0_matches_the_reference_reader():
    _real_checks("Q8_0")


def test_real_file_q4_k_m_matches_the_reference_reader():
    _real_checks("Q4_K_M")


# =============================================================================
# The from_pretrained door
# =============================================================================


def test_the_door_refuses_by_name_before_resolving_anything():
    """No network, no file: each refusal must come before the id is looked up."""
    _shim()
    import torchnative.transformers as tnt
    from torchnative.gguf import UnsupportedGGUF

    try:
        tnt.AutoModelForCausalLM.from_pretrained(
            "torchnative/no-such-repo", gguf_file="no-such.gguf", quantization_config=object()
        )
    except UnsupportedGGUF as exc:
        assert "quantization_config" in str(exc), str(exc)
    else:
        raise AssertionError("gguf_file + quantization_config was accepted")

    from transformers.utils.import_utils import is_gguf_available

    if is_gguf_available():
        _skip.skip("`gguf` is importable in the gate's interpreter, so its absence cannot be refused here")
        return
    try:
        tnt.AutoModelForCausalLM.from_pretrained("torchnative/no-such-repo", gguf_file="no-such.gguf")
    except ImportError as exc:
        assert "gguf" in str(exc), str(exc)
    else:
        raise AssertionError("a GGUF load without the gguf package was not refused")
    print("    gguf: quantization_config and a missing gguf package refuse before any lookup")


def test_a_tensor_rewriting_architecture_refuses_by_name():
    """Architectures whose GGUF TensorProcessor is not ported (bloom, qwen2moe) refuse by name."""
    _shim()
    g = _gguf()
    from torchnative.gguf.hf import state_dict_from_gguf

    for arch, proc_name in (("bloom", "BloomTensorProcessor"), ("qwen2moe", "Qwen2MoeTensorProcessor")):
        path = _write(f"{arch}.gguf", _gguf_bytes([("general.architecture", 8, arch)], []))
        with g.GGUFFile(path) as f:
            try:
                state_dict_from_gguf(f, None, None)
            except g.UnsupportedGGUF as exc:
                assert proc_name in str(exc) and repr(arch) in str(exc), (arch, str(exc))
            else:
                raise AssertionError(f"a {arch} GGUF was accepted without {proc_name}")
    print("    gguf: architectures whose tensors are rewritten upstream refuse by name")


_KEEP_BLOCKS_SCRIPT = r"""
import hashlib, json, os, sys
sys.path.append(os.environ["TN_GGUF_SITE"])
import torch
from torchnative.transformers import AutoModelForCausalLM
from torchnative.quant import QuantizedLinear, TorchnativeConfig
import torchnative.gguf as g

in_file = []  # the blocks left in the file, and whether they are read by the row
make = torch._C._quantized_mapped
def recorded(path, offset, shape, fmt, by_row):
    in_file.append((shape, by_row))
    return make(path, offset, shape, fmt, by_row)
torch._C._quantized_mapped = recorded

path = os.environ["TN_GGUF_FILE"]
mode = os.environ.get("TN_KEEP_MODE", "flag")
if mode == "flag":
    model = AutoModelForCausalLM.from_pretrained(
        os.path.dirname(path), gguf_file=os.path.basename(path), keep_blocks="file", dtype=torch.float32
    )
elif mode == "config":
    model = AutoModelForCausalLM.from_pretrained(
        os.path.dirname(path),
        gguf_file=os.path.basename(path),
        quantization_config=TorchnativeConfig("q8_0"),
        dtype=torch.float32,
    )
elif mode == "config_q4_0":
    model = AutoModelForCausalLM.from_pretrained(
        os.path.dirname(path),
        gguf_file=os.path.basename(path),
        quantization_config=TorchnativeConfig("q4_0"),
        dtype=torch.float32,
    )
else:
    raise ValueError(mode)

_C = torch._C
def f32(t):
    return bytes(_C._quantized_blob(_C._quantize(t.contiguous(), "f32")))

with g.GGUFFile(path) as gf:
    file_raw = {name: gf.raw(name) for name in gf.tensors}
    file_info = {name: gf.tensors[name] for name in gf.tensors}

q_layers = {}
dense_layers = {}
for name, mod in model.named_modules():
    if isinstance(mod, QuantizedLinear):
        blob = bytes(_C._quantized_blob(mod.qweight))
        deq = _C._dequantize(mod.qweight)
        q_layers[name] = {
            "format": mod.format,
            "qfmt": _C._quantized_format(mod.qweight),
            "shape": list(mod.qweight.shape),
            "raw_sha256": hashlib.sha256(blob).hexdigest(),
            "f32_sha256": hashlib.sha256(f32(deq)).hexdigest(),
        }
    elif isinstance(mod, torch.nn.Linear):
        dense_layers[name] = {
            "shape": list(mod.weight.shape),
            "dtype": str(mod.weight.dtype),
            "f32_sha256": hashlib.sha256(f32(mod.weight.to(torch.float32))).hexdigest(),
        }

ids = torch.tensor([[1, 2, 3, 4]])
with torch.no_grad():
    logits = model(input_ids=ids).logits

# `keep_blocks=True` copies the blocks when at most half of the memory available holds them.
where, first, size = {}, list(in_file), sum(i.nbytes for i in file_info.values() if i.kind == "block")
if mode == "flag" and size < 1 << 26:
    for name, free in (("little", size), ("plenty", 2 * size), ("unknown", None)):
        in_file.clear()
        torch._C._memory_available = lambda: free
        again = AutoModelForCausalLM.from_pretrained(os.path.dirname(path), gguf_file=os.path.basename(path), keep_blocks=True, dtype=torch.float32)
        with torch.no_grad():
            where[name] = [sum(not by_row for _, by_row in in_file), torch.equal(again(input_ids=ids).logits, logits)]
in_file = first

table, head = model.get_input_embeddings(), model.get_output_embeddings()
print(json.dumps({
    "in_file": in_file,
    "where": where,
    "table": type(table).__name__,
    "one_table": getattr(table, "qweight", table._parameters.get("weight")) is getattr(head, "qweight", head._parameters.get("weight")),
    "class": type(model).__module__ + "." + type(model).__name__,
    "dequantised": model.torchnative_gguf.dequantised,
    "kept_blocks": getattr(model.torchnative_gguf, "kept_blocks", []),
    "loaded": model.torchnative_gguf.loaded,
    "q_layers": q_layers,
    "dense_layers": dense_layers,
    "logits_shape": list(logits.shape),
    "logits_finite": bool(torch.isfinite(logits).all()),
}))
"""


def _run_door_script(script, path, extra_env=None):
    _shim()
    if not os.path.isfile(_GGUF_PY):
        raise _skip.Skip(f"no reference interpreter at {_GGUF_PY}")
    sites = glob.glob(os.path.join(os.path.dirname(os.path.dirname(_GGUF_PY)), "lib", "python3*", "site-packages"))
    if not sites:
        raise _skip.Skip(f"no site-packages beside {_GGUF_PY}")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([_VENDOR_DIR] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    env["TN_GGUF_SITE"] = sites[0]
    env["TN_GGUF_FILE"] = path
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_HOME"] = os.path.join(_CACHES, "hf-home")
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=3600
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_from_pretrained_gguf_keeps_blocks_in_quantized_linear_per_layer():
    """S2.5: `keep_blocks=True` and `quantization_config=TorchnativeConfig(...)` keep per-layer GGUF blocks.

    On `tiny-qwen3.gguf`, the six block-quantised attention/MLP linear layers
    (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`) carry six
    different GGUF block formats (`Q8_0`, `Q4_0`, `Q5_1`, `Q4_K`, `Q4_1`, `Q5_0`),
    `token_embd.weight` is `Q8_0` (tied to `lm_head` because `output.weight` is
    absent), and `down_proj` is stored as dense `BF16`:

    * `keep_blocks=True` alone keeps every block-quantised linear weight the
      file stores, including `lm_head` backed by `token_embd.weight`'s `Q8_0`
      blocks (issue #186).
    * `quantization_config=TorchnativeConfig("q8_0")` applies its default
      `modules_to_not_convert` skip to the tied `lm_head` (leaving it dense)
      while keeping the six attention/MLP layers' own per-layer GGUF blocks.
    * In both modes `down_proj` (stored as `BF16`) stays a dense `nn.Linear`.
    """
    _shim()
    os.makedirs(_TMP, exist_ok=True)
    path = os.path.join(_TMP, "tiny-qwen3-keep.gguf")
    _ref(["tiny", path])
    ref = _ref(["file", path])
    by_gguf = {t["name"]: t for t in ref["tensors"]}

    base_q = {
        "model.layers.0.self_attn.q_proj": ("blk.0.attn_q.weight", "q8_0"),
        "model.layers.0.self_attn.k_proj": ("blk.0.attn_k.weight", "q4_0"),
        "model.layers.0.self_attn.v_proj": ("blk.0.attn_v.weight", "q5_1"),
        "model.layers.0.self_attn.o_proj": ("blk.0.attn_output.weight", "q4_k"),
        "model.layers.0.mlp.gate_proj": ("blk.0.ffn_gate.weight", "q4_1"),
        "model.layers.0.mlp.up_proj": ("blk.0.ffn_up.weight", "q5_0"),
    }
    for mode in ("flag", "config"):
        out = _run_door_script(_KEEP_BLOCKS_SCRIPT, path, {"TN_KEEP_MODE": mode})
        assert out["dequantised"] is False, (mode, out)
        assert out["logits_shape"][:2] == [1, 4] and out["logits_finite"], (mode, out)
        want_q = dict(base_q)
        # The tied table is there once: as the file's blocks, or dense when `lm_head` is skipped (#584).
        assert out["one_table"] and out["table"] == {"flag": "QuantizedEmbedding", "config": "Embedding"}[mode], (mode, out["table"])
        if mode == "flag":
            assert len(out["in_file"]) == len(out["q_layers"]), "each weight stays in the file, the table with the output layer's"
            many = len(out["in_file"])
            assert out["where"] == {"little": [many, True], "plenty": [0, True], "unknown": [0, True]}, out["where"]
        assert not any(by_row for _, by_row in out["in_file"]), "the output layer multiplies by this table"
        if mode == "flag":
            want_q["lm_head"] = ("token_embd.weight", "q8_0")
        assert set(out["q_layers"]) == set(want_q), (mode, sorted(out["q_layers"]), sorted(want_q))
        for hf_mod, (gguf_name, want_fmt) in want_q.items():
            got = out["q_layers"][hf_mod]
            ref_t = by_gguf[gguf_name]
            assert got["format"] == want_fmt and got["qfmt"] == want_fmt, (mode, hf_mod, got)
            assert got["raw_sha256"] == ref_t["raw_sha256"], (
                f"{mode} {hf_mod}: QuantizedLinear bytes differ from {gguf_name} in the file"
            )
            assert got["f32_sha256"] == ref_t["f32_sha256"], (mode, hf_mod)
        if mode == "config":
            assert "lm_head" in out["dense_layers"], (mode, out["dense_layers"])
            assert out["dense_layers"]["lm_head"]["f32_sha256"] == by_gguf["token_embd.weight"]["f32_sha256"]
        # down_proj is BF16 in tiny-qwen3.gguf, so it stays a dense nn.Linear
        assert "model.layers.0.mlp.down_proj" in out["dense_layers"], (mode, out["dense_layers"])
        down = out["dense_layers"]["model.layers.0.mlp.down_proj"]
        assert down["f32_sha256"] == by_gguf["blk.0.ffn_down.weight"]["f32_sha256"], (mode, down)
    print(
        "    gguf: keep_blocks=True keeps all 6 per-layer GGUF block formats + tied Q8_0 lm_head "
        "byte for byte; TorchnativeConfig skips tied lm_head and leaves BF16 down_proj dense"
    )


def test_a_half_precision_layer_beside_blocks_is_read_from_the_file():
    """S2.5, issue #613: Gemma 4's `per_layer_model_proj` is F16 in a file of blocks."""
    _shim()
    os.makedirs(_TMP, exist_ok=True)
    path = os.path.join(_TMP, "tiny-qwen3-half.gguf")
    _ref(["tiny", path, "F16"])
    ref = {t["name"]: t for t in _ref(["file", path])["tensors"]}["blk.0.ffn_down.weight"]
    for mode in ("flag", "config"):
        out = _run_door_script(_KEEP_BLOCKS_SCRIPT, path, {"TN_KEEP_MODE": mode})
        down = out["q_layers"]["model.layers.0.mlp.down_proj"]
        assert down["format"] == down["qfmt"] == "f16", (mode, down)
        assert down["raw_sha256"] == ref["raw_sha256"] and down["f32_sha256"] == ref["f32_sha256"], (mode, down)
        assert [down["shape"], False] in out["in_file"], (mode, out["in_file"])
        assert out["logits_finite"], mode


def test_what_upstream_leaves_out_of_a_gemma4_file_is_read():
    """Three values of the file that transformers 5.23 drops, each of which made E4B answer nonsense."""
    out = _run_door_script(r"""
import json, os, sys
sys.path.append(os.environ["TN_GGUF_SITE"])
import types
import torch
import torchnative.gguf.hf as door

config = types.SimpleNamespace(num_kv_shared_layers=0, final_logit_softcapping=None, hidden_size_per_layer_input=256)
file = {"general.architecture": "gemma4", "gemma4.attention.shared_kv_layers": 18, "gemma4.final_logit_softcapping": 30.0}
door._complete_config(config, file, given={"final_logit_softcapping"})
first = dict(vars(config))
door._complete_config(config, file)
other = types.SimpleNamespace()
door._complete_config(other, {"general.architecture": "qwen3", "qwen3.final_logit_softcapping": 1.0})

from transformers import Qwen3Config, Qwen3ForCausalLM
class Scaled(Qwen3ForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        self.register_buffer("scalar", torch.ones(1))
upstream = door.get_gguf_hf_weights_map
door.get_gguf_hf_weights_map = lambda *a, **k: {**upstream(*a, **k), "blk.0.layer_output_scale": "scalar"}
value = torch.tensor([0.25])
door.load_tensor = lambda f, name, **k: value
info = types.SimpleNamespace(kind="dense", shape=(1,), ggml_type=0, format=None)
f = types.SimpleNamespace(metadata={"general.architecture": "qwen3"}, version=3, path="x",
                          tensors={"blk.0.layer_output_scale.weight": info, "nobody.weight": info})
small = Qwen3Config(vocab_size=8, hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1, head_dim=8)
state, report = door.state_dict_from_gguf(f, Scaled, small)
print(json.dumps({"first": first, "then": vars(config), "other": vars(other), "state": {k: v.tolist() for k, v in state.items()}, "unmapped": report.unmapped}))
""", "-")
    assert out["first"] == {"num_kv_shared_layers": 18, "final_logit_softcapping": None, "hidden_size_per_layer_input": 256}, out
    assert out["then"]["final_logit_softcapping"] == 30.0 and out["other"] == {}, out
    assert out["state"] == {"scalar": [0.25]} and out["unmapped"] == ["nobody.weight"], out


def test_an_untied_block_lm_head_is_kept_by_the_flag_and_loaded_dense_when_skipped():
    """A block-quantised `output.weight` never reaches `nn.Parameter` as a block carrier (issue #175).

    Qwen3-0.6B-Q4_0.gguf stores its own Q4_0 `output.weight` (untied, unlike the
    Q8_0 file), and `keep_blocks=True` died in `set_param_for_module` with
    `'_GGUFBlockCarrier' object has no attribute 'detach'`: the loader kept the
    block for `lm_head`, and the quantiser's default `modules_to_not_convert`
    then left `lm_head` a dense `nn.Linear`. Two answers, one per entrance:

    * `keep_blocks=True` with no config keeps every block the file stores, so
      `lm_head` is a `QuantizedLinear` holding `output.weight`'s bytes -- the
      layer llama.cpp runs from the same file.
    * `quantization_config=TorchnativeConfig("q4_0")` keeps its documented
      default skip, and the skipped `lm_head` loads dense, its float32 equal bit
      for bit to the file tensor dequantised by gguf-py.

    What this cannot find: whether generation from either model matches
    llama.cpp; that is the bench's `gguf_blocks` mode, not this test.
    """
    path = _real_file("Q4_0")
    ref = _ref(["file", path])
    by_gguf = {t["name"]: t for t in ref["tensors"]}
    assert "output.weight" in by_gguf and by_gguf["output.weight"]["type"] == "Q4_0", sorted(by_gguf)[:5]

    flag = _run_door_script(_KEEP_BLOCKS_SCRIPT, path, {"TN_KEEP_MODE": "flag"})
    assert flag["logits_finite"], flag["logits_shape"]
    head = flag["q_layers"].get("lm_head")
    assert head is not None, ("lm_head was not kept as blocks", sorted(flag["dense_layers"]))
    assert head["format"] == "q4_0" and head["raw_sha256"] == by_gguf["output.weight"]["raw_sha256"], head
    # Nothing multiplies by the token table of this file, so it is read from there a row at a time.
    assert flag["table"] == "QuantizedEmbedding" and sum(by_row for _, by_row in flag["in_file"]) == 1, (flag["table"], flag["in_file"])

    cfg = _run_door_script(_KEEP_BLOCKS_SCRIPT, path, {"TN_KEEP_MODE": "config_q4_0"})
    assert cfg["logits_finite"], cfg["logits_shape"]
    assert "lm_head" not in cfg["q_layers"], cfg["q_layers"].get("lm_head")
    dense = cfg["dense_layers"]["lm_head"]
    assert dense["f32_sha256"] == by_gguf["output.weight"]["f32_sha256"], dense
    assert len(cfg["q_layers"]) == len(flag["q_layers"]) - 1, (len(cfg["q_layers"]), len(flag["q_layers"]))
    print(
        "    gguf: Qwen3-0.6B-Q4_0's untied Q4_0 lm_head is kept byte for byte by keep_blocks=True "
        f"({len(flag['q_layers'])} QuantizedLinear) and loads dense, bit for bit, when TorchnativeConfig skips it"
    )


def test_llama_gguf_permutes_qk_rows_for_dense_and_kept_blocks():
    """S2.5: `LlamaTensorProcessor` (`general.architecture == 'llama'`) reverses llama.cpp's q/k row permutation.

    Verified both on the dense `from_pretrained` path (every parameter's
    float32 bytes match llama.cpp's `dequantize` + `reverse_permute_weights`
    bit for bit) and on the `keep_blocks=True` path (where `attn_q` and `attn_k`
    block rows are permuted directly as byte slices without decoding or
    re-encoding, so `_dequantize(qweight)` matches the permuted float32 reference
    bit for bit).
    """
    _shim()
    os.makedirs(_TMP, exist_ok=True)
    path = os.path.join(_TMP, "tiny-llama.gguf")
    llama_ref = _ref(["tiny_llama", path])
    want_permuted = llama_ref["permuted_f32_sha256"]
    raw_ref = _ref(["file", path])
    unpermuted = {t["name"]: t["f32_sha256"] for t in raw_ref["tensors"]}
    # Confirm the fixture's q and k actually change under the permutation.
    assert want_permuted["blk.0.attn_q.weight"] != unpermuted["blk.0.attn_q.weight"]
    assert want_permuted["blk.0.attn_k.weight"] != unpermuted["blk.0.attn_k.weight"]

    # 1. Dense load through from_pretrained
    dense_out = _run_door_script(_DOOR_SCRIPT, path)
    assert dense_out["class"].startswith("transformers.models.llama."), dense_out["class"]
    assert dense_out["logits_shape"][:2] == [1, 4] and dense_out["logits_finite"], dense_out
    bad = [n for n, d in dense_out["digests"].items() if d != want_permuted[n]]
    assert not bad, f"dense llama GGUF weights differ from reference after q/k permutation: {bad}"

    # 2. Block-keeping load through from_pretrained(..., keep_blocks=True)
    kept_out = _run_door_script(_KEEP_BLOCKS_SCRIPT, path, {"TN_KEEP_MODE": "flag"})
    assert kept_out["dequantised"] is False, kept_out
    assert kept_out["logits_shape"][:2] == [1, 4] and kept_out["logits_finite"], kept_out
    want_q = {
        "model.layers.0.self_attn.q_proj": ("blk.0.attn_q.weight", "q8_0"),
        "model.layers.0.self_attn.k_proj": ("blk.0.attn_k.weight", "q4_0"),
        "model.layers.0.self_attn.v_proj": ("blk.0.attn_v.weight", "q8_0"),
        "model.layers.0.self_attn.o_proj": ("blk.0.attn_output.weight", "q4_0"),
        "model.layers.0.mlp.gate_proj": ("blk.0.ffn_gate.weight", "q4_0"),
        "model.layers.0.mlp.up_proj": ("blk.0.ffn_up.weight", "q8_0"),
        "model.layers.0.mlp.down_proj": ("blk.0.ffn_down.weight", "q4_0"),
        "lm_head": ("token_embd.weight", "q8_0"),
    }
    assert set(kept_out["q_layers"]) == set(want_q), (sorted(kept_out["q_layers"]), sorted(want_q))
    for hf_mod, (gguf_name, want_fmt) in want_q.items():
        got = kept_out["q_layers"][hf_mod]
        assert got["format"] == want_fmt, (hf_mod, got)
        assert got["f32_sha256"] == want_permuted[gguf_name], (
            f"{hf_mod} ({gguf_name}): kept-block dequantisation does not match permuted reference"
        )
    print(
        "    gguf: tiny-llama: dense and keep_blocks=True loads match llama.cpp's q/k row "
        "permutation bit for bit and forward to finite logits"
    )


_DOOR_SCRIPT = r"""
import hashlib, json, os, sys
sys.path.append(os.environ["TN_GGUF_SITE"])  # after site-packages: only `gguf` resolves from it
import torch
assert hasattr(torch._C, "_aten_implemented"), "not the shim"
from transformers.utils.import_utils import is_gguf_available
assert is_gguf_available(), "gguf did not become importable"
from torchnative.transformers import AutoModelForCausalLM

path = os.environ["TN_GGUF_FILE"]
model = AutoModelForCausalLM.from_pretrained(
    os.path.dirname(path), gguf_file=os.path.basename(path), dtype=torch.float32
)
_C = torch._C
def f32(t):
    return bytes(_C._quantized_blob(_C._quantize(t.contiguous(), "f32")))
sd = model.state_dict()
digests = {}
for hf_name, (gguf_name, kind) in model.torchnative_gguf.loaded.items():
    t = sd[hf_name]
    assert t.dtype == torch.float32, (hf_name, t.dtype)
    h = hashlib.sha256()
    rows = t.reshape(-1, t.shape[-1])
    for s in range(0, rows.shape[0], 4096):
        h.update(f32(rows[s : s + 4096]))
    digests[gguf_name] = h.hexdigest()
ids = torch.tensor([[1, 2, 3, 4]])
with torch.no_grad():
    logits = model(input_ids=ids).logits
print(json.dumps({
    "class": type(model).__module__ + "." + type(model).__name__,
    "digests": digests,
    "unmapped": model.torchnative_gguf.unmapped,
    "tied": model.lm_head.weight is model.model.embed_tokens.weight,
    "logits_shape": list(logits.shape),
    "logits_finite": bool(torch.isfinite(logits).all()),
}))
"""


def _door(path):
    """Load `path` through the door in a subprocess; return (its JSON, gguf-py's digests).

    The subprocess gets the gguf venv's site-packages **appended** to
    `sys.path`, so spike-venv's numpy and transformers win and only `gguf`
    resolves from there (docs/graph/GGUF.md §3).
    """
    _shim()
    ref = _ref(["file", path])
    if not os.path.isfile(_GGUF_PY):
        raise _skip.Skip(f"no reference interpreter at {_GGUF_PY}")
    sites = glob.glob(os.path.join(os.path.dirname(os.path.dirname(_GGUF_PY)), "lib", "python3*", "site-packages"))
    if not sites:
        raise _skip.Skip(f"no site-packages beside {_GGUF_PY}")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([_VENDOR_DIR] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    env["TN_GGUF_SITE"] = sites[0]
    env["TN_GGUF_FILE"] = path
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_HOME"] = os.path.join(_CACHES, "hf-home")
    proc = subprocess.run(
        [sys.executable, "-c", _DOOR_SCRIPT], capture_output=True, text=True, env=env, timeout=3600
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    return out, ref


def _door_checks(out, ref):
    assert out["class"].startswith("transformers.models.qwen3."), out["class"]
    want = {t["name"]: t["f32_sha256"] for t in ref["tensors"]}
    assert out["unmapped"] == [], out["unmapped"]
    assert set(out["digests"]) == set(want), sorted(set(want) ^ set(out["digests"]))
    bad = [n for n, d in out["digests"].items() if d != want[n]]
    assert not bad, f"{len(bad)} parameters differ from gguf-py's dequantisation, e.g. {bad[:5]}"
    assert out["tied"], "lm_head is not tied to the embedding, but the file has no output.weight"
    assert out["logits_shape"][:2] == [1, 4] and out["logits_finite"], out
    return (
        f"from_pretrained(gguf_file=) built {out['class']}; "
        f"{len(out['digests'])} of {len(want)} tensors agree with gguf-py bit for bit "
        f"({', '.join(sorted({t['type'] for t in ref['tensors']}))}); forward reaches finite logits"
    )


def test_from_pretrained_gguf_on_a_tiny_qwen3_written_by_gguf_py():
    """The door end to end, on a file llama.cpp's own writer produced.

    One layer, nine tensor types, a few hundred kilobytes -- so the door is
    exercised on every gate run without a real checkpoint, and on types the two
    Qwen files do not carry (F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1). Graded like the
    real-file test below: **agrees** on weights, **reaches** on the forward.
    """
    _shim()
    os.makedirs(_TMP, exist_ok=True)
    path = os.path.join(_TMP, "tiny-qwen3.gguf")
    _ref(["tiny", path])
    out, ref = _door(path)
    print("    gguf: tiny: " + _door_checks(out, ref))


def test_from_pretrained_gguf_loads_qwen3_with_the_reference_weights():
    """Issue #17 criterion 1, on Qwen's own Qwen3-0.6B Q8_0 file.

    The real `transformers` Qwen3 class, loaded through
    `torchnative.transformers.AutoModelForCausalLM.from_pretrained(dir,
    gguf_file=...)`; every loaded parameter's float32 bytes are hashed and
    compared with gguf-py's dequantisation of the tensor it came from
    (**agrees**). The forward is only checked to run and stay finite -- logits
    are not compared with upstream here, so no agreement is claimed for them
    (**reaches**). Loads ~2.4 GB of float32.
    """
    out, ref = _door(_real_file("Q8_0"))
    print("    gguf: Qwen3-0.6B-Q8_0: " + _door_checks(out, ref))


def _main():
    items = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    try:
        failures = _skip.run_tests(items, suite=_SUITE)
    finally:
        if os.path.isdir(_TMP):
            shutil.rmtree(_TMP)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
