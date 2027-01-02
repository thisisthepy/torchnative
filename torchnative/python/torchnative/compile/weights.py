"""The weights file: every weight and buffer of a plan, in one file a program maps read-only (issue #710, step 2).

Internal, and not a public API: a part of a build. The format is an agent proposal (S1.21). The standard
library does the work of the format (`Entry`, `write_entries`, `read`, `verify`); torch is imported only by
`write_weights`, which takes a loaded model.

The file, little endian
    Header, 72 bytes: the magic `TNWGHT\\r\\n`, the format number (u32), the number of the oldest reader that
    understands the file (u32; a reader refuses a file whose number is above its own, and accepts a newer
    format otherwise), the length of the table (u64), the SHA-256 of the table (32 bytes), the offset
    of the data (u64, a multiple of 16,384: the page of Apple's processors) and the length of the data (u64).
    The table follows at byte 72: the number of tensors (u32), then for each tensor its name (u32 length,
    UTF-8), the encoding, the dtype the graph sees, the layout and the pack class (one byte each), the rank
    (u8), the dimensions (u64 each), the offset from the start of the data and the length (u64 each) and the
    SHA-256 of its bytes. The data follows after zeros up to the next page: each tensor starts at a multiple
    of 64 bytes, and the file ends with the last tensor.

Encodings
    float32, float16, bfloat16, int64 and bool hold the bytes of the tensor as torch has them. q8_0 and q4_0 hold
    the blocks of a matrix (34 and 18 bytes for 32 values, GGML's own). The layout says in which order:
    `plain` is the order of `torch._C._quantized_blob`, which every kernel can read; `packed` is the order of
    `torch._C._quantized_packed`, four rows interleaved, which holds only for one class of processor, named
    by the pack class (`arm-smmla`: blocks of 8 bytes, `arm-sdot`: blocks of 4). A plain order is always
    possible, a packed one is asked for.
    Seen and stored may differ in one way: bfloat16 stored, float32 seen. The writer does that when widening
    the stored numbers gives the same bits as the float32 tensor, checked at write time, for
    every number; otherwise the tensor is stored as float32.

Identical bytes are stored once: a tensor tied to another, or equal to it, shares its place, and the table
names both.
"""

import collections
import hashlib
import os
import pathlib
import struct
import sys

FORMAT = 1
#: The oldest reader that understands a file of this format.
MIN_READER = 1
MAGIC = b"TNWGHT\r\n"
HEADER = 72
ALIGN = 64
PAGE = 16384

#: The same numbers as `plan.DTYPES` (a test holds them equal): the dtype a graph sees.
DTYPES = {"float16": 1, "bfloat16": 2, "float32": 3, "float64": 4, "int8": 5, "int16": 6, "int32": 7,
          "int64": 8, "uint8": 9, "bool": 10}
_DTYPE_NAMES = {v: k for k, v in DTYPES.items()}
#: What a tensor may be stored as, and the size of an element (of a block for q8_0 and q4_0).
ENCODINGS = {"float32": (1, 4), "float16": (2, 2), "bfloat16": (3, 2), "int64": (4, 8), "bool": (5, 1),
             "q8_0": (6, 34), "q4_0": (7, 18)}
_ENCODING_NAMES = {v[0]: k for k, v in ENCODINGS.items()}
_BLOCK = 32
_QUANTISED = ("q8_0", "q4_0")
LAYOUTS = {"plain": 0, "packed": 1}
_LAYOUT_NAMES = {v: k for k, v in LAYOUTS.items()}
#: For which class of processor a packed order holds. None: plain.
PACKS = {"arm-smmla": 1, "arm-sdot": 2}
_PACK_NAMES = {v: k for k, v in PACKS.items()}
_MOST_RANK = 16
_MOST_NAME = 4096
#: What `torch._C._quantized_rows_kernel()` says, as a pack class.
_KERNEL_PACK = {"smmla": "arm-smmla", "sdot": "arm-sdot"}


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------

class WeightsRefused(Exception):
    """A tensor or file that cannot be a part of a weights file; the class says why."""


class WeightMissing(WeightsRefused):
    """A name of the plan that the model does not have."""


class ShapeDiffers(WeightsRefused):
    """The tensor's shape is not the plan's."""


class DtypeDiffers(WeightsRefused):
    """The tensor's dtype is not the one the plan's graph sees."""


class DtypeNotInWeights(WeightsRefused):
    """A dtype that the file has no encoding for."""


class NotQuantised(WeightsRefused):
    """The plan wants blocks and the model has a dense tensor, or the other way round."""


class FormatNotInWeights(WeightsRefused):
    """A quantisation other than q8_0 and q4_0."""


# ---------------------------------------------------------------------------
# The format, in the standard library
# ---------------------------------------------------------------------------

class Entry:
    """One tensor to write: `data` is its bytes, or a function that gives them (called twice, so that the
    file is written without holding every tensor at once)."""

    def __init__(self, name, encoding, seen, shape, data, layout="plain", pack=None):
        self.name, self.encoding, self.seen = name, encoding, seen
        self.shape, self.data, self.layout, self.pack = tuple(shape), data, layout, pack

    def bytes(self):
        return bytes(self.data() if callable(self.data) else self.data)


def _length_of(encoding, shape):
    """The bytes that `shape` takes in `encoding`; refuses a shape that does not fit the encoding."""
    elements = 1
    for d in shape:
        elements *= d
    code, size = ENCODINGS[encoding]
    if encoding in _QUANTISED:
        if len(shape) != 2:
            raise WeightsRefused(f"{encoding} holds a matrix, not rank {len(shape)}")
        if shape[1] % _BLOCK:
            raise WeightsRefused(f"{encoding} holds blocks of {_BLOCK} values, a row has {shape[1]}")
        return elements // _BLOCK * size
    return elements * size


def _check(e):
    where = f"{e.name!r}"
    if not isinstance(e.name, str) or not e.name or len(e.name.encode()) > _MOST_NAME:
        raise WeightsRefused(f"{where}: a name is 1 to {_MOST_NAME} bytes of UTF-8")
    if e.encoding not in ENCODINGS:
        raise DtypeNotInWeights(f"{where}: {e.encoding} has no encoding in the file; they are {', '.join(ENCODINGS)}")
    if e.seen not in DTYPES:
        raise DtypeNotInWeights(f"{where}: the graph sees {e.seen}, which the file does not know")
    if e.encoding in _QUANTISED:
        if e.seen != "float32":
            raise WeightsRefused(f"{where}: blocks are seen as float32, not {e.seen}")
    elif e.seen != e.encoding and not (e.encoding == "bfloat16" and e.seen == "float32"):
        raise WeightsRefused(f"{where}: stored as {e.encoding}, seen as {e.seen}: only bfloat16 widens to float32")
    if e.layout not in LAYOUTS:
        raise WeightsRefused(f"{where}: layout {e.layout!r} is not one of {', '.join(LAYOUTS)}")
    if e.layout == "packed":
        if e.encoding not in _QUANTISED:
            raise WeightsRefused(f"{where}: only blocks are packed, not {e.encoding}")
        if e.pack not in PACKS:
            raise WeightsRefused(f"{where}: a packed order names its pack class ({', '.join(PACKS)}), not {e.pack!r}")
        if e.shape[0] % 4:
            raise WeightsRefused(f"{where}: four rows are packed together, not {e.shape[0]}")
    elif e.pack is not None:
        raise WeightsRefused(f"{where}: a plain order has no pack class, not {e.pack!r}")
    if len(e.shape) > _MOST_RANK or any(not isinstance(d, int) or d < 0 for d in e.shape):
        raise WeightsRefused(f"{where}: shape {e.shape} is not up to rank {_MOST_RANK} of whole numbers")
    try:
        return _length_of(e.encoding, e.shape)
    except WeightsRefused as err:
        raise WeightsRefused(f"{where}: {err}") from None


def _align(n, to):
    return -(-n // to) * to


def _table_bytes(entries):
    """(table bytes, data length) for `entries`: (entry, length, sha256, offset) in the order to write."""
    out = [struct.pack("<I", len(entries))]
    for e, length, sha, offset in entries:
        name = e.name.encode()
        out.append(struct.pack("<I", len(name)) + name)
        out.append(bytes([ENCODINGS[e.encoding][0], DTYPES[e.seen], LAYOUTS[e.layout],
                          PACKS.get(e.pack, 0), len(e.shape)]))
        out.append(b"".join(struct.pack("<Q", d) for d in e.shape))
        out.append(struct.pack("<QQ", offset, length) + sha)
    return b"".join(out)


def write_entries(path, entries, *, progress=None):
    """Writes `entries` (`Entry` objects) to `path` through `path + ".part"`, renamed at the end. Raises
    `WeightsRefused` and leaves neither the part file nor a changed `path`. Returns `{"stored_once": n}`: the
    number of tensors that share the bytes of an earlier one."""
    if sys.byteorder != "little":
        raise WeightsRefused("the file is little endian and this machine is not")
    path = pathlib.Path(path)
    part = path.with_name(path.name + ".part")
    try:
        seen_names, where, placed, end, shared = set(), {}, [], 0, 0
        for e in entries:
            length = _check(e)
            if e.name in seen_names:
                raise WeightsRefused(f"{e.name!r}: twice in the file")
            seen_names.add(e.name)
            data = e.bytes()
            if len(data) != length:
                raise WeightsRefused(f"{e.name!r}: {e.encoding} of shape {e.shape} is {length} bytes by its length, and the data are {len(data)}")
            sha = hashlib.sha256(data).digest()
            key = (e.encoding, e.layout, e.pack, sha, length)
            if key in where:
                offset = where[key]
                shared += 1
            else:
                offset = end = _align(end, ALIGN)
                where[key] = offset
                end += length
            placed.append((e, length, sha, offset))
            if progress:
                progress(e.name)
        table = _table_bytes(placed)
        data_offset = _align(HEADER + len(table), PAGE)
        head = (MAGIC + struct.pack("<IIQ", FORMAT, MIN_READER, len(table)) + hashlib.sha256(table).digest()
                + struct.pack("<QQ", data_offset, end))
        with open(part, "wb") as f:
            f.write(head + table + b"\x00" * (data_offset - HEADER - len(table)))
            written = set()
            for e, length, sha, offset in placed:
                if offset in written and length:
                    continue
                written.add(offset)
                f.seek(data_offset + offset)
                data = e.bytes()
                if hashlib.sha256(data).digest() != sha:
                    raise WeightsRefused(f"{e.name!r}: the bytes changed while the file was written")
                f.write(data)
            f.truncate(data_offset + end)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return {"stored_once": shared}


class Tensor:
    """One line of the table, as `read` gives it."""

    __slots__ = ("name", "encoding", "seen", "layout", "pack", "shape", "offset", "length", "sha256", "_data_offset")

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)

    def data_bytes(self, blob):
        start = self._data_offset + self.offset
        return bytes(blob[start:start + self.length])

    def __repr__(self):
        return f"Tensor({self.name!r}, {self.encoding}, seen {self.seen}, {self.layout}, shape {self.shape})"


class Table:
    def __init__(self, entries, data_offset, data_len, min_reader, format_):
        self.entries, self.data_offset, self.data_len = entries, data_offset, data_len
        self.min_reader, self.format = min_reader, format_


def read(blob):
    """The table of a weights file, checked as the Rust reader checks it (not the hashes of the data; that is
    `verify`). Raises `WeightsRefused`."""
    def refuse(msg):
        raise WeightsRefused(msg)

    if len(blob) < HEADER or blob[:8] != MAGIC:
        refuse("not a weights file: the magic is not there" if len(blob) >= 8 else "not a weights file: too short")
    format_, minimum, table_len = struct.unpack_from("<IIQ", blob, 8)
    if minimum > FORMAT:
        refuse(f"the file needs a reader of number {minimum}; this one is {FORMAT}")
    sha = blob[24:56]
    data_offset, data_len = struct.unpack_from("<QQ", blob, 56)
    if table_len > len(blob) - HEADER:
        refuse("the table reaches past the end of the file")
    table = bytes(blob[HEADER:HEADER + table_len])
    if hashlib.sha256(table).digest() != sha:
        refuse("the table does not match its hash")
    if data_offset != _align(HEADER + table_len, PAGE) or data_offset + data_len != len(blob):
        refuse("the data are not where the header says")
    pos = 0

    def take(n):
        nonlocal pos
        if n > len(table) - pos:
            refuse("the table ends inside a tensor")
        pos += n
        return table[pos - n:pos]

    count = struct.unpack("<I", take(4))[0]
    entries, names = [], set()
    for _ in range(count):
        name_len = struct.unpack("<I", take(4))[0]
        name = bytes(take(name_len)).decode("utf-8", "strict")
        code, seen, layout, pack, rank = take(5)
        if code not in _ENCODING_NAMES or seen not in _DTYPE_NAMES or layout not in _LAYOUT_NAMES \
                or (pack and pack not in _PACK_NAMES):
            refuse(f"{name!r}: an encoding, dtype, layout or pack class that this reader does not know")
        shape = struct.unpack(f"<{rank}Q", take(8 * rank)) if rank else ()
        offset, length = struct.unpack("<QQ", take(16))
        e = Tensor(name=name, encoding=_ENCODING_NAMES[code], seen=_DTYPE_NAMES[seen], layout=_LAYOUT_NAMES[layout],
                   pack=_PACK_NAMES.get(pack), shape=shape, offset=offset, length=length, sha256=bytes(take(32)),
                   _data_offset=data_offset)
        _check(Entry(name, e.encoding, e.seen, shape, b"", e.layout, e.pack))
        if name in names:
            refuse(f"{name!r}: twice in the table")
        names.add(name)
        if length != _length_of(e.encoding, shape):
            refuse(f"{name!r}: the length is not that of its shape")
        if offset % ALIGN or offset + length > data_len:
            refuse(f"{name!r}: its data are misaligned or past the end")
        entries.append(e)
    if pos != len(table):
        refuse("there are bytes after the last tensor in the table")
    last = None
    for e in sorted((e for e in entries if e.length), key=lambda e: (e.offset, e.length)):
        if last is not None and e.offset < last.offset + last.length:
            same = (e.offset, e.length) == (last.offset, last.length) and \
                (e.encoding, e.layout, e.pack, e.sha256) == (last.encoding, last.layout, last.pack, last.sha256)
            if not same:
                refuse(f"{last.name!r} and {e.name!r} overlap")
        if last is None or e.offset + e.length > last.offset + last.length:
            last = e
    return Table(entries, data_offset, data_len, minimum, format_)


def verify(blob):
    """Hashes the data of every tensor against the table; raises `WeightsRefused` naming the first that differs."""
    for e in read(blob).entries:
        if hashlib.sha256(e.data_bytes(blob)).digest() != e.sha256:
            raise WeightsRefused(f"{e.name!r}: the data do not match their hash")


# ---------------------------------------------------------------------------
# What a plan needs, and the writer from a loaded model
# ---------------------------------------------------------------------------

class Need(collections.namedtuple("Need", "name shape dtype quantised")):
    """A weight or buffer of a plan: its name, its shape (None: not checked), the dtype its graph sees and
    whether it is a quantised weight (`module.qweight`, blocks) or a dense tensor."""

    __slots__ = ()


def _constant(shape, name):
    dims = []
    for c, a, b in shape:
        if a or b:
            raise WeightsRefused(f"{name!r}: a weight's shape does not depend on the length or the room of the cache")
        dims.append(c)
    return tuple(dims)


def requirements(graphs):
    """The `Need`s of the weights and buffers of the graphs that `plan.describe` gives: the inputs of kind
    weight and buffer by state-dict name, and the constants (dense, or quantised when they are a `qweight`).
    A name that two graphs name is one need; where they disagree it is refused."""
    found = {}
    for g in graphs:
        named = [(nm, dtype, shape, False) for kind, _, nm, dtype, shape in g.inputs if kind in (7, 8)]
        named += [(nm, dtype, shape, encoding == 1) for nm, encoding, dtype, shape in g.consts]
        for nm, dtype, shape, quantised in named:
            need = Need(nm, _constant(shape, nm), _DTYPE_NAMES[dtype], quantised)
            if found.setdefault(nm, need) != need:
                raise WeightsRefused(f"{nm!r}: two graphs name it with different shapes, dtypes or encodings")
    return list(found.values())


def _resolve(model, name):
    prefix, _, attr = name.rpartition(".")
    try:
        holder = model.get_submodule(prefix) if prefix else model
        return getattr(holder, attr)
    except AttributeError:
        raise WeightMissing(f"{name!r}: the model has no such weight or buffer") from None


def write_weights(model, needs, path, *, packed=False, narrow=True):
    """Writes the weights file of `needs` (a list of `Need`, or of names) from a loaded `model` to `path`.

    Refuses by name what it cannot represent (`WeightMissing`, `ShapeDiffers`, `DtypeDiffers`,
    `DtypeNotInWeights`, `NotQuantised`, `FormatNotInWeights`), before it writes anything. `packed=True` writes
    the blocks in the packed order of this processor where it has one, and the plain order where it has not.
    `narrow=False` stores every float32 tensor as float32. Returns a report: the number of tensors, of those
    stored once, of packed ones, and the names stored as bfloat16 and seen as float32."""
    import torch

    entries, report = [], {"tensors": 0, "packed": 0, "narrowed": []}
    for need in needs:
        need = Need(need, None, None, None) if isinstance(need, str) else need
        tensor = _resolve(model, need.name)
        if not isinstance(tensor, torch.Tensor):
            raise WeightMissing(f"{need.name!r}: the model has an attribute of that name, and it is no tensor")
        quantised_tensor = hasattr(torch._C, "_quantized_format") and _is_quantised(torch, tensor)
        if need.quantised is not None and bool(need.quantised) != quantised_tensor:
            raise NotQuantised(f"{need.name!r}: the plan wants {'blocks' if need.quantised else 'a dense tensor'}, "
                               f"the model has {'blocks' if quantised_tensor else 'a dense tensor'}")
        shape = tuple(tensor.shape)
        if need.shape is not None and tuple(need.shape) != shape:
            raise ShapeDiffers(f"{need.name!r}: the plan has shape {tuple(need.shape)}, the model {shape}")
        if quantised_tensor:
            entries.append(_blocks(torch, need, tensor, shape, packed, report))
        else:
            entries.append(_dense(torch, need, tensor, shape, narrow, report))
    report["tensors"] = len(entries)
    report.update(write_entries(path, entries))
    return report


def _is_quantised(torch, tensor):
    try:
        torch._C._quantized_format(tensor)
    except Exception:
        return False
    return True


def _blocks(torch, need, tensor, shape, packed, report):
    fmt = torch._C._quantized_format(tensor)
    if fmt not in _QUANTISED:
        raise FormatNotInWeights(f"{need.name!r}: blocks of {fmt}; the file has q8_0 and q4_0")
    if need.dtype is not None and need.dtype != "float32":
        raise DtypeDiffers(f"{need.name!r}: blocks are seen as float32, the plan has {need.dtype}")
    pack = None
    blob = None
    if packed:
        blob = torch._C._quantized_packed(tensor)
        kernel = torch._C._quantized_rows_kernel()
        if blob is not None and kernel in _KERNEL_PACK:
            pack = _KERNEL_PACK[kernel]
        else:
            blob = None
    if blob is None:
        blob = torch._C._quantized_blob(tensor)
    else:
        report["packed"] += 1
    return Entry(need.name, fmt, "float32", shape, blob, "packed" if pack else "plain", pack)


_TORCH_DTYPES = {"float32": "float32", "float16": "float16", "bfloat16": "bfloat16", "int64": "int64", "bool": "bool"}


def _dense(torch, need, tensor, shape, narrow, report):
    name = str(tensor.dtype).removeprefix("torch.")
    if name not in _TORCH_DTYPES:
        raise DtypeNotInWeights(f"{need.name!r}: {name} has no encoding in the file; they are float32, float16, bfloat16, int64, bool")
    if need.dtype is not None and need.dtype != name:
        raise DtypeDiffers(f"{need.name!r}: the plan's graph sees {need.dtype}, the model has {name}")

    def contiguous():
        return tensor.detach().cpu().contiguous()

    def raw():
        t = contiguous()
        if name == "bfloat16":
            t = t.view(torch.int16)
        return t.numpy().tobytes()

    if name == "float32" and narrow and tensor.numel():
        t = contiguous()
        small = t.to(torch.bfloat16)
        if torch.equal(small.to(torch.float32).view(torch.int32), t.view(torch.int32)):
            report["narrowed"].append(need.name)
            return Entry(need.name, "bfloat16", "float32", shape, lambda: contiguous().to(torch.bfloat16).view(torch.int16).numpy().tobytes())
    return Entry(need.name, name, name, shape, raw)
