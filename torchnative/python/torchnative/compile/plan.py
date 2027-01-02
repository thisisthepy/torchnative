"""The plan file: a recorded model graph in a form that needs no Python to read (issue #710, step 1).

Internal, and not a public API: a part of a build, not yet of torchnative's surface. It is written from
a kept graphs file (`kept.py`) and read by the std-only crate `torchnative/rust/plan`. This module needs
only the standard library: it does not import torch, and reads no module of the model.

What a plan holds, and what it leaves out
    Per graph: the inputs by what they are (token ids, positions, the mask, key, value and position of
    the cache of layer k, a weight or buffer by its name), the weights the graph reads as constants
    (by name, with the shape and the encoding), the nodes, the node that is the logits, and the
    inputs that are written in place (the cache). A node is one of a CLOSED table of operations
    (`OPS`: a number, a name of ours, a version of its meaning, typed parameters), all its arguments
    in the table's order with every default written out. Aliasing is stated by the table: an
    operation that writes says which argument it changes, one whose result is a view says of
    which. Overload strings, the conditions (Python text), class names, the training flags and the
    module check of the kept file are not in it.

What is proved, and what is not
    The kept file holds one record of a graph per combination of the integers that follow the
    length, at most four: one, or two (one integer varies), or four (two vary: the length L of the
    prompt of this call, and the room R of the cache, at the corners of a rectangle). Every integer
    of a plan (a size, a dimension of any shape, an argument) is `c + a*L + b*R`. It is fitted to the
    records and to nothing else: one record means constants only; two records put a line through
    each integer (an integer that is not a whole step of the other is refused); four records put
    a plane, and a fourth corner that is not on the plane of the other three is refused as
    `NotAffine`. The kept file proves the fit at these records, and at the recorded call once
    more (it answers it with the same bits before anything is written); that is all. So a plan
    is valid for the L and R it records and, for a line or plane, for the closed range between
    the smallest and the largest recorded value, and it says so. Python itself uses such a graph
    beyond them, wherever the conditions of the kept file hold, and the plan says that too (section
    `LIMT`): the conditions on sizes, each as `c + a*L + b*R >= 0`. Where one of them has a form that
    this file does not read, the plan has no such section and only the recorded range is left. L and R of a record are read off its inputs (`input_ids` size 1 and
    the keys of the cache of layer 0 size 2), not guessed.

What the kept file does not say, and a plan therefore does not
    Which quantisation a weight has (q8_0, q4_0): a constant named `qweight` is stored as "quantised,
    the weights file decides". The dtype of a dense weight is the dtype of the tensor the graph saw.
    A batch other than 1 or a cache layout other than the one of the recorded inputs is not
    representable: the inputs' shapes are the description.

Refusals are named errors (`PlanRefused` and its subclasses), raised at write time.
"""

import collections
import hashlib
import json
import math
import pathlib
import re
import struct
import zlib

FORMAT = 1
#: The oldest reader that understands a file of this format.
MIN_READER = 1
MAGIC = b"TNPLAN\r\n"
_KEPT_MAGIC = b"torchnative graphs\n"
_KEPT_MOST = 1 << 30

# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


class PlanRefused(Exception):
    """A kept file that cannot become a plan; the class says why."""


class NotAKeptFile(PlanRefused):
    """The file is not a kept graphs file, or is damaged."""


class OpNotInPlan(PlanRefused):
    """Operations outside the table: `counts` is overload name to number of nodes."""

    def __init__(self, counts):
        self.counts = dict(counts)
        super().__init__("OpNotInPlan: " + ", ".join(f"{k} x{v}" for k, v in sorted(self.counts.items())))


class ArgumentNotInPlan(PlanRefused):
    """An argument the table does not know, a missing one, or one of another type."""


class DeviceNotInPlan(PlanRefused):
    """A device other than cpu; `counts` is device to occurrences."""

    def __init__(self, counts):
        self.counts = dict(counts)
        super().__init__("DeviceNotInPlan: " + ", ".join(f"{k} x{v}" for k, v in sorted(self.counts.items())))


class DtypeNotInPlan(PlanRefused):
    """A dtype outside the closed list; `counts` is dtype to occurrences."""

    def __init__(self, counts):
        self.counts = dict(counts)
        super().__init__("DtypeNotInPlan: " + ", ".join(f"{k} x{v}" for k, v in sorted(self.counts.items())))


class InputNotClassified(PlanRefused):
    """An input place or constant that is none of the kinds of `_INPUT_KINDS`."""


class NotAffine(PlanRefused):
    """An integer that is not `c + a*L + b*R` at the records."""


class RecordsDiffer(PlanRefused):
    """Records of one graph that are not one program with sizes in it, or too few or too many."""


class OutputsNotInPlan(PlanRefused):
    """An answer or output that is not the logits and the cache, or a node with other outputs than the table's."""


class CacheNotInPlan(PlanRefused):
    """A cache that is not made of plain static layers, or a graph without one, or a drafter."""


# ---------------------------------------------------------------------------
# The closed table of operations
# ---------------------------------------------------------------------------

REQUIRED = object()

#: Closed lists. A code, once given, is never reused.
DTYPES = {"float16": 1, "bfloat16": 2, "float32": 3, "float64": 4, "int8": 5, "int16": 6, "int32": 7,
          "int64": 8, "uint8": 9, "bool": 10}
DEVICES = {"cpu": 0}
#: The types of a parameter. A `?` means that None is allowed.
TYPES = ("tensor", "tensor?", "tensors", "int", "int?", "ints", "float", "float?", "bool", "dtype", "dtype?",
         "device?", "scalar")


class Op:
    __slots__ = ("number", "name", "version", "overload", "params", "nout", "effect", "kwonly")

    def __init__(self, number, name, overload, params, nout=1, effect="none", kwonly=None, version=1):
        self.number, self.name, self.version, self.overload = number, name, version, overload
        self.params, self.nout, self.effect = tuple(params), nout, effect
        self.kwonly = len(self.params) if kwonly is None else kwonly
        assert all(t in TYPES for _, t, _ in self.params)
        assert effect == "none" or effect.split(":")[1] in [p[0] for p in self.params]


def _t(name):
    return (name, "tensor", REQUIRED)


_A = "aten."
OPS = (
    Op(1, "embedding", _A + "embedding.default",
       [_t("weight"), _t("indices"), ("padding_idx", "int", -1), ("scale_grad_by_freq", "bool", False),
        ("sparse", "bool", False)]),
    Op(2, "unsqueeze", _A + "unsqueeze.default", [_t("self"), ("dim", "int", REQUIRED)], effect="view:self"),
    Op(3, "to_copy", _A + "_to_copy.default",
       [_t("self"), ("dtype", "dtype?", None), ("device", "device?", None), ("non_blocking", "bool", False)], kwonly=1),
    Op(4, "mul", _A + "mul.Tensor", [_t("self"), _t("other")]),
    Op(5, "mul_scalar", _A + "mul.Scalar", [_t("self"), ("other", "scalar", REQUIRED)]),
    Op(6, "cat", _A + "cat.default", [("tensors", "tensors", REQUIRED), ("dim", "int", 0)]),
    Op(7, "cos", _A + "cos.default", [_t("self")]),
    Op(8, "sin", _A + "sin.default", [_t("self")]),
    Op(9, "neg", _A + "neg.default", [_t("self")]),
    Op(10, "rsqrt", _A + "rsqrt.default", [_t("self")]),
    Op(11, "silu", _A + "silu.default", [_t("self")]),
    Op(12, "pow_scalar", _A + "pow.Tensor_Scalar", [_t("self"), ("exponent", "scalar", REQUIRED)]),
    Op(13, "mean_dim", _A + "mean.dim",
       [_t("self"), ("dim", "ints", REQUIRED), ("keepdim", "bool", False), ("dtype", "dtype?", None)], kwonly=3),
    Op(14, "add_scalar", _A + "add.Scalar", [_t("self"), ("other", "scalar", REQUIRED), ("alpha", "scalar", 1)]),
    Op(15, "add", _A + "add.Tensor", [_t("self"), _t("other"), ("alpha", "scalar", 1)]),
    Op(16, "add_scalar_inplace", _A + "add_.Scalar", [_t("self"), ("other", "scalar", REQUIRED), ("alpha", "scalar", 1)],
       effect="write:self"),
    Op(17, "slice", _A + "slice.Tensor",
       [_t("self"), ("dim", "int", 0), ("start", "int?", None), ("end", "int?", None), ("step", "int", 1)],
       effect="view:self"),
    Op(18, "transpose", _A + "transpose.int", [_t("self"), ("dim0", "int", REQUIRED), ("dim1", "int", REQUIRED)],
       effect="view:self"),
    Op(19, "view", _A + "view.default", [_t("self"), ("size", "ints", REQUIRED)], effect="view:self"),
    Op(20, "reshape", _A + "reshape.default", [_t("self"), ("shape", "ints", REQUIRED)], effect="maybe_view:self"),
    Op(21, "contiguous", _A + "contiguous.default", [_t("self")], effect="maybe_view:self"),
    Op(22, "arange", _A + "arange.default",
       [("end", "scalar", REQUIRED), ("dtype", "dtype?", None), ("device", "device?", None)], kwonly=1),
    Op(23, "index_copy_inplace", _A + "index_copy_.default",
       [_t("self"), ("dim", "int", REQUIRED), _t("index"), _t("source")], effect="write:self"),
    Op(24, "attention", _A + "_scaled_dot_product_flash_attention_for_cpu.default",
       [_t("query"), _t("key"), _t("value"), ("dropout_p", "float", 0.0), ("is_causal", "bool", False),
        ("attn_mask", "tensor?", None), ("scale", "float?", None)], nout=2, kwonly=5),
    Op(25, "matmul", _A + "matmul.default", [_t("self"), _t("other")]),
    Op(26, "t", _A + "t.default", [_t("self")], effect="view:self"),
    Op(27, "scalar_tensor", _A + "scalar_tensor.default",
       [("s", "scalar", REQUIRED), ("dtype", "dtype?", None), ("device", "device?", None)], kwonly=1),
    Op(28, "where_scalar_tensor", _A + "where.ScalarSelf",
       [("condition", "tensor", REQUIRED), ("self", "scalar", REQUIRED), ("other", "tensor", REQUIRED)]),
    Op(29, "quantized_linear", "torchnative.quantized_linear",
       [("x", "tensor", REQUIRED), ("weight", "tensor", REQUIRED), ("bias", "tensor?", None)]),
    Op(30, "expand", _A + "expand.default", [_t("self"), ("size", "ints", REQUIRED), ("implicit", "bool", False)], kwonly=1,
       effect="view:self"),
)
_BY_NUMBER = {op.number: op for op in OPS}
_BY_OVERLOAD = {op.overload: op for op in OPS}
assert len(_BY_NUMBER) == len(OPS) == len(_BY_OVERLOAD)


def ops_text():
    """The table as the crate reads it (`rust/plan/ops.txt`): one line per operation, in the order of numbers.
    Fields, separated by a tab: number, name, version, outputs, effect, parameters as `name:type`."""
    lines = ["# Written by torchnative/python/torchnative/compile/plan.py (`ops_text`); a test holds the two equal."]
    for op in sorted(OPS, key=lambda o: o.number):
        params = ",".join(f"{n}:{t}" for n, t, _ in op.params)
        lines.append("\t".join((str(op.number), op.name, str(op.version), str(op.nout), op.effect, params)))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# The kept file
# ---------------------------------------------------------------------------

def read_kept(path):
    """The parsed data of a kept graphs file; `NotAKeptFile` for anything that is not whole."""
    raw = pathlib.Path(path).read_bytes()
    head = len(_KEPT_MAGIC) + 32
    if raw[:len(_KEPT_MAGIC)] != _KEPT_MAGIC or len(raw) <= head:
        raise NotAKeptFile("NotAKeptFile: the magic is not a kept graphs file's")
    if hashlib.sha256(raw[head:]).digest() != raw[len(_KEPT_MAGIC):head]:
        raise NotAKeptFile("NotAKeptFile: the file is damaged")
    try:
        unpack = zlib.decompressobj()
        text = unpack.decompress(raw[head:], _KEPT_MOST)
        if unpack.unconsumed_tail or not unpack.eof:
            raise NotAKeptFile("NotAKeptFile: larger than any file we write")
        return json.loads(text)
    except (zlib.error, ValueError) as error:
        raise NotAKeptFile(f"NotAKeptFile: {error}") from error


def write_plan(kept_path, out_path):
    """Read a kept graphs file and write its plan file. Returns the bytes written."""
    body = build_plan(read_kept(kept_path))
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    part.write_bytes(body)
    part.replace(out)
    return len(body)


# ---------------------------------------------------------------------------
# Reading the records
# ---------------------------------------------------------------------------

_LAYER = r"L\['kwargs'\]\['(?:cache|past_key_values)'\]\.layers\[(\d+)\]"
_WEIGHT = re.compile(r"L\['self'\]((?:\._modules\['[^']+'\])*)\.(_parameters|_buffers)\['([^']+)'\]")
_CACHE = re.compile(_LAYER + r"\.(keys|values|cumulative_length)")
_MASK = re.compile(r"L\['kwargs'\]\['attention_mask'\]\['([^']+)'\]")
_MODULE = re.compile(r"\._modules\['([^']+)'\]")

TOKENS, POSITIONS, MASK, CACHE_KEYS, CACHE_VALUES, CACHE_POSITION, WEIGHT, BUFFER = range(1, 9)
_INPUT_KINDS = {TOKENS: "tokens", POSITIONS: "positions", MASK: "mask", CACHE_KEYS: "cache keys",
                CACHE_VALUES: "cache values", CACHE_POSITION: "cache position", WEIGHT: "weight", BUFFER: "buffer"}
#: Constants: a dense tensor of the model, or a quantised weight whose blocks the weights file holds.
DENSE, QUANTISED = 0, 1
_NO_LAYER = 0xFFFFFFFF


def _classify(place):
    """(kind, layer or None, name or "") of the place of an input, in Dynamo's words; None for no kind."""
    if place == "L['kwargs']['input_ids']":
        return TOKENS, None, ""
    if place == "L['kwargs']['position_ids']":
        return POSITIONS, None, ""
    if found := _CACHE.fullmatch(place):
        kind = {"keys": CACHE_KEYS, "values": CACHE_VALUES, "cumulative_length": CACHE_POSITION}[found[2]]
        return kind, int(found[1]), ""
    if found := _MASK.fullmatch(place):
        return MASK, None, found[1]
    if found := _WEIGHT.fullmatch(place):
        path = _MODULE.findall(found[1])
        return (WEIGHT if found[2] == "_parameters" else BUFFER), None, ".".join([*path, found[3]])
    return None


def _raw(value, counts):
    """A JSON argument of the kept file as a tagged tuple (none, bool, int, float, dtype, device, node, input,
    const, list). `counts` collects devices and dtypes outside the lists."""
    if value is None:
        return ("none",)
    kind = type(value)
    if kind is bool:
        return ("bool", value)
    if kind is int:
        return ("int", value)
    if kind is float:
        return ("float", value)
    if kind is not list or not value or type(value[0]) is not str:
        raise ArgumentNotInPlan(f"ArgumentNotInPlan: a value of kind {kind.__name__}")
    tag, rest = value[0], value[1:]
    if tag == "f" and len(rest) == 1 and rest[0] in ("inf", "-inf", "nan"):
        return ("float", float(rest[0]))
    if tag == "i" and len(rest) == 1 and type(rest[0]) is int:
        return ("input", rest[0])
    if tag == "c" and len(rest) == 1 and type(rest[0]) is int:
        return ("const", rest[0])
    if tag == "n" and len(rest) in (1, 2) and all(type(r) is int for r in rest):
        return ("node", rest[0], rest[1] if len(rest) == 2 else 0)
    if tag in ("t", "l"):
        return ("list", [_raw(v, counts) for v in rest])
    if tag == "y" and len(rest) == 1:
        if rest[0] not in DTYPES:
            counts["dtype"][rest[0]] += 1
        return ("dtype", rest[0])
    if tag == "d" and len(rest) == 1:
        if rest[0] not in DEVICES:
            counts["device"][rest[0]] += 1
        return ("device", rest[0])
    raise ArgumentNotInPlan(f"ArgumentNotInPlan: a value tagged {tag!r} (a layout, a memory format, a packed weight or a string)")


def _meta(m, counts):
    shape, dtype, device = m
    if dtype.removeprefix("torch.") not in DTYPES:
        counts["dtype"][dtype.removeprefix("torch.")] += 1
    if device not in DEVICES:
        counts["device"][device] += 1


def _records_of(graph):
    out = []
    for r in graph["records"]:
        out.append(json.loads(r) if isinstance(r, str) else r)
    return out


def scan(data):
    """Every refusal the table and the closed lists give for these data, in order: operations, arguments,
    devices, dtypes, then the cache and the drafter. A list of exceptions; empty when none. The first
    record of each graph is read: the others must agree with it, which the build checks."""
    counts = {"op": collections.Counter(), "dtype": collections.Counter(), "device": collections.Counter()}
    arg_errors = collections.Counter()
    cache = False
    for graph in data.get("graphs", ()):
        trace = _records_of(graph)[0]["trace"]
        for m in (*trace["inputs"], *[c[1:] for c in trace["constants"]]):
            _meta(m, counts)
        for op, args, kwargs, outputs, _ in trace["nodes"]:
            if op not in _BY_OVERLOAD:
                counts["op"][op] += 1
            for o in outputs:
                if o is not None:
                    _meta(o, counts)
            for v in (*args, *kwargs.values()):
                try:
                    _raw(v, counts)
                except ArgumentNotInPlan as error:
                    arg_errors[f"{op}: {error}"] += 1
        cache = cache or not graph["layers"] or any(kind != "StaticLayer" for kind in graph["layers"])
    out = []
    if counts["op"]:
        out.append(OpNotInPlan(counts["op"]))
    if arg_errors:
        name = min(arg_errors)
        out.append(ArgumentNotInPlan(f"ArgumentNotInPlan: {name} ({len(arg_errors)} kinds)"))
    if counts["device"]:
        out.append(DeviceNotInPlan(counts["device"]))
    if counts["dtype"]:
        out.append(DtypeNotInPlan(counts["dtype"]))
    if cache:
        out.append(CacheNotInPlan("CacheNotInPlan: the cache is not made of static layers"))
    if data.get("drafter"):
        out.append(CacheNotInPlan("CacheNotInPlan: a drafter graph"))
    return out


# ---------------------------------------------------------------------------
# Lengths: c + a*L + b*R
# ---------------------------------------------------------------------------

class _Fit:
    """How the integers of the records of one graph follow (L, R). `points` is (L, R) per record."""

    def __init__(self, points):
        self.points = points
        ls, rs = sorted({p[0] for p in points}), sorted({p[1] for p in points})
        n = len(points)
        if len(set(points)) != n:
            raise RecordsDiffer("RecordsDiffer: two records at the same length and room")
        if n == 1:
            self.mode = 0
        elif n == 2 and (len(ls) == 1) != (len(rs) == 1):
            self.mode = 1
        elif n == 4 and len(ls) == 2 and len(rs) == 2 and set(points) == {(l, r) for l in ls for r in rs}:
            self.mode = 2
        else:
            raise RecordsDiffer(f"RecordsDiffer: {n} records at {sorted(points)} are not a point, a line or a rectangle")
        self.ls, self.rs = ls, rs

    def fit(self, values, where):
        """`values`, one per record, as (c, a, b)."""
        if any(type(v) is not int for v in values):
            raise NotAffine(f"NotAffine: {where}: not integers")
        if len(set(values)) == 1:
            return (values[0], 0, 0)
        if self.mode == 0:
            raise AssertionError("one record, two values")
        at = dict(zip(self.points, values))
        if self.mode == 1:
            axis = 0 if len(self.ls) == 2 else 1
            (p, q) = sorted(self.points)
            x0, x1 = p[axis], q[axis]
            slope, rest = divmod(at[q] - at[p], x1 - x0)
            if rest:
                raise NotAffine(f"NotAffine: {where}: {values} at {sorted(self.points)} is not a whole step")
            c = at[p] - slope * x0
            return (c, slope, 0) if axis == 0 else (c, 0, slope)
        (l0, l1), (r0, r1) = self.ls, self.rs
        a, ra = divmod(at[(l1, r0)] - at[(l0, r0)], l1 - l0)
        b, rb = divmod(at[(l0, r1)] - at[(l0, r0)], r1 - r0)
        if ra or rb or at[(l1, r1)] != at[(l0, r0)] + a * (l1 - l0) + b * (r1 - r0):
            raise NotAffine(f"NotAffine: {where}: {values} at {sorted(self.points)} is not on a plane")
        return (at[(l0, r0)] - a * l0 - b * r0, a, b)

    def valid(self):
        return (self.ls[0], self.ls[-1], self.rs[0], self.rs[-1])


# ---------------------------------------------------------------------------
# Building a graph
# ---------------------------------------------------------------------------

def _default_raw(value):
    return _raw(value, None) if value is not None else ("none",)


def _bind(op, args, kwargs, counts, where):
    """The arguments of a node as raws in the table's order, defaults written out."""
    names = [p[0] for p in op.params]
    if len(args) > op.kwonly:
        raise ArgumentNotInPlan(f"ArgumentNotInPlan: {where}: {len(args)} positional arguments to {op.name}")
    bound = dict(zip(names, args))
    for key, value in kwargs.items():
        if key not in names:
            raise ArgumentNotInPlan(f"ArgumentNotInPlan: {where}: {op.name} has no argument {key!r}")
        if key in bound:
            raise ArgumentNotInPlan(f"ArgumentNotInPlan: {where}: {key!r} twice")
        bound[key] = value
    out = []
    for name, _, default in op.params:
        if name in bound:
            out.append(_raw(bound[name], counts))
        elif default is REQUIRED:
            raise ArgumentNotInPlan(f"ArgumentNotInPlan: {where}: {op.name} misses {name!r}")
        else:
            out.append(_default_raw(default))
    return out


def _merge(raws, fit, where):
    """One value from the same argument of every record: integers are fitted, all else must agree."""
    first = raws[0]
    tag = first[0]
    if any(r[0] != tag for r in raws):
        raise RecordsDiffer(f"RecordsDiffer: {where}: the records have different kinds of value")
    if tag == "int":
        return ("int", fit.fit([r[1] for r in raws], where))
    if tag == "list":
        if any(len(r[1]) != len(first[1]) for r in raws):
            raise RecordsDiffer(f"RecordsDiffer: {where}: lists of different lengths")
        return ("list", [_merge([r[1][i] for r in raws], fit, where) for i in range(len(first[1]))])
    if tag == "float":
        if any(repr(r[1]) != repr(first[1]) for r in raws):
            raise NotAffine(f"NotAffine: {where}: a float that differs between the records")
        return first
    if any(r != first for r in raws):
        raise RecordsDiffer(f"RecordsDiffer: {where}: a value that differs between the records")
    return first


def _typed(value, type_, op, name, where):
    """Checks `value` against a parameter type; returns it, a float for an int where a float is due."""
    tag = value[0]

    def bad():
        raise ArgumentNotInPlan(f"ArgumentNotInPlan: {where}: {op.name}.{name} is {tag}, not {type_}")

    optional = type_.endswith("?")
    base = type_.rstrip("?")
    if tag == "none":
        if not optional:
            bad()
        return value
    if base == "tensor":
        if tag not in ("node", "input", "const"):
            bad()
    elif base == "tensors":
        if tag != "list" or not all(v[0] in ("node", "input", "const") for v in value[1]):
            bad()
    elif base == "int":
        if tag != "int":
            bad()
    elif base == "ints":
        if tag != "list" or not all(v[0] == "int" for v in value[1]):
            bad()
    elif base == "float":
        if tag == "int" and value[1][1:] == (0, 0) and abs(value[1][0]) < 1 << 53:
            return ("float", float(value[1][0]))
        if tag != "float":
            bad()
    elif base == "bool":
        if tag != "bool":
            bad()
    elif base == "dtype":
        if tag != "dtype":
            bad()
    elif base == "device":
        if tag != "device":
            bad()
    elif base == "scalar":
        if tag not in ("int", "float"):
            bad()
    return value


_SIZE_TERM = re.compile(r"(L\[.+)\.size\(\)\[(\d+)\]|(-?\d+)")
_COMPARED = re.compile(r"(.+?) (<=|>=|==|<|>) (.+)")


def _limits(graph, tensor_places, g, points):
    """The sizes for which Python uses the graph, as integers `(c, a, b)` that must not be negative, or None where
    a condition is not understood. Conditions on a weight's size hold for the weights the plan names."""
    shapes = {place: entry[4] for place, entry in zip(tensor_places, g.inputs)}

    # Older versions of transformers pass a mask that is a view of a larger tensor, which the graph does not read. That of a
    # program is whole, so it stands for the tensor behind it.
    masks = {place: entry[4] for place, entry in zip(tensor_places, g.inputs) if entry[0] == MASK}

    def term(text):
        found = _SIZE_TERM.fullmatch(text)
        if found is None:
            return None
        if found[3] is not None:
            return (int(found[3]), 0, 0)
        shape = shapes.get(found[1]) or masks.get(found[1].removesuffix("._base"))
        return shape[int(found[2])] if shape is not None and int(found[2]) < len(shape) else None

    limits = [(-1, 1, 0), (-1, 0, 1)]
    ls, rs = {p[0] for p in points}, {p[1] for p in points}
    for axis, seen in (((1, 0), ls), ((0, 1), rs)):
        if len(seen) == 1:   # no record says what another length would change
            at, = seen
            limits += [(-at, *axis), (at, *(-x for x in axis))]
    for text in graph["conditions"]:
        # The strides are those of a cache laid out row after row, which is the only one a program makes.
        if ".size()" not in text and ".shape" not in text and ".numel()" not in text or ".stride()" in text:
            continue
        found = _COMPARED.fullmatch(text)
        left, right = (term(found[1]), term(found[3])) if found else (None, None)
        if left is None or right is None:
            return None
        less = tuple(r - l for l, r in zip(left, right))
        more = tuple(-d for d in less)
        below = lambda d: (d[0] - 1, d[1], d[2])
        limits += {"<=": [less], "<": [below(less)], ">=": [more], ">": [below(more)], "==": [less, more]}[found[2]]
    limits = sorted({d for d in limits if d[1] or d[2] or d[0] < 0})
    if any(evaluate(d, *point) < 0 for d in limits for point in points):
        raise RecordsDiffer("RecordsDiffer: a record is outside the conditions of its own graph")
    return limits


class _Graph:
    pass


def _build_graph(index, graph, data):
    name = f"graph {index}"
    records = _records_of(graph)
    if len(records) not in (1, 2, 4):
        raise RecordsDiffer(f"RecordsDiffer: {name} has {len(records)} records; 1, 2 or 4 are a point, a line or a rectangle")
    if any(r["numbers"] for r in records):
        raise OutputsNotInPlan(f"OutputsNotInPlan: {name} returns integers")
    traces = [r["trace"] for r in records]
    places = graph["places"]
    counts = {"dtype": collections.Counter(), "device": collections.Counter()}
    # Which places are tensors, in order: the integers of the key are the others.
    integer_places = {i for i, _ in records[0]["key"]}
    tensor_places = [places[i] for i in range(len(places)) if i not in integer_places]
    t0 = traces[0]
    if len(tensor_places) != len(t0["inputs"]) or any(len(t["inputs"]) != len(t0["inputs"]) for t in traces):
        raise NotAKeptFile(f"NotAKeptFile: {name}: the inputs and the places do not match")

    inputs = []
    for at, place in enumerate(tensor_places):
        found = _classify(place)
        if found is None:
            raise InputNotClassified(f"InputNotClassified: {name}: input {at} is {place!r}")
        inputs.append(found)
    kinds = collections.Counter(k for k, _, _ in inputs)
    if kinds[TOKENS] != 1 or kinds[POSITIONS] > 1 or kinds[MASK] > 1:
        raise InputNotClassified(f"InputNotClassified: {name}: no single token ids")
    layers = sorted({layer for k, layer, _ in inputs if layer is not None})
    for layer in layers:
        if {k for k, ly, _ in inputs if ly == layer} != {CACHE_KEYS, CACHE_VALUES, CACHE_POSITION}:
            raise CacheNotInPlan(f"CacheNotInPlan: {name}: layer {layer} lacks its keys, values or position")
    if not layers:
        raise CacheNotInPlan(f"CacheNotInPlan: {name}: no cache")
    tokens_at = next(i for i, (k, _, _) in enumerate(inputs) if k == TOKENS)
    keys_at = next(i for i, (k, ly, _) in enumerate(inputs) if k == CACHE_KEYS and ly == layers[0])

    # L and R of each record, from its own inputs.
    points = []
    for t in traces:
        tokens, keys = t["inputs"][tokens_at][0], t["inputs"][keys_at][0]
        if len(tokens) != 2 or len(keys) != 4:
            raise InputNotClassified(f"InputNotClassified: {name}: token ids or keys of another rank")
        if tokens[0] != 1:
            raise InputNotClassified(f"InputNotClassified: {name}: a batch of {tokens[0]}; the plan is for batch 1")
        points.append((tokens[1], keys[2]))
    fit = _Fit(points)
    blend = graph["blend"]
    if fit.mode and blend is None:
        raise RecordsDiffer(f"RecordsDiffer: {name}: records of different sizes without a blend")

    def shape_of(shapes, where):
        if any(len(s) != len(shapes[0]) for s in shapes):
            raise RecordsDiffer(f"RecordsDiffer: {where}: shapes of different rank")
        return [fit.fit([s[d] for s in shapes], f"{where} dim {d}") for d in range(len(shapes[0]))]

    def dtype_of(name_):
        return DTYPES[name_.removeprefix("torch.")]

    def check_meta(metas, where):
        if any(m[1] != metas[0][1] or m[2] != metas[0][2] for m in metas):
            raise RecordsDiffer(f"RecordsDiffer: {where}: dtype or device differs between the records")
        return dtype_of(metas[0][1]), shape_of([m[0] for m in metas], where)

    g = _Graph()
    g.proof = fit.mode
    g.valid = fit.valid()
    g.inputs = []
    for at, (kind, layer, nm) in enumerate(inputs):
        dtype, shape = check_meta([t["inputs"][at] for t in traces], f"{name} input {at}")
        g.inputs.append((kind, layer, nm, dtype, shape))
    g.consts = []
    for at, c in enumerate(t0["constants"]):
        (module, attr) = c[0]
        for t in traces:
            if t["constants"][at][0] != c[0]:
                raise RecordsDiffer(f"RecordsDiffer: {name} constant {at} differs")
        dtype, shape = check_meta([t["constants"][at][1:] for t in traces], f"{name} constant {at}")
        g.consts.append((f"{module}.{attr}", QUANTISED if attr == "qweight" else DENSE, dtype, shape))

    g.limits = _limits(graph, tensor_places, g, points)
    g.nodes = []
    for at in range(len(t0["nodes"])):
        where = f"{name} node {at}"
        nodes = [t["nodes"][at] if len(t["nodes"]) == len(t0["nodes"]) else None for t in traces]
        if None in nodes:
            raise RecordsDiffer(f"RecordsDiffer: {name}: the records have different numbers of nodes")
        overload = nodes[0][0]
        if any(n[0] != overload for n in nodes):
            raise RecordsDiffer(f"RecordsDiffer: {where}: the records have different operations")
        op = _BY_OVERLOAD[overload]
        if len(nodes[0][3]) != op.nout or any(len(n[3]) != op.nout for n in nodes):
            raise OutputsNotInPlan(f"OutputsNotInPlan: {where}: {overload} has {len(nodes[0][3])} outputs, the table {op.nout}")
        bound = [_bind(op, n[1], n[2], counts, where) for n in nodes]
        values = []
        for p, (pname, ptype, _) in enumerate(op.params):
            merged = _merge([b[p] for b in bound], fit, f"{where} {op.name}.{pname}")
            values.append(_typed(merged, ptype, op, pname, where))
        outs = []
        for o in range(op.nout):
            metas = [n[3][o] for n in nodes]
            if any(m is None for m in metas):
                if not all(m is None for m in metas):
                    raise RecordsDiffer(f"RecordsDiffer: {where}: an output that is there in some records only")
                outs.append(None)
            else:
                outs.append(check_meta(metas, f"{where} output {o}"))
        g.nodes.append((op, values, outs))
    _check_refs(g, name)

    # The logits: the output of the answer that is named `logits`; the rest of the answer is the cache.
    answer = graph["answer"]
    parts = answer[-1] if answer and answer[0] in ("class", "dict") else None
    logits = parts.get("logits") if isinstance(parts, dict) else None
    if not (isinstance(logits, list) and len(logits) == 2 and logits[0] == "out" and type(logits[1]) is int):
        raise OutputsNotInPlan(f"OutputsNotInPlan: {name}: the answer has no logits")
    if any(k != "logits" and v not in (["cache"], ["value", None]) for k, v in parts.items()):
        raise OutputsNotInPlan(f"OutputsNotInPlan: {name}: the answer holds more than the logits and the cache")
    out = t0["outputs"]
    if logits[1] >= len(out) or any(t["outputs"] != out for t in traces):
        raise OutputsNotInPlan(f"OutputsNotInPlan: {name}: the outputs are not the same in every record")
    ref = _raw(out[logits[1]], None)
    if ref[0] != "node" or ref[1] >= len(g.nodes) or ref[2] >= len(g.nodes[ref[1]][2]) or g.nodes[ref[1]][2][ref[2]] is None:
        raise OutputsNotInPlan(f"OutputsNotInPlan: {name}: the logits are not the result of a node")
    g.logits = (ref[1], ref[2])
    g.mutated = _mutated(g)
    return g


def _check_refs(g, name):
    """References point to earlier nodes or to inputs and constants that exist."""
    def walk(value, at):
        tag = value[0]
        if tag == "node":
            if not value[1] < at or not value[2] < len(g.nodes[value[1]][2]) or g.nodes[value[1]][2][value[2]] is None:
                raise NotAKeptFile(f"NotAKeptFile: {name} node {at} refers to node {value[1]} output {value[2]}")
        elif tag == "input" and value[1] >= len(g.inputs):
            raise NotAKeptFile(f"NotAKeptFile: {name} node {at} refers to input {value[1]}")
        elif tag == "const" and value[1] >= len(g.consts):
            raise NotAKeptFile(f"NotAKeptFile: {name} node {at} refers to constant {value[1]}")
        elif tag == "list":
            for v in value[1]:
                walk(v, at)

    for at, (_, values, _) in enumerate(g.nodes):
        for v in values:
            walk(v, at)


def _mutated(g):
    """The inputs that an operation writes to, found through views, in order."""
    def root(ref):
        while ref[0] == "node":
            op, values, _ = g.nodes[ref[1]]
            if op.effect.split(":")[0] not in ("view", "maybe_view", "write"):
                return None
            ref = values[[p[0] for p in op.params].index(op.effect.split(":")[1])]
        return ref[1] if ref[0] == "input" else None

    found = set()
    for op, values, _ in g.nodes:
        if op.effect.startswith("write:"):
            at = root(values[[p[0] for p in op.params].index(op.effect.split(":")[1])])
            if at is not None:
                found.add(at)
    return sorted(found)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def _u8(v):
    return struct.pack("<B", v)


def _u32(v):
    return struct.pack("<I", v)


def _i64(v):
    return struct.pack("<q", v)


def _str(s):
    raw = s.encode()
    return _u32(len(raw)) + raw


def _affine(t):
    c, a, b = t
    flags = (1 if a else 0) | (2 if b else 0)
    return _u8(flags) + _i64(c) + (_i64(a) if a else b"") + (_i64(b) if b else b"")


def _shape(shape):
    return _u8(len(shape)) + b"".join(_affine(d) for d in shape)


#: The tags of a value on the wire.
V_NONE, V_BOOL, V_INT, V_FLOAT, V_DTYPE, V_DEVICE, V_NODE, V_INPUT, V_CONST, V_LIST = range(10)


def _value(v):
    tag = v[0]
    if tag == "none":
        return _u8(V_NONE)
    if tag == "bool":
        return _u8(V_BOOL) + _u8(1 if v[1] else 0)
    if tag == "int":
        return _u8(V_INT) + _affine(v[1])
    if tag == "float":
        return _u8(V_FLOAT) + struct.pack("<d", v[1])
    if tag == "dtype":
        return _u8(V_DTYPE) + _u8(DTYPES[v[1]])
    if tag == "device":
        return _u8(V_DEVICE) + _u8(DEVICES[v[1]])
    if tag == "node":
        return _u8(V_NODE) + _u32(v[1]) + _u8(v[2])
    if tag == "input":
        return _u8(V_INPUT) + _u32(v[1])
    if tag == "const":
        return _u8(V_CONST) + _u32(v[1])
    return _u8(V_LIST) + _u32(len(v[1])) + b"".join(_value(x) for x in v[1])


def _graph_bytes(g):
    out = [_u8(g.proof), *(_i64(x) for x in g.valid)]
    out.append(_u32(len(g.inputs)))
    for kind, layer, nm, dtype, shape in g.inputs:
        out.append(_u8(kind) + _u32(_NO_LAYER if layer is None else layer) + _str(nm) + _u8(dtype) + _shape(shape))
    out.append(_u32(len(g.consts)))
    for nm, encoding, dtype, shape in g.consts:
        out.append(_str(nm) + _u8(encoding) + _u8(dtype) + _shape(shape))
    out.append(_u32(len(g.nodes)))
    for op, values, outs in g.nodes:
        out.append(struct.pack("<H", op.number) + b"".join(_value(v) for v in values) + _u8(len(outs)))
        for o in outs:
            out.append(b"\x00" if o is None else b"\x01" + _u8(o[0]) + _shape(o[1]))
    out.append(_u32(g.logits[0]) + _u8(g.logits[1]))
    out.append(_u32(len(g.mutated)) + b"".join(_u32(i) for i in g.mutated))
    return b"".join(out)


def _section(tag, body):
    assert len(tag) == 4
    return tag + struct.pack("<Q", len(body)) + body


def build_plan(data):
    """The bytes of a plan file for the parsed data of a kept graphs file. Raises `PlanRefused`."""
    if not isinstance(data, dict) or not isinstance(data.get("graphs"), list) or not data["graphs"]:
        raise NotAKeptFile("NotAKeptFile: no graphs")
    if problems := scan(data):
        raise problems[0]
    graphs = [_build_graph(i, g, data) for i, g in enumerate(data["graphs"])]
    used = sorted({op.number for g in graphs for op, _, _ in g.nodes})
    versions = _u32(len(used)) + b"".join(struct.pack("<HH", n, _BY_NUMBER[n].version) for n in used)
    payload = _section(b"OPVR", versions) + b"".join(_section(b"GRPH", _graph_bytes(g)) for g in graphs)
    for at, g in enumerate(graphs):
        if g.limits is not None:
            payload += _section(b"LIMT", _u32(at) + _u32(len(g.limits)) + b"".join(_affine(d) for d in g.limits))
    head = MAGIC + struct.pack("<IIQ", FORMAT, MIN_READER, len(payload)) + hashlib.sha256(payload).digest()
    return head + payload


def write_ops_file(path):
    """Writes the table where the crate reads it."""
    pathlib.Path(path).write_text(ops_text())


# ---------------------------------------------------------------------------
# A reading in Python, for tests and the comparison with a kept file: the evaluation of what was written
# ---------------------------------------------------------------------------

def evaluate(affine, length, room):
    c, a, b = affine
    return c + a * length + b * room


def describe(data):
    """The graphs of `data` as the plan holds them (before the bytes): for tests and for hand checks."""
    return [_build_graph(i, g, data) for i, g in enumerate(data["graphs"])]
