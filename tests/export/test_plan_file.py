"""The plan file of issue #710, step 1: what `compile/plan.py` writes from a kept graphs file.

Needs no torch: `plan.py` is loaded by its path. The kept data are made up in this file: a tiny model with
one layer, at the lengths a real kept file has its records (one, two or four). The Rust reader
(`torchnative/rust/plan`) reads the file these data give, `rust/plan/tests/tiny.tnplan`, which this suite holds
byte for byte equal to what the writer writes; `--write-fixture` writes it again.
"""

import copy
import hashlib
import importlib.util
import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import zlib

_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "tests" / "_support")]

import _skip

_PLAN_PY = _REPO_ROOT / "torchnative" / "python" / "torchnative" / "compile" / "plan.py"
_CRATE = _REPO_ROOT / "torchnative" / "rust" / "plan"
_spec = importlib.util.spec_from_file_location("tn_plan_writer", _PLAN_PY)
plan = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = plan
_spec.loader.exec_module(plan)

_MODEL = "L['self']._modules['model']"
_PLACES = [
    "L['kwargs']['input_ids'].size()[1]",                                   # 0  L
    "L['kwargs']['input_ids']",                                             # 1
    f"{_MODEL}._modules['embed_tokens']._parameters['weight']",             # 2
    "L['kwargs']['position_ids']",                                          # 3
    "L['kwargs']['past_key_values'].layers[0].cumulative_length",           # 4
    "L['kwargs']['past_key_values'].layers[0].keys.size()[2]",              # 5  R
    "L['kwargs']['past_key_values'].layers[0].keys",                        # 6
    "L['kwargs']['past_key_values'].layers[0].values.size()[2]",            # 7  R
    "L['kwargs']['past_key_values'].layers[0].values",                      # 8
    f"{_MODEL}._modules['norm']._parameters['weight']",                     # 9
    f"{_MODEL}._modules['rotary_emb']._buffers['inv_freq']",                # 10
]
_F, _I = "torch.float32", "torch.int64"


def _m(shape, dtype=_F):
    return [shape, dtype, "cpu"]


def _nodes(L, R, two_long_records=False):
    """The nodes of the tiny model's graph at length L and room R. An integer that follows a size is written with it."""
    return [
        ["aten.embedding.default", [], {"weight": ["i", 1], "indices": ["i", 0]}, [_m([1, L, 4])], False],
        ["aten.arange.default", [], {"end": L, "device": ["d", "cpu"]}, [_m([L], _I)], False],
        ["torchnative.quantized_linear", [["n", 0], ["c", 0], None], {}, [_m([1, L, 4])], False],
        ["aten.index_copy_.default", [], {"self": ["i", 4], "dim": 2, "index": ["n", 1], "source": ["n", 2]}, [_m([1, 1, R, 4])], False],
        ["aten.slice.Tensor", [["i", 5], 2, 0, L, 1], {}, [_m([1, 1, L, 4])], False],
        ["aten.index_copy_.default", [], {"self": ["n", 4], "dim": 2, "index": ["n", 1], "source": ["n", 2]}, [_m([1, 1, L, 4])], False],
        ["aten.add_.Scalar", [], {"self": ["i", 3], "other": L}, [_m([], _I)], False],
        ["aten._scaled_dot_product_flash_attention_for_cpu.default", [["n", 2], ["n", 2], ["n", 2], 0.0, True], {"scale": 0.5},
         [_m([1, 1, L, 4]), _m([1, 1, L])], True],
        ["aten.mul.Tensor", [], {"self": ["n", 7], "other": ["i", 6]}, [_m([1, 1, L, 4])], False],
        ["aten.view.default", [], {"self": ["n", 8], "size": ["t", 1, L, -1]}, [_m([1, L, 4])], False],
        ["aten.mean.dim", [], {"self": ["n", 9], "dim": ["t", -1], "keepdim": True}, [_m([1, L, 1])], False],
        ["aten.cat.default", [], {"tensors": ["t", ["n", 9], ["n", 9]], "dim": -1}, [_m([1, L, 8])], False],
    ]


def _record(L, R, nodes=None):
    inputs = [_m([1, L], _I), _m([10, 4]), _m([1, L], _I), _m([], _I), _m([1, 1, R, 4]), _m([1, 1, R, 4]), _m([4]), _m([4])]
    return {
        "key": [[0, L], [5, R], [7, R]], "many": True, "numbers": [], "width": None,
        "trace": {"in_place": True, "inputs": inputs, "constants": [[["model.mlp", "qweight"], [4, 4], _F, "cpu"]],
                  "nodes": nodes or _nodes(L, R), "outputs": [["n", 11]]},
    }


# The order of the inputs is that of the tensor places; the integers of the key are the others.
_ORDER = [1, 2, 3, 4, 6, 8, 9, 10]


def _graph(points, edit=None):
    records = [_record(L, R) for L, R in points]
    if edit:
        edit(records)
    varies = (len({p[0] for p in points}) > 1, len({p[1] for p in points}) > 1)
    blend = None if len(points) == 1 else [[0, 5, 7], 0, 1] if all(varies) else [[0, 5, 7], 1 if varies[1] else 0, None]
    # `blend` is [where, x, y]: the index in `where` of the integer that varies, and of a second one
    if len(points) == 2 and varies[1]:
        blend = [[0, 5, 7], 1, None]
    return {"places": list(_PLACES), "conditions": ["len(L['kwargs']) == 7"], "call": [], "layers": ["StaticLayer"],
            "training": [False], "blend": blend, "records": records,
            "answer": ["class", "transformers.modeling_outputs", "CausalLMOutputWithPast",
                       {"logits": ["out", 0], "past_key_values": ["cache"]}]}


def _points(kind):
    return {"plane": [(3, 8), (5, 8), (3, 12), (5, 12)], "line_l": [(3, 8), (5, 8)], "line_r": [(3, 8), (3, 12)],
            "point": [(3, 8)]}[kind]


def _data(kind="plane", edit=None):
    return {"graphs": [_graph(_points(kind), edit)], "drafter": [], "cache": [], "key": "0" * 64}


def _kept_file(data):
    body = zlib.compress(json.dumps(data).encode())
    return plan._KEPT_MAGIC + hashlib.sha256(body).digest() + body


def _refusal(data, error):
    try:
        plan.build_plan(data)
    except plan.PlanRefused as e:
        assert type(e) is error, f"{type(e).__name__}: {e}"
        return e
    raise AssertionError(f"not refused with {error.__name__}")


# ---------------------------------------------------------------------------
# An independent reader of the bytes, for the round trip
# ---------------------------------------------------------------------------

class _Rd:
    def __init__(self, b, p=0):
        self.b, self.p = b, p

    def u(self, f):
        v = struct.unpack_from(f, self.b, self.p)
        self.p += struct.calcsize(f)
        return v[0]

    def aff(self):
        flags, c = self.u("<B"), self.u("<q")
        return (c, self.u("<q") if flags & 1 else 0, self.u("<q") if flags & 2 else 0)

    def shape(self):
        return [self.aff() for _ in range(self.u("<B"))]

    def string(self):
        n = self.u("<I")
        self.p += n
        return self.b[self.p - n:self.p].decode()


_DTYPE = {v: k for k, v in plan.DTYPES.items()}


def _value(r):
    tag = r.u("<B")
    if tag == 0:
        return None
    if tag == 1:
        return bool(r.u("<B"))
    if tag == 2:
        return r.aff()
    if tag == 3:
        return r.u("<d")
    if tag == 4:
        return "dtype:" + _DTYPE[r.u("<B")]
    if tag == 5:
        r.u("<B")
        return "cpu"
    if tag == 6:
        return ("n", r.u("<I"), r.u("<B"))
    if tag in (7, 8):
        return ("i" if tag == 7 else "c", r.u("<I"))
    return [_value(r) for _ in range(r.u("<I"))]


def _read(blob):
    """The plan's header, and each graph as a dict."""
    assert blob[:8] == plan.MAGIC
    format_, minimum, length = struct.unpack_from("<IIQ", blob, 8)
    assert length == len(blob) - 56 and hashlib.sha256(blob[56:]).digest() == blob[24:56]
    graphs, versions, p = [], None, 56
    while p < len(blob):
        tag, (size,) = blob[p:p + 4], struct.unpack_from("<Q", blob, p + 4)
        body = blob[p + 12:p + 12 + size]
        p += 12 + size
        r = _Rd(body)
        if tag == b"LIMT":
            at, n = r.u("<I"), r.u("<I")
            graphs[at]["limits"] = [r.aff() for _ in range(n)]
            assert r.p == len(body)
        elif tag == b"OPVR":
            versions = [(r.u("<H"), r.u("<H")) for _ in range(r.u("<I"))]
        elif tag == b"GRPH":
            g = {"proof": r.u("<B"), "valid": [r.u("<q") for _ in range(4)], "inputs": [], "consts": [], "nodes": []}
            for _ in range(r.u("<I")):
                kind, layer, name = r.u("<B"), r.u("<I"), r.string()
                g["inputs"].append((kind, layer, name, _DTYPE[r.u("<B")], r.shape()))
            for _ in range(r.u("<I")):
                name, enc, dt = r.string(), r.u("<B"), _DTYPE[r.u("<B")]
                g["consts"].append((name, enc, dt, r.shape()))
            for _ in range(r.u("<I")):
                op = plan._BY_NUMBER[r.u("<H")]
                args = {p_[0]: _value(r) for p_ in op.params}
                outs = [(_DTYPE[r.u("<B")], r.shape()) if r.u("<B") else None for _ in range(r.u("<B"))]
                g["nodes"].append((op.name, args, outs))
            g["logits"] = (r.u("<I"), r.u("<B"))
            g["mutated"] = [r.u("<I") for _ in range(r.u("<I"))]
            assert r.p == len(body)
            graphs.append(g)
    return {"format": format_, "minimum": minimum, "versions": versions, "graphs": graphs}


def _at(a, L, R):
    return a[0] + a[1] * L + a[2] * R


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_the_plan_of_a_rectangle_round_trips_and_evaluates_at_every_record():
    data = _data("plane")
    plan_ = _read(plan.build_plan(data))
    assert (plan_["format"], plan_["minimum"]) == (plan.FORMAT, plan.MIN_READER)
    g, = plan_["graphs"]
    assert g["proof"] == 2 and g["valid"] == [3, 5, 8, 12]
    kinds = [i[0] for i in g["inputs"]]
    assert kinds == [plan.TOKENS, plan.WEIGHT, plan.POSITIONS, plan.CACHE_POSITION, plan.CACHE_KEYS, plan.CACHE_VALUES,
                     plan.WEIGHT, plan.BUFFER]
    assert g["inputs"][1][2] == "model.embed_tokens.weight" and g["inputs"][7][2] == "model.rotary_emb.inv_freq"
    assert [i[1] for i in g["inputs"][3:6]] == [0, 0, 0] and g["inputs"][0][1] == 0xFFFFFFFF
    assert g["consts"][0][:3] == ("model.mlp.qweight", plan.QUANTISED, "float32")
    # every node, at every record: the same op, the arguments the kept file gave, and the shapes it recorded
    for record, (L, R) in zip(data["graphs"][0]["records"], _points("plane")):
        nodes = record["trace"]["nodes"]
        assert len(nodes) == len(g["nodes"]) == 12
        for (over, args, kwargs, metas, _), (name, plan_args, outs) in zip(nodes, g["nodes"]):
            assert plan._BY_OVERLOAD[over].name == name
            assert [[_at(d, L, R) for d in o[1]] for o in outs] == [m[0] for m in metas]
            for key, given in kwargs.items():
                if isinstance(given, int) and not isinstance(given, bool):
                    assert _at(plan_args[key], L, R) == given
        assert [[_at(d, L, R) for d in s] for s in (i[4] for i in g["inputs"])] == [m[0] for m in record["trace"]["inputs"]]
    assert g["logits"] == (11, 0)
    # the keys, the values (written through the slice, a view) and the position of the cache
    assert g["mutated"] == [3, 4, 5]
    assert plan_["versions"] == sorted({(op.number, 1) for op in plan.OPS if op.name in {
        "embedding", "arange", "quantized_linear", "index_copy_inplace", "slice", "add_scalar_inplace", "attention", "mul",
        "view", "mean_dim", "cat"}})


def _graph_with(kind, *conditions):
    data = _data(kind)
    data["graphs"][0]["conditions"] += conditions
    return _read(plan.build_plan(data))["graphs"][0]


def _serves(g, L, R):
    return all(_at(d, L, R) >= 0 for d in g["limits"])


def test_a_graph_is_used_where_its_conditions_on_sizes_hold():
    tokens, keys = _PLACES[1], _PLACES[6]
    g = _graph_with("plane", f"2 <= {tokens}.size()[1]", f"{keys}.size()[2] > {tokens}.size()[1]",
                    f"{keys}.stride()[1] == 4*{keys}.size()[2]", f"{_PLACES[2]}.size()[0] == 10")
    assert g["valid"] == [3, 5, 8, 12]
    for L, R, want in ((2, 3, True), (500, 4096, True), (1, 8, False), (8, 8, False), (7, 8, True)):
        assert _serves(g, L, R) == want, (L, R)
    # an integer that no record varied stays what it was
    line = _graph_with("line_r")
    assert _serves(line, 3, 999) and not _serves(line, 4, 999) and not _serves(line, 2, 8)
    point = _graph_with("point")
    assert _serves(point, 3, 8) and not _serves(point, 3, 9)
    # a condition of another form: only the recorded range is left
    for text in (f"{tokens}.size()[1] % 2 == 1", f"{tokens}.numel() <= 7", f"2 <= L['other'].size()[0]"):
        assert "limits" not in _graph_with("plane", text), text
    try:
        _graph_with("plane", f"4 <= {tokens}.size()[1]")
    except plan.RecordsDiffer:
        pass
    else:
        raise AssertionError("a record outside the conditions of its graph was written")


def test_integers_follow_the_length_and_the_room_as_far_as_the_records_prove():
    nodes = _read(plan.build_plan(_data("plane")))["graphs"][0]["nodes"]
    assert nodes[1][1]["end"] == (0, 1, 0)                        # arange(L)
    assert nodes[4][1]["end"] == (0, 1, 0)                        # slice end
    assert nodes[6][1]["other"] == (0, 1, 0)                      # add_(position, L)
    assert nodes[9][1]["size"] == [(1, 0, 0), (0, 1, 0), (-1, 0, 0)]
    assert nodes[3][2][0][1][2] == (0, 0, 1)                      # the keys' room
    assert nodes[0][1]["padding_idx"] == (-1, 0, 0)               # a default, written out
    # two records that differ in the room: a line in R, and L is constant
    line = _read(plan.build_plan(_data("line_r")))["graphs"][0]
    assert line["proof"] == 1 and line["valid"] == [3, 3, 8, 12]
    assert line["nodes"][1][1]["end"] == (3, 0, 0) and line["nodes"][3][2][0][1][2] == (0, 0, 1)
    # in L: a line in L, the room constant
    line = _read(plan.build_plan(_data("line_l")))["graphs"][0]
    assert line["proof"] == 1 and line["valid"] == [3, 5, 8, 8]
    assert line["nodes"][1][1]["end"] == (0, 1, 0) and line["nodes"][3][2][0][1][2] == (8, 0, 0)
    # one record: constants only, and valid for exactly its length and room
    one = _read(plan.build_plan(_data("point")))["graphs"][0]
    assert one["proof"] == 0 and one["valid"] == [3, 3, 8, 8]
    assert one["nodes"][1][1]["end"] == (3, 0, 0) and one["nodes"][3][2][0][1][2] == (8, 0, 0)
    assert all(d[1] == 0 and d[2] == 0 for i in one["inputs"] for d in i[4])


def test_an_integer_with_a_constant_and_a_slope_is_fitted():
    def edit(records):
        for rec, (L, R) in zip(records, _points("plane")):
            rec["trace"]["nodes"][1][2]["end"] = 2 * L + R - 5

    nodes = _read(plan.build_plan(_data("plane", edit)))["graphs"][0]["nodes"]
    assert nodes[1][1]["end"] == (-5, 2, 1)


def test_an_integer_that_is_not_on_the_line_or_the_plane_is_refused_by_name():
    def half(records):   # 2 at L=3, 3 at L=5: not a whole step
        for rec, v in zip(records, (2, 3)):
            rec["trace"]["nodes"][1][2]["end"] = v

    assert "not a whole step" in str(_refusal(_data("line_l", half), plan.NotAffine))

    def bent(records):   # a product: the fourth corner is not on the plane of the others
        for rec, (L, R) in zip(records, _points("plane")):
            rec["trace"]["nodes"][1][2]["end"] = L * R

    assert "not on a plane" in str(_refusal(_data("plane", bent), plan.NotAffine))

    def ratio(records):  # L/R at the corners is no integer step
        for rec, (L, R) in zip(records, _points("plane")):
            rec["trace"]["nodes"][1][2]["end"] = 1 if R == 8 else 2 if L == 3 else 3

    _refusal(_data("plane", ratio), plan.NotAffine)

    def other_float(records):
        records[1]["trace"]["nodes"][7][2]["scale"] = 0.25

    _refusal(_data("plane", other_float), plan.NotAffine)


def test_records_that_are_not_one_program_are_refused():
    three = _data("plane")
    three["graphs"][0]["records"] = three["graphs"][0]["records"][:3]
    _refusal(three, plan.RecordsDiffer)

    def other_op(records):
        records[1]["trace"]["nodes"][7][0] = "aten.silu.default"
        records[1]["trace"]["nodes"][7][1:3] = [[["n", 2]], {}]
        records[1]["trace"]["nodes"][7][3] = [_m([1, 1, 3, 4])]

    _refusal(_data("plane", other_op), plan.RecordsDiffer)

    def shorter(records):
        del records[1]["trace"]["nodes"][-1]

    _refusal(_data("plane", shorter), plan.RecordsDiffer)
    _refusal({"graphs": [_graph([(3, 8), (3, 8)])], "drafter": []}, plan.RecordsDiffer)
    no_blend = _data("plane")
    no_blend["graphs"][0]["blend"] = None
    _refusal(no_blend, plan.RecordsDiffer)


def test_an_operation_outside_the_table_is_refused_with_its_name_and_count():
    def edit(records):
        for rec in records:
            rec["trace"]["nodes"][10] = ["aten.gelu.default", [], {"self": ["n", 9]}, [_m([1, 3, 4])], False]
            rec["trace"]["nodes"][9] = ["aten.tanh.default", [["n", 8]], {}, [_m([1, 3, 4])], False]
    data = _data("plane", edit)
    data["graphs"].append(copy.deepcopy(data["graphs"][0]))
    error = _refusal(data, plan.OpNotInPlan)
    assert error.counts == {"aten.gelu.default": 2, "aten.tanh.default": 2}, error.counts
    assert str(error) == "OpNotInPlan: aten.gelu.default x2, aten.tanh.default x2"
    assert [type(p).__name__ for p in plan.scan(data)] == ["OpNotInPlan"]


def test_an_argument_the_table_does_not_know_is_refused():
    def extra(records):
        for rec in records:
            rec["trace"]["nodes"][1][2]["pin_memory"] = False

    assert "no argument 'pin_memory'" in str(_refusal(_data("plane", extra), plan.ArgumentNotInPlan))

    def missing(records):
        for rec in records:
            del rec["trace"]["nodes"][1][2]["end"]

    assert "misses 'end'" in str(_refusal(_data("plane", missing), plan.ArgumentNotInPlan))

    def layout(records):
        for rec in records:
            rec["trace"]["nodes"][1][2]["layout"] = ["s", "strided"]

    _refusal(_data("plane", layout), plan.ArgumentNotInPlan)

    def wrong_type(records):
        for rec in records:
            rec["trace"]["nodes"][9][2]["size"] = 7

    assert "is int, not ints" in str(_refusal(_data("plane", wrong_type), plan.ArgumentNotInPlan))

    def too_many(records):
        for rec in records:
            rec["trace"]["nodes"][4][1] = [["i", 5], 2, 0, 3, 1, 9]

    _refusal(_data("plane", too_many), plan.ArgumentNotInPlan)


def test_a_device_or_dtype_outside_the_lists_is_refused_with_counts():
    def device(records):
        for rec in records:
            rec["trace"]["nodes"][1][2]["device"] = ["d", "cuda:0"]

    error = _refusal(_data("plane", device), plan.DeviceNotInPlan)
    assert error.counts == {"cuda:0": 1}

    def meta_device(records):
        for rec in records:
            rec["trace"]["inputs"][1][2] = "mps"

    assert _refusal(_data("plane", meta_device), plan.DeviceNotInPlan).counts == {"mps": 1}

    def dtype(records):
        for rec in records:
            rec["trace"]["nodes"][0][3][0][1] = "torch.complex64"

    assert _refusal(_data("plane", dtype), plan.DtypeNotInPlan).counts == {"complex64": 1}

    def cast(records):
        for rec in records:
            rec["trace"]["nodes"][2][1] = [["n", 0], ["c", 0], None]
            rec["trace"]["nodes"].insert(3, ["aten._to_copy.default", [["n", 2]], {"dtype": ["y", "float8_e4m3fn"], "device": None},
                                             [_m([1, 3, 4])], False])

    _refusal(_data("plane", cast), plan.DtypeNotInPlan)


def test_an_input_that_is_none_of_the_kinds_is_refused_by_name():
    def place(data, at, text):
        data["graphs"][0]["places"][at] = text
        return data

    error = _refusal(place(_data(), 3, "L['kwargs']['some_extra_tensor']"), plan.InputNotClassified)
    assert "some_extra_tensor" in str(error) and "input 2" in str(error)
    _refusal(place(_data(), 9, "L['self']._modules['x'].weight_scale"), plan.InputNotClassified)

    batch = _data()
    for rec in batch["graphs"][0]["records"]:
        rec["trace"]["inputs"][0][0] = [2, rec["trace"]["inputs"][0][0][1]]
    assert "batch of 2" in str(_refusal(batch, plan.InputNotClassified))

    nocache = _data()
    nocache["graphs"][0]["places"] = [p for i, p in enumerate(_PLACES) if i not in (4, 5, 6, 7, 8)]
    for rec in nocache["graphs"][0]["records"]:
        rec["key"] = [[0, rec["key"][0][1]]]
        del rec["trace"]["inputs"][3:6]
    _refusal(nocache, plan.CacheNotInPlan)


def test_a_cache_of_other_layers_a_drafter_and_outputs_that_are_not_the_logits_are_refused():
    sliding = _data()
    sliding["graphs"][0]["layers"] = ["StaticSlidingWindowLayer"]
    _refusal(sliding, plan.CacheNotInPlan)
    drafted = _data()
    drafted["drafter"] = [copy.deepcopy(drafted["graphs"][0])]
    _refusal(drafted, plan.CacheNotInPlan)
    answer = _data()
    answer["graphs"][0]["answer"] = ["tuple", ["out", 0]]
    _refusal(answer, plan.OutputsNotInPlan)
    more = _data()
    more["graphs"][0]["answer"][-1]["hidden_states"] = ["out", 1]
    _refusal(more, plan.OutputsNotInPlan)
    numbers = _data()
    for rec in numbers["graphs"][0]["records"]:
        rec["numbers"] = [[1, 5]]
    _refusal(numbers, plan.OutputsNotInPlan)
    outputs = _data("plane")
    outputs["graphs"][0]["records"][0]["trace"]["nodes"][7][3] = [_m([1, 1, 3, 4])]
    _refusal(outputs, plan.OutputsNotInPlan)


def test_a_reference_to_a_later_node_or_a_missing_input_is_refused():
    def forward(records):
        for rec in records:
            rec["trace"]["nodes"][2][1][0] = ["n", 5]

    _refusal(_data("plane", forward), plan.NotAKeptFile)

    def missing(records):
        for rec in records:
            rec["trace"]["nodes"][0][2]["indices"] = ["i", 40]

    _refusal(_data("plane", missing), plan.NotAKeptFile)


def test_a_kept_file_that_is_damaged_is_refused_and_a_good_one_is_written():
    data = _data("plane")
    blob = _kept_file(data)
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        kept, out = folder / "kept.bin", folder / "sub" / "out.tnplan"
        kept.write_bytes(blob)
        size = plan.write_plan(kept, out)
        assert out.read_bytes() == plan.build_plan(data) and size == out.stat().st_size
        assert not list(out.parent.glob("*.part"))
        for name, raw in (("magic", b"x" + blob[1:]), ("cut", blob[:-5]), ("hash", blob[:60] + bytes([blob[60] ^ 1]) + blob[61:]),
                          ("empty", b""), ("junk", plan._KEPT_MAGIC + bytes(32) + b"not zlib")):
            kept.write_bytes(raw)
            try:
                plan.write_plan(kept, folder / "none.tnplan")
            except plan.NotAKeptFile:
                pass
            else:
                raise AssertionError(f"a kept file with a bad {name} was read")
        assert not (folder / "none.tnplan").exists()
        records_as_text = copy.deepcopy(data)
        graph = records_as_text["graphs"][0]
        graph["records"] = [json.dumps(r) for r in graph["records"]]   # the file of the kept module writes them so
        assert plan.build_plan(records_as_text) == plan.build_plan(data)


def test_the_file_is_exactly_what_it_says_and_a_newer_reader_number_is_not_needed():
    blob = plan.build_plan(_data("plane"))
    assert blob[:8] == b"TNPLAN\r\n"
    format_, minimum, length = struct.unpack_from("<IIQ", blob, 8)
    assert (format_, minimum, length) == (1, 1, len(blob) - 56) and blob[24:56] == hashlib.sha256(blob[56:]).digest()
    assert plan.build_plan(_data("plane")) == blob           # deterministic
    tags, p = [], 56
    while p < len(blob):
        tags.append(blob[p:p + 4])
        p += 12 + struct.unpack_from("<Q", blob, p + 4)[0]
    assert tags == [b"OPVR", b"GRPH", b"LIMT"] and p == len(blob)
    text = blob.decode("latin-1")
    for word in ("aten.", "StaticLayer", "torch.", "transformers", "CausalLM", "L['kwargs']", "training"):
        assert word not in text, word


def test_the_table_is_closed_typed_and_the_same_in_the_crate():
    assert len({op.number for op in plan.OPS}) == len({op.name for op in plan.OPS}) == len(plan.OPS) >= 29
    assert all(op.number > 0 and op.version >= 1 for op in plan.OPS)
    for op in plan.OPS:
        assert all(t in plan.TYPES for _, t, _ in op.params), op.name
        # a parameter that has no default comes before every one that has, apart from those after `*`
        required = [d is plan.REQUIRED for _, _, d in op.params[:op.kwonly]]
        assert required == sorted(required, reverse=True), op.name
    assert (_CRATE / "ops.txt").read_text() == plan.ops_text(), "run: python tests/export/test_plan_file.py --write-ops"
    # what a write is, and what a view is, names a parameter
    assert {op.effect.split(":")[0] for op in plan.OPS} == {"none", "view", "maybe_view", "write"}
    assert len(plan.DTYPES) == len(set(plan.DTYPES.values())) and list(plan.DEVICES) == ["cpu"]


def test_the_fixture_of_the_crate_is_what_the_writer_writes():
    assert (_CRATE / "tests" / "tiny.tnplan").read_bytes() == plan.build_plan(_data("plane")), (
        "run: python tests/export/test_plan_file.py --write-fixture")


def test_the_writer_imports_no_torch():
    code = ("import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('p', {str(_PLAN_PY)!r})\n"
            "m = importlib.util.module_from_spec(spec); sys.modules['p'] = m; spec.loader.exec_module(m)\n"
            "assert 'torch' not in sys.modules and 'torchnative' not in sys.modules\n")
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


if __name__ == "__main__":
    if "--write-fixture" in sys.argv:
        (_CRATE / "tests").mkdir(exist_ok=True)
        (_CRATE / "tests" / "tiny.tnplan").write_bytes(plan.build_plan(_data("plane")))
        raise SystemExit(0)
    if "--write-ops" in sys.argv:
        plan.write_ops_file(_CRATE / "ops.txt")
        raise SystemExit(0)
    only = sys.argv[1:]
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and (not only or any(o in n for o in only))]
    raise SystemExit(1 if _skip.run_tests(tests, suite="test_plan_file") else 0)
