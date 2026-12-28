"""Compiled graphs kept between two starts of an app (issue #639).

`in_background(model, cache_dir=...)` writes what its compile found out into one file in
that folder, and the next start reads it instead of compiling. The file is data: operators
and their arguments, the names of the weights they read, sizes, and the conditions under
which a graph may answer a call, as Dynamo worded them. Nothing in it is run. A condition is
read by `_Reader`, which knows comparisons, sizes and attributes and nothing else.

Nothing is guessed. What this module cannot put into data, or a condition of a kind it does
not know, means that nothing is kept, with the reason in the log; and before anything is
written, each graph read back from its own data has answered a call beside the original
with the same bits. What does not fit when a file is read means a compile, as without one.
"""

import ast
import collections
import copy
import functools
import hashlib
import importlib
import json
import logging
import math
import operator
import os
import pathlib
import platform
import re
import sys
import tempfile
import threading
import zlib

logger = logging.getLogger("torchnative.compile")

_FORMAT = 3
_MAGIC = b"torchnative graphs\n"
_PREFIX = "torchnative-graphs-"
#: What a file may hold at most, packed and unpacked. Gemma 4 E4B with a drafter is far below both.
_MOST_PACKED, _MOST = 64 << 20, 1 << 30

from .drafting import cache_name


class NotKept(Exception):
    """Why a graph cannot be kept, or a file not used."""


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------

_COMPARE = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Is: operator.is_, ast.IsNot: operator.is_not,
}
_ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv}


class _Reader:
    """Turns an expression as Dynamo writes it (`L['kwargs']['x'].size()[1] <= 8`) into a function of the
    call's locals. Names other than `L` and `torch`'s dtypes, calls other than `size`, `stride`, `len`,
    `hasattr` and `set.__contains__`, and double-underscore attributes other than two are refused."""

    def read(self, text):
        try:
            return self._node(ast.parse(text, mode="eval").body)
        except (SyntaxError, RecursionError, ValueError, NotKept) as error:
            raise NotKept(f"the condition {text[:160]!r} cannot be read: {error}") from None

    def _node(self, node):
        kind = type(node)
        if kind is ast.Constant:
            value = node.value
            return lambda loc: value
        if kind is ast.Name and node.id == "L":
            return lambda loc: loc
        if kind is ast.Subscript:
            held, key = self._node(node.value), self._constant(node.slice)
            return lambda loc: held(loc)[key]
        if kind is ast.Attribute:
            if type(node.value) is ast.Name and node.value.id == "torch":
                return self._dtype(node.attr)
            if node.attr.startswith("__") and node.attr not in ("__class__", "__dict__"):
                raise NotKept(f"a condition reads {node.attr}")
            held, name = self._node(node.value), node.attr
            return lambda loc: getattr(held(loc), name)
        if kind is ast.Call and not node.keywords:
            if type(node.func) is ast.Attribute and node.func.attr in ("size", "stride") and not node.args:
                held, name = self._node(node.func.value), node.func.attr
                return lambda loc: getattr(held(loc), name)()
            if type(node.func) is ast.Name and node.func.id == "len" and len(node.args) == 1:
                held = self._node(node.args[0])
                return lambda loc: len(held(loc))
            if type(node.func) is ast.Name and node.func.id == "hasattr" and len(node.args) == 2:
                held, name = self._node(node.args[0]), self._constant(node.args[1])
                return lambda loc: hasattr(held(loc), name)
            if type(node.func) is ast.Name and node.func.id == "set" and not node.args:
                return lambda loc: set()  # how Python writes an empty one
            if ast.unparse(node.func) == "set.__contains__" and len(node.args) == 2:
                held, key = self._node(node.args[0]), self._constant(node.args[1])
                return lambda loc: key in held(loc)
        if kind is ast.Compare and all(type(op) in _COMPARE for op in node.ops):
            terms, ops = [self._node(n) for n in (node.left, *node.comparators)], [_COMPARE[type(op)] for op in node.ops]
            if len(ops) == 1:
                (a, b), (op,) = terms, ops
                return lambda loc: op(a(loc), b(loc))
            return lambda loc: all(op(a(loc), b(loc)) for op, a, b in zip(ops, terms, terms[1:]))
        if kind is ast.BinOp and type(node.op) in _ARITHMETIC:
            a, b, op = self._node(node.left), self._node(node.right), _ARITHMETIC[type(node.op)]
            return lambda loc: op(a(loc), b(loc))
        if kind is ast.UnaryOp and type(node.op) in (ast.Not, ast.USub):
            held = self._node(node.operand)
            return (lambda loc: not held(loc)) if type(node.op) is ast.Not else (lambda loc: -held(loc))
        if kind in (ast.Set, ast.Tuple, ast.List):
            value = {ast.Set: set, ast.Tuple: tuple, ast.List: list}[kind](self._constant(n) for n in node.elts)
            return lambda loc: value
        raise NotKept(f"a condition holds {kind.__name__}")

    @staticmethod
    def _constant(node):
        value = ast.literal_eval(node)
        if type(value) not in (int, str):
            raise NotKept("a key that is neither a number nor a string")
        return value

    @staticmethod
    def _dtype(name):
        import torch

        value = getattr(torch, name, None)
        if not isinstance(value, torch.dtype):
            raise NotKept(f"torch.{name} in a condition")
        return lambda loc: value


_CLASS = r"(type\(L\['self'\]\S*\)|L\['self'\]\S*\.__class__)"
#: Conditions that are not kept because something else answers them: the key of the file (code, types,
#: modules, globals and defaults are those of the same versions), `KeptGraph.fits` (tensors, the cache,
#: the global state), or because they are Dynamo's notes to itself on tensors.
_ANSWERED = re.compile(
    r"___check_(type|obj)_id\(|check_tensor\(|check_no_aliasing\(|not ___dict_contains\(|___dict_contains\("
    r"|hasattr\(.*, '_dynamo_\w+'\) == False$|___check_torch_function_mode_stack\(\)|___check_global_state\(\)"
    r"|utils_device\.CURRENT_DEVICE == None|torch\._functorch\.aot_autograd\.utils\.top_saved_tensors_hooks ids == None"
    r"|(not |len\()?(hasattr\()?(G\[|L\['func'\]|dict\(type\()|not L\['args'\]$|len\(L\['args'\]\) == 1$"
    r"|L\['kwargs'\]\['(?:cache|past_key_values)'\]\.layers\[\d+\]\.device == device\(type='cpu'\)$"
    # Classes of modules are in the key.
    rf"|{_CLASS} is {_CLASS}$|{_CLASS}\.__name__ == '\w+'$"
    # Names of modules and of the config are in the key, those of the arguments in `KeptGraph.call`.
    r"|list\(dict\.keys\("
    # What names no argument at all: the modules of the same versions.
    r"|(?!.*\bL\[).*\bG\['"
    # Hooks: `KeptGraph.fits` allows transformers' own for hidden states, which a kept graph returns itself.
    r"|.*\._output_capturing_hooks_installed\b|.*\._forward(_pre)?_hooks\b"
)


def _conditions(manager):
    """The conditions of a guard manager that a call has to meet, as text."""
    parts = []

    def walk(node):
        for guard in node.get_leaf_guards():
            parts.extend(guard.verbose_code_parts())
        for child in node.get_child_managers():
            walk(child)
        for key in getattr(node, "get_key_value_managers", dict)().values():
            for child in key:
                if child is not None:
                    walk(child)

    walk(manager.root)
    for guard in manager.root.get_epilogue_lambda_guards():
        parts.extend(guard.verbose_code_parts())
    read, kept = _Reader(), {}
    for part in parts:
        text = _as_method(part.split("  #")[0].strip())
        if text in kept or _ANSWERED.match(text):
            continue
        read.read(text)
        kept[text] = None
    return list(kept)


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------

def _pack(value, names={}):
    """A literal of a record as JSON. Lists hold a letter first, so that no two kinds look alike.
    `names` says where in the model a weight hangs that is no tensor (`_names`)."""
    import torch

    kind = type(value)
    if value is None or kind in (bool, int, str):
        return value
    if kind is float:
        return value if math.isfinite(value) else ["f", repr(value)]
    if kind in (list, tuple):
        return ["l" if kind is list else "t", *(_pack(v, names) for v in value)]
    if kind is torch._C.CaptureValue:
        return [value.kind[0], value.index, value.output] if value.output else [value.kind[0], value.index]
    if kind is torch.device:
        return ["d", str(value)]
    for letter, wanted in (("y", torch.dtype), ("m", torch.memory_format), ("s", torch.layout)):
        if isinstance(value, wanted):
            return [letter, str(value).removeprefix("torch.")]
    if id(value) in names:
        return ["w", *names[id(value)]]
    raise NotKept(f"a record holds a {kind.__module__}.{kind.__qualname__}")


def _unpack(value, model):
    import torch

    if type(value) is not list:
        return value
    letter, rest = value[0], value[1:]
    if letter in ("i", "c", "n"):
        return torch._C._capture_value({"i": "input", "c": "const", "n": "node"}[letter], *rest)
    if letter in ("l", "t"):
        return [_unpack(v, model) for v in rest] if letter == "l" else tuple([_unpack(v, model) for v in rest])
    if letter == "w":
        held = vars(model.get_submodule(rest[0]))[rest[1]]
        if not _is_packed(held):
            raise NotKept(f"{rest[0]}.{rest[1]} is no packed weight")
        return held
    if letter == "f":
        return {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}[rest[0]]
    if letter == "d":
        return torch.device(rest[0])
    found = getattr(torch, rest[0])
    if not isinstance(found, {"y": torch.dtype, "m": torch.memory_format, "s": torch.layout}[letter]):
        raise NotKept(f"torch.{rest[0]} is not what the file calls it")
    return found


def _meta(d):
    return [d["shape"], d["dtype"], d["device"]]


def _unmeta(m):
    return {"shape": m[0], "dtype": m[1], "device": m[2]}


def _pack_trace(trace, names):
    graph = trace.graph()
    constants = []
    for value in trace.constant_values:
        name = names.get(id(value))
        if name is None:
            raise NotKept("a record holds a tensor that is no weight of the model")
        constants.append(name)
    return {
        "in_place": trace.in_place,
        "inputs": [_meta(d) for d in graph["placeholders"]],
        "constants": [[name, *_meta(d)] for name, d in zip(constants, graph["constants"])],
        "nodes": [
            [n["op"], [_pack(a, names) for a in n["args"]], {k: _pack(v, names) for k, v in n["kwargs"].items()},
             [None if o is None else _meta(o) for o in n["outputs"]], n["sequence"]]
            for n in graph["nodes"]
        ],
        "outputs": [_pack(v) for v in graph["outputs"]],
    }


def _unpack_trace(data, model):
    import torch

    graph = {
        "placeholders": [_unmeta(m) for m in data["inputs"]],
        "constants": [_unmeta(m[1:]) for m in data["constants"]],
        "nodes": [
            {"op": op, "args": [_unpack(a, model) for a in args], "kwargs": {k: _unpack(v, model) for k, v in kwargs.items()},
             "outputs": [None if o is None else _unmeta(o) for o in outputs], "sequence": sequence}
            for op, args, kwargs, outputs, sequence in data["nodes"]
        ],
        "outputs": [_unpack(v, model) for v in data["outputs"]],
    }
    constants = [getattr(model.get_submodule(name[0]), name[1]) for name, *_ in data["constants"]]
    return torch._C._capture_restore(graph, constants, in_place=data["in_place"])


def _is_packed(value):
    """Whether this is a weight whose integers stay in the model's file, which is no tensor."""
    import torch

    kind = getattr(torch._C, "_PackedIntegers", None)
    return kind is not None and type(value) is kind


def _names(model):
    """Where each weight of the model hangs, by `id`."""
    import torch

    return {
        id(value): [name, key]
        for name, module in model.named_modules()
        for key, value in (*module._parameters.items(), *module._buffers.items(), *vars(module).items())
        if isinstance(value, torch.Tensor) or _is_packed(value)
    }


# ---------------------------------------------------------------------------
# The answer
# ---------------------------------------------------------------------------

def _pack_answer(value, cache, args, outs):
    """What a call returned, in terms of the cache, the graph's inputs and its outputs."""
    import torch
    from transformers.utils import ModelOutput

    pack = functools.partial(_pack_answer, cache=cache, args=args, outs=outs)
    if value is cache and value is not None:
        return ["cache"]
    if value is None or type(value) in (bool, int, str):
        return ["value", value]
    if isinstance(value, torch.Tensor):
        for word, held in (("out", outs), ("arg", args)):
            for i, one in enumerate(held):
                if one is value:
                    return [word, i]
        raise NotKept("the answer holds a tensor that is not one of the graph's")
    kind = type(value)
    if kind in (tuple, list):
        return [kind.__name__, *map(pack, value)]
    if kind is dict and all(type(k) is str for k in value):
        return ["dict", {k: pack(v) for k, v in value.items()}]
    if isinstance(value, ModelOutput) or (
            isinstance(value, collections.UserDict) and vars(value).keys() == {"data"} and all(type(k) is str for k in value)):
        if _class(kind.__module__, kind.__qualname__) is not kind:
            raise NotKept(f"no class {kind.__qualname__} in {kind.__module__}")
        return ["class", kind.__module__, kind.__qualname__, {k: pack(v) for k, v in value.items()}]
    raise NotKept(f"the answer holds a {kind.__qualname__}")


def _class(module, name):
    """A class by name that may be an answer or a part of one: transformers' outputs, and dicts that are `UserDict`s."""
    from transformers.utils import ModelOutput

    kind = None
    if module == "collections" or module.startswith("transformers."):
        kind = getattr(importlib.import_module(module), name, None)
    if not (isinstance(kind, type) and issubclass(kind, (ModelOutput, collections.UserDict))):
        raise NotKept(f"{module}.{name} is no answer of a model")
    return kind


def _read_answer(data):
    """The other way: a function of the cache, the inputs and the outputs."""
    word, *rest = data
    if word == "cache":
        return lambda cache, args, outs: cache
    if word == "value":
        return lambda cache, args, outs: rest[0]
    if word == "out":
        return lambda cache, args, outs: outs[rest[0]]
    if word == "arg":
        return lambda cache, args, outs: args[rest[0]]
    if word in ("tuple", "list"):
        kind, parts = {"tuple": tuple, "list": list}[word], [_read_answer(d) for d in rest]
        return lambda cache, args, outs: kind([p(cache, args, outs) for p in parts])
    if word not in ("dict", "class"):
        raise NotKept(f"an answer of {word!r}")
    parts = {k: _read_answer(d) for k, d in rest[-1].items()}
    if word == "dict":
        return lambda cache, args, outs: {k: p(cache, args, outs) for k, p in parts.items()}
    kind = _class(*rest[:2])
    if issubclass(kind, collections.UserDict):
        return lambda cache, args, outs: kind({k: p(cache, args, outs) for k, p in parts.items()})
    return lambda cache, args, outs: kind(**{k: p(cache, args, outs) for k, p in parts.items()})


# ---------------------------------------------------------------------------
# A graph
# ---------------------------------------------------------------------------

def _as_method(text):
    """What Dynamo writes of a `forward` in a wrapper that takes `*args` alone, as of one that takes `self`.
    transformers has had both since 5.24, whose outermost wrapper renames an argument."""
    return text.replace("L['args'][0]", "L['self']")


def _own(loc):
    """The locals of a call, in the same way."""
    if "self" in loc or not loc.get("args"):
        return loc
    first, *more = loc["args"]
    return {**loc, "self": first, "args": tuple(more)}


_LAYER = r"L\['kwargs'\]\['(?:cache|past_key_values)'\]\.layers\[(\d+)\]"
#: The parts of a call that are read for every token, with where they are.
_WEIGHT = re.compile(r"L\['self'\]((?:\._modules\['[^']+'\])*)\.(_parameters|_buffers)\['([^']+)'\]")
_ATTRIBUTE = re.compile(r"L\['self'\]((?:\._modules\['[^']+'\])*)\.((?!__)[A-Za-z_]\w*) (==|is) ([^\[\]()]+)")
_NO_WEIGHT = re.compile(_WEIGHT.pattern + " is None")
_ONE_OBJECT = re.compile(r"L\['self'\]((?:\._modules\['[^']+'\])*)\.(\w+) is L\['self'\]((?:\._modules\['[^']+'\])*)\.(\w+)")
_IN_LAYER = re.compile(_LAYER + r"\.(\w+)(?:\.size\(\)\[(\d+)\])?")
#: Depends on sizes and strides alone, and not on those of a tensor that `fits` does not look at.
_OF_SIZES = re.compile(r"L\['kwargs'\].*\.(size|stride)\(\)")


def _flat(kwargs):
    """The arguments of a call apart from the cache; masks may come as one for each kind of layer. Those are in the
    order of their names: transformers makes that dict from a set, whose order differs from one process to the next."""
    for name, value in kwargs.items():
        if name in ("cache", "past_key_values"):
            continue
        if type(value) is dict:
            for key, item in sorted(value.items(), key=lambda held: str(held[0])):
                if type(item) is tuple:  # the keys and values of a kind of layer, for a drafter
                    for i, one in enumerate(item):
                        yield (name, key, i), one
                else:
                    yield (name, key), item
        else:
            yield (name,), value


def _lies(tensor):
    """How a tensor lies in memory: "tensor" in the order of its sizes, "slice" for the first part along one
    axis of one that does, and None for any other."""
    base = tensor._base
    if base is None:
        return "tensor" if tensor.is_contiguous() else None
    if (tensor.dim() == base.dim() and base.is_contiguous() and tensor.stride() == base.stride() and not tensor.storage_offset()
            and sum(a != b for a, b in zip(tensor.shape, base.shape)) <= 1):
        return "slice"
    return "tensor" if tensor.is_contiguous() else None


def _call_of(kwargs):
    """What of a call has to be the same: the names, and the values of what is no tensor."""
    import torch

    found = []
    for name, value in _flat(kwargs):
        if isinstance(value, torch.Tensor):
            found.append([list(name), "slice" if len(name) == 3 and _lies(value) == "slice" else "tensor", str(value.dtype)])
        elif value is None or type(value) in (bool, int, float, str):
            found.append([list(name), "value", type(value).__name__, value])
        else:
            raise NotKept(f"the argument {'.'.join(name)} is a {type(value).__qualname__}")
    return found


def _holding(cache):
    """The layers with keys and values of their own. Newer transformers put a `DummyLayer` where a layer
    reads those of another one (Gemma 4)."""
    return [layer for layer in getattr(cache, "layers", ()) if type(layer).__name__ != "DummyLayer"]


def _kinds(cache):
    """The classes of a cache's layers; None for a layer that a graph cannot be sure of."""
    from transformers import cache_utils

    from .half import is_static

    empty = getattr(cache_utils, "DummyLayer", None)
    return [
        type(layer).__name__
        if (is_static(layer) and layer.is_initialized and not vars(layer).keys() & _METHODS)
        or (type(layer) is empty and vars(layer) == {"is_initialized": True, "keys": None, "values": None}) else None
        for layer in getattr(cache, "layers", ())]


def _tensors(kwargs, cache):
    import torch

    found = [value for _, value in _flat(kwargs) if isinstance(value, torch.Tensor)]
    for layer in _holding(cache):
        found += [layer.keys, layer.values, layer.cumulative_length]
    return found


def _process():
    """What the whole process shares and a graph depends on: hooks on all modules, and the functions that
    transformers looks up by name for attention and its masks. A user can change both."""
    from torch.nn.modules import module
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    return [bool(module._has_any_global_hook())] + [
        x for table in (ALL_ATTENTION_FUNCTIONS, ALL_MASK_ATTENTION_FUNCTIONS)
        for x in (dict(table._local_mapping), table._global_mapping.get("sdpa"))]


class KeptGraph:
    """One graph read from data, on the weights of `model`."""

    def __init__(self, data, model):
        from . import _Record, _replay_backend

        self.model = model
        self.call, self.layers = data["call"], data["layers"]
        read = _Reader()
        # Most places and conditions name a module, and the modules are found once: `fits` looks whether
        # each still has the modules inside that it had.
        def module(path):
            return model.get_submodule(".".join(re.findall(r"'([^']+)'", path)))

        self.width, self.weights, self.in_layers, self.elsewhere = len(data["places"]), [], [], []
        for at, text in enumerate(data["places"]):
            if found := _WEIGHT.fullmatch(text):
                self.weights.append((at, getattr(module(found[1]), found[2]), found[3]))
            elif found := _IN_LAYER.fullmatch(text):
                self.in_layers.append((at, int(found[1]), found[2], None if found[3] is None else int(found[3])))
            else:
                self.elsewhere.append((at, read.read(text)))
        self.sized, self.always, self.equal, self.same, self.none, self.one = [], [], [], [], [], []
        for text in data["conditions"]:
            if found := _ATTRIBUTE.fullmatch(text):
                value = read.read(found[4])({})
                (self.equal if found[3] == "==" else self.same).append((module(found[1]), found[2], value))
            elif found := _NO_WEIGHT.fullmatch(text):
                self.none.append((getattr(module(found[1]), found[2]), found[3]))
            elif found := _ONE_OBJECT.fullmatch(text):
                self.one.append((module(found[1]), found[2], module(found[3]), found[4]))
            elif re.fullmatch(_LAYER + r"\.is_initialized == True", text):
                pass  # `fits` asks each layer
            elif _OF_SIZES.search(text) and "._base" not in text or re.fullmatch(_LAYER + r"\.max_cache_len != \d+", text):
                self.sized.append(read.read(text))
            else:
                self.always.append(read.read(text))
        self.answer = _read_answer(data["answer"])
        records = []
        for text in data["records"]:
            r = json.loads(text)
            trace, numbers = _unpack_trace(r["trace"], model), {i: n for i, n in r["numbers"]}
            key = tuple((i, n) for i, n in r["key"])
            records.append((key, _Record(trace, r["many"], numbers, r["width"]) if numbers else (trace, r["many"])))
        state = {"records": dict(records), "refused": None, "plain": None, "full": False,
                 "blend": None, "blend_refused": None, "blended": {}, "edges": {}}
        if data["blend"] is not None:
            where, x, y = data["blend"]
            corners = tuple((tuple(n for _, n in key), record) for key, record in records)
            if len(corners) != (2 if y is None else 4):
                raise NotKept("a blend without its corners")
            state["blend"] = tuple(where), (corners, x, y)
        self.held = _replay_backend(None, (), state).held
        self.modules, self.process, self.training = list(model.modules()), _process(), data["training"]
        # `kernels` puts another `forward` on these when a user takes one from the Hub.
        self.kernels = [vars(f) for m in self.modules for f in (vars(m).get("_kernel_funcs") or {}).values()]
        self.tree = [(m._modules, dict(m._modules)) for m in self.modules if m._modules]
        self.inside = self.modules[1:]  # the model's own hooks run around its forward, and with it
        if self.process[0] or self.process[1] or self.process[3]:
            raise NotKept("hooks on all modules, or attention functions of the user's own")
        self.known = {}  # the sizes of a call and the types of its cache -> its record, or why there is none

    def fits(self, loc):
        """The inputs and the record for a call, or None when this graph is not for it."""
        found = self.look(loc)
        return None if type(found) is str else found

    def look(self, loc):
        """As `fits`, with the reason in place of None."""
        import torch
        from transformers.cache_utils import StaticCache

        from . import _REPLAY_BLENDED, _drop_oldest

        kwargs = loc["kwargs"]
        cache = kwargs.get(cache_name(kwargs))
        if loc["args"] or loc["self"] is not self.model or (cache is None) != (not self.layers) or cache is not None and (
                type(cache) is not StaticCache or cache.offloading or vars(cache).keys() & _METHODS):
            return "another cache"
        if _kinds(cache) != self.layers:
            return "another layer of the cache"
        at = 0
        for name, value in _flat(kwargs):
            if at == len(self.call):
                return "more arguments"
            want = self.call[at]
            at += 1
            if tuple(want[0]) != name:
                return f"the argument {name}"
            if want[1] in ("tensor", "slice"):
                if not isinstance(value, torch.Tensor) or str(value.dtype) != want[2]:
                    return f"the type of {name}"
                if want[1] == "slice" and _lies(value) != "slice" or want[1] == "tensor" and not value.is_contiguous():
                    return f"how {name} lies in memory"
            elif type(value).__name__ != want[2] or value != want[3]:
                return f"the value of {name}"
        if at != len(self.call):
            return "fewer arguments"
        tensors = _tensors(kwargs, cache)
        # No two arguments may be one tensor, and those of the cache lie in memory in the order of their sizes.
        if len({id(t) for t in tensors}) != len(tensors) or not all(t.is_contiguous() for t in _tensors({}, cache)):
            return "how a tensor lies in memory"
        if torch.is_grad_enabled() or torch.is_autocast_enabled("cpu") or torch._C._len_torch_function_stack():
            return "the mode of the thread"
        if [m.training for m in self.modules] != self.training or not self._only_capturing() or _process() != self.process:
            return "training, or hooks"
        if any(["forward" in held for held in self.kernels]):
            return "a kernel of another kind"
        try:
            if any(now != then for now, then in self.tree):
                return "other modules"
            if (any([getattr(module, name) != value for module, name, value in self.equal])
                    or any([getattr(module, name) is not value for module, name, value in self.same])
                    or any([held[key] is not None for held, key in self.none])
                    or any([getattr(a, x) is not getattr(b, y) for a, x, b, y in self.one])):
                return "an attribute of a module"
            if not all([holds(loc) for holds in self.always]):
                return f"condition {[holds(loc) for holds in self.always].index(False)} of the others"
            args = self._inputs(loc, getattr(cache, "layers", ()))
            sizes = (*[a for a in args if type(a) is int], *[layer.max_cache_len for layer in _holding(cache)],
                     *[t.shape for t in tensors],
                     # A cache of `static_cache` is in float32 until its graphs are there, also in the call
                     # that they arrive in.
                     *[layer.keys.dtype for layer in _holding(cache)])
            held = self.known.get(sizes)
            if held is None:
                if len(self.known) >= _REPLAY_BLENDED:
                    _drop_oldest(self.known)
                held = self.known[sizes] = self._record(args) if all(holds(loc) for holds in self.sized) else "a condition on sizes"
        except (AttributeError, KeyError, IndexError, TypeError) as error:  # a place this call has not
            return f"{type(error).__name__}: {error}"
        return held if type(held) is str else (args, held)

    def _inputs(self, loc, layers):
        args = [None] * self.width
        for at, held, key in self.weights:
            args[at] = held[key]
        for at, layer, name, dim in self.in_layers:
            value = getattr(layers[layer], name)
            args[at] = value if dim is None else value.shape[dim]
        for at, place in self.elsewhere:
            args[at] = place(loc)
        return args

    def _only_capturing(self):
        """Whether transformers' hooks for hidden states are the only ones on the modules inside."""
        return not any(m._forward_hooks or m._forward_pre_hooks for m in self.inside) or not any(
            m._forward_pre_hooks for m in self.inside) and all(
            getattr(hook, "__module__", "") == "transformers.utils.output_capturing"
            for m in self.inside for hook in m._forward_hooks.values())

    def _record(self, args):
        """The record for these inputs, if it describes each of them."""
        import torch

        held = self.held(tuple((i, a) for i, a in enumerate(args) if type(a) is int))
        if held is None:
            return "sizes that no record holds for"
        trace = held[0] if type(held) is tuple else held.trace
        tensors = [a for a in args if type(a) is not int]
        want = trace.guards
        if len(want) != len(tensors) or not all(
            isinstance(t, torch.Tensor) and list(t.shape) == w["shape"] and str(t.dtype) == w["dtype"] and str(t.device) == w["device"]
            for t, w in zip(tensors, want)
        ):
            return "an input that differs from its record"
        return held

    def run(self, found, cache):
        from . import _REPLAY_STATS

        args, held = found
        _REPLAY_STATS["replayed"] += 1
        tensors = [a for a in args if type(a) is not int]
        if type(held) is tuple:
            out = held[0].replay(tensors)
            many = held[1]
        else:
            out, many = held.replay(tensors), held.many
            out = out if many else (out,)
        return self.answer(cache, args, tuple(out))


#: Methods that an object may hold in place of its class's: then it is not the cache the graph was made for.
_METHODS = {"update", "lazy_initialization", "get_seq_length", "get_mask_sizes", "is_sliding", "is_compileable"}


class KeptGraphs:
    """All graphs of a model, asked before Dynamo's (`Engine._run`)."""

    def __init__(self, graphs, forward):
        self.graphs, self.forward = graphs, forward
        self.met = False  # whether one of them was for a call

    def __call__(self, fn, loc):
        """`(answer,)`, or None when no graph is for this call."""
        if fn is not self.forward:
            return None
        loc = _own(loc)
        for at, graph in enumerate(self.graphs):
            found = graph.fits(loc)
            if found is not None:
                self.met = True
                if at:  # the next token asks for the same one
                    self.graphs = [graph, *(g for g in self.graphs if g is not graph)]
                return (graph.run(found, loc["kwargs"].get(cache_name(loc["kwargs"]))),)
        return None


class KeptSets:
    """The kept graphs for each class of cache layers. A set may come or go while another thread asks."""

    def __init__(self):
        self.sets = {}

    def __call__(self, fn, loc):
        for graphs in tuple(self.sets.values()):
            if (answer := graphs(fn, loc)) is not None:
                return answer
        return None


# ---------------------------------------------------------------------------
# Making the data
# ---------------------------------------------------------------------------

def _same(a, b):
    import torch

    if isinstance(a, torch.Tensor):
        return (isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape
                and a.contiguous().view(-1).view(torch.uint8).equal(b.contiguous().view(-1).view(torch.uint8))
                if a.numel() else isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype)
    if type(a) is not type(b):
        return False
    if isinstance(a, (dict, collections.UserDict)):
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(map(_same, a, b))
    return _same_cache(a, b) if hasattr(a, "layers") else a == b


def _same_cache(a, b):
    return all(_same(getattr(x, k), getattr(y, k)) for x, y in zip(_holding(a), _holding(b), strict=True)
               for k in ("keys", "values", "cumulative_length"))


class Keeping:
    """While an engine has one as `keeping`, each graph's first call is written down and answered twice."""

    def __init__(self, model):
        self.model, self.names = model, _names(model)
        self.graphs, self.thread = {}, threading.get_ident()

    def __call__(self, manager, newfn, args, kwargs, loc):
        from . import _runs

        if id(manager) in self.graphs or threading.get_ident() != self.thread:
            return newfn(*args, **kwargs)
        cache = loc["kwargs"].get(cache_name(loc["kwargs"]))
        if cache is None and loc["kwargs"].get("shared_kv_states") is None:
            raise NotKept("a graph for a call without a cache")
        if None in _kinds(cache):
            raise NotKept("a layer of the cache is of no known kind")
        loc = _own(loc)
        beside = copy.deepcopy(cache)
        parts = (cache, *cache.layers) if cache is not None else ()
        before = [dict(vars(x)) for x in parts]
        runs = _runs.seen = []
        try:
            answer = newfn(*args, **kwargs)
        finally:
            _runs.seen = None
        if len(runs) != 1:
            raise NotKept(f"one call ran {len(runs)} graphs")
        if any(b.keys() != vars(x).keys() or any(vars(x)[k] is not v for k, v in b.items())
               for b, x in zip(before, parts)):
            raise NotKept("a call changes more of its cache than the tensors in it")
        (state, places, inputs, outs), = runs
        data = json.loads(json.dumps(self._data(manager, state, places, loc["kwargs"], cache, inputs, outs, answer), allow_nan=False))
        again = KeptGraph(data, self.model)
        call = loc if cache is None else dict(loc, kwargs={**loc["kwargs"], cache_name(loc["kwargs"]): beside})
        found = again.look(call)
        if type(found) is str:
            raise NotKept(f"a graph read back does not take the call it was made from: {found}")
        if not _same(answer, again.run(found, beside)) or not _same_cache(cache, beside):
            raise NotKept("a graph read back gives another answer")
        self.graphs[id(manager)] = data
        return answer

    def _data(self, manager, state, places, kwargs, cache, inputs, outs, answer):
        def record(key, held):
            trace, many, numbers, width = held if len(held) == 4 else (*held, {}, None)
            # Text of its own, read when its turn comes: E4B's with a drafter, 9 MB together, are 70 MB of objects.
            return json.dumps({"key": [list(k) for k in key], "many": many, "numbers": [list(n) for n in numbers.items()],
                               "width": width, "trace": _pack_trace(trace, self.names)}, separators=(",", ":"), allow_nan=False)

        def parts(held):
            return held if type(held) is tuple else (held.trace, held.many, held.numbers, held.width)

        if state["refused"] is not None:
            raise NotKept(f"a graph without a record: {state['refused']}")
        if places is None or None in places:
            raise NotKept("an input of a graph has no place in the call")
        blend = None
        if state["plain"] is not None:
            records = [record((), parts(state["plain"]))]
        elif state["blend"] is not None:
            where, (corners, x, y) = state["blend"]
            if y is None and (cache is None or "L['kwargs']['input_ids'].size()[1]" in places):
                raise NotKept("records of one length only, which hold for no other")
            blend = [list(where), x, y]
            records = [record(tuple(zip(where, vals)), parts(held)) for vals, held in corners]
        else:
            if cache is None:
                raise NotKept("records of the drafter that hold for no other sizes")
            records = [record(key, parts(held)) for key, held in state["records"].items()]
        return {
            "places": [_as_method(p) for p in places], "conditions": _conditions(manager), "call": _call_of(kwargs), "layers": _kinds(cache),
            "training": [m.training for m in self.model.modules()],
            "blend": blend, "records": records, "answer": _pack_answer(answer, cache, inputs, outs),
        }


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------

def _digest(value):
    def other(held):  # the order of a set differs from one process to the next
        return sorted(map(str, held)) if isinstance(held, (set, frozenset)) else str(held)

    return hashlib.sha256(json.dumps(value, sort_keys=True, default=other).encode()).hexdigest()


def _files_of(model):
    """The folder a model was loaded from, and its files with size, time and a hash of the first 64 KiB,
    which hold the header of a safetensors or GGUF file."""
    name = getattr(model.config, "_name_or_path", "")
    folder = pathlib.Path(name) if name else None
    if folder is not None and not folder.is_dir():
        from transformers.utils import cached_file

        try:
            found = cached_file(name, "config.json", local_files_only=True)
        except Exception:  # not a name of the Hub, or not on this machine
            found = None
        folder = pathlib.Path(found).parent if found else None
    files = []
    for path in sorted(folder.iterdir()) if folder is not None else ():
        if path.suffix in (".safetensors", ".gguf", ".bin", ".json"):
            stat = path.stat()
            with open(path, "rb") as f:
                files.append([path.name, stat.st_size, stat.st_mtime_ns, hashlib.sha256(f.read(1 << 16)).hexdigest()])
    if not any(not f[0].endswith(".json") for f in files):
        raise NotKept("the files the model was loaded from are not known")
    return str(folder.resolve()), files


def _shape_of(model):
    """The modules and what they hold. Small tensors count by value: a scale may be a number in a record."""
    import torch

    found = []
    for name, module in model.named_modules():
        held = []
        for key, value in (*module._parameters.items(), *module._buffers.items(), *vars(module).items()):
            if isinstance(value, torch.Tensor):
                small = value.detach().tolist() if value.numel() <= 16 and value.dtype != torch.bfloat16 else None
                held.append([key, list(value.shape), str(value.dtype), str(value.device), repr(small)])
            elif _is_packed(value):  # its place in the file follows from the file and the config
                held.append([key, "packed"])
        # By name: a module may register its buffers in the order of a set, as Gemma 4's rotary embedding does.
        found.append([name, type(module).__module__, type(module).__qualname__, sorted(held, key=lambda one: one[0])])
    return found


@functools.lru_cache(maxsize=1)
def _build():
    """This build of torchnative and what else a record depends on in the process."""
    import torch
    import transformers

    code = hashlib.sha256()
    here = pathlib.Path(__file__).parent
    for path in (pathlib.Path(torch._C.__file__), *sorted(here.glob("*.py")), here.parent / "_dynamo_fills.py"):
        if path.is_file():
            with open(path, "rb") as f:
                while block := f.read(1 << 20):
                    code.update(block)
    cpu = ""
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next((line for line in f if line.lower().startswith(("features", "flags"))), "")
    except OSError:
        pass
    return [_FORMAT, code.hexdigest(), torch.__version__, transformers.__version__, sys.version, platform.platform(),
            platform.machine(), cpu]


class Folder:
    """Where the graphs of one model, compiled one way, are kept."""

    def __init__(self, folder, model, assistant_model, plan, kind):
        import torch

        self.folder = pathlib.Path(folder)
        where, files = _files_of(model)
        key = [_build(), torch.get_num_threads(), str(torch.get_default_dtype()), files, model.config.to_dict(),
               model.generation_config.to_dict() if getattr(model, "generation_config", None) else None, _shape_of(model), plan, kind]
        if assistant_model is not None:
            key += [type(assistant_model).__qualname__, assistant_model.config.to_dict(), assistant_model.generation_config.to_dict(),
                    _shape_of(assistant_model)]
        # One file for each model, way to compile it and class of cache layers: none removes another's.
        self.mine = _PREFIX + _digest([where, assistant_model is not None, kind])[:12] + "-"
        self.key = _digest(key)
        self.path = self.folder / f"{self.mine}{self.key[:24]}.bin"

    def read(self):
        """The data, or None without a file. `NotKept` for one that is not whole."""
        try:
            with open(self.path, "rb") as f:
                raw = f.read(_MOST_PACKED + 1)
        except FileNotFoundError:
            return None
        head = len(_MAGIC) + 32
        if len(raw) > _MOST_PACKED or raw[:len(_MAGIC)] != _MAGIC or hashlib.sha256(raw[head:]).digest() != raw[len(_MAGIC):head]:
            raise NotKept("the file is damaged")
        unpack = zlib.decompressobj()
        text = unpack.decompress(raw[head:], _MOST)
        if unpack.unconsumed_tail or not unpack.eof:
            raise NotKept("the file is larger than any we write")
        data = json.loads(text)
        if data["key"] != self.key:
            raise NotKept("the file is for something else")
        return data

    def write(self, data):
        body = zlib.compress(json.dumps(dict(data, key=self.key), separators=(",", ":"), allow_nan=False).encode(), 6)
        self.folder.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(prefix=self.mine, suffix=".part", dir=self.folder)
        try:
            with os.fdopen(handle, "wb") as f:
                f.write(_MAGIC + hashlib.sha256(body).digest() + body)
                f.flush()
                os.fsync(f.fileno())
            os.replace(name, self.path)
        except BaseException:
            pathlib.Path(name).unlink(missing_ok=True)
            raise
        for old in self.folder.glob(self.mine + "*.bin"):
            if old != self.path and re.fullmatch(re.escape(self.mine) + r"[0-9a-f]{24}\.bin", old.name):
                old.unlink(missing_ok=True)
