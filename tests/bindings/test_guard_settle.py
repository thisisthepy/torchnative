"""The part of a guard tree that is left out until something changes (issue #505).

`torch._C._GuardPlan.check` drops the guards on objects CPython reports changes
of (`guard_settle.rs`). A change it missed would run a compiled call for a model
that is no longer the one it was compiled for, so every way to change what a
guard reads is tried here, each against a plan made on the spot, which has
settled nothing and walks everything.
"""

import collections
import gc
import json
import os
import pathlib
import random
import subprocess
import sys
import types
import weakref

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "_support"))
# The vendored tree, whatever torch the interpreter has beside it.
_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path.insert(0, str(_REPO_ROOT / "torchnative" / "python"))

# The operation codes of `_dynamo_guards._plan_ops`.
TYPE, IS, IS_NONE, IS_TRUE, SAME, HAS, DISTINCT, LEAF = 0, 1, 2, 4, 6, 7, 10, 11
DICT_ITEM, OWN, ATTR, LIST_ITEM, TUPLE_ITEM, TYPE_OF, CODE = 20, 21, 22, 23, 24, 25, 26
UP, GET, SHAPE, ITEMS, KEY_AT, VALUE_AT, END_ITEMS = 30, 29, 32, 33, 34, 35, 36
LEN, DICT_LEN, ITEM, OF_FUNCTION, TYPE_DICT = 37, 38, 39, 40, 41


def _plan(ops, sets=1):
    import torch
    return torch._C._GuardPlan(ops, sets)


def _equal(value):
    return (SAME, value, lambda v: type(v) is type(value) and v == value)


def _settle(plan, frame, tries=40):
    """Checks `frame` until the plan has a settled part; whether it got one."""
    for _ in range(tries):
        assert plan.check(frame) is True
        if plan._settled()[1]:
            return True
    return False


def _available():
    """Whether this interpreter's watchers can be relied on."""
    class Any:
        pass
    o = Any()
    o.a = 1
    return _settle(_plan([(ITEM, "o"), (OWN,)] + [(DICT_ITEM, "a"), (IS, id(o.a)), (UP,)] * 4 + [(UP,), (UP,)]), {"o": o})


def _tp_dict(cls):
    return next(d for d in gc.get_referents(cls) if type(d) is dict and "__module__" in d)


class World:
    """A small model, everything a frame reaches, and the guards on it."""

    def __init__(self):
        ns = {"__name__": "made"}
        exec(
            "class Root:\n    kind = 'root'\n    shared = ('s',)\n"
            "class Mid(Root):\n    pass\n"
            "class Module(Mid):\n"
            "    size = 4096\n"
            "    def __init__(self):\n        self.training = True\n        self.depth = 7000\n"
            "    def forward(self, x, n=5):\n        return helper(x)\n"
            "class Twin(Mid):\n    size = 4096\n"
            "class Slots:\n    __slots__ = ('a', '__weakref__')\n"
            "def helper(x, k=(1, 2)):\n    return x\n"
            "def other(x, k=(1, 2)):\n    return x + 1\n"
            "def closing(cell):\n    def inner():\n        return cell\n    return inner\n"
            "flag = True\nlimit = 9000\n"
            "def set_flag(v):\n    global flag\n    flag = v\n"
            "def set_depth(m, v):\n    m.depth = v\n",
            ns,
        )
        self.ns = ns
        Module = ns["Module"]
        self.model = m = Module()
        m._modules = {"0": Module(), "1": Module()}
        for sub in m._modules.values():
            sub._parameters = {"weight": Module(), "bias": None}
        m.layers = [Module(), Module()]
        m.config = types.SimpleNamespace(heads=8000, name="tiny")
        m.table = {"alpha": 10000, "beta": 20000}
        m.closed = ns["closing"](m.config)
        m.blocks = {"0": Module(), "1": Module()}
        m.ordered = collections.OrderedDict(first=30000, second=40000)
        m.pairs = {"pair": (m.closed.__closure__[0],)}
        m.slots = ns["Slots"]()
        m.slots.a = m.config
        self.library = types.ModuleType("library")
        self.library.rate = 12345
        self.library.fn = ns["helper"]
        ns["library"] = self.library
        for _ in range(60):  # specialised stores, as in code that has run
            ns["set_flag"](True)
            ns["set_depth"](m, m.depth)

    def frame(world, /, **changes):
        frame = {"self": world.model, "x": object(), "fn": world.ns["helper"]}
        frame.update(changes)
        return frame

    def ops(self):
        m, ns = self.model, self.ns
        cls = type(m)
        sub0, sub1 = m._modules["0"], m._modules["1"]

        def child(sub):
            w = sub._parameters["weight"]
            return [
                (TYPE, id(cls)), (OWN,), (HAS, "hook", False, None),
                (DICT_ITEM, "training"), (IS_TRUE,), (UP,),
                (DICT_ITEM, "_parameters"), (DICT_LEN, 2),
                (DICT_ITEM, "weight"), (TYPE, id(cls)), (DISTINCT, 0), (UP,),
                (DICT_ITEM, "bias"), (IS_NONE,), (UP,),
                (UP,), (UP,),
            ] if w is not None else []

        ops = [(ITEM, "self"), (TYPE, id(cls)), (OWN,)]
        ops += [(DICT_ITEM, "depth"), _equal(m.depth), (UP,)]
        ops += [(DICT_ITEM, "_modules"), (LEN, 2)]
        ops += [(DICT_ITEM, "0")] + child(sub0) + [(UP,), (DICT_ITEM, "1")] + child(sub1) + [(UP,), (UP,)]
        ops += [(DICT_ITEM, "layers"), (TYPE, id(list)), (LEN, 2)]
        for i in (0, 1):
            ops += [(LIST_ITEM, i), (TYPE, id(cls)), (OWN,), (DICT_ITEM, "depth"), _equal(m.layers[i].depth), (UP,), (UP,), (UP,)]
        ops += [(UP,)]
        ops += [(DICT_ITEM, "config"), (ATTR, "heads"), _equal(m.config.heads), (UP,), (UP,)]
        ops += [(DICT_ITEM, "table"), (SHAPE, id(dict), 2), (ITEMS,), (KEY_AT, 0), _equal("alpha"), (UP,),
                (VALUE_AT, 1), _equal(20000), (UP,), (END_ITEMS,), (UP,)]
        # `ModuleList`: each entry by its position, with guards on the module.
        ops += [(DICT_ITEM, "blocks"), (SHAPE, id(dict), 2), (ITEMS,)]
        for i, sub in enumerate(m.blocks.values()):
            ops += [(KEY_AT, i), _equal(str(i)), (UP,), (VALUE_AT, i), (TYPE, id(cls)), (OWN,), (DICT_ITEM, "depth"), _equal(sub.depth), (UP,), (UP,), (UP,)]
        ops += [(END_ITEMS,), (UP,)]
        ops += [(DICT_ITEM, "ordered"), (ITEMS,), (KEY_AT, 0), _equal("first"), (UP,), (VALUE_AT, 1), _equal(40000), (UP,), (END_ITEMS,), (UP,)]
        ops += [(DICT_ITEM, "pairs"), (ITEMS,), (VALUE_AT, 0), (TUPLE_ITEM, 0), (ATTR, "cell_contents"), (ATTR, "heads"), _equal(m.config.heads),
                (UP,), (UP,), (UP,), (UP,), (END_ITEMS,), (UP,)]
        ops += [(DICT_ITEM, "closed"), (CODE,), (IS, id(m.closed.__code__)), (UP,), (OF_FUNCTION, "__closure__"), (LEN, 1),
                (TUPLE_ITEM, 0), (ATTR, "cell_contents"), (ATTR, "heads"), _equal(m.config.heads), (UP,), (UP,), (UP,), (UP,), (UP,)]
        ops += [(DICT_ITEM, "slots"), (ATTR, "a"), (IS, id(m.config)), (UP,), (UP,)]
        ops += [(UP,)]
        ops += [(ATTR, "size"), _equal(4096), (UP,), (ATTR, "kind"), _equal("root"), (UP,)]
        ops += [(ATTR, "forward"), (CODE,), (IS, id(cls.forward.__code__)), (UP,), (OF_FUNCTION, "__defaults__"), (ITEM, 0), _equal(5), (UP,), (UP,), (UP,)]
        ops += [(TYPE_OF,), (IS, id(cls)), (ATTR, "__mro__"), (LEN, 4), (TUPLE_ITEM, 1), (IS, id(cls.__mro__[1])), (UP,),
                (TUPLE_ITEM, 2), (TYPE_DICT, _tp_dict), (DICT_ITEM, "shared"), (IS, id(cls.shared)), (UP,), (UP,), (UP,), (UP,), (UP,)]
        ops += [(UP,)]
        ops += [(ITEM, "fn"), (CODE,), (IS, id(ns["helper"].__code__)), (UP,), (UP,)]
        ops += [(ITEM, "x"), (DISTINCT, 0), (UP,)]
        lib = self.library
        ops += [(GET, lambda v: ns), (HAS, "absent", False, None),
                (DICT_ITEM, "flag"), (IS_TRUE,), (UP,), (DICT_ITEM, "limit"), _equal(9000), (UP,),
                (DICT_ITEM, "helper"), (CODE,), (IS, id(ns["helper"].__code__)), (UP,),
                (OF_FUNCTION, "__defaults__"), (TUPLE_ITEM, 0), _equal((1, 2)), (UP,), (UP,), (UP,),
                (DICT_ITEM, "library"), (IS, id(lib)), (ATTR, "rate"), _equal(12345), (UP,), (ATTR, "fn"), (IS, id(lib.fn)), (UP,), (UP,), (UP,)]
        return ops


def _changes():
    """`(name, change(world))`: each breaks a guard, or leaves all of them true
    by a way that must be looked at (`same` in the name)."""
    def model(f):
        return lambda w: f(w.model)

    def run(code):
        return lambda w: exec(code, w.ns, {"m": w.model, "w": w})

    def twin(m):
        m.__class__ = type("Late", (type(m).__mro__[1],), {"size": 4096, "forward": type(m).forward})

    def swap_dict(m):
        m._modules["0"].__dict__ = dict(m._modules["0"].__dict__, training=False)

    def swap_dict_then_edit(m):
        sub = m._modules["0"]
        sub.__dict__ = new = dict(sub.__dict__)
        new["training"] = False

    def cell(m):
        m.closed.__closure__[0].cell_contents = types.SimpleNamespace(heads=1)

    def data_descriptor(m):
        type(m).size = property(lambda self: 1)

    def deep_base(m):
        type(m).__mro__[2].kind = "changed"

    return [
        ("an attribute by assignment", run("m.depth = 1")),
        ("an attribute by a store that has specialised", run("set_depth(m, 1)")),
        ("an attribute by setattr", model(lambda m: setattr(m, "depth", 1))),
        ("an attribute by object.__setattr__", model(lambda m: object.__setattr__(m, "depth", 1))),
        ("an attribute through __dict__", model(lambda m: m.__dict__.__setitem__("depth", 1))),
        ("an attribute through dict.update", model(lambda m: vars(m).update(depth=1))),
        ("an attribute through |=", run("d = m.__dict__; d |= {'depth': 1}")),
        ("an equal value, same", model(lambda m: setattr(m, "depth", int("7000")))),
        ("an attribute deleted", run("del m.depth")),
        ("an attribute popped", model(lambda m: m.__dict__.pop("depth"))),
        ("a __dict__ cleared", model(lambda m: m._modules["1"].__dict__.clear())),
        ("a __dict__ replaced", model(swap_dict)),
        ("a __dict__ replaced by an equal one that is then changed", model(swap_dict_then_edit)),
        ("a __dict__ replaced by an equal one, same", model(lambda m: setattr(m._modules["0"], "__dict__", dict(m._modules["0"].__dict__)))),
        ("a class replaced", model(twin)),
        ("a class of a child replaced", model(lambda m: twin(m._modules["1"]))),
        ("a class in a list replaced", model(lambda m: twin(m.layers[1]))),
        ("a class of a weight replaced", model(lambda m: twin(m._modules["0"]._parameters["weight"]))),
        ("a key added that must be absent", model(lambda m: setattr(m._modules["1"], "hook", 1))),
        ("a module replaced", model(lambda m: m._modules.__setitem__("0", type(m)()))),
        ("a module removed", model(lambda m: m._modules.popitem())),
        ("a module added", model(lambda m: m._modules.setdefault("2", 1))),
        ("a parameter replaced, same", model(lambda m: m._modules["0"]._parameters.update(weight=type(m)()))),
        ("two names for one weight", model(lambda m: m._modules["0"]._parameters.update(weight=m._modules["1"]._parameters["weight"]))),
        ("a parameter where None was", model(lambda m: m._modules["0"]._parameters.update(bias=1))),
        ("a parameter added", model(lambda m: m._modules["0"]._parameters.update(more=1))),
        ("a list item replaced", model(lambda m: m.layers.__setitem__(0, 3))),
        ("a list item replaced by one that passes, same", model(lambda m: m.layers.__setitem__(0, type(m)()))),
        ("a list item replaced and the new one changed", run("m.layers[0] = type(m)(); m.layers[0].depth = 1")),
        ("a list appended to", model(lambda m: m.layers.append(1))),
        ("a list reversed, same", model(lambda m: m.layers.reverse())),
        ("a list emptied", model(lambda m: m.layers.clear())),
        ("a list replaced", model(lambda m: setattr(m, "layers", []))),
        ("an attribute of a list item", model(lambda m: setattr(m.layers[1], "depth", 1))),
        ("a plain object's attribute", model(lambda m: setattr(m.config, "heads", 1))),
        ("a plain object replaced", model(lambda m: setattr(m, "config", types.SimpleNamespace(heads=1)))),
        ("a dictionary's value", model(lambda m: m.table.__setitem__("beta", 1))),
        ("a block replaced", model(lambda m: m.blocks.__setitem__("1", types.SimpleNamespace(depth=7000)))),
        ("a block replaced by an equal one, same", model(lambda m: m.blocks.__setitem__("1", type(m)()))),
        ("an attribute of a block", model(lambda m: setattr(m.blocks["1"], "depth", 1))),
        ("a class of a block", model(lambda m: twin(m.blocks["0"]))),
        ("a __dict__ of a block replaced", model(lambda m: setattr(m.blocks["0"], "__dict__", {"depth": 1}))),
        ("blocks in another order", run("a = m.blocks.pop('0'); m.blocks['0'] = a")),
        ("a block more", run("m.blocks['2'] = m.blocks['0']")),
        ("blocks cleared", run("m.blocks.clear()")),
        ("an ordered dictionary's order", run("m.ordered.move_to_end('first')")),
        ("an ordered dictionary's value", run("m.ordered['second'] = 1")),
        ("a cell under a dictionary's value", model(cell)),
        ("a dictionary's order", run("a = m.table.pop('alpha'); m.table['alpha'] = a")),
        ("a cell's contents", model(cell)),
        ("a slot", model(lambda m: setattr(m.slots, "a", None))),
        ("a class attribute", model(lambda m: setattr(type(m), "size", 1))),
        ("a class attribute deleted", run("del type(m).size")),
        ("a class attribute made a property", model(data_descriptor)),
        ("a class attribute hidden by the instance", model(lambda m: setattr(m, "size", 1))),
        ("an attribute of a base", model(deep_base)),
        ("an attribute of a base hidden by a class between", model(lambda m: setattr(type(m).__mro__[1], "kind", "mid"))),
        ("an attribute of a base read from its __dict__", run("Root.shared = ('t',)")),
        ("the bases of a class", run("class New(Root): pass\ntype(m).__bases__ = (New,)")),
        ("the bases of a base", run("class New: kind = 'new'\nMid.__bases__ = (New,)")),
        ("a __getattribute__ given to the class", run("type(m).__getattribute__ = lambda s, n: 1 if n == 'size' else object.__getattribute__(s, n)")),
        ("a method replaced", run("type(m).forward = lambda self: 1")),
        ("a method's code", run("type(m).forward.__code__ = (lambda self, x, n: 1).__code__")),
        ("a method's defaults", run("type(m).forward.__defaults__ = (6,)")),
        ("a global by an assignment in a function", run("set_flag(False)")),
        ("a global by exec", lambda w: exec("limit = 1", w.ns)),
        ("a global through the dictionary", lambda w: w.ns.update(limit=1)),
        ("a global deleted", lambda w: exec("del limit", w.ns)),
        ("a global added that must be absent", lambda w: exec("absent = 1", w.ns)),
        ("a global function replaced", run("w.ns['helper'] = other")),
        ("a function's code", run("helper.__code__ = other.__code__")),
        ("a function's defaults", run("helper.__defaults__ = ((1, 3),)")),
        ("a function's defaults deleted", run("del helper.__defaults__")),
        ("a library's attribute", lambda w: setattr(w.library, "rate", 1)),
        ("a library's attribute through its dictionary", lambda w: w.library.__dict__.update(rate=1)),
        ("a library's function", lambda w: setattr(w.library, "fn", print)),
        ("a library's attribute deleted", lambda w: delattr(w.library, "rate")),
        ("a library's class", run("class Lazy(type(w.library)):\n    rate = property(lambda s: 1)\nw.library.__class__ = Lazy")),
        ("a library replaced", lambda w: w.ns.update(library=types.ModuleType("library"))),
    ]


def _truth(world, frame, ops):
    return _plan(ops).check(frame)


def run_changes():
    names = set()
    for name, change in _changes():
        assert name not in names
        names.add(name)
        world = World()
        ops = world.ops()
        plan = _plan(ops)
        frame = world.frame()
        assert _settle(plan, frame), (name, "nothing settled")
        passes = plan._settled()[0]
        assert plan.check(world.frame()) is True and plan._settled()[0] == passes + 1, (name, "the settled part was not used")
        keep = [world.model.__dict__, list(world.model.layers)]
        change(world)
        truth = _truth(world, frame, ops)
        assert truth is ("same" in name.split(", ")[-1:]), (name, "the change does not do what its name says", truth)
        assert plan.check(frame) is truth, (name, "missed")
        assert plan.check(frame) is truth, (name, "missed the second time")
        del keep
    return len(names)


def run_undone():
    """A change made, undone and made again, with settling in between."""
    world = World()
    ops = world.ops()
    plan = _plan(ops)
    m, cls = world.model, type(world.model)

    def other_class():
        return type("Late", (cls.__mro__[1],), {})

    steps = [
        (lambda: setattr(cls, "size", 1), lambda: setattr(cls, "size", 4096)),
        (lambda: setattr(cls.__mro__[2], "kind", 1), lambda: setattr(cls.__mro__[2], "kind", "root")),
        (lambda: setattr(m, "depth", 1), lambda: setattr(m, "depth", 7000)),
        (lambda: world.ns["set_flag"](False), lambda: world.ns["set_flag"](True)),
        (lambda: setattr(m._modules["0"], "__class__", other_class()), lambda: setattr(m._modules["0"], "__class__", cls)),
        (lambda: m.layers.append(1), lambda: m.layers.pop()),
        (lambda: setattr(world.ns["helper"], "__defaults__", (3,)), lambda: setattr(world.ns["helper"], "__defaults__", ((1, 2),))),
    ]
    for turn in range(3):
        for at, (do, undo) in enumerate(steps):
            assert _settle(plan, world.frame(), 6000), (turn, at)
            do()
            assert plan.check(world.frame()) is False, (turn, at, "missed")
            undo()
            assert plan.check(world.frame()) is True, (turn, at, "not undone")


def run_alone():
    """One kind of guard and the changes only it can see: in the model above
    another guard on the same object could hide that one does not look."""
    ns = {}
    exec("class Base:\n    low = 1000\nclass C(Base):\n    size = 4096\ndef f(a=1000):\n    return a\n"
         "def g(a=1000):\n    return 2\n", ns)
    C, Base = ns["C"], ns["Base"]

    def changed_base():
        C.__bases__ = (type("Other", (), {"low": 1}),)

    cases = [
        ("a class attribute", lambda o: [(ATTR, "size"), _equal(4096), (UP,)], lambda o: setattr(C, "size", 1), lambda o: setattr(C, "size", 4096)),
        ("a base's attribute", lambda o: [(ATTR, "low"), _equal(1000), (UP,)], lambda o: setattr(Base, "low", 1), lambda o: setattr(Base, "low", 1000)),
        ("another base", lambda o: [(ATTR, "low"), _equal(1000), (UP,)], lambda o: changed_base(), lambda o: setattr(C, "__bases__", (Base,))),
        ("another base, by __mro__", lambda o: [(TYPE_OF,), (ATTR, "__mro__"), (TUPLE_ITEM, 1), (IS, id(Base)), (UP,), (UP,), (UP,)],
         lambda o: changed_base(), lambda o: setattr(C, "__bases__", (Base,))),
        ("an instance's attribute hides the class's", lambda o: [(ATTR, "size"), _equal(4096), (UP,)], lambda o: setattr(o, "size", 1), lambda o: delattr(o, "size")),
        ("another class, by type()", lambda o: [(TYPE_OF,), (IS, id(C)), (UP,)], lambda o: setattr(o, "__class__", Base), lambda o: setattr(o, "__class__", C)),
        ("another class", lambda o: [(TYPE, id(C))], lambda o: setattr(o, "__class__", Base), lambda o: setattr(o, "__class__", C)),
        ("an attribute", lambda o: [(ATTR, "own"), _equal(5000), (UP,)], lambda o: setattr(o, "own", 1), lambda o: setattr(o, "own", 5000)),
        ("a list's length", lambda o: [(OWN,), (DICT_ITEM, "seq"), (LEN, 1), (UP,), (UP,)], lambda o: o.seq.append(1), lambda o: o.seq.pop()),
        ("a function's code", lambda o: [(OWN,), (DICT_ITEM, "fn"), (CODE,), (IS, id(ns["f"].__code__)), (UP,), (UP,), (UP,)],
         lambda o: setattr(o.fn, "__code__", ns["g"].__code__), lambda o, code=ns["f"].__code__: setattr(o.fn, "__code__", code)),
        ("a function's defaults", lambda o: [(OWN,), (DICT_ITEM, "fn"), (OF_FUNCTION, "__defaults__"), (TUPLE_ITEM, 0), _equal(1000), (UP,), (UP,), (UP,), (UP,)],
         lambda o: setattr(o.fn, "__defaults__", (1,)), lambda o: setattr(o.fn, "__defaults__", (1000,))),
        ("a dictionary's length", lambda o: [(OWN,), (DICT_ITEM, "table"), (DICT_LEN, 1), (UP,), (UP,)], lambda o: o.table.update(b=1), lambda o: o.table.pop("b")),
    ]
    for name, guards, do, undo in cases:
        o = C()
        o.own, o.seq, o.fn, o.table = 5000, [1], ns["f"], {"a": 1}
        plan = _plan([(ITEM, "o")] + guards(o) * 10 + [(UP,)])
        frame = {"o": o}
        for turn in range(2):
            assert _settle(plan, frame, 200), (name, turn, "nothing settled")
            do(o)
            assert plan.check(frame) is False, (name, turn, "missed")
            undo(o)
            assert plan.check(frame) is True, (name, turn, "not undone")


def run_unread():
    """torch sets globals of its own around every call of a compiled module, in
    modules whose other globals the guards read: a new value under a key no
    guard reads keeps the settled part, any other change does not."""
    world = World()
    world.ns["busy"] = world.model.__dict__["calls"] = 0
    ops = world.ops()
    plan = _plan(ops)
    assert _settle(plan, world.frame())
    passes = plan._settled()[0]
    for n in range(1, 21):
        world.ns["busy"], world.model.calls = n, n
        assert plan.check(world.frame()) is True
    assert plan._settled()[0] == passes + 20, "a key no guard reads ended the settled part"
    # The guard that wants `absent` not to be there, and one that comes to read `busy`.
    world.ns["absent"] = 1
    assert plan.check(world.frame()) is False
    del world.ns["absent"]
    assert _settle(plan, world.frame(), 200)
    other = _plan([(GET, lambda v: world.ns), (DICT_ITEM, "busy"), _equal(20), (UP,)] + [(HAS, str(i), False, None) for i in range(9)] + [(UP,)])
    assert _settle(other, world.frame())
    world.ns["busy"] = 21
    assert other.check(world.frame()) is False, "the key is read by another plan"
    assert plan.check(world.frame()) is True


def run_frames():
    """What is new in each call is still asked each time."""
    world = World()
    ops = world.ops()
    plan = _plan(ops)
    assert _settle(plan, world.frame())
    weight = world.model._modules["1"]._parameters["weight"]
    assert plan.check(world.frame(x=weight)) is False, "an argument that is one of the weights"
    assert plan.check(world.frame()) is True
    assert _settle(plan, world.frame(), 6000)
    assert plan.check(world.frame(fn=print)) is False
    assert _settle(plan, world.frame(), 6000)
    missing = world.frame()
    del missing["self"]
    assert plan.check(missing) is False
    assert _settle(plan, world.frame(), 6000)

    # Another model: the same guards on it are asked, not taken as settled.
    good, bad = type(world.model)(), type(world.model)()
    good.__dict__.update(world.model.__dict__)
    bad.__dict__.update(world.model.__dict__, depth=1)
    assert plan.check(world.frame(self=good)) is _truth(world, world.frame(self=good), ops) is True
    assert plan.check(world.frame(self=bad)) is False


def run_lifetime():
    """The plan keeps nothing of the model alive, and does not mistake a new
    object at an old address for the one that was there."""
    world = World()
    plan = _plan(world.ops())
    assert _settle(plan, world.frame())
    gone = weakref.ref(world.model._modules["0"])
    model = weakref.ref(world.model)
    world.model._modules["0"] = None
    gc.collect()
    assert gone() is None, "a removed module is kept"
    del world
    gc.collect()
    # `ops()`'s leaves do not reach the model; the globals' accessor does not either.
    assert model() is None, "the model is kept"
    assert plan.check({"self": 1, "x": 1, "fn": 1}) is False

    class Item:
        pass

    for _ in range(300):
        holder = [Item(), Item()]
        holder[0].a = 1
        ops = [(ITEM, "h"), (OWN,), (DICT_ITEM, "l"), (LIST_ITEM, 0), (OWN,), (DICT_ITEM, "a"), (IS, id(1))] + [(UP,)] * 6
        ops += [(ITEM, "h"), (OWN,)] + [(HAS, str(i), False, None) for i in range(8)] + [(UP,), (UP,)]
        h = Item()
        h.l = holder
        plan = _plan(ops)
        _settle(plan, {"h": h}, 8)
        del holder[0]
        new = Item()  # often where the freed one was
        new.a = 2
        holder.insert(0, new)
        assert plan.check({"h": h}) is False


def run_random(seconds=4):
    """Changes in any order, on plans at any stage, against a full walk."""
    import time
    rng = random.Random(505)
    changes = _changes()
    end = time.monotonic() + seconds
    checks = used = 0
    while time.monotonic() < end:
        world = World()
        ops = world.ops()
        plan = _plan(ops)
        for _ in range(rng.randrange(0, 9)):
            plan.check(world.frame())
        for _ in range(rng.randrange(1, 5)):
            name, change = rng.choice(changes)
            try:
                change(world)
            except (AttributeError, KeyError, TypeError, IndexError, NameError):
                pass  # an earlier change took away what this one edits
            for _ in range(rng.randrange(0, 5)):
                frame = world.frame()
                truth, got = _truth(world, frame, ops), plan.check(frame)
                assert got is truth, (name, got, truth)
                checks += 1
        used += plan._settled()[0]
    assert used > 50, used
    return checks


def run_threads(seconds=3):
    """Another thread changes the model: after its change is finished, no check
    that begins may still pass, and nothing breaks while it is made."""
    import threading
    import time
    world = World()
    ops = world.ops()
    plan = _plan(ops)
    m = world.model
    state = {"bad": 0, "stop": False}
    failures = []

    def writer():
        while not state["stop"]:
            state["bad"] += 1      # odd: being changed or wrong
            m.config.heads = 1
            state["bad"] += 1      # 2 mod 4: wrong for certain
            time.sleep(0.0005)
            state["bad"] += 1
            m.config.heads = 8000
            state["bad"] += 1      # 0 mod 4: right for certain
            time.sleep(0.003)

    def reader():
        try:
            while not state["stop"]:
                before = state["bad"]
                got = plan.check(world.frame())
                if state["bad"] == before and before % 2 == 0 and got is not (before % 4 == 0):
                    failures.append((before, got))
        except BaseException as e:
            failures.append(repr(e))

    threads = [threading.Thread(target=writer)] + [threading.Thread(target=reader) for _ in range(3)]
    for t in threads:
        t.start()
    time.sleep(seconds)
    state["stop"] = True
    for t in threads:
        t.join()
    assert not failures, failures[:3]


def _fill(kind):
    """Takes every free watcher of `kind`, as other libraries could; how many."""
    import ctypes
    signature = {"Dict": (ctypes.c_int,) + (ctypes.c_void_p,) * 3, "Type": (ctypes.c_void_p,),
                 "Function": (ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)}[kind]
    callback = ctypes.PYFUNCTYPE(ctypes.c_int, *signature)(lambda *a: 0)
    add = getattr(ctypes.pythonapi, f"Py{kind}_AddWatcher")
    clear = getattr(ctypes.pythonapi, f"Py{kind}_ClearWatcher")
    ids = []
    while True:
        try:
            ids.append(add(callback))
        except RuntimeError:
            break
    # Freed again by the caller before the callback goes away.
    return ids, clear, callback


def run_full(kind):
    """No watcher left of one kind: every guard is asked, as without this file,
    and the kinds that were free are free afterwards."""
    held = _fill(kind)
    assert held[0], "there was none to take"
    try:
        for name, change in _changes():
            world = World()
            ops = world.ops()
            plan = _plan(ops)
            frame = world.frame()
            assert not _settle(plan, frame, 12), (name, f"settled without a {kind} watcher")
            change(world)
            assert plan.check(frame) is _truth(world, frame, ops) is ("same" in name.split(", ")[-1:]), name
        assert plan._settled() == (0, False, 0)
        left = {}
        for other in {"Dict", "Type", "Function"} - {kind}:
            ids, clear, callback = _fill(other)
            left[other] = len(ids)
            for i in ids:
                clear(i)
    finally:
        for i in held[0]:
            held[1](i)
    return {"taken": len(held[0]), "left": left}


def run_count():
    """The free watchers of each kind in a process that has made no plan."""
    counts = {}
    for kind in ("Dict", "Type", "Function"):
        ids, clear, callback = _fill(kind)
        counts[kind] = len(ids)
        for i in ids:
            clear(i)
    return counts


#: Targets that must find the watchers untouched.
_FIRST = ("fullDict", "fullType", "fullFunction", "count")


def run_model(steps=40):
    """A compiled model generating token by token: nearly every call after the
    first few must leave the settled part out. Nothing else would show that it
    does not (the answers stay right, only slower): the first version settled
    in every test above and never in a model."""
    import torch
    import torchnative.compile as C
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.cache_utils import StaticCache

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=8,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    model = LlamaForCausalLM(cfg).eval()
    known = len(C._all_engines)
    with torch.no_grad():
        compiled = torch.compile(model, backend="replay")
        cache = StaticCache(config=cfg, max_cache_len=128)
        compiled(torch.tensor([[1, 2, 3]]), use_cache=True, past_key_values=cache)
        token = torch.tensor([[5]])

        def step():
            return compiled(token, use_cache=True, past_key_values=cache).logits

        def plans():
            roots = [guards for engine in C._all_engines[known:] for entries in engine.entries.values() for guards, _ in entries]
            roots = [getattr(guards, "root", guards) for guards in roots]
            return [root.__dict__["_plan"][1] for root in roots if root.__dict__.get("_plan")]

        for _ in range(20):
            step()
        held = plans()
        assert held, "no guard plan was made for the model"
        before = sum(plan._settled()[0] for plan in held)
        for _ in range(steps):
            step()
        assert plans() == held, "the plans were made again while the model did not change"
        skipped = sum(plan._settled()[0] for plan in held) - before
        assert skipped >= steps * 0.9, f"only {skipped} of {steps} tokens left the settled guards out"
        left, total = max((plan._settled()[2], len(plan)) for plan in held if plan._settled()[1])
        # What stays is the place and class of each module, and what is new in each call.
        assert left * 4 < total, f"{left} of {total} operations are still done for each token"

        # The part left out is still guarded, in the model as in the tests above.
        def translated():
            return sum(engine.stats["translate"] for engine in C._all_engines[known:])

        seen = translated()
        step()
        assert translated() == seen
        model.model.layers[1].self_attn.scaling *= 2
        step()
        assert translated() == seen + 1, "a changed attribute of a layer was not seen"
    return {"skipped": skipped, "of": steps, "left": left, "total": total}


def run_off():
    world = World()
    plan = _plan(world.ops())
    assert not _settle(plan, world.frame()), "settled although switched off"
    world.model.depth = 1
    assert plan.check(world.frame()) is False


_TARGETS = {"changes": run_changes, "undone": run_undone, "alone": run_alone, "unread": run_unread, "model": run_model, "frames": run_frames, "lifetime": run_lifetime,
            "fullDict": lambda: run_full("Dict"), "fullType": lambda: run_full("Type"),
            "fullFunction": lambda: run_full("Function"), "count": run_count,
            "random": run_random, "threads": run_threads, "off": run_off}


def _run(target, **env):
    done = subprocess.run([sys.executable, os.path.abspath(__file__), target], capture_output=True, text=True,
                          env={**os.environ, "TORCH_USE_RTLD_GLOBAL": "1", **env}, timeout=300)
    assert done.returncode == 0, f"{target}: exit {done.returncode}\n{done.stdout}\n{done.stderr}"
    said = json.loads(done.stdout.strip().splitlines()[-1])
    if said["available"] is False and target != "off":
        # Only an interpreter known to lack them may say so, and it is no pass.
        assert sys.version_info[:3] < (3, 13, 1), "the watchers were found wanting on this interpreter"
        import _skip
        _skip.skip("CPython 3.13.0 does not report every change of a dictionary: nothing is settled there")
    return said["result"]


def test_every_way_to_change_what_a_guard_reads_is_seen():
    _run("changes")


def test_a_change_undone_and_made_again_is_seen_each_time():
    _run("undone")


def test_each_kind_of_guard_sees_its_change_with_no_other_to_help():
    _run("alone")


def test_a_value_no_guard_reads_does_not_end_the_settled_part():
    _run("unread")


def test_a_compiled_model_leaves_the_settled_guards_out_at_nearly_every_token():
    got = _run("model")
    if got is not None:
        print("    ", got)


def test_what_is_new_in_each_call_is_asked_each_time():
    _run("frames")


def test_the_plan_keeps_no_model_alive_and_trusts_no_reused_address():
    _run("lifetime")


def test_changes_in_any_order_agree_with_a_full_walk():
    _run("random")


def test_a_change_from_another_thread_is_seen():
    _run("threads")


def test_with_every_watcher_taken_by_others_each_guard_is_asked():
    free = _run("count")
    for kind in ("Dict", "Type", "Function"):
        got = _run(f"full{kind}")
        assert got["taken"] == free[kind] > 0, (kind, got, free)
        for other, left in got["left"].items():
            assert left == free[other], (kind, other, got, free, "a watcher was kept that is of no use")


def test_the_switch_turns_it_off():
    _run("off", TORCHNATIVE_GUARD_WATCH="0")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        import _skip
        sys.exit(_skip.run_tests([(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)],
                                 suite="test_guard_settle"))
    target = sys.argv[1]
    available = True if target in _FIRST else _available()
    result = _TARGETS[target]() if available or target == "off" else None
    print(json.dumps({"available": available, "result": result}))
