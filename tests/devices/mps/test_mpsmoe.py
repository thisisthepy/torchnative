"""What a mixture-of-experts router and its expert loop call, on mps (#685):
`topk`, `one_hot`, `nonzero`, one-argument `where` and `index_add(_)`.

All five read their operand to the host and were refused by
`device.rs::MPS_HOST_READBACK_OPS`. `topk` and `nonzero` now have Metal
kernels (`select_metal.rs`); `one_hot` and `index_add` are candle device ops.

Oracle: upstream torch in its own process, on cpu and on mps. Both sides run
the same script (`_SCRIPT`), and every number is compared exactly. Where the
two upstream devices differ, the row says which one is followed:

* **The order of ties** in `topk`: upstream's cpu answers what its runtime's
  `nth_element` leaves, its mps ascending positions. This follows its mps, and
  the values are compared with its cpu.
* **Subnormal floats** in `topk`: upstream's mps takes them for zeros, its cpu
  orders them. This orders them.
* **Errors** follow upstream's cpu, whose words differ from its mps's. Those of
  `index_add` follow this build's cpu, which uses upstream's words for one axis
  whatever the number of axes.

The downloads of each call are counted: none for `topk`, one for the others
(the range of the index, or the number of hits, which is the result's shape).

What can fail: ties taken from the later block first in `merge_blocks` turns
the tie rows of more than 64 elements; dropping `held` turns every length that
is no multiple of 64; comparing floats with `<` turns the NaN rows; dropping
the range check in `index_add_on_device` turns its error rows; sending a device
tensor to a `*_on_host` half turns every download count.
"""

import json
import os
import subprocess
import sys

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")

import test_shim
from test_shim import _C
import _skip

_REPO = next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
_VENDOR = str(_REPO / "torchnative" / "python")

_SCRIPT = r'''
import json, sys
import torch
import torch.nn.functional as F
SHIM = hasattr(torch._C, "_aten_implemented")
assert SHIM == (sys.argv[1] == "shim"), "wrong torch in this child"
out = {}

def plain(r):
    if isinstance(r, (tuple, list)):
        return [plain(v) for v in r]
    host = r.detach().cpu()
    return [str(r.dtype), list(r.shape), [repr(v) for v in host.reshape(-1).tolist()]]

def row(name, f, *tensors):
    for device in ("cpu", "mps"):
        moved = [t.clone().to(device) for t in tensors]
        if SHIM and device == "mps":
            before = torch._C._metal_counters()["host_downloads"]
        try:
            r = f(*moved)
            kinds = {v.device.type for v in (r if isinstance(r, tuple) else (r,))}
            assert kinds <= {device}, kinds
            if SHIM and device == "mps":
                out[name + "|downloads"] = torch._C._metal_counters()["host_downloads"] - before
            out[name + "|" + device] = plain(tuple(r) if isinstance(r, tuple) else r)
        except Exception as e:
            out[name + "|" + device] = "%s: %s" % (type(e).__name__, str(e).splitlines()[0])

def numbers(n, seed, span):
    # the same list in both processes, without either one's generator
    v = []
    x = seed
    for _ in range(n):
        x = (x * 1103515245 + 12345) % (1 << 31)
        v.append((x >> 12) % span - span // 2)
    return v

NAMES = ("float32", "float16", "bfloat16", "int64", "int32", "int8")
for n in (1, 5, 63, 64, 65, 129, 200, 1000):
    for span in (4, 100):                       # many ties, few ties
        x = torch.tensor([numbers(n, s, span) for s in (1, 2, 3)])
        for name in NAMES if n in (5, 200) else ("float32",):
            for k in sorted({1, min(3, n), min(70, n), n}):
                for largest in (True, False):
                    row("topk %s n=%d span=%d k=%d %s" % (name, n, span, k, largest),
                        lambda t: t.topk(k, largest=largest), x.to(getattr(torch, name)))
v = torch.tensor(numbers(3 * 70 * 4, 7, 50)).reshape(3, 70, 4).float()
row("topk dim=0", lambda t: t.topk(2, dim=0), v)
row("topk dim=1", lambda t: t.topk(66, dim=1), v)
row("topk of a transposed view", lambda t: t.transpose(0, 2)[1:].topk(3), v)
row("topk sorted=False", lambda t: t.topk(5, dim=1, sorted=False), v)
nan, inf = float("nan"), float("inf")
special = torch.tensor([1.0, nan, inf, -0.0, 0.0, nan, -inf, 2.0, -1.0] * 9)
for name in ("float32", "float16", "bfloat16"):
    for largest in (True, False):
        row("topk special %s %s" % (name, largest), lambda t: t.topk(80, largest=largest), special.to(getattr(torch, name)))
row("subnormal topk", lambda t: t.topk(4), torch.tensor([0.0, 1e-40, -1e-40, 1.0]))
row("topk beyond 2**53", lambda t: t.topk(3), torch.tensor([2**60, 2**60 + 1, -2**60]))
row("topk k=0", lambda t: t.topk(0), v)
row("topk no rows", lambda t: t.topk(2), torch.zeros(0, 3))
row("topk 0-d", lambda t: t.topk(1), torch.tensor(3.0))
row("topk k too large", lambda t: t.topk(5), v)
row("topk bool", lambda t: t.topk(1), torch.tensor([True, False]))

for classes in ([0, 2, 1], [[4, 0], [3, 3]], [], 2, [0, 5], [0, -1]):
    for n in (5, -1):
        row("one_hot %s %d" % (classes, n), lambda t: F.one_hot(t, n), torch.tensor(classes, dtype=torch.int64))
row("one_hot int32", lambda t: F.one_hot(t, 3), torch.tensor([1], dtype=torch.int32))

masks = {
    "a third": (torch.tensor(numbers(5 * 67, 3, 3)) == 0).reshape(5, 67),
    "none": torch.zeros(4, 70, dtype=torch.bool),
    "all": torch.ones(2, 3, 65, dtype=torch.bool),
    "empty": torch.zeros(0, 3, dtype=torch.bool),
    "0-d true": torch.tensor(True), "0-d false": torch.tensor(False),
    "float": torch.tensor([0.0, -0.0, nan, 1e-40, -3.0]),
}
for name in ("float16", "bfloat16", "int64", "int32", "int8", "uint8"):
    masks[name] = torch.tensor(numbers(130, 5, 3)).abs().to(getattr(torch, name))
for name, m in masks.items():
    row("nonzero " + name, lambda t: t.nonzero(), m)
    row("where " + name, lambda t: torch.where(t), m)
row("nonzero of a transposed view", lambda t: t.t().nonzero(), masks["a third"])
row("nonzero of a slice", lambda t: t[1:, 3:].nonzero(), masks["a third"])

for name in NAMES + ("uint8", "bool"):
    kind = getattr(torch, name)
    base = torch.tensor(numbers(4 * 3 * 5, 11, 90)).reshape(4, 3, 5).to(kind)
    rows = torch.tensor(numbers(6 * 3 * 5, 13, 90)).reshape(6, 3, 5).to(kind)
    pick = torch.tensor([3, 0, 0, 1, 3, 3])
    row("index_add " + name, lambda b, i, r: b.index_add(0, i, r), base, pick, rows)
    row("index_add dim=1 alpha " + name, lambda b, i, r: b.index_add(1, i, r, alpha=2), base, torch.tensor([2, 2]), rows[:4, :2])
    row("index_add_ view " + name, lambda b, i, r: (b.transpose(0, 1).index_add_(1, i, r.transpose(0, 1)), b)[1], base, pick, rows)
b, r = torch.zeros(3, 2), torch.ones(2, 2)
row("index_add int32 index", lambda b, i, r: b.index_add(0, i, r), b, torch.tensor([2, 0], dtype=torch.int32), r)
row("index_add no index", lambda b, i, r: b.index_add(0, i, r), b, torch.tensor([], dtype=torch.int64), r[:0])
row("index_add 0-d", lambda b, i, r: b.index_add(0, i, r), torch.tensor(1.0), torch.tensor([0]), torch.tensor(2.0))
row("index_add too large", lambda b, i, r: b.index_add(0, i, r), b, torch.tensor([0, 3]), r)
row("index_add negative", lambda b, i, r: b.index_add(0, i, r), b, torch.tensor([0, -1]), r)
print(json.dumps(out))
'''
_answers = {}


def _run(side):
    if side not in _answers:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "TORCH_C_ARTEFACT")}
        if side == "shim":
            env["PYTHONPATH"] = _VENDOR
        done = subprocess.run([sys.executable, "-c", _SCRIPT, side], capture_output=True, text=True, timeout=900, env=env)
        assert done.returncode == 0, side + ":\n" + done.stderr[-3000:]
        _answers[side] = json.loads(done.stdout.strip().splitlines()[-1])
    return _answers[side]


def _mps_or_skip():
    if not os.path.isfile(os.path.join(_VENDOR, "torch", "_C.abi3.so")):
        _skip.skip("   (skipped: no vendored shim -- run scripts/vendor/install_shim.sh)")
        return False
    try:
        _C._aten_dispatch("aten.ones.default", [1], device=_C.device("mps"))
    except (NotImplementedError, RuntimeError) as e:
        _skip.skip("   (skipped: no mps device on this machine -- %s)" % str(e).splitlines()[0])
        return False
    return True


def _compare(prefix, least, downloads, follows="mps"):
    """Every row whose name begins with `prefix`; `follows` is upstream's
    device for an answer. An error always follows upstream's cpu."""
    if not _mps_or_skip():
        return
    ours, theirs = _run("shim"), _run("upstream")
    names = sorted(k[:-4] for k in ours if k.startswith(prefix) and k.endswith("|mps"))
    assert len(names) >= least, (prefix, len(names))
    wrong = []
    for name in names:
        got, cpu, mps = ours[name + "|mps"], theirs[name + "|cpu"], theirs[name + "|mps"]
        want = cpu if isinstance(cpu, str) or follows == "cpu" else mps
        if prefix == "index_add" and isinstance(cpu, str):
            want = ours[name + "|cpu"]
        if got != want:
            wrong.append("%s: %s, wanted %s" % (name, str(got)[:300], str(want)[:300]))
        elif not isinstance(got, str):
            count = ours[name + "|downloads"]
            if count > downloads:
                wrong.append("%s: %d downloads" % (name, count))
        if prefix.startswith("topk") and "special" not in name and not isinstance(cpu, str) \
                and "sorted=False" not in name and got[0] != cpu[0]:
            wrong.append("%s: not the values of upstream's cpu" % name)
    assert not wrong, "%d of %d rows:\n%s" % (len(wrong), len(names), "\n".join(wrong[:12]))


def test_topk():
    _compare("topk", 100, 0)
    _compare("subnormal topk", 1, 0, follows="cpu")


def test_one_hot():
    _compare("one_hot", 13, 1)


def test_nonzero():
    _compare("nonzero", 14, 1)


def test_where_with_one_argument():
    _compare("where", 12, 1)


def test_index_add():
    _compare("index_add", 25, 1, follows="cpu")


def test_the_five_left_the_refusal_list_and_only_routers_reach_the_host_halves():
    refused = set(_C._shim_mps_host_readback_ops())
    assert not refused & {"aten.topk.default", "aten.one_hot.default", "aten.nonzero.default", "aten.where.default",
                          "aten.index_add.default", "aten.index_add_.default"}
    mods = test_shim._all_rs_modules()
    if mods is None:
        _skip.skip("   (skipped: torchnative/rust/torch_c/src is not beside this file)")
        return
    for half, router in (("topk_on_host", "topk_default"), ("one_hot_on_host", "one_hot_default"),
                         ("nonzero_on_host", "nonzero_default"), ("where_on_host", "where_default"),
                         ("index_add_on_host", "index_add_common")):
        callers = {fn for fn, body in mods["aten"][0].items() if half in test_shim._CALL_IN_MODULE.findall(body)}
        assert callers == {router}, (half, callers)
        assert "is_cpu()" in mods["aten"][0][router] or "Device::Cpu" in mods["aten"][0][router], router


def _main():
    items = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    return 1 if _skip.run_tests(items, suite="test_mpsmoe") else 0


if __name__ == "__main__":
    raise SystemExit(_main())
