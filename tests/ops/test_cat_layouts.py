"""`torch.cat` of entries that do not lie in order: values, strides, dtype and errors are upstream's.

`layout.rs::cat_in_order` writes such a result once; before, candle's `cat` copied every entry three times
(transformers' `rotate_half` of a transposed query, #692). The same script runs here and on upstream PyTorch in a
process of its own, and every answer is compared exactly.

What can fail: a wrong run length takes numbers of a neighbour (sliced, expanded, permuted rows); a forgotten offset
turns the sliced ones; an entry without elements that is not handed on turns the empty rows.
"""

import json
import os
import pathlib
import subprocess
import sys

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
_REPO = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
_VENDOR = str(_REPO / "torchnative" / "python")
sys.path.insert(0, _VENDOR)

_SCRIPT = r'''
import itertools, json, torch
out = {}
def row(name, f):
    try:
        t = f()
        out[name] = [str(t.dtype), list(t.shape), list(t.stride()), t.to(torch.float64).reshape(-1).tolist()]
    except Exception as e:
        out[name] = [type(e).__name__, str(e).splitlines()[0]]
names = ("float32", "float16", "bfloat16", "float64", "int64", "int32", "int16", "int8", "uint8", "bool")
def entries(kind):
    x = (torch.arange(2 * 5 * 4 * 6) % 101).to(getattr(torch, kind))
    a = x.reshape(2, 5, 4, 6).transpose(1, 2)
    return {
        "in order": a.contiguous(), "transposed": a, "reversed": x.reshape(6, 5, 4, 2).permute(3, 2, 1, 0),
        "expanded": x[:5].reshape(1, 1, 5, 1).expand(2, 4, 5, 6), "every second": x.repeat(2).reshape(2, 5, 4, 12).transpose(1, 2)[..., 1::2],
        "channels last": x.reshape(2, 4, 5, 6).to(memory_format=torch.channels_last),
        "overlapping": x.as_strided((2, 4, 5, 6), (3, 2, 1, 1), 7),
    }
for kind in names:
    e = entries(kind)
    for (m, a), (n, b) in itertools.product(e.items(), e.items()):
        for dim in (0, 1, 2, 3, -1):
            row("%s: %s, %s, dim %d" % (kind, m, n, dim), lambda: torch.cat((a, b), dim))
    a = e["transposed"]
    row(kind + ": halves", lambda: torch.cat((a[..., 3:], a[..., :3]), -1))
    row(kind + ": one piece overlaps the other", lambda: torch.cat((a[..., 1:5], a[..., 2:6]), -1))
    row(kind + ": other lengths", lambda: torch.cat((a[:, :1], a, a[:, 1:3]), 1))
    row(kind + ": with an empty slice", lambda: torch.cat((a[..., :0], a, a[..., 6:]), -1))
    row(kind + ": with an old empty one", lambda: torch.cat((torch.empty(0), a), -1))
    row(kind + ": only empty", lambda: torch.cat((a[:0], a[:0]), 1))
    row(kind + ": alone", lambda: torch.cat((a,), 1))
    row(kind + ": another length", lambda: torch.cat((a, a[:, :2]), 0))
    row(kind + ": another rank", lambda: torch.cat((a, a[0]), 0))
    row(kind + ": no such axis", lambda: torch.cat((a, a), 4))
    row(kind + ": two axes", lambda: torch.cat((a[0, 0].t(), a[0, 1].t()), 1))
    for other in names:
        row("%s and %s" % (kind, other), lambda: torch.cat((a, entries(other)["transposed"]), -1))
x = torch.arange(240.0, requires_grad=True); a = x.reshape(2, 5, 4, 6).transpose(1, 2)
y = torch.cat((-a[..., 3:], a[..., :3]), -1); (y * torch.arange(240.0).reshape(y.shape)).sum().backward()
row("gradient", lambda: x.grad)
print(json.dumps(out))
'''


def _answers(shim):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "TORCH_C_ARTEFACT")}
    if shim:
        env["PYTHONPATH"] = _VENDOR
    done = subprocess.run([sys.executable, "-c", _SCRIPT], capture_output=True, text=True, timeout=300, env=env)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_every_mix_of_layouts_is_upstreams():
    ours, theirs = _answers(True), _answers(False)
    assert ours.keys() == theirs.keys() and len(ours) > 2500, len(ours)
    wrong = ["%s: %s, wanted %s" % (name, str(ours[name])[:160], str(want)[:160]) for name, want in theirs.items() if ours[name] != want]
    assert not wrong, "%d of %d:\n%s" % (len(wrong), len(theirs), "\n".join(wrong[:20]))
    assert sum(isinstance(a[1], str) for a in theirs.values()) >= 30, "the refusals are not among the rows"


if __name__ == "__main__":
    failed = 0
    for name, test in sorted((n, t) for n, t in globals().items() if n.startswith("test_")):
        try:
            test()
            print("ok  ", name)
        except Exception as e:
            failed += 1
            print("FAIL", name + ":", "%s: %s" % (type(e).__name__, e))
    sys.exit(1 if failed else 0)
