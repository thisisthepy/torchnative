"""Special values, where a documented rule was not what upstream does (issue #732).

Each rule was written down without a run of upstream at that value: softmax of a 0-d tensor, the power 0.5,
`addmm` with `alpha=0`, a negative order of `vector_norm` on nothing, and the gradients of `x**0` and `relu`.
So every case here runs in both builds and the answers, or the kinds of error, are compared as they are.

What this cannot find: a rule whose value is not in the list.
"""

import json
import os
import pathlib
import subprocess
import sys

_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "tests" / "_support")]

import _skip

_VENDOR = str(_REPO_ROOT / "torchnative" / "python")

_CASES = r'''
import json, sys
import torch
ours = hasattr(torch._C, "_aten_implemented")
assert ours == (sys.argv[1] == "ours")
n, i = float("nan"), float("inf")
devices = ["cpu"]
try:
    torch.ones(1, device="mps").cpu(); devices.append("mps")
except Exception:
    pass
out = {}
def put(name, f):
    try:
        r = f(); r = r if isinstance(r, tuple) else (r,)
        out[name] = [[str(x.dtype), list(x.shape), [repr(v) for v in x.detach().cpu().flatten().tolist()]] for x in r]
    except BaseException as e:
        out[name] = type(e).__name__
def grad(f, x):
    x = x.clone().requires_grad_(True); f(x).sum().backward(); return x.grad
torch.manual_seed(0)
some = torch.rand(1001) * 100
for d in devices:
    for t in (torch.float32, torch.float16, torch.bfloat16):
        k = "%s %s " % (d, t)
        odd = torch.tensor([n, i, -i, 0.0, -0.0, 1.0, 4.0], dtype=t).to(d)
        for v in (n, i, -i, 3.0): put(k + "softmax of a number %s" % v, lambda: torch.softmax(torch.tensor(v, dtype=t).to(d), 0))
        put(k + "log_softmax of a number", lambda: torch.log_softmax(torch.tensor(i, dtype=t).to(d), 0))
        for p in (0.5, -0.5):
            put(k + "pow %s" % p, lambda: odd ** p)
            if d == "cpu": put(k + "pow %s of many" % p, lambda: some.to(t) ** p)
        a = torch.tensor([[i, 1.0], [2.0, 3.0]], dtype=t).to(d)
        put(k + "addmm alpha=0", lambda: torch.addmm(torch.ones(2, 2, dtype=t).to(d), a, a, alpha=0))
        put(k + "addmm beta=0", lambda: torch.addmm(torch.full((2, 2), n, dtype=t).to(d), a, a, beta=0))
        put(k + "gradient of x**0", lambda: grad(lambda x: x ** 0, odd))
        put(k + "gradient of relu", lambda: grad(torch.relu, odd))
        put(k + "eye", lambda: torch.eye(3, dtype=t, device=d)); put(k + "eye 2x4", lambda: torch.eye(2, 4, dtype=t, device=d))
    put(d + " eye int64", lambda: torch.eye(3, dtype=torch.int64, device=d)); put(d + " eye bool", lambda: torch.eye(2, dtype=torch.bool, device=d))
for o in (-2, -1, -0.5, 0, 0.5, 3, i, -i):
    for dim in (None, 0, 1, (0, 1)): put("vector_norm %s %s" % (o, dim), lambda: torch.linalg.vector_norm(torch.empty(2, 0), o, dim=dim))
low = torch.tensor([-2**63, 7, -7]); put("floor_divide", lambda: torch.floor_divide(low, torch.tensor([-1, -2, 2])))
def leaf(*seeds, **kw):
    def run():
        x = torch.ones(2, requires_grad=True)
        for s in seeds: x.backward(s, **kw)
        return x.grad
    return run
put("leaf", leaf(torch.ones(2))); put("leaf twice", leaf(torch.ones(2), torch.full((2,), 3.0))); put("leaf without a seed", leaf(None))
put("leaf of another shape", leaf(torch.ones(3))); put("leaf, no gradient wanted", lambda: torch.ones(2).backward(torch.ones(2)))
def seed_stays():
    x, s = torch.ones(2, requires_grad=True), torch.ones(2)
    x.backward(s); x.backward(s); return x.grad, s
put("the seed is not written to", seed_stays)
def hooked():
    x = torch.ones(2, requires_grad=True); x.register_hook(lambda g: g * 10); x.backward(torch.ones(2)); return x.grad
put("leaf with a hook", hooked)
x = torch.ones(2, requires_grad=True); put("grad of a leaf", lambda: torch.autograd.grad(x, x, torch.ones(2)))
z = torch.zeros(2)
for name, mean, std in (("a number", z, -1.0), ("NaN", z, n), ("a tensor", 0.0, z - 1), ("two tensors", z, z - 1), ("a tensor of NaN", z, z / 0)):
    put("normal, a negative deviation in " + name, lambda: torch.normal(mean, std))
print("RESULT " + json.dumps(out))
'''


def _run(mode):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "TORCH_C_ARTEFACT")}
    env["TORCH_USE_RTLD_GLOBAL"] = "1"
    if mode == "ours":
        env["PYTHONPATH"] = _VENDOR
    return subprocess.run([sys.executable, "-c", _CASES, mode], capture_output=True, text=True, timeout=600, env=env)


def _result(done):
    lines = [l for l in done.stdout.splitlines() if l.startswith("RESULT ")]
    assert done.returncode == 0 and lines, (done.stdout[-500:], done.stderr[-3000:])
    return json.loads(lines[-1][len("RESULT "):])


def test_special_values_are_upstreams():
    if not (pathlib.Path(_VENDOR) / "torch" / "_C.abi3.so").is_file():
        _skip.skip("no vendored shim installed")
        return
    done = _run("upstream")
    if "No module named 'torch'" in done.stderr or "AssertionError" in done.stderr:
        _skip.skip("upstream torch is not installed")
        return
    want, got = _result(done), _result(_run("ours"))
    shared = [k for k in want if k in got]
    assert len(shared) >= 90, len(shared)
    bad = ["%s: %s, upstream %s" % (k, str(got[k])[:300], str(want[k])[:300]) for k in shared if got[k] != want[k]]
    assert not bad, "\n".join(bad)
    print("   %d values" % len(shared))


if __name__ == "__main__":
    sys.exit(_skip.run_tests([(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")], suite="test_special_values"))
