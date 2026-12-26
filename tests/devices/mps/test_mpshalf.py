"""float16/bfloat16 on `mps`: one Metal kernel per op, not widen-compute-narrow (issue #542).

float16 decode of SmolLM2-135M on `mps` ran at half of float32's speed. Every
half-precision `mm`/`matmul` widened both operands to float32 on each call (a new
Metal buffer and a conversion kernel each, which made the step host-bound), and
every `+ - *` was three kernels. Claims:

* *float16 arithmetic is native and exact*: `add`, `sub`, `mul` of two float16
  `mps` tensors open one compute encoder and equal the CPU result bit for bit
  over every 16-bit pattern (paired with a shuffled partner). Killed by sending
  them back through the widened path (3 encoders) or by a native kernel that
  rounds differently.
* *half GEMM is native*: `mm` and `matmul` (the `linear` route) of float16 and
  bfloat16 `mps` operands open one compute encoder and agree with the float32
  product within the dtype's tolerance (the sum order is the GEMM kernel's).
"""

import os
import pathlib
import sys

_TESTS_DIR = pathlib.Path(__file__).resolve().parents[2]
for extra in (_TESTS_DIR / "_support", _TESTS_DIR.parent / "torchnative" / "python"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")

import _skip  # noqa: E402


def _torch():
    if not (_TESTS_DIR.parent / "torchnative" / "python" / "torch" / "__init__.py").is_file():
        return None
    import torch

    if not hasattr(torch._C, "_metal_counters") or not torch.backends.mps.is_available():
        return None
    return torch


def _encoders(torch, f):
    before = torch._C._metal_counters()["compute_encoders"]
    out = f()
    return out, torch._C._metal_counters()["compute_encoders"] - before


def test_float16_add_sub_mul_are_one_native_kernel_bit_equal_to_the_cpu():
    torch = _torch()
    if torch is None:
        _skip.skip("no mps device or vendored tree not built")
        return
    torch.manual_seed(1)
    n = 1 << 16
    a = (torch.arange(n, dtype=torch.int32) - 32768).to(torch.int16).view(torch.float16)
    b = a[torch.randperm(n)]
    am, bm = a.to("mps"), b.to("mps")
    for name, f in (("add", torch.add), ("sub", torch.sub), ("mul", torch.mul)):
        out, enc = _encoders(torch, lambda: f(am, bm))
        assert enc == 1, f"{name}: {enc} compute encoders, expected one native kernel"
        cpu, mps = f(a, b), out.cpu()
        same = (cpu.view(torch.int16) == mps.view(torch.int16)) | (cpu.isnan() & mps.isnan())
        assert bool(same.all()), f"{name}: {int((~same).sum())} of {n} differ from the CPU"
    print("ok   test_float16_add_sub_mul_are_one_native_kernel_bit_equal_to_the_cpu")


def test_half_mm_and_matmul_are_one_native_kernel_within_tolerance():
    torch = _torch()
    if torch is None:
        _skip.skip("no mps device or vendored tree not built")
        return
    torch.manual_seed(2)
    x, w = torch.randn(1, 1, 576), torch.randn(1536, 576) / 24
    want = (x @ w.t()).double()
    for dt, tol in ((torch.float16, 2e-2), (torch.bfloat16, 6e-2)):
        xm, wm = x.to(dt).to("mps"), w.to(dt).to("mps")
        wt = wm.t()
        for name, f in (("mm", lambda: torch.mm(xm[0], wt)), ("matmul", lambda: torch.matmul(xm, wt))):
            out, enc = _encoders(torch, f)
            assert out.dtype == dt, (name, out.dtype)
            assert enc == 1, f"{dt} {name}: {enc} compute encoders, expected one native GEMM"
            err = (out.cpu().double().reshape(want.shape) - want).abs().max().item()
            assert err < tol, f"{dt} {name}: max error {err} against the float32 product"
    print("ok   test_half_mm_and_matmul_are_one_native_kernel_within_tolerance")


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(list(globals().items())):
        if not name.startswith("test_") or not callable(fn):
            continue
        _skip._state["current"] = name
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            if name in _skip._state["skipped"]:
                print(f"SKIP test_mpshalf: {name} -- {_skip._state['skipped'][name]}")
        _skip._state["current"] = None
    raise SystemExit(1 if failures else 0)
