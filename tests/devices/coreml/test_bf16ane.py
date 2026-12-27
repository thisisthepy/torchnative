"""The first real checkpoint the CoreML arm met, and what it cost to take it.

docs/graph/NPU2.md §7 landed `to(torchnative.device.npu)` for two leaf types
and measured the Neural Engine actually running them. Every module it was
measured on was hand-built here, in float32. The obvious next thing --

    m = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M",
                                             dtype="auto")
    m.to(torchnative.device.npu)

-- raised `CoreMLRefused: no numpy dtype mapped for torch.bfloat16`. Modern
Hugging Face checkpoints are overwhelmingly bfloat16 and `dtype="auto"` is the
spelling the documentation teaches, so the path worked on everything it was
built against and refused the first real model it was pointed at. `float16`
was missing from the same map, for no reason at all.

**The conversion is a widening and it is exact.** numpy has no bfloat16 and
`ml_dtypes` is not a dependency here, so a bf16 numpy array cannot be produced
at all; and `torch._C._shim_tensor_bytes` refuses *both* half-width floats by
name, so even float16 -- which numpy does have -- cannot cross as its own
bytes. bf16 and f16 are both strict subsets of float32, so widening to float32
moves no value, keeps the byte route that removed the shutdown segfault
(docs/graph/NPU2.md §7.3), and leaves the float16 narrowing where it already
was: in `ct.convert(compute_precision=FLOAT16)`. Narrowing here instead would
round twice, and would be wrong outright for `precision="float32"`.

What that narrowing costs on this checkpoint was measured rather than reasoned
about. bf16 and f16 are the same width split differently -- 8 exponent bits
and 7 of mantissa against 5 and 10 -- so f16 *gains* mantissa and loses range,
and the only error is at the two ends. Over all 134,515,008 SmolLM2-135M
weights: zero overflow to inf, 60 elements flush to zero, worst absolute
error 2.98e-08. That is under the float32 tolerance, so neither grade moves.

**And then the model lowers, runs, and a decode step still does not reach the
unit.** All 211 `Linear`s swap, the whole model forwards through CoreML and
picks the same next token as its own eager forward -- and `MLComputePlan`
prefers the **CPU** for every one of those 211 leaves at batch 1. Four of the
model's five distinct Linear shapes reach the Neural Engine at a
prefill-shaped batch of 128; `lm_head` (576->49152) does not reach it at 128
either. That is the finding, not a defect, and it is asserted here so that
nobody reads "SmolLM2 lowered" as "SmolLM2 ran on the Neural Engine".

**One defect was found, and this file is the reason it was found late.** The
first version of these tests compiled every leaf at the real shape *before*
forwarding -- something a caller cannot do, because `_CoreMLLinear` compiles
lazily and the forward is the only thing that supplies a real shape. With that
escape hatch the suite was green while the path a user types --
`from_pretrained` -> `to(device.npu)` -> `model(x)` -- **ended the process**,
with no traceback and no "Segmentation fault" line. The escape hatch is gone
and `_NAIVE_SCRIPT` drives the caller's path with nothing in front of it.

The mechanism turned out to have nothing to do with forwards. `predict` is not
as synchronous as it looks: CoreML keeps the `MLFeatureValue` wrapping each
numpy input bound into a *lingering* execution stream, and some milliseconds
later a libdispatch worker runs `-[MLE5ExecutionStream resetAfterLingering:]`,
which destroys it, which drops `libcoremlpython`'s reference to the array. If
that is the last reference the object is freed **on a thread that does not
hold the GIL** -- `_PyObject_Free` is the innermost frame of the crash report
-- which corrupts CPython's heap, and the next thing to walk it dies.
`gc.collect()` is what usually walks it, and `coremltools.convert` ends with
one, which is why the first diagnosis was "convert inside a forward". Measured
on one leaf with no torch forward anywhere: feed dropped, 5 crashes out of 5;
feed retained, 0 out of 5. `coreml._predict` retains them, and the leaves reuse
one input buffer per compiled shape so the retention stays bounded.

Skips say by name what is missing, for docs/devices/VULKAN3.md §6.1's reason.
"""

import glob
import json
import os
import struct

from test_shim import _CKPT_VENDOR_SHIM, _STDOUT_GUARD, _npu_fixture
import _skip


#: The motivating checkpoint, read from the Hugging Face cache and never
#: downloaded: a gate that reaches the network is a gate that fails for a
#: reason that is not about this repository.
_SMOL = "HuggingFaceTB/SmolLM2-135M"


#: The preamble every script in this file runs before anything else.
#:
#: It lives in `test_shim` now rather than here, because it is not this
#: file's problem: `test_coremlops.py` had the same two writers on stdout
#: and no guard, and was intermittently red under the gate for it. One
#: copy, so a fixture anywhere splices in the text this file's guard test
#: drives. Re-bound to the local name so that test is unchanged.


_BF16_SCRIPT = r"""
import io
import json
import os
import sys
import warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")

@STDOUT_GUARD@

import torch

out = {"is_shim": hasattr(torch._C, "_aten_implemented")}

try:
    import coremltools as ct
    out["coremltools"] = ct.__version__
except Exception as error:
    out["coremltools"] = None
    out["import_error"] = f"{type(error).__name__}: {error}"
    print(json.dumps(out), file=_stdout, flush=True)
    raise SystemExit(0)

import numpy as np

import torchnative
from torchnative import device as tn_device
from torchnative.export import coreml as C
from torchnative.export.decompose import DecomposedTrace


def capture(fn, *inputs):
    torch._C._capture_begin(list(inputs))
    with torch.no_grad():
        produced = fn(*inputs)
    produced = produced if isinstance(produced, (list, tuple)) else [produced]
    trace = torch._C._capture_end(list(produced))
    return DecomposedTrace(
        trace.guards, trace.constants, trace.constant_values,
        trace.nodes, trace.outputs,
    )


_OURS = ("torchnative ", "nn.Module.to(")


def ours(caught):
    return [str(w.message) for w in caught if str(w.message).startswith(_OURS)]


resolution = tn_device.npu.resolve()
out["resolution"] = {"backend": resolution.backend,
                     "unit": resolution.unit, "source": resolution.source}

try:
    # -- 1. the marshalling question, on its own ---------------------------
    #
    # Deliberately values that make the widening's exactness checkable by
    # hand: each is representable in bfloat16, so the float32 array must
    # carry them with no error whatsoever.
    exact = [1.5, -2.25, 3.0, 0.125, -64.0]
    out["marshal"] = {}
    for label, dt in (("bfloat16", torch.bfloat16), ("float16", torch.float16)):
        entry = {}
        t = torch.tensor(exact).to(dt)
        try:
            arr = C._np(t)
        except Exception as error:
            entry["error"] = f"{type(error).__name__}: {error}"
        else:
            entry["dtype"] = str(arr.dtype)
            entry["values"] = [float(v) for v in arr]
            # The identity that makes "the grade cannot move" a fact rather
            # than a hope: the array from the half-width tensor is the array
            # from its float32 widening, bit for bit.
            widened = C._np(t.to(torch.float32))
            entry["identical_to_widened"] = bool(np.array_equal(arr, widened))
        out["marshal"][label] = entry

    # The two values that tell a widening from a narrowing. Both are
    # representable in bfloat16 and neither is representable in float16 --
    # 1e20 is above f16's largest finite value and 1e-10 is below its
    # smallest subnormal -- so a `_np` that routed bfloat16 through float16
    # would hand back `inf` and `0.0` here while still agreeing on every
    # ordinary number.
    out["range"] = {}
    try:
        t = torch.tensor([1e20, -1e20, 1e-10]).to(torch.bfloat16)
        arr = C._np(t)
        out["range"] = {
            "dtype": str(arr.dtype),
            "finite": bool(np.isfinite(arr).all()),
            "nonzero": bool((arr != 0).all()),
            "values": [float(v) for v in arr],
        }
    except Exception as error:
        out["range"] = {"error": f"{type(error).__name__}: {error}"}

    # -- 2. a bfloat16 Linear at SmolLM2's shape, lowered ------------------
    #
    # 576 -> 1536 is SmolLM2-135M's MLP up/gate projection. The two batches
    # are the two regimes a transformer actually runs in: 1 is a decode step,
    # 128 is a prefill chunk.
    w = torch.randn(1536, 576).to(torch.bfloat16)
    b = torch.randn(1536).to(torch.bfloat16)
    out["bf16_linear"] = {}
    for batch in (1, 128):
        leaf = C._CoreMLLinear(w, b, precision="float16",
                               compute_units=ct.ComputeUnit.ALL)
        leaf._compile_for(batch, probe=True)
        rows = C.computes(leaf._report["plans"][-1]["rows"])
        out["bf16_linear"][str(batch)] = {
            "preferred": sorted({r["preferred"] for r in rows}),
            "supported": sorted({d for r in rows for d in r["supported"]}),
            "ops": [r["op"] for r in rows],
        }
    # -- 2a. the same question at a size that clears the program threshold -
    #
    # 576 -> 1536 holds 0.88M weights, an order of magnitude under the ~4.7M
    # `docs/graph/ANEDECODE.md` §3 measures, so its batch-1 CPU verdict says
    # nothing about bfloat16: a float16 leaf of that shape is CPU-preferred
    # too. 576 -> 49152 holds 28.3M and is the one shape a per-leaf program
    # carries on its own, so it is where "are bfloat16-sourced weights
    # excluded from the conv path on the unit?" can actually be asked.
    wh = torch.randn(49152, 576).to(torch.bfloat16)
    bh = torch.randn(49152).to(torch.bfloat16)
    head = C._CoreMLLinear(wh, bh, precision="float16",
                           compute_units=ct.ComputeUnit.ALL)
    head._compile_for(1, probe=True)
    rows = C.computes(head._report["plans"][-1]["rows"])
    out["bf16_head"] = {
        "preferred": sorted({r["preferred"] for r in rows}),
        "supported": sorted({d for r in rows for d in r["supported"]}),
        "ops": [r["op"] for r in rows],
    }
    del wh, bh, head

    # It runs, from a bfloat16 input, and hands a bfloat16 tensor back.
    leaf = C._CoreMLLinear(w, b, precision="float16",
                           compute_units=ct.ComputeUnit.ALL)
    x = torch.randn(1, 576).to(torch.bfloat16)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        y = leaf(x)
    out["bf16_forward"] = {
        "dtype": str(y.dtype),
        "shape": list(y.shape),
        "finite": bool(np.isfinite(C._np(y)).all()),
        "warnings": ours(caught),
    }

    # -- 2b. what compiling leaves behind on disk --------------------------
    #
    # Counted in `NSTemporaryDirectory()` and not in `$TMPDIR`, because the
    # two are not the same place: CoreML's native side ignores the
    # environment variable, which is why pointing `TMPDIR` at another volume
    # does not move these.
    import subprocess as _sp
    _native = _sp.run(["getconf", "DARWIN_USER_TEMP_DIR"],
                      capture_output=True, text=True).stdout.strip()

    def _bundles():
        return {n for n in os.listdir(_native) if n.endswith(".mlmodelc")}

    # That directory is shared by every process of this user, so a snapshot
    # difference counts other processes' live models as ours. Instead, every
    # compiled bundle *this* process writes is recorded where it is written,
    # and other coremltools processes are looked for while the window is open.
    # See the test's docstring for the measurement behind this.
    import coremltools.libcoremlpython as _L
    import coremltools.models.model as _ct_model
    import coremltools.models.utils as _ct_utils

    _loads, _plan_native, _plan_dest = [], [], []
    _Proxy = _L._MLModelProxy
    _real_native_compile = _Proxy.compileModel
    _real_compile_model = _ct_utils.compile_model

    class _RecordingProxy(_Proxy):
        # What `MLModel` constructs; its bundle is the `tmpXXXXXXXX` one.
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            _loads.append(self.get_compiled_model_path())

    def _recording_native_compile(path):
        produced = _real_native_compile(path)
        _plan_native.append(produced)
        return produced

    def _recording_compile_model(*args, **kwargs):
        produced = _real_compile_model(*args, **kwargs)
        _plan_dest.append(produced)
        return produced

    _pids = set()
    _saw_self = []

    def _sample_coreml_processes():
        # Every process of this user with a `libcoremlpython` mapped, which is
        # every process that can write a `tmpXXXXXXXX.mlmodelc` from Python.
        got = _sp.run(["/usr/sbin/lsof", "-nP", "-u", str(os.getuid()),
                       "-a", "-d", "txt", "-Fpn"],
                      capture_output=True, text=True).stdout
        pid = None
        for line in got.splitlines():
            if line.startswith("p"):
                pid = int(line[1:])
            elif line.startswith("n") and "libcoremlpython" in line:
                if pid == os.getpid():
                    _saw_self.append(True)
                else:
                    _pids.add(pid)

    probe = C._CoreMLLinear(w, b, precision="float16",
                            compute_units=ct.ComputeUnit.ALL)
    before = _bundles()
    _ct_model._MLModelProxy = _RecordingProxy
    _Proxy.compileModel = staticmethod(_recording_native_compile)
    _ct_utils.compile_model = _recording_compile_model
    try:
        _sample_coreml_processes()
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            for batch in (11, 13, 17):
                probe._compile_for(batch, probe=True)
                _sample_coreml_processes()
    finally:
        _ct_model._MLModelProxy = _Proxy
        _Proxy.compileModel = staticmethod(_real_native_compile)
        _ct_utils.compile_model = _real_compile_model
    # While the models are alive, `ct.convert`'s own `tmpXXXXXXXX.mlmodelc`
    # is legitimately on disk -- it belongs to the `MLModel`. What matters is
    # what is left **after** they are released, so the probe is dropped first
    # and the difference taken then.
    during = _bundles() - before
    loads_present = sum(os.path.isdir(p) for p in _loads)
    del probe
    import gc as _gc
    _gc.collect()
    _gc.collect()
    survived = _bundles() - before
    _sample_coreml_processes()

    recorded = {os.path.basename(p.rstrip("/"))
                for p in _loads + _plan_native + _plan_dest}
    out["bundles"] = {
        "compiles": 3,
        "loads": [os.path.basename(p.rstrip("/")) for p in _loads],
        "loads_in_native_temp": bool(_loads) and all(
            os.path.dirname(p.rstrip("/")) == _native.rstrip("/")
            for p in _loads),
        "loads_present_during": loads_present,
        "loads_survived": [p for p in _loads if os.path.exists(p)],
        "plan_native": _plan_native,
        "plan_destinations": _plan_dest,
        "plan_survived": [p for p in _plan_native + _plan_dest
                          if os.path.exists(p)],
        "unattributed_during": sorted(during - recorded),
        "unattributed_survived": sorted(survived - recorded),
        "foreign_pids": sorted(_pids),
        "detector_saw_self": bool(_saw_self),
    }

    # -- 3. the agreement grades, through coreml.verify and no other ------
    #
    # `verify` grades a *trace*, and `compile_model`'s input specs are
    # float32 by contract, so what is graded here is the float32 widening --
    # which is the point: section 1 has already established that the widening
    # is the identity on the values, so this is the bf16 checkpoint's grade.
    lin = torch.nn.Linear(576, 1536).eval()
    xf = torch.randn(128, 576)
    trace = capture(lin, xf)
    out["verify"] = {}
    for label, float32 in (("float16", False), ("float32", True)):
        out["verify"][label] = C.verify(
            trace, [xf], float32=float32, tolerance=1.0,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
        )

except Exception as error:  # noqa: BLE001
    import traceback
    out["bf16_error"] = traceback.format_exc()

print(json.dumps(out), file=_stdout, flush=True)
"""


#: The real model, in a **subprocess of its own**, and that is not tidiness.
#:
#: Running the marshalling checks, a compiled leaf and two `verify` calls in
#: the same process as `from_pretrained` reproducibly **segfaults inside
#: `coremltools.converters.convert`** -- three stages that each pass alone.
#: docs/graph/NPU2.md §7.3 recorded the same shape of failure for a different
#: cause, and the lesson there applies here: a fixture that crashes after
#: printing its JSON makes every claim in it, and one that crashes before it
#: reports nothing about the thing it was actually measuring. So the model
#: gets a clean interpreter.
_SMOL_SCRIPT = r"""
import io
import json
import os
import sys
import warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")

@STDOUT_GUARD@

import torch

out = {"is_shim": hasattr(torch._C, "_aten_implemented")}

try:
    import coremltools as ct
    out["coremltools"] = ct.__version__
except Exception as error:
    out["coremltools"] = None
    out["import_error"] = f"{type(error).__name__}: {error}"
    print(json.dumps(out), file=_stdout, flush=True)
    raise SystemExit(0)

import numpy as np

import torchnative
from torchnative import device as tn_device
from torchnative.export import coreml as C

_OURS = ("torchnative ", "nn.Module.to(")


def ours(caught):
    return [str(w.message) for w in caught if str(w.message).startswith(_OURS)]


resolution = tn_device.npu.resolve()
out["resolution"] = {"backend": resolution.backend,
                     "unit": resolution.unit, "source": resolution.source}

try:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        "HuggingFaceTB/SmolLM2-135M", dtype="auto").eval()
    out["checkpoint_dtypes"] = sorted({str(p.dtype) for p in model.parameters()})

    # `eager=False`: the probe compiles every lowered leaf at batch 1, and
    # this model has 211 of them at a batch no forward here uses. What this
    # fixture measures is the report and the compute plans; the *default*
    # spelling, probe included, is driven end to end by `_NAIVE_SCRIPT`.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.to(tn_device.npu, eager=False)
    report = model.torchnative_offload
    out["smol"] = {
        "warnings": ours(caught),
        "n_swapped": len(report["swapped"]),
        "left_on_cpu": report["left_on_cpu"],
        "skipped": report["skipped"][:4],
        "n_skipped": len(report["skipped"]),
        "deferred": report["deferred"],
        "fully_offloaded": report["fully_offloaded"],
        "fraction_moved": report["fraction_moved"],
        "parameters_moved": report["parameters_moved"],
        "parameters_total": report["parameters_total"],
        "precision": report["precision"],
        "decoder_groups": report.get("decoder_groups", []),
        "decoder_plans": report.get("decoder_plans", []),
        "leaf_types": sorted({type(m).__name__
                              for m in model.modules()
                              if not list(m.children())}),
    }

    # -- MLComputePlan per distinct shape, decode batch against prefill ----
    seen = {}
    for name, leaf in model.named_modules():
        if type(leaf).__name__ != "_CoreMLLinear":
            continue
        seen.setdefault((leaf.in_features, leaf.out_features), (name, leaf))
    out["smol_plans"] = {}
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        for (in_f, out_f), (name, leaf) in sorted(seen.items()):
            entry = {"example": name}
            for batch in (1, 128):
                leaf._compile_for(batch, probe=True)
                rows = C.computes(leaf._report["plans"][-1]["rows"])
                entry[str(batch)] = sorted({r["preferred"] for r in rows})
            out["smol_plans"][f"{in_f}->{out_f}"] = entry

except Exception as error:  # noqa: BLE001
    import traceback
    out["smol_error"] = traceback.format_exc()

print(json.dumps(out), file=_stdout, flush=True)
"""


#: The path a user actually types, driven end to end in **one process with no
#: pre-compilation**: `from_pretrained` -> `to(device.npu)` -> `model(x)`.
#:
#: It gets its own script because the first version of this file did not drive
#: it. The fixture compiled every leaf at the real shape before forwarding,
#: which is something a *caller* cannot do -- `_CoreMLLinear` compiles lazily
#: on first use, and the only thing that supplies a real shape is the forward
#: itself. So the tests passed while `to(device.npu)` handed back a model
#: whose first forward **ended the process**: no traceback, no "Segmentation
#: fault" line, nothing. That is the exact shape of defect this project keeps
#: finding, and this fixture exists so that it cannot come back.
#:
#: `eager=False` here is not the workaround it replaced. The eager probe
#: compiles at batch 1 and this model's forward is batch 5, so the probe never
#: covers the shape the forward uses -- skipping it changes only how long the
#: fixture takes, not which compilations happen inside the forward. Every
#: compile this test is about still happens where it happened before: in
#: `forward`.
_NAIVE_SCRIPT = r"""
import io
import json
import os
import sys
import warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")

@STDOUT_GUARD@

import torch

out = {"is_shim": hasattr(torch._C, "_aten_implemented")}

try:
    import coremltools as ct
    out["coremltools"] = ct.__version__
except Exception as error:
    out["coremltools"] = None
    out["import_error"] = f"{type(error).__name__}: {error}"
    print(json.dumps(out), file=_stdout, flush=True)
    raise SystemExit(0)

import numpy as np

import torchnative
from torchnative import device as tn_device
from torchnative.export import coreml as C

resolution = tn_device.npu.resolve()
out["resolution"] = {"backend": resolution.backend,
                     "unit": resolution.unit, "source": resolution.source}

try:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        "HuggingFaceTB/SmolLM2-135M", dtype="auto").eval()
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        reference = model(ids).logits
        # The same checkpoint widened to float32: the truth both the
        # checkpoint's own bfloat16 forward and the lowered one are graded on.
        reference32 = AutoModelForCausalLM.from_pretrained(
            "HuggingFaceTB/SmolLM2-135M", dtype=torch.float32).eval()(ids).logits
        # A real sentence for the argmax claim (see the tests for why).
        from transformers import AutoTokenizer
        text = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")(
            "The capital of France is", return_tensors="pt").input_ids
        text_reference = model(text).logits

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        model.to(tn_device.npu, eager=False)
    report = model.torchnative_offload
    out["lowered"] = report["fraction_moved"]
    out["n_leaves"] = len(report["swapped"])

    # Nothing between the lowering and the forward. No `_compile_for`, no
    # probe, no warm-up: every one of the 211 leaves meets its shape for the
    # first time inside this call.
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        with torch.no_grad():
            produced = model(ids).logits

    # And a second forward at a *different* shape, so the answer cannot be
    # "it survived because nothing had to compile the second time". Any
    # buffer this arm reuses has to give the right answer when the input
    # changes underneath it.
    with torch.no_grad():
        produced_text = model(text).logits

    other = torch.tensor([[7, 8, 9]])
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        with torch.no_grad():
            produced_other = model(other).logits

    # A third at the FIRST shape with DIFFERENT tokens. This is the one that
    # makes the staleness check non-vacuous: a reused buffer that is never
    # refilled reuses the *same* buffer object at the same shape, so it would
    # hand back the first call's logits here and a test that only repeated
    # the first input would not notice.
    other_tokens = torch.tensor([[11, 12, 13, 14, 15]])
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        with torch.no_grad():
            produced_diff = model(other_tokens).logits

    # And a fourth, back at the first input: the buffer must have been
    # refilled with *this* input and not left holding the third call's.
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        with torch.no_grad():
            again = model(ids).logits

    out["naive"] = {
        "shape": list(produced.shape),
        "argmax": int(produced[0, -1].argmax()),
        "dtype": str(produced.dtype),
        "reference_argmax": int(reference[0, -1].argmax()),
        "finite": bool(np.isfinite(C._np(produced.to(torch.float32))).all()),
        "other_shape": list(produced_other.shape),
        "repeat_is_stable": float(np.abs(
            C._np(again.to(torch.float32))
            - C._np(produced.to(torch.float32))).max()),
        "different_input_differs": float(np.abs(
            C._np(produced_diff.to(torch.float32))
            - C._np(produced.to(torch.float32))).max()),
        "max_abs_logit_diff": float(np.abs(
            C._np(produced.to(torch.float32))
            - C._np(reference.to(torch.float32))).max()),
        "scale": float(np.abs(C._np(reference.to(torch.float32))).max()),
        "text_argmax": int(produced_text[0, -1].argmax()),
        "text_reference_argmax": int(text_reference[0, -1].argmax()),
        "err_vs_f32": float(np.abs(
            C._np(produced.to(torch.float32)) - C._np(reference32)).max()),
        "bf16_err_vs_f32": float(np.abs(
            C._np(reference.to(torch.float32)) - C._np(reference32)).max()),
    }
except Exception as error:  # noqa: BLE001
    import traceback
    out["naive_error"] = traceback.format_exc()

print(json.dumps(out), file=_stdout, flush=True)
"""


#: Every script runs `_STDOUT_GUARD` first. Spliced rather than repeated so
#: that `test_the_fixture_guard_stops_a_write_that_bypasses_sys_stdout` is
#: exercising the same text the fixtures run.
_BF16_SCRIPT = _BF16_SCRIPT.replace("@STDOUT_GUARD@", _STDOUT_GUARD)
_SMOL_SCRIPT = _SMOL_SCRIPT.replace("@STDOUT_GUARD@", _STDOUT_GUARD)
_NAIVE_SCRIPT = _NAIVE_SCRIPT.replace("@STDOUT_GUARD@", _STDOUT_GUARD)


_CACHE = {}


def _fixture_or_skip():
    """The fixture, or `None` with the reason printed by name."""
    if not os.path.isfile(_CKPT_VENDOR_SHIM):
        _skip.skip("   (skipped: vendored tree has no _C.abi3.so)")
        return
    if not _checkpoint_path():
        _skip.skip(f"   (skipped: {_SMOL} is not in the Hugging Face cache)")
        return
    if "f" not in _CACHE:
        _CACHE["f"] = _npu_fixture(_BF16_SCRIPT)
    result = _CACHE["f"]
    if result["coremltools"] is None:
        _skip.skip("   (skipped: coremltools not installed for this interpreter)")
        return
    if result.get("resolution", {}).get("backend") != "coreml":
        _skip.skip("   (skipped: this host's npu does not resolve to the coreml "
              "backend)")
        return
    if "bf16_error" in result:
        raise AssertionError(
            "the bfloat16 fixture raised; this is a failure and not a "
            "skip:\n" + result["bf16_error"]
        )
    return result


def _smol_or_skip():
    """The real-model fixture, in its own interpreter, or `None` by name."""
    if not os.path.isfile(_CKPT_VENDOR_SHIM):
        _skip.skip("   (skipped: vendored tree has no _C.abi3.so)")
        return
    if not _checkpoint_path():
        _skip.skip(f"   (skipped: {_SMOL} is not in the Hugging Face cache)")
        return
    if "s" not in _CACHE:
        _CACHE["s"] = _npu_fixture(_SMOL_SCRIPT)
    result = _CACHE["s"]
    if result["coremltools"] is None:
        _skip.skip("   (skipped: coremltools not installed for this interpreter)")
        return
    if result.get("resolution", {}).get("backend") != "coreml":
        _skip.skip("   (skipped: this host's npu does not resolve to the coreml "
              "backend)")
        return
    if "smol_error" in result:
        raise AssertionError(
            "the SmolLM2 fixture raised; this is a failure and not a "
            "skip:\n" + result["smol_error"]
        )
    return result


def _naive_or_skip():
    """The naive-path fixture, or `None` by name.

    A crash here arrives as `_npu_fixture` raising on a non-zero return code,
    which is the point: the defect this covers produced **no** Python-level
    error at all.
    """
    if not os.path.isfile(_CKPT_VENDOR_SHIM):
        _skip.skip("   (skipped: vendored tree has no _C.abi3.so)")
        return
    if not _checkpoint_path():
        _skip.skip(f"   (skipped: {_SMOL} is not in the Hugging Face cache)")
        return
    if "n" not in _CACHE:
        _CACHE["n"] = _npu_fixture(_NAIVE_SCRIPT)
    result = _CACHE["n"]
    if result["coremltools"] is None:
        _skip.skip("   (skipped: coremltools not installed for this interpreter)")
        return
    if result.get("resolution", {}).get("backend") != "coreml":
        _skip.skip("   (skipped: this host's npu does not resolve to the coreml "
              "backend)")
        return
    if "naive_error" in result:
        raise AssertionError(
            "the naive-path fixture raised; this is a failure and not a "
            "skip:\n" + result["naive_error"]
        )
    return result



def _checkpoint_path():
    """The cached `model.safetensors` for `_SMOL`, or `None`."""
    home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    pattern = os.path.join(
        home, "hub", "models--" + _SMOL.replace("/", "--"),
        "snapshots", "*", "model.safetensors")
    found = sorted(glob.glob(pattern))
    return found[0] if found else None


def _checkpoint_tensors():
    """Every tensor in the checkpoint as `(name, dtype, exact float32 array)`.

    Read with `numpy` and `struct` alone, deliberately. The claim being made
    is about the *checkpoint's* numbers, and reading them through the library
    under test would let a marshalling defect agree with itself. bfloat16's
    bit pattern is the top half of the float32 one, so `u16 << 16` is an exact
    widening and needs nothing that knows what bfloat16 is.
    """
    import numpy as np

    path = _checkpoint_path()
    with open(path, "rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
        body = handle.read()
    for name, entry in sorted(header.items()):
        if name == "__metadata__":
            continue
        start, end = entry["data_offsets"]
        raw = np.frombuffer(body[start:end], dtype=np.uint16)
        yield name, entry["dtype"], (raw.astype(np.uint32) << 16).view(np.float32)


def test_the_motivating_checkpoint_really_is_bfloat16_end_to_end():
    """The premise, checked rather than assumed.

    If SmolLM2 were stored in float32 this whole file would be about a
    refusal nobody hits.
    """
    path = _checkpoint_path()
    if path is None:
        _skip.skip(f"   (skipped: {_SMOL} is not in the Hugging Face cache)")
        return
    dtypes = {dtype for _, dtype, _ in _checkpoint_tensors()}
    assert dtypes == {"BF16"}, dtypes


def test_no_smollm2_weight_leaves_float16s_range_so_the_cast_loses_no_value():
    """The measured half of the conversion decision.

    bfloat16 and float16 are the same width split differently: 8 exponent
    bits and 7 of mantissa against 5 and 10. So float16 **gains** mantissa
    and **loses range**, which means a bf16 value inside f16's normal range
    converts with no error at all and everything that can go wrong is at the
    two ends: above 65504 to `inf`, below 5.96e-08 to zero.

    Measured, not assumed, because "assume either way" is exactly what this
    round was told not to do. The numbers are asserted as bounds rather than
    printed, so a future checkpoint that does leave the range goes red here
    rather than silently producing infinities inside `ct.convert`.
    """
    import numpy as np

    path = _checkpoint_path()
    if path is None:
        _skip.skip(f"   (skipped: {_SMOL} is not in the Hugging Face cache)")
        return

    F16_MAX = 65504.0
    F16_MIN_SUBNORMAL = 5.960464477539063e-08
    total = overflow = flushed = 0
    biggest = 0.0
    worst_abs = 0.0
    for _, _, values in _checkpoint_tensors():
        magnitude = np.abs(values)
        total += magnitude.size
        biggest = max(biggest, float(magnitude.max()))
        overflow += int((magnitude > F16_MAX).sum())
        nonzero = magnitude[magnitude > 0]
        flushed += int((nonzero < F16_MIN_SUBNORMAL).sum())
        roundtrip = values.astype(np.float16).astype(np.float32)
        worst_abs = max(worst_abs, float(np.abs(roundtrip - values).max()))

    assert total == 134515008, total
    assert overflow == 0, f"{overflow} weights would become inf in float16"
    assert biggest < F16_MAX, biggest
    assert biggest > 1.0, biggest          # not a degenerate all-tiny checkpoint
    assert flushed < total // 1000000, flushed
    # The whole cost of the narrowing, and it is below `verify`'s float32 bar.
    assert worst_abs < 2e-5, worst_abs
    assert worst_abs <= F16_MIN_SUBNORMAL, worst_abs


def test_a_bfloat16_tensor_reaches_numpy_as_an_exact_float32_array():
    """`_np` widens rather than refusing, and the widening moves no value."""
    r = _fixture_or_skip()
    if r is None:
        return
    entry = r["marshal"]["bfloat16"]
    assert "error" not in entry, entry
    assert entry["dtype"] == "float32", entry
    assert entry["values"] == [1.5, -2.25, 3.0, 0.125, -64.0], entry


def test_compiling_leaves_no_compiled_bundle_behind_in_the_system_temp():
    """`compute_plan` used to orphan one `.mlmodelc` per compile, forever.

    Anatomy, measured: `ct.convert` writes a `tmpXXXXXXXX.mlmodelc` that
    belongs to the `MLModel` and is removed when that object is collected --
    including at interpreter shutdown -- and `MLModel.predict` writes none.
    The one that stayed was **ours**: `compute_plan` calls
    `coremltools.models.utils.compile_model(package)` with no destination, and
    that writes `m_<UUID>.mlmodelc` somewhere the `finally: rmtree` around it
    does not reach. One per compile, 0.64 MiB each, never content-addressed --
    three compiles of the *same* program left three -- and no hook at any
    level to reach them by.

    Measured over a full gate before the fix: `tmp*.mlmodelc` +0 and
    `*.mlpackage` +0 (those two clean themselves), `m_*.mlmodelc` **+454,
    +650 MB**. So this was the whole of what this repository was leaking.

    The count is of `NSTemporaryDirectory()`, which is **not** `$TMPDIR` --
    CoreML's native side ignores the variable.

    **That directory belongs to the user, not to this process, and that made
    the old form of this test unsound.** It took a snapshot before the three
    compiles and after the release and called the difference "survived". Every
    Python process of this account that loads an `MLModel` writes its
    `tmpXXXXXXXX.mlmodelc` into the same place, and `run.sh` running suites
    serially says nothing about other worktrees' gates or other agents. The
    difference therefore counted *their* live models too. That was the whole
    of this test's intermittency, measured: a passing run shows `during: 3`,
    the failing gate showed `during: 6, survived: 3`, and with one neighbour
    process that converts and holds three models the old assertion failed
    **6 runs in 10**. Every survivor was `tmp*`, eight of ten carried the
    neighbour's own `get_compiled_model_path()` names, the other two belonged to
    another agent's process on the machine, and all of them were gone once
    their owners dropped them. No object of ours outlived its scope: with the
    neighbour running, the probe's three bundles were removed on `del` every
    time.

    So the fixture now **attributes** instead of subtracting. It records every
    compiled bundle this process's CoreML entry points write during the window
    -- each `MLModel` load's `get_compiled_model_path()`, each
    `_MLModelProxy.compileModel` output and each `compile_model` destination.
    What that makes true:

    * **What this process wrote must be gone, with no exception.** Both
      defects this file exists for land here: the `m_<UUID>` bundle from an
      undestined `compile_model`, and an `MLModel` kept alive past its scope.
    * **A survivor nobody recorded is tolerated only when another process that
      has `libcoremlpython` mapped was observed during the window.** That is
      the one condition under which a stranger's bundle can be here. With no
      such process, an unrecorded survivor means a writer this fixture does not
      know about, and it fails. The detector is `lsof`, and it must see **this**
      process, so a broken detector fails the test rather than excusing
      everything (see the next test).

    What this cannot see (AGENTS.md §17.4): a CoreML user with no
    `libcoremlpython` (Swift, `coremlcompiler`) writing here during the window,
    and a foreign Python process that loads, compiles and **crashes** between
    two detector samples. The first would show up as an unexcused survivor, a
    red that names the bundle. The second is a stranger's leak that we would
    report as ours.
    """
    r = _fixture_or_skip()
    if r is None:
        return
    bundles = r["bundles"]
    assert bundles["compiles"] == 3, bundles
    assert "error" not in bundles, bundles
    # What this process wrote: nothing of it survives the models.
    assert bundles["loads_survived"] == [], bundles
    assert bundles["plan_survived"] == [], bundles
    # What nobody here wrote: only while someone else was compiling.
    if bundles["unattributed_survived"]:
        assert bundles["foreign_pids"], (
            "a compiled bundle this process did not record survived, and no "
            "other process with libcoremlpython mapped was running: ", bundles)
        print(f"   (tolerated {len(bundles['unattributed_survived'])} "
              f"unattributed survivor(s): coremltools processes "
              f"{bundles['foreign_pids']} were running during the window)")


def test_every_bundle_this_process_compiles_is_attributed_to_it():
    """The measurement that makes the previous test's excuse safe.

    Tolerating strangers' bundles is only honest if attribution cannot quietly
    miss this process's own. So each part is checked separately:

    * three probe compiles give **three** `MLModel` bundles, each in the native
      temp directory, each on disk while its model is alive. That both
      confirms the recorder saw them and confirms the directory is the right
      one to look in;
    * `compute_plan` compiled **three** times, and the recorder saw every
      native output and every destination;
    * the `lsof` detector reports **this** process, since it has
      `libcoremlpython` mapped. A detector that cannot see us cannot see anyone,
      and would turn the tolerance into a blanket excuse;
    * with no other coremltools process observed, **every** bundle added
      during the window is one we recorded. That is the check that found
      `m_<UUID>` in the first place, and it still stands whenever the machine
      lets it.
    """
    r = _fixture_or_skip()
    if r is None:
        return
    bundles = r["bundles"]
    assert "error" not in bundles, bundles
    assert len(bundles["loads"]) == 3, bundles
    assert bundles["loads_in_native_temp"] is True, bundles
    assert bundles["loads_present_during"] == 3, bundles
    assert len(bundles["plan_native"]) == 3, bundles
    assert len(bundles["plan_destinations"]) == 3, bundles
    assert bundles["detector_saw_self"] is True, bundles
    if not bundles["foreign_pids"]:
        assert bundles["unattributed_during"] == [], bundles


def test_float16_is_in_the_map_too_and_is_not_a_second_refusal():
    """float16 was missing for no reason: numpy has it, and the same
    `_shim_tensor_bytes` refusal applies to it, so the same widening answers
    it. A user with an f16 checkpoint should not meet the bf16 wall."""
    r = _fixture_or_skip()
    if r is None:
        return
    entry = r["marshal"]["float16"]
    assert "error" not in entry, entry
    assert entry["dtype"] == "float32", entry
    assert entry["values"] == [1.5, -2.25, 3.0, 0.125, -64.0], entry


def test_the_widening_is_the_identity_so_no_agreement_grade_can_move():
    """The array from a half-width tensor **is** the array from its float32
    widening, bit for bit. That is what makes "adding a bfloat16 source does
    not move the grade" a fact about the program handed to CoreML rather than
    a tolerance argument."""
    r = _fixture_or_skip()
    if r is None:
        return
    for label in ("bfloat16", "float16"):
        assert r["marshal"][label]["identical_to_widened"] is True, r["marshal"]


def test_the_widening_keeps_bfloat16s_range_which_a_float16_route_would_lose():
    """Why the conversion is to float32 and not to float16.

    float16 is the precision the Neural Engine runs, so converting straight
    to it looks free. It is not: bfloat16 and float16 are the same width split
    differently, and float16's exponent is three bits shorter. 1e20 and 1e-10
    are ordinary bfloat16 numbers and are `inf` and `0.0` in float16.

    Widening to float32 keeps them and leaves the narrowing where it already
    was -- in `ct.convert(compute_precision=FLOAT16)`, which is the same cast
    a float32 checkpoint has always gone through. It also makes
    `precision="float32"` mean what it says: there, nothing is narrowed at
    all, and a `_np` that had rounded to float16 would have thrown the range
    away before the spelling was consulted.
    """
    r = _fixture_or_skip()
    if r is None:
        return
    got = r["range"]
    assert "error" not in got, got
    assert got["dtype"] == "float32", got
    assert got["finite"] is True, got
    assert got["nonzero"] is True, got
    assert got["values"][0] > 1e19, got
    assert got["values"][1] < -1e19, got
    assert 0.0 < got["values"][2] < 1e-9, got


def test_the_two_agreement_grades_are_where_npu2_left_them():
    """Graded through `coreml.verify`, at its own tolerance, not a new one.

    float32 must still meet verify's own 2e-05 and float16 must still not,
    at SmolLM2's 576->1536 projection. Adding a bfloat16 source is only
    honest if it leaves this split exactly as docs/graph/NPU2.md §1.1 set it.
    """
    r = _fixture_or_skip()
    if r is None:
        return
    f32 = r["verify"]["float32"]
    f16 = r["verify"]["float16"]
    assert f32["executed"] is True and f16["executed"] is True, r["verify"]
    assert f32["max_abs_diff"] <= 2e-5, f32
    assert f16["max_abs_diff"] > 2e-5, f16
    assert f16["max_abs_diff"] < 5e-2, f16


def test_a_bfloat16_linear_lowers_and_runs_and_gives_bfloat16_back():
    """End to end on one leaf: bfloat16 in, CoreML in the middle, bfloat16
    out. `state_dict()` and `generate()` must not learn anything about the
    hardware, which means the dtype the caller had is the dtype it gets."""
    r = _fixture_or_skip()
    if r is None:
        return
    forward = r["bf16_forward"]
    assert forward["dtype"] == "torch.bfloat16", forward
    assert forward["shape"] == [1, 1536], forward
    assert forward["finite"] is True, forward


def test_a_bfloat16_linear_reaches_the_unit_at_the_size_that_reaches_it():
    """The lowering itself is unaffected by where the weights came from.

    Same leaf, same shape, two batches: the unit is supported at both and
    preferred only at the larger one. If widening bfloat16 had changed the
    program CoreML sees, this is where it would show.

    **The op name at batch 1 changed and the verdict did not.**
    `docs/graph/ANEDECODE.md` rewrites a batch-1 leaf as a 1x1 `ios16.conv`
    over rank-4 `(1, C, 1, 1)`, so `ops` here reads `ios16.conv` where it
    used to read `ios16.linear`. That is asserted rather than relaxed,
    because *which* form the leaf emits at batch 1 is now a decision this
    repository makes and a silent return to `linear` would cost `lm_head`
    the unit.

    What did **not** change is `preferred`: CPU at batch 1, NeuralEngine at
    128. It would have been easy to read that CPU as "the conv rewrite is a
    regression for bfloat16", and it is not one -- 576 -> 1536 holds 0.88M
    weights and the program threshold §3 measures is ~4.7M, so this shape is
    CPU-preferred at batch 1 in *either* form and at float16 as well
    (`test_anedecode.py::test_the_four_projection_shapes_are_still_cpu_at_batch_one`
    asserts exactly that for the float16 leaf of this shape). The dtype the
    weights arrived in is not what decides it, which is this test's premise
    and is still true. `test_a_bfloat16_linear_is_not_excluded_from_the_conv_path`
    is the positive control for that claim.
    """
    r = _fixture_or_skip()
    if r is None:
        return
    small, large = r["bf16_linear"]["1"], r["bf16_linear"]["128"]
    assert small["ops"] == ["ios16.conv"], small
    assert "NeuralEngine" in small["supported"], small
    assert small["preferred"] == ["CPU"], small
    assert large["ops"] == ["ios16.linear"], large
    assert large["preferred"] == ["NeuralEngine"], large


def test_a_bfloat16_linear_is_not_excluded_from_the_conv_path():
    """The control that makes the CPU verdict above a size and not a dtype.

    A bfloat16 `Linear` of 576 -> 49152, widened to float16 by this file's
    own path, compiled at batch 1 through the conv rewrite: **NeuralEngine**.
    So bfloat16-sourced weights reach the unit through `ios16.conv` at the
    size where anything does, and the batch-1 CPU result one test above is
    the ~4.7M program threshold rather than a bfloat16 exclusion.

    Without this, "bfloat16 at batch 1 is CPU" and "bfloat16 cannot use the
    conv path" are the same observation, and the first would have been read
    as the second.
    """
    r = _fixture_or_skip()
    if r is None:
        return
    head = r["bf16_head"]
    assert head["ops"] == ["ios16.conv"], head
    assert head["preferred"] == ["NeuralEngine"], head


def test_a_real_smollm2_checkpoint_lowers_and_names_everything_it_did_not():
    """The goal of the round: `from_pretrained(dtype="auto").to(device.npu)`.

    All 211 `Linear`s move. Everything else is **named** -- the embedding,
    the norms, the activation -- and the offload is partial, so it warns.
    Zero leaves would still be a refusal; this asserts the other side of that
    contract, that a partial one is never silent.
    """
    r = _smol_or_skip()
    if r is None:
        return
    smol = r["smol"]
    assert r["checkpoint_dtypes"] == ["torch.bfloat16"], r["checkpoint_dtypes"]
    # 15 decoder-group programs (two layers each, docs/graph/ANEGEN.md) and
    # `lm_head`; it was 211 Linear leaves before the groups.
    assert smol["n_swapped"] == 16, smol
    assert smol["n_skipped"] == 0, smol["skipped"]
    assert smol["deferred"] == [], smol
    assert smol["precision"] == "float16", smol
    assert smol["fully_offloaded"] is False, smol
    # The total is now counted before the groups replace the layers (their
    # weights live in the programs, not in `parameters()`), so the tied
    # `lm_head` no longer inflates the denominator: 134514432 of 134515008.
    assert 0.9999 < smol["fraction_moved"] <= 1.0, smol
    assert smol["parameters_moved"] == 134514432, smol
    # Named by type and count, not merely absent from `swapped`. The 60 layer
    # norms and 30 activations are inside the programs; the final norm is not.
    assert smol["left_on_cpu"] == {
        "Embedding": 1, "LlamaRMSNorm": 1, "LlamaRotaryEmbedding": 1,
    }, smol["left_on_cpu"]
    assert any("PARTIAL offload" in w for w in smol["warnings"]), smol["warnings"]
    for kind in ("Embedding", "LlamaRMSNorm"):
        assert any(kind in w for w in smol["warnings"]), (kind, smol["warnings"])
    assert "_CoreMLDecoderGroup" in smol["leaf_types"], smol["leaf_types"]
    # The swap really happened in the tree, not just in the report.
    assert "_CoreMLLinear" in smol["leaf_types"], smol["leaf_types"]
    assert "Linear" not in smol["leaf_types"], smol["leaf_types"]


def test_a_decode_step_reaches_the_neural_engine_on_none_of_its_linears():
    """The result that "SmolLM2 lowered" must not be read as.

    `MLComputePlan` at batch 1 -- the shape a decode step actually has --
    prefers the **CPU** for every distinct Linear shape in this model, while
    the unit is in the supported column for all of them. docs/graph/NPU2.md
    §2.1 measured the same crossover and the same cause: CoreML weighs
    dispatch cost against work, and a 576-wide projection of one token is not
    enough work. A prefill-shaped batch is a different answer, which is why
    both are read here on the same leaves.

    This is asserted rather than reported so that a change which made batch 1
    reach the unit would go red and be looked at, instead of quietly
    improving a claim nobody re-measured.

    **It went red, and this is the looking at it.** `docs/graph/ANEDECODE.md`
    found that the attribution above -- "a 576-wide projection of one token is
    not enough work" -- is wrong. Size is not what excludes a batch-1 leaf: a
    rank-2 `ios16.linear` is CPU-preferred at batch 1 at *every* output width
    out to 49152 and in a program holding 64 of them, so there is no amount of
    work that buys it the unit. The *form* is what excludes it, and the same
    arithmetic as a 1x1 `ios16.conv` over rank-4 `(1, C, 1, 1)` is not
    excluded. With that rewrite in `_CoreMLLinear`, `lm_head` -- 28.3M weights,
    the only shape in this model large enough to clear the ~4.7M-weight
    *program* threshold on its own, since this project compiles one program
    per leaf -- now reaches the NeuralEngine at batch 1.

    So the title is no longer "none of its linears", and rather than delete
    the test or soften it to something that cannot fail, it asserts the
    partition: the four projections are still CPU at batch 1, `lm_head` is
    NeuralEngine, and both halves go red if either moves. The intent is
    unchanged -- an unre-measured improvement still cannot pass through here.
    """
    r = _smol_or_skip()
    if r is None:
        return
    # **And it moved again** (docs/graph/ANEGEN.md): the four projections no
    # longer exist as leaves. `to(device.npu)` puts whole decoder layers, two
    # per program, into CoreML, which is ANEDECODE3's answer to their being
    # CPU at batch 1 one leaf at a time. The partition asserted now: the only
    # Linear leaf left is `lm_head`, NeuralEngine at batch 1, and every
    # decoder-group program is NeuralEngine on every op.
    plans = r["smol_plans"]
    assert set(plans) == {"576->49152"}, sorted(plans)
    assert plans["576->49152"]["1"] == ["NeuralEngine"], plans["576->49152"]
    smol = r["smol"]
    assert len(smol["decoder_groups"]) == 15, smol["decoder_groups"]
    assert len(smol["decoder_plans"]) == 15, smol["decoder_plans"]
    for plan in smol["decoder_plans"]:
        assert plan.get("preferred") == ["NeuralEngine"], plan


def test_the_whole_model_runs_through_coreml_and_picks_the_same_next_token():
    """"Lowered" is a claim about a swap; this is the executed one.

    All 211 leaves, the real prompt, and the logits compared against the same
    model's own eager forward before the swap. The token chosen must be the
    same token -- that is the property a user notices, and it is not implied
    by the max-abs number on logits this large.

    Driven through the naive fixture and no other, because an executed claim
    made on a path the caller cannot take is the defect this file's docstring
    is about.
    """
    r = _naive_or_skip()
    if r is None:
        return
    naive = r["naive"]
    assert r["n_leaves"] == 16, r  # 15 decoder groups + lm_head (ANEGEN.md)
    assert naive["shape"] == [1, 5, 49152], naive
    assert naive["finite"] is True, naive
    assert naive["dtype"] == "torch.bfloat16", naive
    # The argmax is asserted on a real sentence, not on `[1, 2, 3, 4, 5]`.
    # That input makes every position an attention sink near 2e4, and its
    # first-place token is precision noise: float32 picks 7910, upstream's
    # bfloat16 407, the shim's bfloat16 9612 (measured 2026-10-26), and the
    # decoder-group lowering 407. On "The capital of France is" all three
    # precisions pick 260. `[1, 2, 3, 4, 5]` keeps the error bar of
    # `test_the_executed_logits_agree_at_float16_and_are_not_asserted_at_float32`.
    assert naive["text_argmax"] == naive["text_reference_argmax"], naive


def test_the_shape_that_never_reaches_the_unit_is_the_output_projection():
    """576->49152 is CPU-preferred at batch 128 -- the one shape in this
    model for which prefill does not help. Named because "most of it
    reaches the unit at prefill" is true and "all of it does" is not.

    The name says "never" and that is now only true of batch 128. At batch 1
    this same shape is the *only* one that does reach the unit, through
    `docs/graph/ANEDECODE.md`'s conv rewrite -- so the two batches have
    swapped which of them is the exception, and the assertion here is
    deliberately still about 128 alone."""
    r = _smol_or_skip()
    if r is None:
        return
    plans = r["smol_plans"]
    assert plans["576->49152"]["128"] == ["CPU"], plans["576->49152"]
    # 576->1536 used to be the prefill-NeuralEngine contrast here; it is now
    # inside a decoder-group program (docs/graph/ANEGEN.md), not a leaf.
    assert "576->1536" not in plans, sorted(plans)


def test_a_cpu_preferred_decode_shape_warns_instead_of_looking_offloaded():
    """The leaf says so at the first real forward.

    A caller who wrote `to(device.npu)`, got no error, and ran a decode step
    would otherwise believe the Neural Engine ran it. docs/graph/NPU2.md §1 is
    that exact failure at model scale.
    """
    r = _fixture_or_skip()
    if r is None:
        return
    warns = r["bf16_forward"]["warnings"]
    assert any("is NOT what it preferred" in w for w in warns), warns
    assert any("MLComputePlan says ['CPU']" in w for w in warns), warns


def test_the_path_a_user_types_survives_its_own_first_forward():
    """`from_pretrained` -> `to(device.npu)` -> `model(x)`, one process, no
    pre-compilation of any kind.

    This is the test the first version of this file did not have. Its fixture
    compiled every leaf at the real shape before forwarding -- an escape hatch
    a caller does not have, because `_CoreMLLinear` compiles lazily and the
    forward is the only thing that supplies a real shape. With that hatch, the
    suite was green while `model(x)` **ended the process**: no traceback, no
    "Segmentation fault" line, nothing a user could see.

    A crash shows up here as `_npu_fixture` raising on the subprocess's return
    code (-11), so this cannot pass by silence.
    """
    r = _naive_or_skip()
    if r is None:
        return
    naive = r["naive"]
    assert naive["shape"] == [1, 5, 49152], naive
    assert naive["finite"] is True, naive
    # The argmax is asserted on a real sentence, not on `[1, 2, 3, 4, 5]`.
    # That input makes every position an attention sink near 2e4, and its
    # first-place token is precision noise: float32 picks 7910, upstream's
    # bfloat16 407, the shim's bfloat16 9612 (measured 2026-10-26), and the
    # decoder-group lowering 407. On "The capital of France is" all three
    # precisions pick 260. `[1, 2, 3, 4, 5]` keeps the error bar of
    # `test_the_executed_logits_agree_at_float16_and_are_not_asserted_at_float32`.
    assert naive["text_argmax"] == naive["text_reference_argmax"], naive
    assert r["lowered"] > 0.82, r


def test_a_second_forward_at_another_shape_also_survives_and_is_not_stale():
    """The forward is not a one-shot, and the retained input buffers are
    refilled.

    Holding on to the arrays handed to `MLModel.predict` is what makes the
    first forward survive (see this file's docstring), and the cheapest way to
    bound that retention is to reuse one buffer per shape. A reused buffer
    that was not refilled would return the previous call's answer, so the
    third forward here repeats the first input and must reproduce the first
    answer **exactly**, with a different shape's forward in between.
    """
    r = _naive_or_skip()
    if r is None:
        return
    naive = r["naive"]
    assert naive["other_shape"] == [1, 3, 49152], naive
    # Same shape, different tokens: the buffer was refilled.
    assert naive["different_input_differs"] > 1.0, naive
    # Same shape, same tokens, after two other calls: bit-for-bit the same.
    assert naive["repeat_is_stable"] == 0.0, naive


#: How far apart 16-bit forwards of SmolLM2-135M are from one another on the
#: worst-case input `[1, 2, 3, 4, 5]`, as a fraction of their distance from
#: float32 (issue #515: 9.66 to 10.28 measured, 6.5%).
_SIXTEEN_BIT_SPREAD = 0.10


def test_the_executed_logits_agree_at_float16_and_are_not_asserted_at_float32():
    """The honest grade for what just ran.

    These logits are a 30-layer float16 accumulation, not a single op, and
    they are not compared through `coreml.verify` because `verify` grades a
    captured trace and this is a whole transformer. So the claim made is the
    weak one and it is named weak: the difference is small *relative to the
    logits' own scale*, and nothing here pretends it meets the 2e-05 that the
    word "agrees" means elsewhere in this project. Stated so that "it stopped
    crashing" cannot be bought with a wrong answer.

    **The bar is upstream's own bfloat16 error, AGENTS.md §16's method.** It
    was `max_abs_logit_diff / scale < 0.05` against the checkpoint's bfloat16
    forward while only the Linear leaves were lowered. With whole decoder
    layers in float16 programs (docs/graph/ANEGEN.md) that read 9.34 / 27.4 =
    0.34 on this input, and the input is the reason: `[1, 2, 3, 4, 5]` makes
    every position an attention sink near 2e4, the worst case for any 16-bit
    format. On the same input upstream's own bfloat16 forward is 9.66 away
    from float32 (scale 24.8) and picks a different argmax (407 against
    7910), so a fixed 5% bar graded the lowered model against a reference
    that is itself further from the truth. Both are now graded against the
    float32 forward, and the lowered model may be no further from it than
    the bfloat16 checkpoint is, within the spread 16-bit forwards have among
    themselves on this input.

    **Why "within the spread" (issue #515).** The bar was `err_vs_f32 <=
    bf16_err_vs_f32` with no margin, and the right-hand side is this shim's
    own bfloat16 forward, which is not a fixed number: it read 10.2835 when
    this test was merged (a09e0c91, lowered 10.2210, a pass by 0.06) and
    10.0989 once aarch64 took the skinny matmul kernel (#464,
    `TORCHNATIVE_SKINNY_GEMM=0` still reads 10.2836), while the lowered model
    did not move (10.2239). A more accurate bfloat16 kernel turned the test
    red on an Apple M1 with nothing wrong. Measured 2026-12-13 on this input,
    maximum distance from the float32 logits (scale 27.25): upstream torch
    2.13 bfloat16 9.6592, shim bfloat16 10.0989 or 10.2836 by kernel, the
    float16 ANE programs 10.2239. Four 16-bit forwards span 6.5%, so the
    margin is `_SIXTEEN_BIT_SPREAD` = 10%. A wrong answer is not near it: a
    lowered model that lost a layer is as far away as the logits are large
    (scale 27 against 10), and the text prompt's argmax is asserted exactly
    in the tests above.
    """
    r = _naive_or_skip()
    if r is None:
        return
    naive = r["naive"]
    assert naive["scale"] > 1.0, naive
    assert naive["bf16_err_vs_f32"] > 0.0, naive
    assert naive["err_vs_f32"] <= naive["bf16_err_vs_f32"] * (1.0 + _SIXTEEN_BIT_SPREAD), naive
    # The margin must not be what lets a broken model through: an error the
    # size of the logits themselves is wrong whatever bfloat16 does.
    assert naive["err_vs_f32"] < 0.5 * naive["scale"], naive
    assert naive["max_abs_logit_diff"] > 0.0, naive


def test_the_fixture_guard_stops_a_write_that_bypasses_sys_stdout():
    """The fixtures' stdout carries the JSON and nothing else -- including
    writes that never go through Python.

    CoreML's ANE compiler writes `CreateBnnsGraphProgramFromMIL` diagnostics
    straight to file descriptor 1 when it cannot produce a bundle, which
    `sys.stdout = io.StringIO()` does not intercept. That made this suite
    flaky, and a flaky gate gets re-run rather than read.

    Driven on `_STDOUT_GUARD` itself, in a subprocess, with an `os.write(1,
    ...)` standing in for the native one -- so this is the same text the three
    fixtures run and not a paraphrase of it. Nullified by replacing the guard
    with `sys.stdout = io.StringIO()`: two lines instead of one.
    """
    import subprocess
    import sys

    script = (
        "import io, json, os, sys\n"
        + _STDOUT_GUARD
        + '\nos.write(1, b"CreateBnnsGraphProgramFromMIL: native noise\\n")\n'
        + 'print("also via sys.stdout")\n'
        + 'print(json.dumps({"ok": True}), file=_stdout, flush=True)\n'
    )
    proc = subprocess.run([sys.executable, "-c", script],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.strip().splitlines()
    assert lines == ['{"ok": true}'], lines


def _main():
    items = [(name, fn) for name, fn in sorted(globals().items())
              if name.startswith("test_")]
    failures = _skip.run_tests(items, suite="test_bf16ane")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
