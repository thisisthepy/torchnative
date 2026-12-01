"""Intel NPU (Core Ultra / AI Boost) reach-the-device layer.

`docs/devices/INTELNPU.md` is the design record. This module reaches the Intel NPU through
the OpenVINO **C** API over `ctypes`, compiles a model for device `"NPU"`, runs it,
and **asserts where it actually ran** by reading OpenVINO's own `EXECUTION_DEVICES`
property back off the compiled model. The assertion, not the arithmetic, is the
point --- see below.

Why that assertion is the whole point. `intel_npu_acceleration_library`, whose
source `docs/devices/INTELNPU.md` §1 dissects, silently rewrites the target device in C++
when the NPU is missing --- `inference.h:77-79`:

    if (!_isNPUAvailable(core)) {
        // Fallback to auto in case there is no NPU device. Handle this situation at python level
        device = "CPU";
    }

and the Python side only calls `warnings.warn` about it (`backend/utils.py:56-60`).
The answers stay correct, so nothing downstream notices. `docs/graph/NPU2.md` records the
CoreML round making exactly this mistake and only catching it by asking CoreML's own
`MLComputePlan` which unit it picked. `EXECUTION_DEVICES` is this stack's equivalent
question, and this module raises on the wrong answer instead of warning.

Why the C API and not the C++ one, and not the archived library. Per
`docs/devices/INTELNPU.md` §1.1, the archived library's own extension links **only**
`openvino::runtime` --- no libtorch, no ATen, no `c10`, no `PyInit_`; it is a plain
`extern "C"` DLL that Python loads with `ctypes` and feeds numpy pointers. That is
what makes any of this hostable by torchnative at all, since torchnative replaces
`torch._C` with a Rust extension and ships no libtorch. `openvino_c` gives us the
same property without taking an archived, Windows-only, end-of-life dependency:
a stable `extern "C"` surface, loadable by `ctypes`, no C++ of our own to ship,
no build-time OpenVINO SDK, and no threat to the abi3 single-wheel discipline.

What it reaches the device *with* --- and this is now a **private** capability,
not an API. `_compile_model(model, device="NPU")` walks a module tree and
replaces every `torch.nn.Linear` with an `_NPULinear` whose forward runs on the
device -- and, since GitHub issue #3, every gated MLP with one `_NPUGatedMLP`
(one compiled graph instead of three leaves), each compiled with a dynamic row
axis where the device allows it (docs/devices/NPUFUSE.md). It was public as `compile_model` and was withdrawn (see the bottom of
this file); it is kept private because the measurements in this file rest on it. That is not an approximation of what the archived library does
--- it is the same mechanism. `intel_npu_acceleration_library.compile`
(`compiler.py:42-81`) does no tracing at all; it is `named_children()` +
`add_module()` (`compiler.py:103-141`) swapping `torch.nn.Linear` for a leaf that
dispatches over the FFI (`compiler.py:144-160`, `nn/linear.py:35-51`). That single
substitution is the whole of what makes `NPUModelForCausalLM.from_pretrained(...)`
followed by `model.generate(...)` run on an NPU: `generate()` never learns
anything about the hardware.

What this module does NOT do, and says so by name rather than pretending: it
does not lower a *captured graph* (there is no `decompose` -> `refold` trace
serialised to OpenVINO IR here, the way `coreml.py` and `nnapi.py` do), it does
not quantize, and it offers no `torch.compile` backend. Nor does it offer a way
to run your model: every such entry point was withdrawn, and each refuses by
name at the bottom of this file. The replacement is
`torchnative.transformers.AutoModelForCausalLM`, which now **exists** --- though
the recompile behind `model.to(torchnative.device.npu)` does not, and refuses by
name after resolving the NPU. For int4 on an Intel NPU today the answer is still
`optimum-intel`.

Where the claims in this file were measured. The IR, the C bindings, the weights
blob, the inference and the numerics were all exercised against a real OpenVINO
2026.3.1 --- on an arm64 Mac, for device `"CPU"`. What an Intel NPU machine adds
is the string `"NPU"` coming back out of `EXECUTION_DEVICES`. docs/devices/INTELNPU.md
section 3.3 draws that line precisely and section 4 is the Windows procedure.
"""

from __future__ import annotations

import contextlib
import ctypes
import glob as _glob
import importlib.util
import struct
import os
import sys
import threading
import warnings

from .. import _cachedir

__all__ = [
    "IntelNPUUnavailable",
    "IntelNPUExecutionError",
    "IntelNPUUnsupported",
    "IntelNPUWithdrawn",
    "IntelNPUCacheWarning",
    "OV_STATUS",
    "EXECUTION_DEVICES",
    "MAX_DIM",
    "OPENVINO_CACHE_ENV",
    "CACHE_DIR_PROPERTY",
    "openvino_cache_dir",
    "ensure_cache_dir",
    "plan_lowering",
    "openvino_package_libs_dir",
    "library_candidates",
    "parse_execution_devices",
    "verdict_execution_devices",
    "minimal_ir",
    "linear_ir",
    "mlp_ir",
    "rmsnorm_ir",
    "embedding_ir",
    "MAX_DYNAMIC_ROWS",
    "DYNAMIC_ROWS",
    "pack_f16",
    "unpack_f16",
    "f16_bytes",
    "f16_tensor",
    "load_openvino_c",
    "OpenVINO",
    "available_devices",
    "npu_available",
    "assert_execution_device",
    "probe",
    "supported_ops",
]


# --------------------------------------------------------------------------
# Refusals. One exception class per failure kind, message prefixed
# "torchnative intelnpu: ", naming the thing and the reason -- the house style
# set by nnapi.JitFacadeRefused and coreml.CoreMLRefused.
# --------------------------------------------------------------------------


class IntelNPUUnavailable(RuntimeError):
    """The Intel NPU could not be reached: wrong OS, no OpenVINO, or no NPU device."""


class IntelNPUExecutionError(RuntimeError):
    """A model compiled, but OpenVINO says it will not run where we asked.

    This is the anti-silent-fallback exception. It exists because a correct
    answer computed on the CPU is indistinguishable from a correct answer
    computed on the NPU.
    """


class IntelNPUUnsupported(NotImplementedError):
    """Something is refused by name, permanently or for now, with the reason given."""


class IntelNPUWithdrawn(IntelNPUUnsupported):
    """A user-facing name this module used to export and no longer does.

    A subclass of `IntelNPUUnsupported` so that anything already catching this
    module's refusals keeps catching it. A withdrawal *is* a refusal: it names
    itself, gives the reason, and names what to use instead (AGENTS.md §18).
    """

class IntelNPUCacheWarning(UserWarning):
    """The compiled-model cache could not be used. Compilation still happened.

    A warning and not an exception, because a cache that cannot be written is a
    slower run and not a wrong one -- and refusing to compile because a
    directory is read-only would be worse than the problem. But it is a warning
    and not silence: `docs/graph/NPU2.md`'s position, arrived at the hard way on
    CoreML, is that the silently degraded path is the defect. A user who thinks
    compilation is cached and is paying for it on every process start should be
    told once.

    Once. `_NPULinear` compiles per leaf per shape -- 252 leaves x 2 shapes on a
    Qwen3-4B -- so a warning per compile would be 504 identical lines. The
    directory is resolved once per `OpenVINO`, and `_CACHE_ANNOUNCED` holds the
    number down even across several of those.
    """



# --------------------------------------------------------------------------
# Pure helpers. Everything in this section is testable without an NPU, without
# OpenVINO, and on any platform -- which is the point, since the machine this
# was written on is an arm64 Mac.
# --------------------------------------------------------------------------

#: `ov_status_e`, openvino/src/bindings/c/include/openvino/c/ov_common.h:135-163.
OV_STATUS = {
    0: "OK",
    -1: "GENERAL_ERROR",
    -2: "NOT_IMPLEMENTED",
    -3: "NETWORK_NOT_LOADED",
    -4: "PARAMETER_MISMATCH",
    -5: "NOT_FOUND",
    -6: "OUT_OF_BOUNDS",
    -7: "UNEXPECTED",
    -8: "REQUEST_BUSY",
    -9: "RESULT_NOT_READY",
    -10: "NOT_ALLOCATED",
    -11: "INFER_NOT_STARTED",
    -12: "NETWORK_NOT_READ",
    -13: "INFER_CANCELLED",
    -14: "INVALID_C_PARAM",
    -15: "UNKNOWN_C_ERROR",
    -16: "NOT_IMPLEMENT_C_METHOD",
    -17: "UNKNOW_EXCEPTION",
}

#: The property key. `ov::execution_devices` is declared as
#: `Property<std::vector<std::string>, PropertyMutability::RO>{"EXECUTION_DEVICES"}`
#: at openvino/src/inference/include/openvino/runtime/properties.hpp:1409, and is
#: readable through `ov_compiled_model_get_property`
#: (openvino/src/bindings/c/include/openvino/c/ov_compiled_model.h:173-176).
EXECUTION_DEVICES = "EXECUTION_DEVICES"

#: Env var to point at `openvino_c` explicitly, for installs we cannot guess.
#: It is consulted *before* `library_candidates()`, so a machine that has an
#: OpenVINO but is not one of the two NPU platforms can still exercise the whole
#: ctypes layer against a real runtime. That is not a loophole in the NPU
#: refusal -- `assert_execution_device` still refuses unless OpenVINO itself
#: lists an `NPU` device -- it is what let the IR, the C bindings and the
#: numerics in this file be measured on an arm64 Mac rather than asserted.
LIBRARY_ENV = "TORCHNATIVE_OPENVINO_C"

#: The largest weight dimension `linear_ir` will emit. The archived library
#: draws the same line at `nn/linear.py:66` (`if any(dim > 2**17 for dim in
#: layer.weight.shape): return layer`) -- except that it *silently hands the
#: torch layer back*, so an oversized layer stays on the CPU and nothing says
#: so. Here it refuses by name instead, for the reason this whole module
#: exists: a layer that quietly did not move is a silent CPU fallback.
#:
#: **This number is not sourced to OpenVINO, and `docs/devices/NPUDIM.md` is
#: the investigation that says so.** `131072`/`2**17` occurs nowhere in the
#: OpenVINO NPU plugin source, the NPU compiler source, the Level Zero graph
#: extension header, or the shipped NPU binaries of the 2025.4.1 and 2026.3.1
#: wheels. The only per-dimension limit the NPU compiler names is
#: `VPU_DIMENSION_LIMIT = 8192` (`nce_invariant.hpp:40`) -- a different number,
#: sixteen times smaller -- and the compiler *tiles* an operation that exceeds
#: it rather than refusing (`ensure_nce_ops_size_requirements.cpp:255-267`).
#: The archived library's own history gives no reason either: `2**17` arrives
#: in its squashed initial commit with no message, issue or comment
#: (NPUDIM.md section 2.6).
#:
#: It is nonetheless **left at `2**17`**, deliberately. Showing that a number
#: is unsourced is not showing that a larger one works: no dimension above 8192
#: has been compiled for `NPU` anywhere in this project. Raising it would be
#: inferring a permissive fact from the absence of a restrictive one, which is
#: the move `docs/devices/QNNOPS.md` section 5 exists to keep out.
#: `scripts/devices/intelnpu_dimsweep.py` is the experiment that would settle it,
#: and NPUDIM.md section 5 says what each of its three outcomes would mean.
#:
#: There is also no runtime discovery to fall back on: no OpenVINO property and
#: no Level Zero descriptor reports a maximum tensor dimension (NPUDIM.md
#: section 2.4). The only discovery available is trial compilation.
MAX_DIM = 2 ** 17


#: Backend-specific cache override, and the way to switch this backend's cache
#: off on its own. Wins over `torchnative._cachedir.CACHE_ROOT_ENV`; used
#: verbatim as the directory. Spelled like `TORCHNATIVE_OPENVINO_C` above, which
#: is this module's naming precedent: `TORCHNATIVE_` + the thing + what it is.
#: `TORCHNATIVE_OPENVINO_CACHE_DIR=0` (or off/no/none/false/empty) disables it.
OPENVINO_CACHE_ENV = "TORCHNATIVE_OPENVINO_CACHE_DIR"

#: `ov::cache_dir`'s C spelling. Declared as an exported *variable*,
#: `OPENVINO_C_VAR(const char*) ov_property_key_cache_dir;` at
#: openvino/c/ov_property.h:97-98, whose definition is the string below. We read
#: the exported symbol when the loaded runtime surfaces it and fall back to this
#: literal otherwise -- see `_cache_dir_property_key`.
CACHE_DIR_PROPERTY = "CACHE_DIR"

#: Directories already announced as unusable, so the announcement is once per
#: process per directory rather than once per compile.
_CACHE_ANNOUNCED = set()
_STATE_LOCK = threading.Lock()

#: How many compiled models this process has made, at two levels that do not
#: share code. `ov_compile` is incremented inside `OpenVINO.compile_ir`, after
#: `ov_core_compile_model` returns OK -- the runtime's own count. `lowered` is
#: incremented by a lowered module (`_NPULinear`, `_NPUGatedMLP`) when it
#: stores a compiled model it will run -- the lowering's count. A fake runtime
#: moves only the second, which is why tests with a real runtime assert both.
#:
#: This is the instrument for GitHub issue #3's "generate() compiles once":
#: values cannot show a recompile, because a recompiled model gives the same
#: answer (AGENTS.md §16 -- counters, not values). Read with
#: `_compile_counters()`, which returns a copy.
_COUNTERS = {"ov_compile": 0, "lowered": 0}


def _compile_counters() -> dict:
    """A copy of `_COUNTERS`. Subtract two readings to bracket a region."""
    with _STATE_LOCK:
        return dict(_COUNTERS)


def _reset_cache_announcements() -> None:
    """Forget what has been announced. For tests, which need to hear it again."""
    with _STATE_LOCK:
        _CACHE_ANNOUNCED.clear()


def openvino_cache_dir(
    platform: "str | None" = None,
    env: "dict[str, str] | None" = None,
    android: "bool | None" = None,
) -> "str | None":
    """Where OpenVINO should keep compiled blobs, or `None` for "do not cache".

    Pure, and injectable per platform for the same reason `library_candidates`
    is: the Windows answer has to be checkable from the machine this was written
    on. `torchnative._cachedir` holds the platform table and the reasoning for
    each entry, including why this does not sit under `HF_HOME`.

    Nothing is created here. `ensure_cache_dir` does that, and announces.
    """
    return _cachedir.backend_cache_dir(
        "openvino",
        backend_env=OPENVINO_CACHE_ENV,
        platform=platform,
        env=env,
        android=android,
    )


def ensure_cache_dir(path: "str | None") -> "str | None":
    """Create `path` and confirm it is writable, or degrade to `None` with a warning.

    Degraded, not broken: a read-only or unwritable cache directory must not
    stop a model compiling. `None` comes back and the caller passes no
    properties, which is exactly the call this module made before caching
    existed -- so "off" is the shipped path and not a third one.

    The writability *probe* is a real file, created and removed, not
    `os.access`. `os.access` answers with the real uid's permission bits and
    gets network filesystems, read-only mounts, ACLs, full disks and container
    overlays wrong in both directions; the failure it misses here would surface
    later as an OpenVINO error from inside the plugin, which is the worst place
    for it.
    """
    if path is None:
        return None
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, ".torchnative-write-probe")
        with open(probe, "wb") as handle:
            handle.write(b"")
        os.remove(probe)
        return path
    except OSError as exc:
        with _STATE_LOCK:
            should_warn = path not in _CACHE_ANNOUNCED
            if should_warn:
                _CACHE_ANNOUNCED.add(path)
        if should_warn:
            warnings.warn(
                f"torchnative intelnpu: could not use {path!r} as OpenVINO's "
                f"compiled-model cache ({type(exc).__name__}: {exc}). Compiling "
                f"anyway, WITHOUT a cache -- every model will be recompiled on "
                f"every process start, and a Qwen3-4B is 252 leaves x 2 shapes "
                f"of driver compilation. Point {OPENVINO_CACHE_ENV} at a writable "
                f"directory, or set it to 0 to turn caching off on purpose and "
                f"silence this.",
                IntelNPUCacheWarning,
                stacklevel=2,
            )
        return None


def _cache_dir_property_key(lib) -> bytes:
    """The `CACHE_DIR` key, preferring the one the loaded runtime exports.

    `ov_property_key_cache_dir` is a `const char*` **data** export, so it is read
    with `ctypes.c_char_p.in_dll` rather than called. Reading it means the key
    comes from the same binary that will consume it. The literal fallback covers
    a runtime that does not surface data symbols and an older release that does
    not have this one; both spellings are `"CACHE_DIR"`, which is the only
    reason the fallback is safe to take silently.
    """
    exported = getattr(lib, "_torchnative_exported_cache_key", None)
    if exported:
        return exported
    try:
        value = ctypes.c_char_p.in_dll(lib, "ov_property_key_cache_dir").value
    except (ValueError, AttributeError, TypeError):
        value = None
    return value or CACHE_DIR_PROPERTY.encode()


def openvino_package_libs_dir(search_locations: "list[str] | tuple[str, ...] | None" = None) -> str | None:
    """Return the `libs` directory of an installed `openvino` pip package, or `None`.

    `uv add openvino` ships the *entire* runtime -- `openvino_c` and every
    plugin, including `openvino_intel_npu_plugin` -- inside the package's `libs/`
    directory. This finds that directory without importing `openvino` (importing
    would load its native extension, `_pyopenvino`, for no reason we need here;
    `importlib.util.find_spec` walks the import machinery far enough to get the
    package's `submodule_search_locations` without executing `openvino/__init__.py`).

    `search_locations` is the injection point for tests: pass a fake package
    root (or several) directly and the `find_spec` lookup is skipped entirely,
    so this is checkable against a directory tree that mirrors the real wheel
    layout without an actual OpenVINO install.

    Returns `None` if no `openvino` package is found, or if it has no `libs`
    directory (e.g. an sdist/editable install, or a future layout change) --
    callers fall back to bare filenames and the OS loader path in that case.
    """
    if search_locations is None:
        try:
            spec = importlib.util.find_spec("openvino")
        except (ImportError, ValueError):
            spec = None
        search_locations = list(spec.submodule_search_locations) if spec and spec.submodule_search_locations else []
    for location in search_locations:
        candidate = os.path.join(location, "libs")
        if os.path.isdir(candidate):
            return candidate
    return None


#: Fallback filenames, tried only when no pip-installed `openvino` package's
#: `libs/` directory could be found -- i.e. for a system-wide OpenVINO install
#: that ctypes must locate through the OS loader path. This list rots (the
#: real Linux wheel ships `libopenvino_c.so.2541`, a version this list never
#: had), which is exactly why `library_candidates` prefers globbing a real
#: directory over trusting this when it can.
_SYSTEM_LIBRARY_NAMES = {
    "win32": ("openvino_c.dll", "openvino_c_d.dll"),
    "linux": ("libopenvino_c.so", "libopenvino_c.so.2025", "libopenvino_c.so.2024"),
}


def library_candidates(platform: str | None = None, libs_dir: str | None = None) -> tuple[str, ...]:
    """Shared-library paths to try for the OpenVINO C API, newest naming first.

    Pure: takes the platform string rather than reading `sys.platform`, so the
    Windows and Linux answers are both checkable from a Mac. `libs_dir`, if
    given, is globbed for the real filename OpenVINO shipped there instead of
    guessing -- the pip wheel's Linux `.so` carries a build-number suffix
    (`libopenvino_c.so.2541`) that no hardcoded list keeps up with. When
    `libs_dir` is `None` or the glob finds nothing, this falls back to
    `_SYSTEM_LIBRARY_NAMES`, which is what a system-wide (non-pip) install
    needs, since there is no directory to glob in that case.

    Raises:
        IntelNPUUnavailable: on any platform where the OpenVINO NPU plugin does
            not exist. The plugin ships for Windows and Linux on x86-64 only; on
            macOS there is no Intel NPU to reach and no plugin to reach it with.
    """
    platform = sys.platform if platform is None else platform
    if platform == "win32":
        key = "win32"
        globs = ("openvino_c.dll", "openvino_c_d.dll")
    elif platform.startswith("linux"):
        key = "linux"
        globs = ("libopenvino_c.so*",)
    else:
        raise IntelNPUUnavailable(
            f"torchnative intelnpu: platform {platform!r} has no Intel NPU path. The NPU "
            f"is reached through OpenVINO's NPU plugin, which Intel ships for Windows and "
            f"Linux on x86-64 only -- see docs/devices/INTELNPU.md section 1.3. The archived "
            f"intel_npu_acceleration_library draws the same line explicitly at "
            f"backend/bindings.py:56-59, refusing every sys.platform that is not 'win32' or "
            f"'linux'. This is not a missing feature; there is no such hardware here."
        )
    if libs_dir:
        found = []
        for pattern in globs:
            found.extend(sorted(_glob.glob(os.path.join(libs_dir, pattern))))
        if found:
            return tuple(found)
    return _SYSTEM_LIBRARY_NAMES[key]


def parse_execution_devices(value: str) -> tuple[str, ...]:
    """Split the `EXECUTION_DEVICES` property string into device names.

    OpenVINO renders a `std::vector<std::string>` property through the C API as a
    single string. Observed spellings vary by version and by plugin -- a bare
    ``NPU``, a comma-joined ``NPU,CPU``, a space-joined ``NPU CPU``, and some
    versions bracket the list. All four are accepted; anything left over after
    stripping separators is preserved verbatim so a surprise is visible rather
    than silently dropped.
    """
    text = value.strip().strip("[]{}()")
    parts = [p.strip().strip("'\"") for p in text.replace(",", " ").split()]
    return tuple(p for p in parts if p)


def verdict_execution_devices(devices, expect: str = "NPU") -> str:
    """Return the matching device, or raise `IntelNPUExecutionError`.

    The rule is strict on purpose:

    * the expected device must be present, and
    * it must be the *only* device.

    The second half matters. A ``HETERO:NPU,CPU`` compilation reports both, which
    means part of the graph runs on the CPU -- exactly the partial-offload case
    `docs/graph/NPU2.md` caught on the CoreML side, where results were right and the
    Neural Engine was never touched. Accepting "NPU is in the list" would let that
    through.
    """
    devices = tuple(devices)
    if not devices:
        raise IntelNPUExecutionError(
            "torchnative intelnpu: OpenVINO reported an empty EXECUTION_DEVICES for "
            "this compiled model, so there is no evidence of where it will run. "
            "Refusing to claim NPU execution on no evidence."
        )
    if expect not in devices:
        raise IntelNPUExecutionError(
            f"torchnative intelnpu: asked OpenVINO to compile for {expect!r}, but the "
            f"compiled model reports EXECUTION_DEVICES = {list(devices)!r}. This is the "
            f"silent fallback described in docs/devices/INTELNPU.md section 1.3 -- "
            f"intel_npu_acceleration_library's inference.h:77-79 rewrites the device to "
            f"\"CPU\" when the NPU is absent and only warns. The results would still be "
            f"correct, which is why this has to be checked and not inferred."
        )
    if len(devices) > 1:
        raise IntelNPUExecutionError(
            f"torchnative intelnpu: compiled model reports EXECUTION_DEVICES = "
            f"{list(devices)!r}. {expect!r} is present but so is at least one other "
            f"device, meaning the graph is split and part of it runs elsewhere. "
            f"docs/graph/NPU2.md records a partial offload of exactly this kind going "
            f"unnoticed because the answers were still right. Refused."
        )
    return devices[0]


def minimal_ir(name: str = "torchnative_intelnpu_probe", size: int = 8) -> str:
    """An OpenVINO IR v11 document for `Parameter -> ReLU -> Result`, f16, no weights.

    This exists so the probe has something real to compile. Nothing is written to
    disk: the string goes to `ov_core_read_model_from_memory_buffer`
    (ov_core.h:189-194) with a NULL weights tensor, which is legal because the graph
    has no constants.

    f16 is deliberate. Per `docs/graph/NPU2.md`, the CoreML round's models ran on the CPU
    precisely *because* they were compiled float32, and the Neural Engine is
    float16-only; the Intel NPU is likewise a low-precision engine, and asking it for
    f32 is a good way to get a compile-time redirect to the CPU and never notice.

    This document is **accepted by a real OpenVINO**: `test_the_hand_written_ir_is
    _accepted_by_a_real_openvino` reads it back through
    `ov_core_read_model_from_memory_buffer` and compiles it. See docs/devices/INTELNPU.md
    section 3.3 for where that was measured and what it does and does not settle.
    """
    dims = f"<dim>1</dim><dim>{int(size)}</dim>"
    return (
        '<?xml version="1.0"?>\n'
        f'<net name="{name}" version="11">\n'
        "  <layers>\n"
        '    <layer id="0" name="input" type="Parameter" version="opset1">\n'
        f'      <data shape="1,{int(size)}" element_type="f16"/>\n'
        f'      <output><port id="0" precision="FP16">{dims}</port></output>\n'
        "    </layer>\n"
        '    <layer id="1" name="act" type="ReLU" version="opset1">\n'
        f'      <input><port id="0" precision="FP16">{dims}</port></input>\n'
        f'      <output><port id="1" precision="FP16">{dims}</port></output>\n'
        "    </layer>\n"
        '    <layer id="2" name="output" type="Result" version="opset1">\n'
        f'      <input><port id="0" precision="FP16">{dims}</port></input>\n'
        "    </layer>\n"
        "  </layers>\n"
        "  <edges>\n"
        '    <edge from-layer="0" from-port="0" to-layer="1" to-port="0"/>\n'
        '    <edge from-layer="1" from-port="1" to-layer="2" to-port="0"/>\n'
        "  </edges>\n"
        "</net>\n"
    )


def _port(pid: int, dims, names: str = "", precision: str = "FP16") -> str:
    tag = f' names="{names}"' if names else ""
    body = "".join(f"<dim>{d if isinstance(d, str) else int(d)}</dim>" for d in dims)
    return f'<port id="{pid}" precision="{precision}"{tag}>{body}</port>'


#: Upper bound on the bounded dynamic row dimension (`batch=None`).
#: OpenVINO's NPU frontend (`IE::FrontEnd::importNetwork`) rejects an unbounded
#: `-1` row axis with `Upper bounds are not specified for node 'matmul' (type
#: 'MatMul'): input '0' bounds are '[9223372036854775807, 576]'`. Giving the
#: row axis an explicit finite bound (`1..2048`) satisfies the frontend's bound
#: check; any sequence longer than `MAX_DYNAMIC_ROWS` or any device that still
#: refuses dynamic shapes falls back to one static row-block model (`static-block`).
MAX_DYNAMIC_ROWS = 2048

#: Rows of the one static model a module compiles when the device refuses the
#: dynamic row axis (or returns wrong numbers from it, #457). Inputs run in
#: blocks of this many rows, the last one zero-padded: one infer per block, not
#: per row (#468). Qwen3's `q_norm`/`k_norm` see one row per head at decode (16
#: and 8 on Qwen3-0.6B), so one row per infer made 869 infers per decode step
#: for 253 modules (tester s4, 2026-12-01). The tester's s3 (2026-11-30) put a
#: 1024->2048 linear at 0.699/0.620/0.621/0.715 ms per call for 1/8/32/128
#: rows, so padding a 1-row decode call to 16 rows is not measured to cost more.
STATIC_ROW_BLOCK = 16


def _run_row_blocks(ov, compiled, raw, rows, row_bytes, block=None):
    """Run `rows` rows of `raw` through a static `block`-row model, zero-padded."""
    block = STATIC_ROW_BLOCK if block is None else block
    out = []
    for start in range(0, rows, block):
        take = min(block, rows - start)
        chunk = raw[start * row_bytes:(start + take) * row_bytes]
        if take < block:
            chunk = chunk + bytes((block - take) * row_bytes)
        blob = ov.infer(compiled, chunk)
        out.append(blob[: take * (len(blob) // block)])
    return b"".join(out)

#: Rows in the fixed probe a dynamically compiled model must pass before it is
#: kept (`_NPULinear._dynamic_probe_refusal`). More than one, because the defect
#: it exists for (torchnative #21) was seen on multi-row prefill.
DYNAMIC_PROBE_ROWS = 3

#: Agent proposal, not derived (AGENTS.md section 16): a gross-defect bound.
#: f16 IR rounding on that NPU measured 1.4e-04..1.5e-03 relative (#21, e2 and
#: e4); the defect this catches measured 1.000. 2**-4 sits a factor of 40 above
#: the first and 16 below the second. It does not certify agreement.
DYNAMIC_PROBE_TOLERANCE = 2.0 ** -4

#: The row dimension's spelling when it is dynamic: a bounded range `"1..2048"`
#: in the Parameter's `shape` attribute and in every port that carries it.
#: docs/devices/NPUFUSE.md section 3.
DYNAMIC_ROWS = f"1..{MAX_DYNAMIC_ROWS}"


def _row_dim(batch) -> "int | str":
    """`None` -> `DYNAMIC_ROWS`; a positive int -> itself; anything else refuses.

    The row axis is every leading dimension of the activation flattened
    (batch x sequence for a decoder), which is what `forward` feeds. A static
    IR bakes one value of it in, and `generate()` sees a new value for every
    prompt length -- the reason `None` exists (GitHub issue #3, #21).
    """
    if batch is None:
        return DYNAMIC_ROWS
    if int(batch) < 1:
        raise IntelNPUUnsupported(
            f"torchnative intelnpu: a static row count of {int(batch)} is not a "
            f"shape any input has. Pass a positive row count, or None for a "
            f"dynamic row axis (`{DYNAMIC_ROWS}` in the IR)."
        )
    return int(batch)


def linear_ir(in_features: int, out_features: int, batch: "int | None" = 1,
              bias: bool = True) -> str:
    """OpenVINO IR v11 for `y = x @ W.T + b`, f16, weights in the companion blob.

    `batch` is the row count (every leading dimension flattened). `None`
    emits a dynamic row axis, `-1`, so one compiled model serves every row
    count; see `_row_dim` and docs/devices/NPUFUSE.md section 3.

    This is `torch.nn.Linear` and nothing else, which is deliberate: it is the
    exact leaf `intel_npu_acceleration_library` replaces. `lower_linear`
    (`compiler.py:144-173`) walks the module tree and swaps `torch.nn.Linear` for
    its own `nn.Linear`, whose `forward` (`nn/linear.py:35-51`) calls `run_matmul`
    over the FFI. Everything else about that library -- the LLM fast paths, the
    horizontal fusion, the dynamo backend -- sits on top of that one substitution.

    Two layout facts, both of which would produce a plausible-looking wrong answer
    if got wrong:

    * **`transpose_b="true"`, so the weight is stored `[out, in]`** -- which is
      already `torch.nn.Linear.weight`'s layout. No transpose happens anywhere;
      getting this backwards yields a shape error for non-square layers and
      silently wrong numbers for square ones.
    * **The bias is `[1, out]` with `auto_broadcast="numpy"`**, not `[out]`. The
      constant's declared shape and its byte count are read independently by
      OpenVINO, so a shape that does not match `size` is a load-time refusal
      rather than a misread.

    The emitted shape was not written from the schema. It was **read off a
    reference document** that OpenVINO's own `ov.save_model` produced for this
    exact graph, and then checked back through `ov_core_read_model_from_memory_buffer`
    -- docs/devices/INTELNPU.md section 3.3.

    Raises:
        IntelNPUUnsupported: for a dimension above `MAX_DIM`, by name.
    """
    for label, value in (("in_features", in_features), ("out_features", out_features)):
        if int(value) > MAX_DIM:
            raise IntelNPUUnsupported(
                f"torchnative intelnpu: {label}={int(value)} exceeds MAX_DIM={MAX_DIM}, "
                f"so this Linear is not lowered. intel_npu_acceleration_library draws "
                f"the same line at nn/linear.py:66 but *returns the torch layer "
                f"unchanged*, which leaves it running on the CPU inside a model the "
                f"caller believes is on the NPU. Refusing by name instead -- an "
                f"unannounced CPU layer is the failure docs/graph/NPU2.md is about. "
                f"MAX_DIM itself is an unsourced constant: docs/devices/NPUDIM.md "
                f"records that it appears nowhere in OpenVINO, and names the "
                f"experiment (scripts/devices/intelnpu_dimsweep.py) that would say "
                f"what the real ceiling is."
            )
        if int(value) < 1:
            raise IntelNPUUnsupported(
                f"torchnative intelnpu: {label}={int(value)} is not a positive "
                f"dimension, so there is no Linear to lower."
            )
    in_features, out_features = int(in_features), int(out_features)
    batch = _row_dim(batch)
    weight_bytes = out_features * in_features * 2

    layers = [
        f'<layer id="0" name="input" type="Parameter" version="opset1">'
        f'<data shape="{batch},{in_features}" element_type="f16"/>'
        f"<output>{_port(0, (batch, in_features), 'input')}</output></layer>",
        f'<layer id="1" name="weight" type="Const" version="opset1">'
        f'<data element_type="f16" shape="{out_features}, {in_features}" '
        f'offset="0" size="{weight_bytes}"/>'
        f"<output>{_port(0, (out_features, in_features))}</output></layer>",
        f'<layer id="2" name="matmul" type="MatMul" version="opset1">'
        f'<data transpose_a="false" transpose_b="true"/>'
        f"<input>{_port(0, (batch, in_features))}"
        f"{_port(1, (out_features, in_features))}</input>"
        f"<output>{_port(2, (batch, out_features), '' if bias else 'output')}</output>"
        f"</layer>",
    ]
    edges = [
        '<edge from-layer="0" from-port="0" to-layer="2" to-port="0"/>',
        '<edge from-layer="1" from-port="0" to-layer="2" to-port="1"/>',
    ]
    tail, tail_port, result_id = 2, 2, 3
    if bias:
        layers.append(
            f'<layer id="3" name="bias" type="Const" version="opset1">'
            f'<data element_type="f16" shape="1, {out_features}" '
            f'offset="{weight_bytes}" size="{out_features * 2}"/>'
            f"<output>{_port(0, (1, out_features))}</output></layer>"
        )
        layers.append(
            f'<layer id="4" name="add" type="Add" version="opset1">'
            f'<data auto_broadcast="numpy"/>'
            f"<input>{_port(0, (batch, out_features))}"
            f"{_port(1, (1, out_features))}</input>"
            f"<output>{_port(2, (batch, out_features), 'output')}</output></layer>"
        )
        edges.append('<edge from-layer="2" from-port="2" to-layer="4" to-port="0"/>')
        edges.append('<edge from-layer="3" from-port="0" to-layer="4" to-port="1"/>')
        tail, tail_port, result_id = 4, 2, 5
    layers.append(
        f'<layer id="{result_id}" name="output" type="Result" version="opset1" '
        f'output_names="output"><input>{_port(0, (batch, out_features))}</input></layer>'
    )
    edges.append(
        f'<edge from-layer="{tail}" from-port="{tail_port}" '
        f'to-layer="{result_id}" to-port="0"/>'
    )
    return (
        '<?xml version="1.0"?>\n<net name="torchnative_linear" version="11">\n'
        "  <layers>\n    " + "\n    ".join(layers) + "\n  </layers>\n"
        "  <edges>\n    " + "\n    ".join(edges) + "\n  </edges>\n</net>\n"
    )


def mlp_ir(hidden: int, intermediate: int, batch: "int | None" = 1) -> str:
    """OpenVINO IR v11 for a gated MLP, `down(silu(gate(x)) * up(x))`, as ONE graph.

    **A subtree, not a leaf.** `LlamaMLP.forward` (and Qwen's, Mistral's, ...)
    is three `Linear`s and two elementwise ops. Lowered as leaves that is three
    compiled models, three FFI crossings, and the SiLU and the multiply done on
    the host between them. Lowered as this graph it is one compiled model, one
    crossing, and the activation and the multiply happen on the device between
    matmuls whose intermediates never leave it. `intel_npu_acceleration_library`
    reached for the same shape once its leaf lowering worked (its `LlamaMLP`
    fast path, `compiler.py:176-191`). docs/graph/QUANT2.md section 3 names the
    ceiling this stays under: subtree replacement cannot see between modules,
    so the residual add and the norms around this block stay on the CPU.

    `Swish` (opset4) with one input is SiLU: its `beta` defaults to 1.0, and
    `x * sigmoid(1.0 * x)` is `torch.nn.functional.silu`.

    The blob is `gate`, then `up`, then `down`, each `[out, in]` and consumed
    with `transpose_b="true"` -- `linear_ir`'s layout, for `linear_ir`'s reason.
    No bias: a gated MLP with one is refused by `_gated_mlp_refusal` and its
    Linears go down the leaf path instead.

    `batch` is the row count; `None` is the dynamic row axis (`-1`).

    Written from the archived `work/intelnpu2` branch's `mlp_ir` (tag
    `archive/wip/bw-intelnpu2`), and **checked here against a real
    OpenVINO** rather than inherited: docs/devices/NPUFUSE.md section 4.

    Raises:
        IntelNPUUnsupported: for a dimension above `MAX_DIM` or below 1, or a
            non-positive static row count, by name.
    """
    for label, value in (("hidden", hidden), ("intermediate", intermediate)):
        if int(value) > MAX_DIM:
            raise IntelNPUUnsupported(
                f"torchnative intelnpu: {label}={int(value)} exceeds "
                f"MAX_DIM={MAX_DIM}, so this gated MLP is not lowered as one "
                f"graph. Refusing by name rather than handing the torch module "
                f"back inside a model the caller believes is offloaded. MAX_DIM "
                f"is itself unsourced -- docs/devices/NPUDIM.md."
            )
        if int(value) < 1:
            raise IntelNPUUnsupported(
                f"torchnative intelnpu: {label}={int(value)} is not a positive "
                f"dimension, so there is no gated MLP to lower."
            )
    hidden, intermediate = int(hidden), int(intermediate)
    rows = _row_dim(batch)
    proj_bytes = intermediate * hidden * 2  # gate, up and down are each this size

    def const(lid, name, dims, offset):
        return (
            f'<layer id="{lid}" name="{name}" type="Const" version="opset1">'
            f'<data element_type="f16" shape="{dims[0]}, {dims[1]}" '
            f'offset="{offset}" size="{dims[0] * dims[1] * 2}"/>'
            f"<output>{_port(0, dims)}</output></layer>"
        )

    def matmul(lid, name, a_dims, b_dims, out_dims):
        return (
            f'<layer id="{lid}" name="{name}" type="MatMul" version="opset1">'
            f'<data transpose_a="false" transpose_b="true"/>'
            f"<input>{_port(0, a_dims)}{_port(1, b_dims)}</input>"
            f"<output>{_port(2, out_dims)}</output></layer>"
        )

    x_dims = (rows, hidden)
    inter = (rows, intermediate)
    layers = [
        f'<layer id="0" name="input" type="Parameter" version="opset1">'
        f'<data shape="{rows},{hidden}" element_type="f16"/>'
        f"<output>{_port(0, x_dims, 'input')}</output></layer>",
        const(1, "gate_weight", (intermediate, hidden), 0),
        matmul(2, "gate", x_dims, (intermediate, hidden), inter),
        const(3, "up_weight", (intermediate, hidden), proj_bytes),
        matmul(4, "up", x_dims, (intermediate, hidden), inter),
        f'<layer id="5" name="silu" type="Swish" version="opset4">'
        f"<input>{_port(0, inter)}</input>"
        f"<output>{_port(1, inter)}</output></layer>",
        f'<layer id="6" name="gated" type="Multiply" version="opset1">'
        f'<data auto_broadcast="numpy"/>'
        f"<input>{_port(0, inter)}{_port(1, inter)}</input>"
        f"<output>{_port(2, inter)}</output></layer>",
        const(7, "down_weight", (hidden, intermediate), 2 * proj_bytes),
        f'<layer id="8" name="down" type="MatMul" version="opset1">'
        f'<data transpose_a="false" transpose_b="true"/>'
        f"<input>{_port(0, inter)}{_port(1, (hidden, intermediate))}</input>"
        f"<output>{_port(2, x_dims, 'output')}</output></layer>",
        f'<layer id="9" name="output" type="Result" version="opset1" '
        f'output_names="output"><input>{_port(0, x_dims)}</input></layer>',
    ]
    edges = [
        '<edge from-layer="0" from-port="0" to-layer="2" to-port="0"/>',
        '<edge from-layer="1" from-port="0" to-layer="2" to-port="1"/>',
        '<edge from-layer="0" from-port="0" to-layer="4" to-port="0"/>',
        '<edge from-layer="3" from-port="0" to-layer="4" to-port="1"/>',
        # SiLU on the GATE projection. On the up projection it is a different
        # function with identical op counts -- test_npufuse pins this edge.
        '<edge from-layer="2" from-port="2" to-layer="5" to-port="0"/>',
        '<edge from-layer="5" from-port="1" to-layer="6" to-port="0"/>',
        '<edge from-layer="4" from-port="2" to-layer="6" to-port="1"/>',
        '<edge from-layer="6" from-port="2" to-layer="8" to-port="0"/>',
        '<edge from-layer="7" from-port="0" to-layer="8" to-port="1"/>',
        '<edge from-layer="8" from-port="2" to-layer="9" to-port="0"/>',
    ]
    return (
        '<?xml version="1.0"?>\n<net name="torchnative_mlp" version="11">\n'
        "  <layers>\n    " + "\n    ".join(layers) + "\n  </layers>\n"
        "  <edges>\n    " + "\n    ".join(edges) + "\n  </edges>\n</net>\n"
    )


def rmsnorm_ir(hidden: int, batch: "int | None" = 1, eps: float = 1e-6) -> str:
    """OpenVINO IR v11 for RMSNorm: `f16(x_f32 * rsqrt(mean(x_f32^2, -1) + eps)) * weight`.

    Variance and `rsqrt` are computed in `f32` (matching `LlamaRMSNorm`,
    `Qwen2RMSNorm`, `Qwen3RMSNorm`, `MistralRMSNorm` and `torch.nn.RMSNorm`,
    which upcast `x` to float32 before squaring so large activations do not
    overflow f16) and cast back to `f16` before the learned scale `weight`.

    The companion weights blob is:
      * offset 0, size `hidden * 2`: `weight` as f16 (`[1, hidden]`)
      * offset `hidden * 2`, size 8: reduction axis `-1` as `i64`
      * offset `hidden * 2 + 8`, size 4: `eps` as `f32`
      * offset `hidden * 2 + 12`, size 4: exponent `-0.5` as `f32`
    """
    if int(hidden) > MAX_DIM:
        raise IntelNPUUnsupported(
            f"torchnative intelnpu: hidden={int(hidden)} exceeds MAX_DIM={MAX_DIM}, "
            f"so this RMSNorm is not lowered."
        )
    if int(hidden) < 1:
        raise IntelNPUUnsupported(
            f"torchnative intelnpu: hidden={int(hidden)} is not a positive "
            f"dimension, so there is no RMSNorm to lower."
        )
    hidden = int(hidden)
    rows = _row_dim(batch)
    w_bytes = hidden * 2
    x_dims = (rows, hidden)
    r_dims = (rows, 1)
    layers = [
        f'<layer id="0" name="input" type="Parameter" version="opset1">'
        f'<data shape="{rows},{hidden}" element_type="f16"/>'
        f"<output>{_port(0, x_dims, 'input')}</output></layer>",
        f'<layer id="1" name="to_f32" type="Convert" version="opset1">'
        f'<data destination_type="f32"/>'
        f"<input>{_port(0, x_dims)}</input>"
        f"<output>{_port(1, x_dims, precision='FP32')}</output></layer>",
        f'<layer id="2" name="sq" type="Multiply" version="opset1">'
        f'<data auto_broadcast="numpy"/>'
        f"<input>{_port(0, x_dims, precision='FP32')}{_port(1, x_dims, precision='FP32')}</input>"
        f"<output>{_port(2, x_dims, precision='FP32')}</output></layer>",
        f'<layer id="3" name="axis" type="Const" version="opset1">'
        f'<data element_type="i64" shape="1" offset="{w_bytes}" size="8"/>'
        f"<output>{_port(0, (1,), precision='I64')}</output></layer>",
        f'<layer id="4" name="mean" type="ReduceMean" version="opset1">'
        f'<data keep_dims="true"/>'
        f"<input>{_port(0, x_dims, precision='FP32')}{_port(1, (1,), precision='I64')}</input>"
        f"<output>{_port(2, r_dims, precision='FP32')}</output></layer>",
        f'<layer id="5" name="eps" type="Const" version="opset1">'
        f'<data element_type="f32" shape="1, 1" offset="{w_bytes + 8}" size="4"/>'
        f"<output>{_port(0, (1, 1), precision='FP32')}</output></layer>",
        f'<layer id="6" name="add_eps" type="Add" version="opset1">'
        f'<data auto_broadcast="numpy"/>'
        f"<input>{_port(0, r_dims, precision='FP32')}{_port(1, (1, 1), precision='FP32')}</input>"
        f"<output>{_port(2, r_dims, precision='FP32')}</output></layer>",
        f'<layer id="7" name="neg_half" type="Const" version="opset1">'
        f'<data element_type="f32" shape="1, 1" offset="{w_bytes + 12}" size="4"/>'
        f"<output>{_port(0, (1, 1), precision='FP32')}</output></layer>",
        f'<layer id="8" name="rsqrt" type="Power" version="opset1">'
        f'<data auto_broadcast="numpy"/>'
        f"<input>{_port(0, r_dims, precision='FP32')}{_port(1, (1, 1), precision='FP32')}</input>"
        f"<output>{_port(2, r_dims, precision='FP32')}</output></layer>",
        f'<layer id="9" name="normed_f32" type="Multiply" version="opset1">'
        f'<data auto_broadcast="numpy"/>'
        f"<input>{_port(0, x_dims, precision='FP32')}{_port(1, r_dims, precision='FP32')}</input>"
        f"<output>{_port(2, x_dims, precision='FP32')}</output></layer>",
        f'<layer id="10" name="to_f16" type="Convert" version="opset1">'
        f'<data destination_type="f16"/>'
        f"<input>{_port(0, x_dims, precision='FP32')}</input>"
        f"<output>{_port(1, x_dims)}</output></layer>",
        f'<layer id="11" name="weight" type="Const" version="opset1">'
        f'<data element_type="f16" shape="1, {hidden}" offset="0" size="{w_bytes}"/>'
        f"<output>{_port(0, (1, hidden))}</output></layer>",
        f'<layer id="12" name="scaled" type="Multiply" version="opset1">'
        f'<data auto_broadcast="numpy"/>'
        f"<input>{_port(0, x_dims)}{_port(1, (1, hidden))}</input>"
        f"<output>{_port(2, x_dims, 'output')}</output></layer>",
        f'<layer id="13" name="output" type="Result" version="opset1" '
        f'output_names="output"><input>{_port(0, x_dims)}</input></layer>',
    ]
    edges = [
        '<edge from-layer="0" from-port="0" to-layer="1" to-port="0"/>',
        '<edge from-layer="1" from-port="1" to-layer="2" to-port="0"/>',
        '<edge from-layer="1" from-port="1" to-layer="2" to-port="1"/>',
        '<edge from-layer="2" from-port="2" to-layer="4" to-port="0"/>',
        '<edge from-layer="3" from-port="0" to-layer="4" to-port="1"/>',
        '<edge from-layer="4" from-port="2" to-layer="6" to-port="0"/>',
        '<edge from-layer="5" from-port="0" to-layer="6" to-port="1"/>',
        '<edge from-layer="6" from-port="2" to-layer="8" to-port="0"/>',
        '<edge from-layer="7" from-port="0" to-layer="8" to-port="1"/>',
        '<edge from-layer="1" from-port="1" to-layer="9" to-port="0"/>',
        '<edge from-layer="8" from-port="2" to-layer="9" to-port="1"/>',
        '<edge from-layer="9" from-port="2" to-layer="10" to-port="0"/>',
        '<edge from-layer="10" from-port="1" to-layer="12" to-port="0"/>',
        '<edge from-layer="11" from-port="0" to-layer="12" to-port="1"/>',
        '<edge from-layer="12" from-port="2" to-layer="13" to-port="0"/>',
    ]
    return (
        '<?xml version="1.0"?>\n<net name="torchnative_rmsnorm" version="11">\n'
        "  <layers>\n    " + "\n    ".join(layers) + "\n  </layers>\n"
        "  <edges>\n    " + "\n    ".join(edges) + "\n  </edges>\n</net>\n"
    )


def qkv_norm_ir(hidden: int, q_heads: int, kv_heads: int, head_dim: int,
                batch: "int | None" = 1, eps: float = 1e-6) -> str:
    """OpenVINO IR v11 for a Qwen3 attention's input side as ONE graph (#470).

    `concat(head_rms(x @ Wq.T, q_norm), head_rms(x @ Wk.T, k_norm), x @ Wv.T)`,
    where `head_rms` is `rmsnorm_ir`'s arithmetic (f32 variance and rsqrt, cast
    to f16 before the learned scale) applied to every `head_dim` slice. One
    output of width `(q_heads + 2 * kv_heads) * head_dim`; the caller splits it.

    The companion weights blob, in this order:
      `Wq` f16 `[q_heads*head_dim, hidden]`, `Wk` and `Wv` f16
      `[kv_heads*head_dim, hidden]`, `q_norm` and `k_norm` f16 `[1, head_dim]`,
      the reduction axis `-1` as i64, `eps` and `-0.5` as f32, and the two
      reshape targets `[-1, head_dim]`, `[-1, q_heads*head_dim]`,
      `[-1, kv_heads*head_dim]` as i64 pairs.
    """
    hidden, q_heads, kv_heads, head_dim = (int(v) for v in (hidden, q_heads, kv_heads, head_dim))
    for what, v in (("hidden", hidden), ("q_heads", q_heads), ("kv_heads", kv_heads),
                    ("head_dim", head_dim)):
        if v < 1:
            raise IntelNPUUnsupported(
                f"torchnative intelnpu: {what}={v} is not a positive dimension, so "
                f"there is no attention input graph to lower.")
    qd, kd = q_heads * head_dim, kv_heads * head_dim
    for what, v in (("hidden", hidden), ("q_heads*head_dim", qd)):
        if v > MAX_DIM:
            raise IntelNPUUnsupported(
                f"torchnative intelnpu: {what}={v} exceeds MAX_DIM={MAX_DIM}, so "
                f"this attention is not lowered as one graph.")
    rows = _row_dim(batch)
    dyn = isinstance(rows, str)
    out_w = qd + 2 * kd
    off = {}
    cursor = 0
    for name, size in (("w_q", qd * hidden * 2), ("w_k", kd * hidden * 2),
                       ("w_v", kd * hidden * 2), ("q_norm_weight", head_dim * 2),
                       ("k_norm_weight", head_dim * 2), ("axis", 8), ("eps", 4),
                       ("neg_half", 4), ("to_heads", 16), ("q_back", 16), ("k_back", 16)):
        off[name] = (cursor, size)
        cursor += size
    layers, edges = [], []

    def add(xml):
        layers.append(xml)
        return len(layers) - 1

    def edge(a, ap, b, bp):
        edges.append(f'<edge from-layer="{a}" from-port="{ap}" to-layer="{b}" to-port="{bp}"/>')

    def const(name, etype, dims, prec):
        o, size = off[name]
        shape = ", ".join(str(d) for d in dims)
        return add(f'<layer id="{len(layers)}" name="{name}" type="Const" version="opset1">'
                   f'<data element_type="{etype}" shape="{shape}" offset="{o}" size="{size}"/>'
                   f"<output>{_port(0, dims, precision=prec)}</output></layer>")

    def binop(kind, name, a, ap, da, b, bp, db, dout, prec="FP16", extra='auto_broadcast="numpy"'):
        lid = add(f'<layer id="{len(layers)}" name="{name}" type="{kind}" version="opset1">'
                  f"<data {extra}/>"
                  f"<input>{_port(0, da, precision=prec)}{_port(1, db, precision=prec)}</input>"
                  f"<output>{_port(2, dout, precision=prec)}</output></layer>")
        edge(a, ap, lid, 0)
        edge(b, bp, lid, 1)
        return lid, 2

    x_dims = (rows, hidden)
    x = add(f'<layer id="0" name="input" type="Parameter" version="opset1">'
            f'<data shape="{rows},{hidden}" element_type="f16"/>'
            f"<output>{_port(0, x_dims, 'input')}</output></layer>")
    axis = const("axis", "i64", (1,), "I64")
    eps_c = const("eps", "f32", (1, 1), "FP32")
    half = const("neg_half", "f32", (1, 1), "FP32")
    to_heads = const("to_heads", "i64", (2,), "I64")

    def project(wname, width):
        w = const(wname, "f16", (width, hidden), "FP16")
        return binop("MatMul", f"mm_{wname[-1]}", x, 0, x_dims, w, 0, (width, hidden),
                     (rows, width), extra='transpose_a="false" transpose_b="true"')

    def head_norm(src, width, heads, wname, back):
        n_rows = "-1" if dyn else rows * heads
        hd = (n_rows, head_dim)
        rd = (n_rows, 1)
        tag = wname[0]
        r = add(f'<layer id="{len(layers)}" name="{tag}_heads" type="Reshape" version="opset1">'
                f'<data special_zero="false"/>'
                f"<input>{_port(0, (rows, width))}{_port(1, (2,), precision='I64')}</input>"
                f"<output>{_port(2, hd)}</output></layer>")
        edge(src[0], src[1], r, 0)
        edge(to_heads, 0, r, 1)
        f32 = add(f'<layer id="{len(layers)}" name="{tag}_f32" type="Convert" version="opset1">'
                  f'<data destination_type="f32"/><input>{_port(0, hd)}</input>'
                  f"<output>{_port(1, hd, precision='FP32')}</output></layer>")
        edge(r, 2, f32, 0)
        sq = binop("Multiply", f"{tag}_sq", f32, 1, hd, f32, 1, hd, hd, prec="FP32")
        mean = add(f'<layer id="{len(layers)}" name="{tag}_mean" type="ReduceMean" version="opset1">'
                   f'<data keep_dims="true"/>'
                   f"<input>{_port(0, hd, precision='FP32')}{_port(1, (1,), precision='I64')}</input>"
                   f"<output>{_port(2, rd, precision='FP32')}</output></layer>")
        edge(sq[0], 2, mean, 0)
        edge(axis, 0, mean, 1)
        ae = binop("Add", f"{tag}_add_eps", mean, 2, rd, eps_c, 0, (1, 1), rd, prec="FP32")
        rs = binop("Power", f"{tag}_rsqrt", ae[0], 2, rd, half, 0, (1, 1), rd, prec="FP32")
        nm = binop("Multiply", f"{tag}_normed", f32, 1, hd, rs[0], 2, rd, hd, prec="FP32")
        f16 = add(f'<layer id="{len(layers)}" name="{tag}_f16" type="Convert" version="opset1">'
                  f'<data destination_type="f16"/><input>{_port(0, hd, precision="FP32")}</input>'
                  f"<output>{_port(1, hd)}</output></layer>")
        edge(nm[0], 2, f16, 0)
        w = const(wname, "f16", (1, head_dim), "FP16")
        sc = binop("Multiply", f"{tag}_scaled", f16, 1, hd, w, 0, (1, head_dim), hd)
        bk = const(back, "i64", (2,), "I64")
        out = add(f'<layer id="{len(layers)}" name="{tag}_rows" type="Reshape" version="opset1">'
                  f'<data special_zero="false"/>'
                  f"<input>{_port(0, hd)}{_port(1, (2,), precision='I64')}</input>"
                  f"<output>{_port(2, (rows, width))}</output></layer>")
        edge(sc[0], 2, out, 0)
        edge(bk, 0, out, 1)
        return out, 2

    q = head_norm(project("w_q", qd), qd, q_heads, "q_norm_weight", "q_back")
    k = head_norm(project("w_k", kd), kd, kv_heads, "k_norm_weight", "k_back")
    v = project("w_v", kd)
    cat = add(f'<layer id="{len(layers)}" name="qkv" type="Concat" version="opset1">'
              f'<data axis="1"/>'
              f"<input>{_port(0, (rows, qd))}{_port(1, (rows, kd))}{_port(2, (rows, kd))}</input>"
              f"<output>{_port(3, (rows, out_w), 'output')}</output></layer>")
    for i, src in enumerate((q, k, v)):
        edge(src[0], src[1], cat, i)
    res = add(f'<layer id="{len(layers)}" name="output" type="Result" version="opset1" '
              f'output_names="output"><input>{_port(0, (rows, out_w))}</input></layer>')
    edge(cat, 3, res, 0)
    return (
        '<?xml version="1.0"?>\n<net name="torchnative_qkv_norm" version="11">\n'
        "  <layers>\n    " + "\n    ".join(layers) + "\n  </layers>\n"
        "  <edges>\n    " + "\n    ".join(edges) + "\n  </edges>\n</net>\n"
    )


def qkv_norm_tail(q_heads: int, kv_heads: int, head_dim: int, eps: float) -> bytes:
    """The non-weight tail of `qkv_norm_ir`'s blob: axis, eps, -0.5, reshape targets."""
    return struct.pack("<qff", -1, float(eps), -0.5) + struct.pack(
        "<6q", -1, int(head_dim), -1, int(q_heads) * int(head_dim),
        -1, int(kv_heads) * int(head_dim))


def with_input_rmsnorm(xml: str, hidden: int, eps: float, blob_len: int) -> str:
    """`xml` with an RMSNorm put between its input and every consumer of it (#472).

    A decoder layer's `input_layernorm` feeds only the attention's q/k/v and its
    `post_attention_layernorm` only the MLP, so each norm can live inside the
    graph it feeds instead of being an infer of its own. The arithmetic is
    `rmsnorm_ir`'s (f32 variance and rsqrt, f16 before the learned scale). The
    net is renamed `<name>_prenorm`. Its constants are appended to the blob at
    `blob_len`: weight f16 `[1, hidden]`, axis `-1` i64, `eps` f32, `-0.5` f32
    (`prenorm_tail`).
    """
    import xml.etree.ElementTree as ET

    hidden = int(hidden)
    root = ET.fromstring(xml)
    layers_el, edges_el = root.find("layers"), root.find("edges")
    param = next(l for l in layers_el if l.get("type") == "Parameter")
    pid = int(param.get("id"))
    rows_s = param.find("data").get("shape").split(",")[0].strip()
    rows = rows_s if (".." in rows_s or rows_s == "-1") else int(rows_s)
    x_dims, r_dims = (rows, hidden), (rows, 1)
    nid = max(int(l.get("id")) for l in layers_el) + 1
    ids = {}
    w_bytes = hidden * 2

    def add(key, text):
        nonlocal nid
        ids[key] = nid
        layers_el.append(ET.fromstring(text.replace("@ID@", str(nid))))
        nid += 1

    add("f32", f'<layer id="@ID@" name="pre_to_f32" type="Convert" version="opset1">'
        f'<data destination_type="f32"/><input>{_port(0, x_dims)}</input>'
        f"<output>{_port(1, x_dims, precision='FP32')}</output></layer>")
    add("sq", f'<layer id="@ID@" name="pre_sq" type="Multiply" version="opset1">'
        f'<data auto_broadcast="numpy"/>'
        f"<input>{_port(0, x_dims, precision='FP32')}{_port(1, x_dims, precision='FP32')}</input>"
        f"<output>{_port(2, x_dims, precision='FP32')}</output></layer>")
    add("axis", f'<layer id="@ID@" name="pre_norm_axis" type="Const" version="opset1">'
        f'<data element_type="i64" shape="1" offset="{blob_len + w_bytes}" size="8"/>'
        f"<output>{_port(0, (1,), precision='I64')}</output></layer>")
    add("mean", f'<layer id="@ID@" name="pre_mean" type="ReduceMean" version="opset1">'
        f'<data keep_dims="true"/>'
        f"<input>{_port(0, x_dims, precision='FP32')}{_port(1, (1,), precision='I64')}</input>"
        f"<output>{_port(2, r_dims, precision='FP32')}</output></layer>")
    add("eps", f'<layer id="@ID@" name="pre_norm_eps" type="Const" version="opset1">'
        f'<data element_type="f32" shape="1, 1" offset="{blob_len + w_bytes + 8}" size="4"/>'
        f"<output>{_port(0, (1, 1), precision='FP32')}</output></layer>")
    add("add", f'<layer id="@ID@" name="pre_add_eps" type="Add" version="opset1">'
        f'<data auto_broadcast="numpy"/>'
        f"<input>{_port(0, r_dims, precision='FP32')}{_port(1, (1, 1), precision='FP32')}</input>"
        f"<output>{_port(2, r_dims, precision='FP32')}</output></layer>")
    add("half", f'<layer id="@ID@" name="pre_neg_half" type="Const" version="opset1">'
        f'<data element_type="f32" shape="1, 1" offset="{blob_len + w_bytes + 12}" size="4"/>'
        f"<output>{_port(0, (1, 1), precision='FP32')}</output></layer>")
    add("rsqrt", f'<layer id="@ID@" name="pre_rsqrt" type="Power" version="opset1">'
        f'<data auto_broadcast="numpy"/>'
        f"<input>{_port(0, r_dims, precision='FP32')}{_port(1, (1, 1), precision='FP32')}</input>"
        f"<output>{_port(2, r_dims, precision='FP32')}</output></layer>")
    add("normed", f'<layer id="@ID@" name="pre_normed" type="Multiply" version="opset1">'
        f'<data auto_broadcast="numpy"/>'
        f"<input>{_port(0, x_dims, precision='FP32')}{_port(1, r_dims, precision='FP32')}</input>"
        f"<output>{_port(2, x_dims, precision='FP32')}</output></layer>")
    add("f16", f'<layer id="@ID@" name="pre_to_f16" type="Convert" version="opset1">'
        f'<data destination_type="f16"/><input>{_port(0, x_dims, precision="FP32")}</input>'
        f"<output>{_port(1, x_dims)}</output></layer>")
    add("w", f'<layer id="@ID@" name="pre_norm_weight" type="Const" version="opset1">'
        f'<data element_type="f16" shape="1, {hidden}" offset="{blob_len}" size="{w_bytes}"/>'
        f"<output>{_port(0, (1, hidden))}</output></layer>")
    add("scaled", f'<layer id="@ID@" name="pre_scaled" type="Multiply" version="opset1">'
        f'<data auto_broadcast="numpy"/>'
        f"<input>{_port(0, x_dims)}{_port(1, (1, hidden))}</input>"
        f"<output>{_port(2, x_dims)}</output></layer>")
    # Every consumer of the input now reads the normed rows.
    for e in edges_el:
        if int(e.get("from-layer")) == pid:
            e.set("from-layer", str(ids["scaled"]))
            e.set("from-port", "2")
    for a, ap, b, bp in ((pid, 0, "f32", 0), ("f32", 1, "sq", 0), ("f32", 1, "sq", 1),
                         ("sq", 2, "mean", 0), ("axis", 0, "mean", 1), ("mean", 2, "add", 0),
                         ("eps", 0, "add", 1), ("add", 2, "rsqrt", 0), ("half", 0, "rsqrt", 1),
                         ("f32", 1, "normed", 0), ("rsqrt", 2, "normed", 1),
                         ("normed", 2, "f16", 0), ("f16", 1, "scaled", 0), ("w", 0, "scaled", 1)):
        fa = a if isinstance(a, int) else ids[a]
        edges_el.append(ET.fromstring(
            f'<edge from-layer="{fa}" from-port="{ap}" to-layer="{ids[b]}" to-port="{bp}"/>'))
    root.set("name", root.get("name") + "_prenorm")
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def prenorm_tail(weight_bytes: bytes, eps: float) -> bytes:
    """The blob `with_input_rmsnorm` appends: weight f16, axis -1, eps, -0.5."""
    return weight_bytes + struct.pack("<qff", -1, float(eps), -0.5)


def embedding_ir(num_embeddings: int, embedding_dim: int, batch: "int | None" = 1) -> str:
    """OpenVINO IR v11 for `torch.nn.Embedding`: `Gather(weight, indices, axis=0)`.

    The companion weights blob is:
      * offset 0, size `num_embeddings * embedding_dim * 2`: `weight` as f16
      * offset `num_embeddings * embedding_dim * 2`, size 8: axis `0` as `i64`
    """
    for label, value in (("num_embeddings", num_embeddings), ("embedding_dim", embedding_dim)):
        if int(value) > MAX_DIM:
            raise IntelNPUUnsupported(
                f"torchnative intelnpu: {label}={int(value)} exceeds MAX_DIM={MAX_DIM}, "
                f"so this Embedding is not lowered."
            )
        if int(value) < 1:
            raise IntelNPUUnsupported(
                f"torchnative intelnpu: {label}={int(value)} is not a positive "
                f"dimension, so there is no Embedding to lower."
            )
    num_embeddings, embedding_dim = int(num_embeddings), int(embedding_dim)
    rows = _row_dim(batch)
    w_bytes = num_embeddings * embedding_dim * 2
    layers = [
        f'<layer id="0" name="input" type="Parameter" version="opset1">'
        f'<data shape="{rows}" element_type="i64"/>'
        f"<output>{_port(0, (rows,), 'input', precision='I64')}</output></layer>",
        f'<layer id="1" name="weight" type="Const" version="opset1">'
        f'<data element_type="f16" shape="{num_embeddings}, {embedding_dim}" '
        f'offset="0" size="{w_bytes}"/>'
        f"<output>{_port(0, (num_embeddings, embedding_dim))}</output></layer>",
        f'<layer id="2" name="axis" type="Const" version="opset1">'
        f'<data element_type="i64" shape="1" offset="{w_bytes}" size="8"/>'
        f"<output>{_port(0, (1,), precision='I64')}</output></layer>",
        f'<layer id="3" name="gather" type="Gather" version="opset8">'
        f'<data batch_dims="0"/>'
        f"<input>{_port(0, (num_embeddings, embedding_dim))}"
        f"{_port(1, (rows,), precision='I64')}"
        f"{_port(2, (1,), precision='I64')}</input>"
        f"<output>{_port(3, (rows, embedding_dim), 'output')}</output></layer>",
        f'<layer id="4" name="output" type="Result" version="opset1" '
        f'output_names="output"><input>{_port(0, (rows, embedding_dim))}</input></layer>',
    ]
    edges = [
        '<edge from-layer="1" from-port="0" to-layer="3" to-port="0"/>',
        '<edge from-layer="0" from-port="0" to-layer="3" to-port="1"/>',
        '<edge from-layer="2" from-port="0" to-layer="3" to-port="2"/>',
        '<edge from-layer="3" from-port="3" to-layer="4" to-port="0"/>',
    ]
    return (
        '<?xml version="1.0"?>\n<net name="torchnative_embedding" version="11">\n'
        "  <layers>\n    " + "\n    ".join(layers) + "\n  </layers>\n"
        "  <edges>\n    " + "\n    ".join(edges) + "\n  </edges>\n</net>\n"
    )


def pack_f16(values) -> bytes:
    """Pack a flat sequence of Python floats as little-endian IEEE half.

    `struct`'s `<e`, not numpy -- and that is the interesting part.

    The archived library's FFI boundary is **numpy all the way down**: its
    `argtypes` are declared as `np.ctypeslib.ndpointer` (`backend/bindings.py:14-18`)
    and every call site converts with `.numpy()` (`backend/runtime.py:64,76,97,
    183-184`), reading results back with `torch.from_numpy` (`runtime.py:134`).
    Neither of those exists on torchnative's shim -- both raise
    `NotImplementedError`, measured in `test_the_shim_has_no_numpy_bridge_which_is
    _why_this_packs_bytes`. So the numpy boundary, not libtorch, is what would
    actually stop that library from being hosted here (docs/devices/INTELNPU.md section 1.5),
    and it is why this module crosses in bytes.

    The narrowing is upstream's x86 rule, f16(f32(x)) (issue #50). The
    OpenVINO host is x86_64, where c10 builds `Half` from `float` (the
    `float16_t` constructor in torch/headeronly/util/Half.h is aarch64-only),
    so a double is rounded twice. `<e` alone rounds a double once:
    0.031265258789971995 packs as 0.031280517578125 that way and as 0.03125
    upstream. Packing through `<f` first is the `f32(x)` step; `<e` of a value
    `float32` holds is then the second. A double beyond `float32`'s range is
    left as is, so `<e` refuses it exactly as it did before.
    """
    values = [_through_f32(float(v)) for v in values]
    return struct.pack(f"<{len(values)}e", *values)


_F32_MAX = 3.4028234663852886e38


def _through_f32(v: float) -> float:
    """`float(float32(v))`, round to nearest even, without numpy."""
    if v != v or abs(v) == float("inf") or abs(v) > _F32_MAX:
        return v
    return struct.unpack("<f", struct.pack("<f", v))[0]


def unpack_f16(blob: bytes) -> list:
    """Inverse of `pack_f16`. Refuses a byte count that is not a whole number of halves."""
    if len(blob) % 2:
        raise IntelNPUExecutionError(
            f"torchnative intelnpu: OpenVINO returned {len(blob)} bytes for an f16 "
            f"tensor, which is not a whole number of 2-byte halves. Refusing to "
            f"reinterpret a buffer whose element type is not what was asked for."
        )
    return list(struct.unpack(f"<{len(blob) // 2}e", blob))


def _f16_count(blob: bytes, where: str) -> int:
    """How many halves are in `blob`, refusing a byte count that is not whole.

    Split out of `unpack_f16` so that the refusal survives the routes that no
    longer build a Python list on the way past it.
    """
    if len(blob) % 2:
        raise IntelNPUExecutionError(
            f"torchnative intelnpu: {where} returned {len(blob)} bytes for an f16 "
            f"tensor, which is not a whole number of 2-byte halves. Refusing to "
            f"reinterpret a buffer whose element type is not what was asked for."
        )
    return len(blob) // 2


def f16_bytes(tensor) -> bytes:
    """A tensor's elements as little-endian f16 bytes, **without Python floats**.

    This is `pack_f16(tensor.flatten().tolist())`'s output and not its method,
    and the difference is the whole point of docs/devices/INTELNPU.md, `The weights path`.
    `tolist()` materialises one `PyFloat` per element -- about 24 bytes of
    object plus an 8-byte list slot. For a Qwen3 `down_proj` weight, 9728 x 2560
    = 24_903_680 elements, that is roughly 800 MB of CPython heap asked for in
    order to produce a 49 MB blob, and a real user's `generate()` died with
    `MemoryError` inside `_weights_blob` doing exactly that. The same round trip
    ran on **every activation of every forward**, which is why the NPU sat idle
    between matmuls.

    The route is `torch._C._shim_f16_bytes`, added for this: it flattens, makes
    contiguous, converts through the same funnel `.to(torch.float16)` uses, and
    returns one `bytes` object. `tensor.rs::shim_f16_bytes` documents why its
    encoding is byte-identical to `pack_f16`'s and where the two could differ.

    The conversion to f16 is spelled here as well as there, deliberately: with
    the tensor already f16 the Rust-side conversion is a no-op, and the one case
    where `struct`'s `<e` and `half::f16` disagree -- a magnitude above f16's
    range, where `struct` raises `OverflowError` and `half` saturates to
    infinity -- becomes unreachable.

    **There is no `tolist` fallback.** Upstream torch is served by `.numpy()`,
    which the shim does not have (`test_the_shim_has_no_numpy_bridge_which_is_
    why_this_packs_bytes` measures that). Anything else refuses by name, because
    a silent fallback to the route this function exists to remove would put the
    `MemoryError` back without anyone noticing.
    """
    torch = _torch()
    half = tensor.detach().to(torch.float16)
    reader = getattr(torch._C, "_shim_f16_bytes", None)
    if reader is not None:
        return reader(half)
    to_numpy = getattr(half, "numpy", None)
    if to_numpy is not None:
        try:
            return to_numpy().tobytes()
        except NotImplementedError:
            pass
    raise IntelNPUUnsupported(
        "torchnative intelnpu: this torch build offers neither "
        "torch._C._shim_f16_bytes nor a working Tensor.numpy(), so there is no "
        "way to reach a tensor's bytes without building one Python float per "
        "element. Refusing rather than falling back to .tolist(): that fallback "
        "is what raised MemoryError on a 24.9-million-element weight "
        "(docs/devices/INTELNPU.md, `The weights path`)."
    )


def f16_tensor(blob: bytes, shape):
    """`unpack_f16`'s inverse destination, reached without a Python list.

    `torch.tensor(unpack_f16(blob))` is the same defect as `f16_bytes` replaces,
    pointing the other way: it builds one `PyFloat` per returned element on
    every forward. `torch.frombuffer` reads the bytes directly
    (`lib.rs::_frombuffer`), so the result never passes through Python scalars.

    `bytearray(blob)` because `frombuffer` wants a writable buffer; that is one
    C-level copy, not `numel` objects.
    """
    torch = _torch()
    count = _f16_count(blob, "OpenVINO")
    expected = 1
    for dim in shape:
        expected *= int(dim)
    if count != expected:
        raise IntelNPUExecutionError(
            f"torchnative intelnpu: expected {expected} output elements for a "
            f"{tuple(int(d) for d in shape)} result, got {count}."
        )
    frombuffer = getattr(torch, "frombuffer", None)
    if frombuffer is None:
        flat = torch.tensor(unpack_f16(blob), dtype=torch.float16)
    else:
        flat = frombuffer(bytearray(blob), dtype=torch.float16)
    return flat.reshape(*[int(d) for d in shape])


# --------------------------------------------------------------------------
# The ctypes layer.
# --------------------------------------------------------------------------


class _AvailableDevices(ctypes.Structure):
    """`ov_available_devices_t`, ov_core.h:64-67."""

    _fields_ = [("devices", ctypes.POINTER(ctypes.c_char_p)), ("size", ctypes.c_size_t)]


class _Shape(ctypes.Structure):
    """`ov_shape_t`, ov_shape.h:20-23. Passed **by value** to
    `ov_tensor_create_from_host_ptr` (ov_tensor.h:34-37), hence a Structure
    rather than a pointer."""

    _fields_ = [("rank", ctypes.c_int64), ("dims", ctypes.POINTER(ctypes.c_int64))]


#: `ov_element_type_e`, ov_common.h:171-198. Only `U8` is needed: the weights
#: blob is handed over as an opaque byte tensor and OpenVINO reads the real
#: element types out of the IR's `Const` layers. Binding the whole enum would be
#: 26 values that could drift; binding one that is positionally stable (it has
#: not moved since the enum was introduced) is the smaller thing to be wrong about.
OV_ELEMENT_U8 = 16


#: `void (*)(const char *)`, OpenVINO's `ov_util_log_callback`.
_LOG_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_char_p)


@contextlib.contextmanager
def _native_streams_muted():
    """Point file descriptors 1 and 2 at the null device for the `with` body.

    The NPU plugin and the driver compiler (`IE::FrontEnd::importNetwork`,
    `vpux-compiler`) write their `[ERROR]` lines straight to the C streams, and
    neither the log callback nor `LOG_LEVEL` is guaranteed to reach all of them.
    This is used only around an *intended* probe compile whose refusal is
    handled by the caller; the refusal itself still comes back as the status
    code and `ov_get_last_err_msg()` text raised by `_check`, so nothing real
    is lost. Never around a compile whose failure must be shown. If the
    descriptors cannot be duplicated the body simply runs unmuted.
    """
    saved = []
    devnull = -1
    try:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:  # noqa: BLE001
                pass
        devnull = os.open(os.devnull, os.O_WRONLY)
        for fd in (1, 2):
            saved.append((fd, os.dup(fd)))
            os.dup2(devnull, fd)
    except OSError:
        pass
    try:
        yield
    finally:
        for fd, keep in saved:
            try:
                os.dup2(keep, fd)
            finally:
                os.close(keep)
        if devnull >= 0:
            os.close(devnull)


def load_openvino_c(path: str | None = None) -> ctypes.CDLL:
    """Load `openvino_c` and declare the argument types we use.

    Only long-standing entry points are bound. In particular the non-variadic
    `ov_core_compile_model_props` is *not* used: it is present on OpenVINO master
    but not necessarily in the release a user has installed, and
    `ov_core_compile_model(core, model, device, 0, &out)` with zero varargs does
    the same job on every version.

    Raises:
        IntelNPUUnavailable: if the library cannot be found or loaded.
    """
    tried = []
    libs_dir = None
    if path:
        names = [path]
    elif os.environ.get(LIBRARY_ENV):
        # Consulted *before* `library_candidates()`, which refuses outright on any
        # platform that is not Windows or Linux. Reading the env var afterwards
        # made it unreachable on exactly the machines where it is the only way in,
        # and that was not a policy -- `library_candidates` raises, so the
        # `names.insert(0, ...)` that used to follow it never ran.
        names = [os.environ[LIBRARY_ENV]]
    else:
        # An explicit path or LIBRARY_ENV names a specific file and wins outright --
        # a user who names a library gets that one. Otherwise prefer the OpenVINO
        # pip package: `uv add openvino` (or `torchnative[npu]`) ships the
        # entire runtime, including the NPU plugin, in its `libs/` directory, so
        # a user should never have to hunt down a system-wide install or set PATH.
        libs_dir = openvino_package_libs_dir()
        names = list(library_candidates(libs_dir=libs_dir))
    lib = None
    # On Windows, `openvino_c.dll` pulls in sibling DLLs (`openvino.dll`, the
    # plugin DLLs) by bare name at load time. `os.add_dll_directory` is the
    # supported mechanism for making a specific directory resolvable for that --
    # unlike mutating PATH, it is scoped to this process and this call, and it
    # does not exist on non-Windows platforms, hence the guard.
    if libs_dir and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(libs_dir)
    for name in names:
        tried.append(name)
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if lib is None:
        raise IntelNPUUnavailable(
            f"torchnative intelnpu: could not load the OpenVINO C runtime. Tried "
            f"{tried!r}. Easiest fix: `uv add \"torchnative[npu]\"` (or plain "
            f"`uv add openvino`) -- the wheel ships the whole runtime, including "
            f"the NPU plugin, with no system install and no PATH changes required. "
            f"If you have a system-wide OpenVINO install instead, either put its bin "
            f"directory on PATH / LD_LIBRARY_PATH, or set {LIBRARY_ENV} to the full "
            f"path of openvino_c.dll / libopenvino_c.so -- the env var is the escape "
            f"hatch for installs this cannot find on its own. On Windows a system "
            f"install also needs its sibling DLLs resolvable -- see "
            f"docs/devices/INTELNPU.md section 4."
        )

    c_char_pp = ctypes.POINTER(ctypes.c_char_p)
    lib.ov_core_create.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.ov_core_create.restype = ctypes.c_int
    lib.ov_core_free.argtypes = [ctypes.c_void_p]
    lib.ov_core_free.restype = None
    lib.ov_core_get_available_devices.argtypes = [ctypes.c_void_p, ctypes.POINTER(_AvailableDevices)]
    lib.ov_core_get_available_devices.restype = ctypes.c_int
    lib.ov_available_devices_free.argtypes = [ctypes.POINTER(_AvailableDevices)]
    lib.ov_available_devices_free.restype = None
    lib.ov_core_get_property.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, c_char_pp]
    lib.ov_core_get_property.restype = ctypes.c_int
    lib.ov_core_read_model_from_memory_buffer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.ov_core_read_model_from_memory_buffer.restype = ctypes.c_int
    lib.ov_model_free.argtypes = [ctypes.c_void_p]
    lib.ov_model_free.restype = None
    # Variadic: argtypes covers the fixed prefix only, which is what ctypes wants.
    lib.ov_core_compile_model.restype = ctypes.c_int
    # The fixed prefix MUST be declared, or the properties segfault on Apple
    # arm64. That ABI passes variadic arguments on the stack, not in registers,
    # and ctypes only uses the variadic convention (`ffi_prep_cif_var`) when it
    # knows where the fixed arguments end -- which is `len(argtypes)`. With no
    # argtypes it passed CACHE_DIR's key and value in registers, and
    # `ov_core_compile_model` read garbage off the stack: every real-runtime
    # test in test_intelnpu.py died with SIGSEGV on this Mac from the moment
    # the cache properties landed (2591995) -- unseen, because the gate does
    # not set TORCHNATIVE_OPENVINO_C. Windows x64 and Linux x86-64 pass
    # variadic arguments like fixed ones, so the defect was arm64-Darwin only.
    # Found by this round (docs/devices/NPUFUSE.md section 6).
    lib.ov_core_compile_model.argtypes = [
        ctypes.c_void_p,                  # const ov_core_t* core
        ctypes.c_void_p,                  # const ov_model_t* model
        ctypes.c_char_p,                  # const char* device_name
        ctypes.c_size_t,                  # const size_t property_args_size
        ctypes.POINTER(ctypes.c_void_p),  # ov_compiled_model_t** compiled_model
    ]
    lib.ov_compiled_model_get_property.argtypes = [ctypes.c_void_p, ctypes.c_char_p, c_char_pp]
    lib.ov_compiled_model_get_property.restype = ctypes.c_int
    lib.ov_compiled_model_free.argtypes = [ctypes.c_void_p]
    lib.ov_compiled_model_free.restype = None
    lib.ov_free.argtypes = [ctypes.c_char_p]
    lib.ov_free.restype = None
    # -- tensors and inference (ov_tensor.h, ov_infer_request.h) --------------
    lib.ov_tensor_create_from_host_ptr.argtypes = [
        ctypes.c_int,
        _Shape,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.ov_tensor_create_from_host_ptr.restype = ctypes.c_int
    lib.ov_tensor_data.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.ov_tensor_data.restype = ctypes.c_int
    lib.ov_tensor_get_byte_size.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.ov_tensor_get_byte_size.restype = ctypes.c_int
    lib.ov_tensor_free.argtypes = [ctypes.c_void_p]
    lib.ov_tensor_free.restype = None
    lib.ov_compiled_model_create_infer_request.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.ov_compiled_model_create_infer_request.restype = ctypes.c_int
    lib.ov_infer_request_get_input_tensor.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.ov_infer_request_get_input_tensor.restype = ctypes.c_int
    # The dynamic row axis (docs/devices/NPUFUSE.md section 3). On a model whose
    # input has a `-1` dimension, the request's input tensor comes back with
    # zero bytes -- measured: `ov_tensor_get_byte_size` reads 0 -- so there is
    # nothing to copy into until it is given a concrete shape. Setting the shape
    # on the request's own tensor keeps the element type the IR declared, so
    # this module still never binds `ov_element_type_e` for activations.
    # `ov_tensor_set_shape` is in ov_tensor.h beside `ov_tensor_get_byte_size`.
    lib.ov_tensor_set_shape.argtypes = [ctypes.c_void_p, _Shape]
    lib.ov_tensor_set_shape.restype = ctypes.c_int
    lib.ov_infer_request_get_output_tensor.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.ov_infer_request_get_output_tensor.restype = ctypes.c_int
    lib.ov_infer_request_infer.argtypes = [ctypes.c_void_p]
    lib.ov_infer_request_infer.restype = ctypes.c_int
    lib.ov_infer_request_free.argtypes = [ctypes.c_void_p]
    lib.ov_infer_request_free.restype = None
    if hasattr(lib, "ov_get_last_err_msg"):
        lib.ov_get_last_err_msg.argtypes = []
        lib.ov_get_last_err_msg.restype = ctypes.c_char_p
    if hasattr(lib, "ov_util_set_log_callback"):
        lib.ov_util_set_log_callback.argtypes = [_LOG_CALLBACK]
        lib.ov_util_set_log_callback.restype = None
    if hasattr(lib, "ov_util_reset_log_callback"):
        lib.ov_util_reset_log_callback.argtypes = []
        lib.ov_util_reset_log_callback.restype = None
    return lib


#: Distinguishes "the caller said nothing" from "the caller said do not cache".
_UNSET = object()


def _handle(pointer) -> int:
    """The address behind a `c_void_p` (or a plain int), as a dict key."""
    return pointer.value if isinstance(pointer, ctypes.c_void_p) else int(pointer)


class OpenVINO:
    """A borrowed `ov_core_t` with the few operations this stage needs.

    Usable as a context manager. Every OpenVINO call goes through `_check`, which
    turns a non-zero `ov_status_e` into an exception carrying the symbolic status
    name and, when the runtime offers it, `ov_get_last_err_msg()` -- so a failure
    on the user's machine reports OpenVINO's account of itself rather than ours.
    """

    #: This runtime can compile a `-1` row axis and run it at any row count
    #: (`infer(..., shape=...)`). Declared rather than probed so a stand-in
    #: runtime that lacks the `shape` argument takes the static path instead
    #: of being handed a dynamic model it cannot run. Whether the *device*
    #: accepts the dynamic axis is a separate question, answered by trying:
    #: `_NPULinear._compile_for`.
    dynamic_shapes = True

    def __init__(self, path: str | None = None, cache_dir: "str | None" = _UNSET):
        self._lib = load_openvino_c(path)
        # Silence OpenVINO's internal C++ stderr logger (`[ERROR]` lines from
        # `IE::FrontEnd::importNetwork` and `vpux-compiler`) so an intentional
        # probe compile never dumps hundreds of lines to stderr. Real errors are
        # never lost: every C call still passes through `_check`, which reads
        # `ov_get_last_err_msg()` and raises `IntelNPUUnavailable` with the full
        # exception message.
        self._mute_log_callback()
        core = ctypes.c_void_p()
        self._check(self._lib.ov_core_create(ctypes.byref(core)), "ov_core_create")
        self._core = core
        # Resolved and created **once, here**, not per compile. That is not a
        # micro-optimisation: `_NPULinear` compiles once per leaf per input
        # shape, which is 252 x 2 = 504 compiles on a Qwen3-4B before the second
        # generated token, and a `makedirs` + write probe on each of those is 504
        # filesystem round trips -- and, when the directory is unusable, 504
        # warnings. Doing it at construction makes both numbers 1.
        #
        # `_UNSET` rather than `None` as the default because `None` is a
        # meaningful argument here: it means "do not cache", and a caller must be
        # able to say that without being given the environment's answer instead.
        if cache_dir is _UNSET:
            cache_dir = openvino_cache_dir()
        self.cache_dir = ensure_cache_dir(cache_dir)
        self._cache_key = (
            _cache_dir_property_key(self._lib) if self.cache_dir is not None else None
        )

    # -- plumbing ---------------------------------------------------------
    def _check(self, status: int, what: str) -> None:
        if status == 0:
            return
        detail = ""
        if hasattr(self._lib, "ov_get_last_err_msg"):
            try:
                msg = self._lib.ov_get_last_err_msg()
                if msg:
                    detail = f" -- {msg.decode('utf-8', 'replace')}"
            except Exception:  # pragma: no cover - defensive around a C call
                pass
        raise IntelNPUUnavailable(
            f"torchnative intelnpu: {what} failed with ov_status_e "
            f"{OV_STATUS.get(status, status)} ({status}){detail}"
        )

    def _take_string(self, ptr) -> str:
        try:
            return ptr.value.decode("utf-8", "replace") if ptr.value else ""
        finally:
            if ptr.value:
                self._lib.ov_free(ptr)

    def __enter__(self) -> "OpenVINO":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_core", None) is not None:
            self._lib.ov_core_free(self._core)
            self._core = None

    # -- queries ----------------------------------------------------------
    def devices(self) -> tuple[str, ...]:
        """`ov_core_get_available_devices` -- the same question `common.h:36-39` asks."""
        out = _AvailableDevices()
        self._check(
            self._lib.ov_core_get_available_devices(self._core, ctypes.byref(out)),
            "ov_core_get_available_devices",
        )
        try:
            return tuple(out.devices[i].decode("utf-8", "replace") for i in range(out.size))
        finally:
            self._lib.ov_available_devices_free(ctypes.byref(out))

    def device_property(self, device: str, key: str) -> str:
        value = ctypes.c_char_p()
        self._check(
            self._lib.ov_core_get_property(
                self._core, device.encode(), key.encode(), ctypes.byref(value)
            ),
            f"ov_core_get_property({device}, {key})",
        )
        return self._take_string(value)

    def compile_ir(self, xml: str, device: str = "NPU", weights: bytes | None = None,
                   properties: "dict | None" = None, *, quiet: bool = False):
        """Read IR from memory and compile it for `device`. Returns an opaque handle.

        `properties` is extra `{key: value}` strings for `ov_core_compile_model`,
        after the cache directory. Nothing in the lowering passes any; it exists
        so a measurement can name the execution precision it ran at
        (`INFERENCE_PRECISION_HINT`) instead of inheriting the plugin's default
        silently -- docs/devices/NPUFUSE.md section 4 is the measurement that
        needed it.

        `quiet=True` is passed on an intentional probe compile (`_compile_for`'s
        bounded-dynamic check) and ensures `ov_util_set_log_callback(None)` is
        in force before entering OpenVINO's C++ frontend and driver compiler.

        **Nothing touches the filesystem**, and that is the sense in which this is
        not an "OpenVINO export path": no `.xml`/`.bin` pair is written, no `ovc`
        or Model Optimizer runs, and the `openvino` Python package is never
        imported. `ov_core_read_model_from_memory_buffer` (ov_core.h:189-194) takes
        the document as a buffer and the weights as an `ov_tensor_t*`, which is
        NULL for a graph with no constants.

        The weights buffer is kept alive on the returned handle rather than
        dropped at the end of this call. `ov_tensor_create_from_host_ptr` does not
        copy -- OpenVINO reads through the pointer during `read_model`, and letting
        Python collect the buffer first is a use-after-free that presents as
        plausible-looking wrong numbers rather than as a crash.
        """
        if quiet:
            self._mute_log_callback()
            properties = {"LOG_LEVEL": "LOG_NONE", **(properties or {})}
            with _native_streams_muted():
                return self._compile_ir(xml, device, weights, properties)
        return self._compile_ir(xml, device, weights, properties)

    def _mute_log_callback(self) -> None:
        """Install a no-op `ov_util_set_log_callback` handler, once per runtime.

        A real function rather than `NULL`: what OpenVINO does with a null
        callback is not documented, a callback that returns is. It is kept on
        `self` so ctypes cannot collect it while OpenVINO still holds it.
        """
        if getattr(self, "_log_sink", None) is not None:
            return
        if not hasattr(self._lib, "ov_util_set_log_callback"):
            return
        self._log_sink = _LOG_CALLBACK(lambda message: None)
        self._lib.ov_util_set_log_callback(self._log_sink)

    def _compile_ir(self, xml, device, weights, properties):
        blob = xml.encode("utf-8")
        keepalive = None
        weights_tensor = None
        if weights is not None:
            keepalive = ctypes.create_string_buffer(weights, len(weights))
            dims = (ctypes.c_int64 * 1)(len(weights))
            shape = _Shape(1, ctypes.cast(dims, ctypes.POINTER(ctypes.c_int64)))
            weights_tensor = ctypes.c_void_p()
            self._check(
                self._lib.ov_tensor_create_from_host_ptr(
                    OV_ELEMENT_U8,
                    shape,
                    ctypes.cast(keepalive, ctypes.c_void_p),
                    ctypes.byref(weights_tensor),
                ),
                "ov_tensor_create_from_host_ptr(weights)",
            )
        model = ctypes.c_void_p()
        try:
            self._check(
                self._lib.ov_core_read_model_from_memory_buffer(
                    self._core, blob, len(blob), weights_tensor, ctypes.byref(model)
                ),
                "ov_core_read_model_from_memory_buffer",
            )
            try:
                compiled = ctypes.c_void_p()
                # The properties, and the count. `ov_core.h:204` defines
                # `property_args_size` as "How many properties args will be
                # passed, each property contains 2 args: key and value" -- it is
                # the ARG count, not the pair count, and the C side rejects an
                # odd one. So one property is 2, and `len(props)` is the count by
                # construction rather than a number written twice.
                #
                # Still the variadic `ov_core_compile_model`, and still not
                # `ov_core_compile_model_props`: that entry point is on OpenVINO
                # master but not in every release a user has installed, and
                # passing properties does not change that. The reasoning in
                # `load_openvino_c` survives this round intact; only the count
                # went from 0 to 2.
                props = ()
                if self.cache_dir is not None:
                    props = (
                        ctypes.c_char_p(self._cache_key),
                        ctypes.c_char_p(self.cache_dir.encode("utf-8")),
                    )
                for key, value in (properties or {}).items():
                    props += (
                        ctypes.c_char_p(str(key).encode("utf-8")),
                        ctypes.c_char_p(str(value).encode("utf-8")),
                    )
                self._check(
                    self._lib.ov_core_compile_model(
                        self._core,
                        model,
                        device.encode(),
                        ctypes.c_size_t(len(props)),
                        ctypes.byref(compiled),
                        *props,
                    ),
                    f"ov_core_compile_model(device={device})",
                )
                compiled._torchnative_weights = keepalive
                # The lifetime anchor. `close()` calls `ov_core_free`, and a
                # compiled model whose core has been freed is a use-after-free
                # that presents as wrong numbers rather than as a crash -- the
                # same failure shape the weights keepalive above prevents, one
                # level up. A strong reference from the handle to the owning
                # Python object means no reachable compiled model can have a
                # collected core underneath it. It does not (and must not) make
                # an explicit `close()` safe: `probe()` closes deliberately, at
                # the end of a `with` block, after its compiled models are gone.
                # What this rules out is the accidental version -- the shared
                # core `_compile_model` builds having no other name.
                compiled._torchnative_core = self
                with _STATE_LOCK:
                    _COUNTERS["ov_compile"] += 1
                return compiled
            finally:
                self._lib.ov_model_free(model)
        finally:
            if weights_tensor is not None:
                self._lib.ov_tensor_free(weights_tensor)

    def infer(self, compiled, input_bytes: bytes, shape=None) -> bytes:
        """Run one synchronous inference and return the output tensor's raw bytes.

        `shape` is for a model compiled with a dynamic row axis: the request's
        input tensor has no concrete shape (and zero bytes) until it is given
        one, so the concrete shape of *this* call is set on it first, through
        `ov_tensor_set_shape`. The byte-count check below then runs against
        that shape, exactly as it does for a static model. Leave it None for a
        static model, whose input tensor already has its one shape.

        The input tensor is **borrowed from the infer request** rather than created:
        `ov_infer_request_get_input_tensor` hands back the buffer OpenVINO already
        allocated at the model's declared shape and element type, and this copies
        into it. That avoids binding `ov_element_type_e` and `ov_shape_t` for the
        activation path at all -- the element type is whatever the IR said, which
        is the only place it should be decided.

        The byte count is checked against what OpenVINO reports rather than
        assumed. A mismatch here is a lowering bug (a shape in the IR that is not
        the shape being fed) and it would otherwise show up as garbage numbers.
        """
        slot = self._slot(compiled)
        if shape is not None:
            tensor = slot["in"]
            dims = tuple(int(d) for d in shape)
            arr = (ctypes.c_int64 * len(dims))(*dims)
            self._check(
                self._lib.ov_tensor_set_shape(
                    tensor, _Shape(len(dims), ctypes.cast(arr, ctypes.POINTER(ctypes.c_int64)))
                ),
                f"ov_tensor_set_shape(input, {list(dims)})",
            )
            in_ptr, in_size = self._tensor_view(tensor, "input")
        else:
            if "in_view" not in slot:
                slot["in_view"] = self._tensor_view(slot["in"], "input")
            in_ptr, in_size = slot["in_view"]
        if in_size != len(input_bytes):
            raise IntelNPUExecutionError(
                f"torchnative intelnpu: the compiled model's input tensor is "
                f"{in_size} bytes but {len(input_bytes)} were supplied. The IR "
                f"this module emitted declares a shape that is not the shape being "
                f"fed to it. Refusing rather than truncating -- a short write here "
                f"produces numbers that look like an arithmetic error."
            )
        ctypes.memmove(in_ptr, input_bytes, in_size)
        self._check(self._lib.ov_infer_request_infer(slot["request"]), "ov_infer_request_infer")
        if shape is not None:
            # A dynamic model's output is reallocated at this call's shape, so
            # it is fetched fresh after the inference and released again.
            out = ctypes.c_void_p()
            self._check(
                self._lib.ov_infer_request_get_output_tensor(slot["request"], ctypes.byref(out)),
                "ov_infer_request_get_output_tensor",
            )
            try:
                out_ptr, out_size = self._tensor_view(out, "output")
                return ctypes.string_at(out_ptr, out_size)
            finally:
                self._lib.ov_tensor_free(out)
        if "out_view" not in slot:
            slot["out_view"] = self._tensor_view(slot["out"], "output")
        out_ptr, out_size = slot["out_view"]
        return ctypes.string_at(out_ptr, out_size)

    def _slot(self, compiled):
        """The one infer request of `compiled`, with its borrowed input and output
        tensors, created on the first call and kept until `free_compiled`.

        torchnative #21, s1 on the Intel NPU: decode at 0.84 tok/s against the CPU's
        7.99, about 4.7 ms per module call, when every call created and freed its
        own request. A static model's tensors keep one shape, so their data
        pointers and byte sizes are read once, on the first static call (a
        dynamic model's tensors have no size until a shape is set). One request per
        compiled model is safe because a lowered module runs one call at a time.
        """
        slots = self.__dict__.setdefault("_slots", {})
        key = _handle(compiled)
        slot = slots.get(key)
        if slot is not None:
            return slot
        request = ctypes.c_void_p()
        self._check(
            self._lib.ov_compiled_model_create_infer_request(compiled, ctypes.byref(request)),
            "ov_compiled_model_create_infer_request",
        )
        slot = {"request": request}
        try:
            for kind, getter in (("in", "ov_infer_request_get_input_tensor"),
                                 ("out", "ov_infer_request_get_output_tensor")):
                tensor = ctypes.c_void_p()
                self._check(getattr(self._lib, getter)(request, ctypes.byref(tensor)), getter)
                slot[kind] = tensor
        except BaseException:
            self._free_slot(slot)
            raise
        slots[key] = slot
        return slot

    def _tensor_view(self, tensor, what):
        size = ctypes.c_size_t()
        self._check(self._lib.ov_tensor_get_byte_size(tensor, ctypes.byref(size)),
                    f"ov_tensor_get_byte_size({what})")
        data = ctypes.c_void_p()
        self._check(self._lib.ov_tensor_data(tensor, ctypes.byref(data)), f"ov_tensor_data({what})")
        return data, size.value

    def _free_slot(self, slot):
        for kind in ("in", "out"):
            if slot.get(kind) is not None:
                self._lib.ov_tensor_free(slot[kind])
        self._lib.ov_infer_request_free(slot["request"])

    def execution_devices(self, compiled) -> tuple[str, ...]:
        """Read `EXECUTION_DEVICES` off a compiled model. The evidence, not an inference."""
        value = ctypes.c_char_p()
        self._check(
            self._lib.ov_compiled_model_get_property(
                compiled, EXECUTION_DEVICES.encode(), ctypes.byref(value)
            ),
            "ov_compiled_model_get_property(EXECUTION_DEVICES)",
        )
        return parse_execution_devices(self._take_string(value))

    def free_compiled(self, compiled) -> None:
        slot = self.__dict__.get("_slots", {}).pop(_handle(compiled), None)
        if slot is not None:
            self._free_slot(slot)
        self._lib.ov_compiled_model_free(compiled)


def available_devices(path: str | None = None) -> tuple[str, ...]:
    with OpenVINO(path) as ov:
        return ov.devices()


def npu_available(path: str | None = None) -> bool:
    """True if OpenVINO lists an `NPU` device. The direct analogue of `common.h:36-39`."""
    return "NPU" in available_devices(path)


def assert_execution_device(xml: str | None = None, expect: str = "NPU", path: str | None = None) -> str:
    """Compile `xml` for `expect` and assert OpenVINO says it will run there.

    Returns the device name on success; raises `IntelNPUExecutionError` otherwise.

    This is the single-question form, and on its own it is **not** enough to claim
    NPU execution: a device reading that never moves is not tracking the request,
    and a right device with a cached answer is not running anything. `probe()` is
    the form with all four questions and their controls (docs/devices/INTELNPU.md section
    3.2). Use this when you already have the controls elsewhere; use `probe()` to
    make the claim.
    """
    xml = minimal_ir() if xml is None else xml
    with OpenVINO(path) as ov:
        found = ov.devices()
        if expect not in found:
            raise IntelNPUUnavailable(
                f"torchnative intelnpu: OpenVINO loaded, but {expect!r} is not among its "
                f"available devices {list(found)!r}. Either the machine has no Intel NPU, "
                f"or the NPU driver / OpenVINO NPU plugin is not installed. Refusing here "
                f"rather than compiling anyway -- intel_npu_acceleration_library only warns "
                f"at this point (backend/utils.py:56-60) and then silently uses the CPU."
            )
        compiled = ov.compile_ir(xml, expect)
        try:
            return verdict_execution_devices(ov.execution_devices(compiled), expect)
        finally:
            ov.free_compiled(compiled)


def evidence(ov, device: str, control_device: str) -> dict:
    """Gather the whole evidence bundle for `device`, with `control_device` as its foil.

    Split out of `probe` and parameterised on the device for one reason: it means
    the *entire* bundle -- the property read, the IR, the weights blob, the
    inference, both controls and both refusals -- is exercised on any machine with
    an OpenVINO, by asking for `"CPU"` with `"NPU"` as the foil. On the arm64 Mac
    this was written on, every line below runs. What Windows adds is the string
    `"NPU"` coming back out of `EXECUTION_DEVICES`, and nothing else.

    Pure Python floats throughout: no torch, no numpy. `probe()` therefore runs
    standalone on a machine that has only OpenVINO installed, which is what makes
    it the first thing to run on the user's laptop.
    """
    out: dict = {"requested": device}

    # 1. Where does OpenVINO say a model compiled for `device` will run?
    xml = minimal_ir()
    compiled = ov.compile_ir(xml, device)
    try:
        devices = ov.execution_devices(compiled)
    finally:
        ov.free_compiled(compiled)
    out["execution_devices"] = list(devices)

    # 2. The same document compiled for the *other* device. A property that
    #    reports the same thing either way is not tracking the request, and the
    #    first reading would then be evidence of nothing. This is the direct
    #    analogue of docs/graph/NPU2.md section 2's third row.
    control = ov.compile_ir(xml, control_device)
    try:
        control_devices = ov.execution_devices(control)
    finally:
        ov.free_compiled(control)
    out["execution_devices_control"] = list(control_devices)

    # 3. Now run something. A compute plan is a statement of intent; docs/graph/NPU2.md
    #    is explicit that identical outputs are what an ignored plan would look
    #    like, so the arithmetic has to be shown too.
    rows, cols = 4, 3
    weight = [((r * cols + c) % 7 - 3) * 0.25 for r in range(rows) for c in range(cols)]
    bias = [0.5, -0.25, 0.125, 0.0]
    blob = pack_f16(weight) + pack_f16(bias)
    x = [0.5, -1.5, 2.0]
    other = [-2.0, 0.75, 1.25]

    def reference(vec):
        return [
            sum(weight[r * cols + c] * vec[c] for c in range(cols)) + bias[r]
            for r in range(rows)
        ]

    linear = ov.compile_ir(linear_ir(cols, rows, 1, True), device, blob)
    try:
        linear_devices = ov.execution_devices(linear)
        got = unpack_f16(ov.infer(linear, pack_f16(x)))
        moved = unpack_f16(ov.infer(linear, pack_f16(other)))
    finally:
        ov.free_compiled(linear)
    out["linear_execution_devices"] = list(linear_devices)
    out["linear_out"] = got
    out["linear_reference"] = reference(x)
    out["linear_max_abs_diff"] = max(abs(a - b) for a, b in zip(got, reference(x)))
    out["linear_control_diff"] = max(abs(a - b) for a, b in zip(moved, got))
    return out


def judge(bundle: dict, device: str, control_device: str, tolerance: float = 1e-2) -> dict:
    """Turn an `evidence` bundle into a verdict, or refuse by name. Pure.

    Separated from the gathering so the refusals can be tested against
    hand-written bundles -- including bundles no hardware here can produce, such
    as one that reports `NPU` for both the request and its control.
    """
    verdict_execution_devices(bundle["execution_devices"], device)
    verdict_execution_devices(bundle["linear_execution_devices"], device)

    if tuple(bundle["execution_devices"]) == tuple(bundle["execution_devices_control"]):
        raise IntelNPUExecutionError(
            f"torchnative intelnpu: the device control failed. Compiling for "
            f"{device!r} and compiling for {control_device!r} both report "
            f"EXECUTION_DEVICES = {bundle['execution_devices']!r}. The property is "
            f"not tracking the requested device, so the {device} reading is not "
            f"evidence of anything. Refusing to claim {device} execution."
        )

    agreement = bundle["linear_max_abs_diff"]
    control = bundle["linear_control_diff"]
    if agreement > tolerance:
        raise IntelNPUExecutionError(
            f"torchnative intelnpu: the model ran on {device} but disagreed with the "
            f"reference by {agreement}, outside the f16 tolerance {tolerance}. The "
            f"device assignment is not the question here -- the arithmetic is wrong."
        )
    # docs/graph/NPU2.md section 3.5: a tolerance is only worth something if a wrong
    # input fails it by a wide margin. That round's first attempt at this check
    # ran on a model so flat that feeding it an entirely different picture moved
    # the answer by less than a thousandth, and it would have passed on the
    # model's flatness rather than on the device's arithmetic.
    #
    # The `tolerance` floor is not belt and braces. `evidence`'s weights and
    # inputs are quarter-integers, all exactly representable in f16, so a correct
    # device gives `agreement == 0.0` -- at which point `control > agreement * 100`
    # is `control > 0` and passes for *any* non-identical pair of answers,
    # including two that differ in the last bit. A relative margin against zero is
    # not a margin. The floor is what the check actually rests on here, and it is
    # what a device returning a constant would fail.
    floor = max(agreement * 100, tolerance)
    if not control > floor:
        raise IntelNPUExecutionError(
            f"torchnative intelnpu: the numeric control failed. Two different inputs "
            f"produced answers {control} apart, against an agreement of {agreement} "
            f"with the reference; this requires the gap to exceed {floor}. A device "
            f"returning a cached or constant answer looks exactly like this. Refusing "
            f"to report the agreement as evidence (docs/graph/NPU2.md section 3.5)."
        )
    return {
        "verdict": device.lower(),
        "assert_device": bundle["execution_devices"][0],
        "control_moved": True,
        "numeric_control_moved": True,
        "agreement": agreement,
        "control_diff": control,
    }


def probe(path: str | None = None, device: str = "NPU") -> dict:
    """Full evidence bundle plus verdict. The thing to run on the Intel NPU laptop.

    Returns a dict; raises `IntelNPUUnavailable` or `IntelNPUExecutionError` rather
    than reporting a soft failure. docs/devices/INTELNPU.md section 4 is what to read the
    output against, field by field, including what each way of failing means.
    """
    control_device = "CPU" if device != "CPU" else "NPU"
    result: dict = {"platform": sys.platform, "requested": device}
    with OpenVINO(path) as ov:
        result["devices"] = list(ov.devices())
        result["npu_available"] = "NPU" in result["devices"]
        for needed in (device, control_device):
            if needed not in result["devices"]:
                result["verdict"] = "no-npu" if needed == "NPU" else "no-device"
                result["missing"] = needed
                return result
        for key in ("FULL_DEVICE_NAME", "NPU_DRIVER_VERSION", "DEVICE_ARCHITECTURE"):
            try:
                result[key] = ov.device_property(device, key)
            except IntelNPUUnavailable as exc:
                result[key] = f"<unavailable: {exc}>"
        result.update(evidence(ov, device, control_device))
    result.update(judge(result, device, control_device))
    return result


# --------------------------------------------------------------------------
# The module-tree rewrite: the mechanism docs/devices/INTELNPU.md section 1.2 found.
#
# `intel_npu_acceleration_library.compile(model, config)` (`compiler.py:42-81`)
# is not a compiler in the torch.compile sense and does no tracing at all. It
# walks the module tree with `named_children()` / `add_module()` and swaps
# `torch.nn.Linear` for its own leaf whose `forward` dispatches over the FFI.
# That is the whole mechanism behind `NPUModelForCausalLM.from_pretrained` +
# `model.generate(...)`: `generate()` never learns anything about the NPU.
#
# It is reproduced here rather than imported, because §2 rejects taking that
# archived package as a dependency -- and §1.5 shows it could not run on this
# shim anyway, its FFI boundary being numpy.
# --------------------------------------------------------------------------


def _torch():
    """Import torch lazily, so `import torchnative.export.intelnpu` stays cheap."""
    import torch

    return torch


def open_core(library: str | None, device: str) -> "OpenVINO":
    """One `ov::Core`, with the device-presence assertion done once on it.

    **Why this is a function and not two lines inside `_compile_for`.** It used
    to be those two lines, and the cost of that was 252 -- a Qwen3-4B lowers 252
    `nn.Linear` leaves, and each one built its own `ov::Core` on its first
    forward. `ov_core_create` dlopens and initialises OpenVINO's whole plugin
    registry; `ov_core_get_available_devices` then enumerates and initialises
    every plugin it found (the NPU plugin, which talks to the Level Zero driver,
    and the GPU plugin included); and `OpenVINO.__init__` resolves and creates
    the compile-cache directory. All of that ran 252 times for one model.

    It is not only waste. OpenVINO's model-cache serialisation is a per-hash
    mutex held *inside one* `CoreImpl` (`src/inference/src/dev/core_impl.cpp`,
    `m_cache_guard.get_hash_lock(...)`), so 252 separate cores do not share it
    at all -- the one-core-per-leaf shape had opted out of the only concurrency
    protection OpenVINO offers before any thread existed. That is why the shared
    core had to land before the parallelism question could even be asked;
    docs/devices/NPUPAR.md section 1 is the record.

    The core is **returned**, not stored on a module global. A process-wide
    singleton would outlive every model, could never be closed, and would freeze
    the cache-directory decision that docs/devices/NPUCACHE.md deliberately
    leaves per-core and overridable.

    Refusing here, when `device` is not among what OpenVINO reports, rather than
    compiling anyway: `intel_npu_acceleration_library` only warns at this spot
    (`backend/utils.py:56-60`) and then silently uses the CPU, which is
    docs/graph/NPU2.md's failure exactly.
    """
    core = OpenVINO(library)
    found = core.devices()
    if device not in found:
        raise IntelNPUUnavailable(
            f"torchnative intelnpu: OpenVINO loaded but does not list "
            f"{device!r} among its devices {list(found)!r}. Either "
            f"the machine has no Intel NPU, or the NPU driver / OpenVINO NPU "
            f"plugin is not installed. Refusing here rather than compiling "
            f"anyway -- intel_npu_acceleration_library only warns at this "
            f"point (backend/utils.py:56-60) and then silently uses the CPU."
        )
    return core


class _NPULinear:
    """A `torch.nn.Linear` replacement whose forward runs on the OpenVINO device.

    Constructed through `from_torch`, never directly from a caller's shapes, so the
    weight it holds is the one the original layer held.

    The compiled model is built **once, lazily, on the first forward** and then
    reused, because compilation for the NPU goes through the driver-resident
    compiler (`NPU_COMPILER_TYPE="DRIVER"`, `inference.h:86`) and is the expensive
    part; the archived library caches at two levels for the same reason
    (`ov::cache_dir` at `inference.h:82`, and a pickle at `modelling.py:95-97,112`).

    **The device assertion happens at compile time, not at forward time, and it
    raises.** A compiled model that reports anything but the requested device is
    refused before it ever produces a number -- because once it has produced a
    number the number is correct and there is nothing left to notice.

    **The row axis is dynamic when the runtime and the device allow it**
    (GitHub issue #3, docs/devices/NPUFUSE.md section 3). The first compile
    emits the IR with a `-1` row axis; if the device compiles it, that one
    model serves every row count and `generate()` never compiles again. If the
    device refuses it, the refusal is recorded on `shape_fallback_reason`,
    carried into `_compile_model`'s report and warned about at `to()`, and
    every new row count compiles its own static model -- the behaviour this
    class had before. A fallback that cost a recompile per prompt length and
    said nothing would be the silent degradation docs/graph/NPU2.md is about.

    `compiles` counts the compiled models this module has stored, and moves
    `_COUNTERS["lowered"]` with it.
    """

    def __new__(cls, *args, **kwargs):
        # Built as a subclass of the *shim's* nn.Module at first use rather than at
        # import, so this module can be imported (and its refusals tested) without
        # torch being importable at all.
        torch = _torch()
        if not issubclass(cls, torch.nn.Module):
            # `cls`, not `_NPULinear`: a subclass (`_NPUGatedMLP`) must stay
            # itself. Hard-coding the base here would hand back an `_NPULinear`
            # for every subclass, which would still construct -- with the
            # subclass's arguments fed to the wrong `__init__`.
            #
            # `forward` is the device's own execution (bytes in, an OpenVINO
            # infer, bytes out; `_NPUEmbedding` packs its ids with `.tolist()`
            # and `struct`), so it is opaque to Dynamo: capture graph-breaks at
            # the call and the leaf runs as itself, on the device. Tracing
            # into it died on `.tolist()` and, once that refused by name, made
            # every `.to(device.npu)` model fail to compile (#255). It is not a
            # fallback: the eager call is the NPU kernel. See
            # `torchnative.compile._device_leaf_forward`.
            from ..compile import _device_leaf_forward

            cls = type(cls.__name__, (cls, torch.nn.Module), {
                "forward": _device_leaf_forward(cls.forward, unit="Intel NPU (openvino)"),
            })
            obj = torch.nn.Module.__new__(cls)
            return obj
        return super().__new__(cls)

    def __init__(self, weight, bias=None, device: str = "NPU", library: str | None = None,
                 core: "OpenVINO | None" = None):
        torch = _torch()
        torch.nn.Module.__init__(self)
        if weight.dim() != 2:
            raise IntelNPUUnsupported(
                f"torchnative intelnpu: _NPULinear needs a 2-D weight, got shape "
                f"{tuple(weight.shape)}. There is no Linear here to lower."
            )
        if not weight.dtype.is_floating_point:
            raise IntelNPUUnsupported(
                f"torchnative intelnpu: _NPULinear will not lower a {weight.dtype} "
                f"weight. This stage emits f16 IR only; integer weights need the "
                f"quantized path, which is not implemented here. Use "
                f"torchnative.quant.quantize_(model, format=...); "
                f"docs/devices/INTELNPU.md section 1.4 has the details."
            )
        self.out_features, self.in_features = int(weight.shape[0]), int(weight.shape[1])
        # Raises here, at construction, for an oversized layer -- before the model
        # is handed back looking offloaded.
        linear_ir(self.in_features, self.out_features, 1, bias is not None)
        self.weight = torch.nn.Parameter(weight.detach().to(torch.float16))
        self.bias = (
            torch.nn.Parameter(bias.detach().to(torch.float16)) if bias is not None else None
        )
        self.device_name = device
        self.library = library
        self._compiled = {}
        # The shared `ov::Core`, when there is one. `_compile_model` builds
        # exactly one and hands it to every leaf; a leaf built on its own
        # through `from_torch` gets None and makes its own at first compile, so
        # sharing did not make a core mandatory. See `_ensure_core`.
        self._ov = core
        self.execution_devices = None
        self._init_shape_state()

    def _init_shape_state(self):
        # None until the first compile decides it: "dynamic" (one model, `-1`
        # rows) or "static-per-length" (one model per row count).
        self.shape_mode = None
        self.shape_fallback_reason = None
        # True only when the DEVICE refused the dynamic compile -- the case
        # `to()` warns about. False when no dynamic compile was attempted
        # because the runtime object does not declare `dynamic_shapes` (only
        # test stand-ins; the real `OpenVINO` declares it).
        self.shape_fallback_refused = False
        self.compiles = 0

    # -- construction -----------------------------------------------------
    @classmethod
    def from_torch(cls, layer, device: str = "NPU", library: str | None = None,
                   core: "OpenVINO | None" = None):
        """The `lower_linear` substitution (`compiler.py:144-160`), one layer.

        `core` is the shared `ov::Core` when the caller has one. `_compile_model`
        always does; a caller lowering a single layer need not, and passing None
        keeps the old behaviour exactly -- a core built lazily, by this leaf, at
        its first compile.
        """
        return cls(layer.weight, getattr(layer, "bias", None), device=device,
                   library=library, core=core)

    # -- the device layer -------------------------------------------------
    def _weights_blob(self) -> bytes:
        """The Constant payload OpenVINO loads: weight then bias, f16, flat.

        Through `f16_bytes`, not `pack_f16(...tolist())`. The old spelling asked
        CPython for ~800 MB of `PyFloat` objects for one Qwen3 `down_proj` and
        raised `MemoryError` before OpenVINO saw a byte
        (docs/devices/INTELNPU.md, `The weights path`).
        """
        blob = f16_bytes(self.weight)
        if self.bias is not None:
            blob += f16_bytes(self.bias)
        return blob

    def _ir(self, batch):
        """This module's IR at row count `batch` (`None` for the dynamic axis).

        One of the two methods a subclass overrides (with `_weights_blob`);
        compiling, asserting the device and choosing a shape mode are the same
        whatever the graph is.
        """
        return linear_ir(self.in_features, self.out_features, batch, self.bias is not None)

    def _finish(self, compiled, key):
        """Assert the device on a freshly compiled model, then keep and count it."""
        devices = self._ov.execution_devices(compiled)
        # The assertion, before any number comes back.
        verdict_execution_devices(devices, self.device_name)
        self.execution_devices = list(devices)
        self._compiled[key] = compiled
        self.compiles += 1
        with _STATE_LOCK:
            _COUNTERS["lowered"] += 1
        return compiled

    def _compile_for(self, batch: int):
        """The compiled model that serves `batch` rows, compiling only if none does.

        The dynamic attempt happens **once**, at the first compile, using a
        bounded row axis (`DYNAMIC_ROWS == "1..2048"`) and `quiet=True`. If it
        succeeds, `self._compiled[None]` serves every row count up to
        `MAX_DYNAMIC_ROWS` and this never compiles again. If the device refuses
        it -- `ov_core_compile_model` fails, which `OpenVINO._check` raises as
        `IntelNPUUnavailable` -- the refusal is kept on `shape_fallback_reason`,
        and this compiles one static `STATIC_ROW_BLOCK`-row model once
        (`self.shape_mode = "static-block"`, #468).
        Because every lowered module here (`_NPULinear`, `_NPUGatedMLP`,
        `_NPURMSNorm`, `_NPUEmbedding`) is strictly row-independent, `forward`
        reuses that single block model for both KV-cache decode and multi-row
        prefill (zero-padded blocks of `STATIC_ROW_BLOCK` rows), eliminating
        per-prompt-length recompilations inside `generate()`.

        A runtime object that does not declare `dynamic_shapes` takes the
        legacy `static-per-length` path from the start. The real `OpenVINO`
        declares `dynamic_shapes = True`; stand-ins in older tests do not.

        A dynamic compile that succeeds but reports the wrong
        `EXECUTION_DEVICES` raises `IntelNPUExecutionError` from `_finish` and
        is **not** a reason to fall back -- the device question is not a shape
        question, and treating it as one would retry the same wrong placement.
        """
        if self.shape_mode == "dynamic":
            if batch <= MAX_DYNAMIC_ROWS:
                return self._compiled[None]
            batch = 1
        elif self.shape_mode == "static-block":
            batch = STATIC_ROW_BLOCK
        if batch in self._compiled:
            return self._compiled[batch]
        if self._ov is None:
            self._ov = open_core(self.library, self.device_name)
        if self.shape_mode is None:
            if getattr(self._ov, "dynamic_shapes", False):
                xml_dyn = self._ir(None)
                blob_w = self._weights_blob()
                try:
                    try:
                        compiled = self._ov.compile_ir(
                            xml_dyn, self.device_name, blob_w, quiet=True
                        )
                    except TypeError:
                        compiled = self._ov.compile_ir(
                            xml_dyn, self.device_name, blob_w
                        )
                except IntelNPUUnavailable as exc:
                    self.shape_mode = "static-block"
                    self.shape_fallback_refused = True
                    self.shape_fallback_reason = (
                        f"{self.device_name} refused the bounded dynamic row axis "
                        f"({DYNAMIC_ROWS}), falling back to one reusable static block "
                        f"of {STATIC_ROW_BLOCK} rows: {exc}"
                    )
                    batch = STATIC_ROW_BLOCK
                else:
                    wrong = self._dynamic_probe_refusal(compiled)
                    if wrong is None:
                        self.shape_mode = "dynamic"
                        return self._finish(compiled, None)
                    free = getattr(self._ov, "free_compiled", None)
                    if free is not None:
                        free(compiled)
                    self.shape_mode = "static-block"
                    self.shape_fallback_refused = True
                    self.shape_fallback_reason = (
                        f"{self.device_name} accepted the bounded dynamic row axis "
                        f"({DYNAMIC_ROWS}) but the model returned wrong numbers on "
                        f"a fixed {DYNAMIC_PROBE_ROWS}-row probe ({wrong}), falling "
                        f"back to one reusable static block of {STATIC_ROW_BLOCK} rows"
                    )
                    batch = STATIC_ROW_BLOCK
            else:
                self.shape_mode = "static-per-length"
                self.shape_fallback_reason = (
                    f"the OpenVINO object in use ({type(self._ov).__name__}) does "
                    f"not declare dynamic_shapes, so no dynamic row axis was tried"
                )
        compiled = self._ov.compile_ir(self._ir(batch), self.device_name, self._weights_blob())
        return self._finish(compiled, batch)

    # -- the dynamic-model check (torchnative #21) ------------------------
    def _probe_input(self, rows):
        """A fixed `(rows, in_features)` input, drawn from no RNG, |x| <= 0.75."""
        torch = _torch()
        n = rows * self.in_features
        x = ((torch.arange(n, dtype=torch.float32) * 7) % 13 - 6) / 8
        return x.reshape(rows, self.in_features).to(torch.float16)

    def _probe_bytes(self, x):
        return f16_bytes(x), (int(x.shape[0]), self.in_features)

    def _host_reference(self, x):
        """This module's function on the host, from its own f16 weights, in f32."""
        y = x.to(_torch().float32) @ self.weight.detach().to(_torch().float32).t()
        if self.bias is not None:
            y = y + self.bias.detach().to(_torch().float32)
        return y

    def _dynamic_probe_refusal(self, compiled):
        """`None` if a dynamically compiled model computes this module's function;
        otherwise the measured error.

        **Accepting the `-1` axis is not evidence that the model computes.** On
        2026-11-30 the Intel NPU compiled every `_NPULinear` with the dynamic axis
        and every q/k/v projection returned local error 1.000 against the CPU module
        fed the same input (torchnative #21, probe e4), while every module the device
        had refused, and so ran static, agreed. So the dynamic model runs one fixed
        multi-row probe before it is kept, compared with `_host_reference`.

        The device is asserted first, so no number is read from a model placed on
        the wrong device. The tolerance, `DYNAMIC_PROBE_TOLERANCE`, is a gross-defect
        bound and not an agreement claim; see its definition. A reference that is all
        zero (an all-zero weight) cannot tell a working model from a zero-returning
        one, so it is reported as unverifiable rather than passed.
        """
        torch = _torch()
        verdict_execution_devices(self._ov.execution_devices(compiled), self.device_name)
        x = self._probe_input(DYNAMIC_PROBE_ROWS)
        raw, shape = self._probe_bytes(x)
        want = self._host_reference(x)
        got = f16_tensor(self._ov.infer(compiled, raw, shape), tuple(want.shape)).to(torch.float32)
        scale = float(want.abs().max())
        if scale == 0.0:
            return "the probe's reference is all zero, so the check could not fail"
        if not bool(torch.isfinite(got).all()):
            return "non-finite output"
        rel = float((got - want).abs().max()) / scale
        if rel > DYNAMIC_PROBE_TOLERANCE:
            return f"max relative error {rel:.3e} > {DYNAMIC_PROBE_TOLERANCE:g}"
        return None

    def forward(self, x):
        """Flatten the leading dimensions into rows, run, and restore the shape.

        `_NPUGatedMLP` and `_NPURMSNorm` inherit this unchanged: their
        `in_features` and `out_features` are both `hidden`.
        """
        torch = _torch()
        width_in, width_out = self.in_features, self.out_features
        shape = tuple(int(d) for d in x.shape)
        if shape[-1] != width_in:
            raise IntelNPUUnsupported(
                f"torchnative intelnpu: input last dimension {shape[-1]} does not "
                f"match in_features={width_in}."
            )
        rows = 1
        for dim in shape[:-1]:
            rows *= dim
        compiled = self._compile_for(rows)
        # Bytes in, bytes out. Neither direction builds Python scalars: the old
        # spelling did `tolist()` on the way in and `torch.tensor(unpack_f16(...))`
        # on the way back, on *every* call, which is the reason the device was
        # idle between matmuls (docs/devices/INTELNPU.md, `The weights path`).
        raw = f16_bytes(x)
        if self.shape_mode == "dynamic" and rows <= MAX_DYNAMIC_ROWS:
            blob = self._ov.infer(compiled, raw, (rows, width_in))
        elif self.shape_mode == "static-block":
            blob = _run_row_blocks(self._ov, compiled, raw, rows, width_in * 2)
        elif self.shape_mode == "static-per-length" or rows == 1:
            blob = self._ov.infer(compiled, raw)
        else:
            row_bytes = width_in * 2
            blob = b"".join(
                self._ov.infer(compiled, raw[i * row_bytes : (i + 1) * row_bytes])
                for i in range(rows)
            )
        result = f16_tensor(blob, (rows, width_out))
        result = result.to(torch.float32).reshape(*shape[:-1], width_out)
        return result.to(x.dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, device={self.device_name!r}, "
            f"execution_devices={self.execution_devices}, shapes={self.shape_mode!r}"
        )


# --------------------------------------------------------------------------
# The fused gated MLP (GitHub issue #3, docs/devices/NPUFUSE.md section 2).
# --------------------------------------------------------------------------

#: The children a gated MLP is recognised by. By attribute name, as
#: `transformers` spells them in `LlamaMLP`, `Qwen2MLP`, `Qwen3MLP`,
#: `MistralMLP`, `GemmaMLP`, ... -- and **then by behaviour**, because a name
#: is a claim about a function, not the function (`_gated_mlp_refusal`).
GATED_MLP_CHILDREN = ("gate_proj", "up_proj", "down_proj")


def _gated_mlp_candidate(mod) -> bool:
    """Whether `mod` is shaped like a gated MLP at all: has all three children.

    A module that is not a candidate is not refused -- it is not a gated MLP,
    and inventing a refusal for every `Sequential` would bury the real ones.
    """
    names = {n for n, _ in mod.named_children()}
    return set(GATED_MLP_CHILDREN) <= names


def _gated_mlp_refusal(mod):
    """`None` if `mod` computes `down(silu(gate(x)) * up(x))` and can be lowered
    as one graph; otherwise **the reason, naming what is missing**.

    Structure first, each check naming its child: all three are bias-free
    `torch.nn.Linear` of floating dtype, `gate`/`up` are `[I, H]`, `down` is
    `[H, I]`, and `mlp_ir`'s own dimension limits hold.

    **Then behaviour, because structure is not enough.** A module can have
    exactly these children and compute something else: Gemma's MLP is the same
    three projections with a GELU, and a module that applies the activation
    to `up` instead of `gate` has identical names, shapes and op counts.
    Lowering either as this graph would return confident wrong numbers. So
    `mod` is run once on a fixed probe and compared with the function this
    lowering computes, built from `mod`'s own three Linears.

    The probe is deterministic and draws no random numbers (it must not move
    the caller's RNG). It is accepted only if it **can tell the difference**:
    the reference must differ from the two nearest wrong functions -- the
    activation on `up` instead of `gate`, and no activation -- by far more
    than the tolerance, or the comparison could not have failed and the
    module is refused for that reason instead (AGENTS.md §17.5).

    The tolerance is 64 ulp of `mod`'s dtype relative to the output's scale:
    two spellings of the same function in the same dtype (`SiLUActivation`
    vs `F.silu`) differ by rounding, and a different activation differs by
    orders of magnitude more.
    """
    torch = _torch()
    for name in GATED_MLP_CHILDREN:
        if name not in {n for n, _ in mod.named_children()}:
            return f"it has no `{name}` child"
    gate, up, down = mod.gate_proj, mod.up_proj, mod.down_proj
    for name, child in (("gate_proj", gate), ("up_proj", up), ("down_proj", down)):
        if not isinstance(child, torch.nn.Linear):
            return (f"`{name}` is {type(child).__name__}, not torch.nn.Linear -- "
                    f"only a float Linear's weight can be laid into this IR")
        if getattr(child, "bias", None) is not None:
            return (f"`{name}` has a bias, and the fused IR emits none; lowering "
                    f"it would drop the bias")
        if not child.weight.dtype.is_floating_point:
            return (f"`{name}` has a {child.weight.dtype} weight; the fused IR is "
                    f"f16 and integer weights need the quantized path")
    inter, hidden = (int(d) for d in gate.weight.shape)
    if tuple(up.weight.shape) != (inter, hidden):
        return (f"`up_proj` has weight shape {tuple(up.weight.shape)} but "
                f"`gate_proj` has {(inter, hidden)}; the elementwise product "
                f"needs them equal")
    if tuple(down.weight.shape) != (hidden, inter):
        return (f"`down_proj` has weight shape {tuple(down.weight.shape)}, not "
                f"{(hidden, inter)} -- it does not map the gated product back to "
                f"the input width")
    try:
        mlp_ir(hidden, inter, 1)
    except IntelNPUUnsupported as exc:
        return str(exc).split("torchnative intelnpu: ", 1)[-1]

    dtype = gate.weight.dtype
    silu = torch.nn.functional.silu
    probe = (torch.sin(torch.arange(2 * hidden, dtype=torch.float32) * 0.37 + 0.1)
             * 2.0).reshape(2, hidden).to(dtype)
    try:
        with torch.no_grad():
            got = mod(probe)
            g, u = gate(probe), up(probe)
            reference = down(silu(g) * u)
            wrong_side = down(silu(u) * g)
            no_act = down(g * u)
    except Exception as exc:  # noqa: BLE001 -- named, not swallowed
        return (f"running it once on a probe input raised "
                f"{type(exc).__name__}: {exc}, so what it computes could not be "
                f"checked")
    if not hasattr(got, "shape") or tuple(got.shape) != tuple(reference.shape):
        return (f"its forward returned {type(got).__name__} "
                f"{tuple(getattr(got, 'shape', ()))}, not a tensor of shape "
                f"{tuple(reference.shape)}")
    scale = float(reference.abs().max())
    try:
        eps = float(torch.finfo(dtype).eps)
    except Exception:  # noqa: BLE001
        eps = 2.0 ** -10
    tolerance = 64 * eps * max(scale, 1e-30)
    distinct = min(float((reference - wrong_side).abs().max()),
                   float((reference - no_act).abs().max()))
    if not distinct > 100 * tolerance:
        return (f"the probe cannot tell `down(silu(gate(x)) * up(x))` from its "
                f"nearest wrong variants on these weights (they differ by "
                f"{distinct:.3e}, tolerance {tolerance:.3e}), so its behaviour "
                f"could not be checked")
    error = float((got.to(reference.dtype) - reference).abs().max())
    if not error <= tolerance:
        return (f"it does not compute down(silu(gate(x)) * up(x)) -- its forward "
                f"differs from that by {error:.3e} on a probe (tolerance "
                f"{tolerance:.3e}); a different activation (e.g. GELU) or a "
                f"different wiring is a different function")
    return None


class _NPUGatedMLP(_NPULinear):
    """A gated-MLP subtree, `down(silu(gate(x)) * up(x))`, as ONE compiled model.

    Inherits `_NPULinear`'s device layer and nothing about Linear: the shared
    core, the dynamic-axis attempt and its named fallback, the
    `EXECUTION_DEVICES` assertion, the compile counter and the byte crossing
    are identical. It overrides the two things that differ -- the IR
    (`mlp_ir`) and the weights blob (gate, up, down) -- plus construction.

    Constructed from the module it replaces. The constructor calls
    `_gated_mlp_refusal` and raises its reason by name, so this class and the
    matcher cannot disagree about what is lowerable.

    `in_features == out_features == hidden`, which is what lets
    `_NPULinear.forward` serve it unchanged.
    """

    def __init__(self, mod, device: str = "NPU", library: str | None = None,
                 core: "OpenVINO | None" = None):
        torch = _torch()
        torch.nn.Module.__init__(self)
        reason = _gated_mlp_refusal(mod)
        if reason is not None:
            raise IntelNPUUnsupported(
                f"torchnative intelnpu: {type(mod).__name__} is not lowered as one "
                f"gated-MLP graph: {reason}. Its Linears can still be lowered as "
                f"separate leaves; _compile_model does exactly that and names this "
                f"module in its report's `unfused`."
            )
        self.intermediate, self.hidden = (int(d) for d in mod.gate_proj.weight.shape)
        self.gate_weight = torch.nn.Parameter(mod.gate_proj.weight.detach().to(torch.float16))
        self.up_weight = torch.nn.Parameter(mod.up_proj.weight.detach().to(torch.float16))
        self.down_weight = torch.nn.Parameter(mod.down_proj.weight.detach().to(torch.float16))
        self.in_features = self.out_features = self.hidden
        self.bias = None
        self.device_name = device
        self.library = library
        self._compiled = {}
        self._ov = core
        self.execution_devices = None
        self._init_shape_state()

    @classmethod
    def from_torch(cls, mod, device: str = "NPU", library: str | None = None,
                   core: "OpenVINO | None" = None):
        return cls(mod, device=device, library=library, core=core)

    def _weights_blob(self) -> bytes:
        """gate, then up, then down -- the order `mlp_ir` writes its offsets in."""
        return (f16_bytes(self.gate_weight) + f16_bytes(self.up_weight)
                + f16_bytes(self.down_weight))

    def _ir(self, batch):
        return mlp_ir(self.hidden, self.intermediate, batch)

    def _host_reference(self, x):
        f = _torch().float32
        x = x.to(f)
        g = x @ self.gate_weight.detach().to(f).t()
        u = x @ self.up_weight.detach().to(f).t()
        return (_torch().nn.functional.silu(g) * u) @ self.down_weight.detach().to(f).t()

    def extra_repr(self) -> str:
        return (
            f"hidden={self.hidden}, intermediate={self.intermediate}, "
            f"device={self.device_name!r}, execution_devices={self.execution_devices}, "
            f"shapes={self.shape_mode!r}"
        )


#: The children a Qwen3-shaped attention has (#470). q_norm/k_norm are what
#: set it apart from Llama's: a per-head RMSNorm on the query and key.
QWEN3_ATTENTION_CHILDREN = ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
_QKV_FUSED = ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm")


def _qwen3_attention_candidate(mod) -> bool:
    """Shaped like a Qwen3 attention at all: has every child. Not a refusal."""
    names = {n for n, _ in mod.named_children()}
    return set(QWEN3_ATTENTION_CHILDREN) <= names


def _qwen3_attention_shape(mod):
    """`(dims, None)` with `dims = (hidden, q_heads, kv_heads, head_dim, eps)`,
    or `(None, reason)` naming the child that does not fit."""
    torch = _torch()
    for name in ("q_proj", "k_proj", "v_proj"):
        child = getattr(mod, name)
        if not isinstance(child, torch.nn.Linear):
            return None, (f"`{name}` is {type(child).__name__}, not torch.nn.Linear")
        if getattr(child, "bias", None) is not None:
            return None, (f"`{name}` has a bias, and the fused q/k/v graph emits none; "
                          f"lowering it would drop the bias")
        if not child.weight.dtype.is_floating_point:
            return None, (f"`{name}` has a {child.weight.dtype} weight; the fused graph is f16")
    for name in ("q_norm", "k_norm"):
        child = getattr(mod, name)
        if not _rmsnorm_candidate(child):
            return None, f"`{name}` is {type(child).__name__}, not an RMSNorm leaf"
        why = _rmsnorm_refusal(child)
        if why is not None:
            return None, f"`{name}`: {why}"
    head_dim = int(mod.q_norm.weight.numel())
    if int(mod.k_norm.weight.numel()) != head_dim:
        return None, (f"`k_norm` has {int(mod.k_norm.weight.numel())} features but "
                      f"`q_norm` has {head_dim}; both must be the head dimension")
    eps_q, eps_k = _rmsnorm_eps(mod.q_norm), _rmsnorm_eps(mod.k_norm)
    if eps_q != eps_k:
        return None, f"`q_norm` eps {eps_q} differs from `k_norm` eps {eps_k}; the graph has one"
    hidden = int(mod.q_proj.in_features)
    for name in ("k_proj", "v_proj"):
        if int(getattr(mod, name).in_features) != hidden:
            return None, f"`{name}` reads {getattr(mod, name).in_features} features, `q_proj` {hidden}"
    qd, kd = int(mod.q_proj.out_features), int(mod.k_proj.out_features)
    if int(mod.v_proj.out_features) != kd:
        return None, f"`v_proj` writes {mod.v_proj.out_features} features, `k_proj` {kd}"
    if qd % head_dim or kd % head_dim:
        return None, (f"`q_proj` ({qd}) and `k_proj` ({kd}) widths are not whole heads "
                      f"of head_dim={head_dim}")
    try:
        qkv_norm_ir(hidden, qd // head_dim, kd // head_dim, head_dim, 1, eps_q)
    except IntelNPUUnsupported as exc:
        return None, str(exc).split("torchnative intelnpu: ", 1)[-1]
    return (hidden, qd // head_dim, kd // head_dim, head_dim, eps_q), None


class _NPUQKVNorm(_NPULinear):
    """A Qwen3 attention's q/k/v projections and q_norm/k_norm as ONE compiled
    model (#470). It sits at `q_proj`; `k_proj`/`v_proj` become `_QKVPart`
    views of its output and `q_norm`/`k_norm` become `_HeadNormInGraph`, so
    transformers' own attention forward runs unchanged.

    Forward returns the normed query rows and keeps the whole output, keyed on
    the input tensor's identity, for the `k_proj` and `v_proj` calls that
    follow with the same `hidden_states`. A call with any other tensor runs
    the graph again (counted in `misses`), so a different calling order is
    slower, never wrong.
    """

    def __init__(self, mod, device: str = "NPU", library: str | None = None,
                 core: "OpenVINO | None" = None):
        torch = _torch()
        torch.nn.Module.__init__(self)
        dims, reason = _qwen3_attention_shape(mod)
        if reason is not None:
            raise IntelNPUUnsupported(
                f"torchnative intelnpu: {type(mod).__name__} is not lowered as one "
                f"q/k/v graph: {reason}.")
        self.hidden, self.q_heads, self.kv_heads, self.head_dim, self.eps = dims
        f16 = torch.float16
        self.q_weight = torch.nn.Parameter(mod.q_proj.weight.detach().to(f16))
        self.k_weight = torch.nn.Parameter(mod.k_proj.weight.detach().to(f16))
        self.v_weight = torch.nn.Parameter(mod.v_proj.weight.detach().to(f16))
        self.q_norm_weight = torch.nn.Parameter(mod.q_norm.weight.detach().to(f16))
        self.k_norm_weight = torch.nn.Parameter(mod.k_norm.weight.detach().to(f16))
        self.q_width = self.q_heads * self.head_dim
        self.kv_width = self.kv_heads * self.head_dim
        self.in_features = self.hidden
        self.out_features = self.q_width + 2 * self.kv_width
        self.bias = None
        self.device_name = device
        self.library = library
        self._compiled = {}
        self._ov = core
        self.execution_devices = None
        self.host = False
        self.misses = 0
        self._stash = None
        self.pre_norm_weight = None
        self.pre_eps = None
        self._init_shape_state()

    def fold_input_norm(self, norm):
        """Run `norm` (the layer's `input_layernorm`) inside this graph (#472)."""
        torch = _torch()
        self.pre_norm_weight = torch.nn.Parameter(norm.weight.detach().to(torch.float16))
        self.pre_eps = float(_rmsnorm_eps(norm))

    def _core_blob(self) -> bytes:
        return (f16_bytes(self.q_weight) + f16_bytes(self.k_weight) + f16_bytes(self.v_weight)
                + f16_bytes(self.q_norm_weight) + f16_bytes(self.k_norm_weight)
                + qkv_norm_tail(self.q_heads, self.kv_heads, self.head_dim, self.eps))

    def _weights_blob(self) -> bytes:
        core = self._core_blob()
        if self.pre_norm_weight is None:
            return core
        return core + prenorm_tail(f16_bytes(self.pre_norm_weight), self.pre_eps)

    def _ir(self, batch):
        ir = qkv_norm_ir(self.hidden, self.q_heads, self.kv_heads, self.head_dim,
                         batch, self.eps)
        if self.pre_norm_weight is None:
            return ir
        return with_input_rmsnorm(ir, self.hidden, self.pre_eps, len(self._core_blob()))

    def _host_reference(self, x):
        torch = _torch()
        f = torch.float32
        x = x.to(f).reshape(-1, self.hidden)
        rows = x.shape[0]
        if self.pre_norm_weight is not None:
            x = _host_prenorm(x, self.pre_norm_weight, self.pre_eps)

        def head_norm(t, w):
            hs = t.reshape(rows, -1, self.head_dim)
            var = hs.pow(2).mean(-1, keepdim=True)
            normed = (hs * torch.rsqrt(var + self.eps)).to(torch.float16).to(f)
            return (normed * w.detach().to(f)).reshape(rows, -1)

        q = head_norm(x @ self.q_weight.detach().to(f).t(), self.q_norm_weight)
        k = head_norm(x @ self.k_weight.detach().to(f).t(), self.k_norm_weight)
        v = x @ self.v_weight.detach().to(f).t()
        return torch.cat([q, k, v], dim=1)

    def _full(self, x):
        if self.host:
            shape = tuple(x.shape)
            return self._host_reference(x).reshape(*shape[:-1], self.out_features).to(x.dtype)
        return _NPULinear.forward(self, x)

    def forward(self, x):
        y = self._full(x)
        self._stash = (x, y)
        return y[..., : self.q_width]

    def _take(self, x, clear):
        stash = self._stash
        if stash is not None and stash[0] is x:
            y = stash[1]
        else:
            self.misses += 1
            y = self._full(x)
            self._stash = (x, y)
        if clear:
            self._stash = None
        return y

    def extra_repr(self) -> str:
        return (f"hidden={self.hidden}, q_heads={self.q_heads}, kv_heads={self.kv_heads}, "
                f"head_dim={self.head_dim}, device={self.device_name!r}, "
                f"execution_devices={self.execution_devices}, shapes={self.shape_mode!r}")


def _qkv_part_class():
    torch = _torch()

    class _QKVPartImpl(torch.nn.Module):
        """`k_proj` or `v_proj` of a fused attention: a slice of the q/k/v graph's output."""

        def __init__(self, leader, part):
            super().__init__()
            object.__setattr__(self, "_leader", leader)
            self.part = part

        def forward(self, x):
            lead = self._leader
            y = lead._take(x, clear=(self.part == "v"))
            q, kv = lead.q_width, lead.kv_width
            if self.part == "k":
                return y[..., q:q + kv]
            return y[..., q + kv:q + 2 * kv]

        def extra_repr(self):
            return f"part={self.part!r}, computed by the fused q/k/v graph at q_proj"

    class _HeadNormInGraphImpl(torch.nn.Module):
        """`q_norm` or `k_norm` of a fused attention: already applied inside the graph."""

        def __init__(self, which):
            super().__init__()
            self.which = which

        def forward(self, x):
            return x

        def extra_repr(self):
            return f"{self.which} is applied inside the fused q/k/v graph at q_proj"

    return _QKVPartImpl, _HeadNormInGraphImpl


def _fuse_qwen3_attention(mod, device, library, core, host=False):
    """Swap `mod`'s q/k/v/norm children for the fused graph in place. Returns the leader."""
    part_cls, norm_cls = _qkv_part_class()
    leader = _NPUQKVNorm(mod, device, library, core=core)
    leader.host = host
    mod.add_module("q_proj", leader)
    mod.add_module("k_proj", part_cls(leader, "k"))
    mod.add_module("v_proj", part_cls(leader, "v"))
    mod.add_module("q_norm", norm_cls("q_norm"))
    mod.add_module("k_norm", norm_cls("k_norm"))
    return leader


def _is_fused_attention_part(mod) -> bool:
    return type(mod).__name__ in ("_QKVPartImpl", "_HeadNormInGraphImpl")


def _qwen3_attention_refusal(mod):
    """`None` if `mod` is a Qwen3-shaped attention whose forward computes the same
    thing with q/k/v and the head norms in one graph; otherwise the reason.

    Structure (`_qwen3_attention_shape`) and then behaviour: `mod` runs once on a
    fixed probe with its own children and once with the fused graph evaluated on
    the host, and the two must agree; the probe must also tell the fused graph
    from the same graph without the head norms, or it is refused as uncheckable.
    """
    torch = _torch()
    dims, reason = _qwen3_attention_shape(mod)
    if reason is not None:
        return reason
    hidden, q_heads, kv_heads, head_dim, eps = dims
    rows = 3
    dtype = mod.q_proj.weight.dtype
    x = (torch.sin(torch.arange(rows * hidden, dtype=torch.float32) * 0.37 + 0.1) * 2.0
         ).reshape(1, rows, hidden).to(dtype)
    cos = torch.ones(1, rows, head_dim, dtype=dtype)
    sin = torch.zeros(1, rows, head_dim, dtype=dtype)
    saved = {n: getattr(mod, n) for n in _QKV_FUSED}
    try:
        with torch.no_grad():
            want = mod(x, (cos, sin), None)[0]
            _fuse_qwen3_attention(mod, "NPU", None, None, host=True)
            got = mod(x, (cos, sin), None)[0]
            for n in ("q_proj", "k_proj", "v_proj"):
                mod.add_module(n, saved[n])
            for n in ("q_norm", "k_norm"):
                mod.add_module(n, torch.nn.Identity())
            unnormed = mod(x, (cos, sin), None)[0]
    except Exception as exc:  # noqa: BLE001 -- named, not swallowed
        return (f"running it once on a probe input raised {type(exc).__name__}: {exc}, "
                f"so what it computes could not be checked")
    finally:
        for n, child in saved.items():
            mod.add_module(n, child)
    scale = float(want.abs().max())
    tolerance = 2e-2 * max(scale, 1e-30)
    distinct = float((want - unnormed).abs().max())
    if not distinct > 5 * tolerance:
        return (f"the probe cannot tell the head norms from none (differ by {distinct:.3e}, "
                f"tolerance {tolerance:.3e}), so its behaviour could not be checked")
    error = float((got.to(want.dtype) - want).abs().max())
    if not error <= tolerance:
        return (f"its forward with q/k/v and q_norm/k_norm as one graph differs by "
                f"{error:.3e} on a probe (tolerance {tolerance:.3e}); it does not use "
                f"them the way Qwen3's attention does")
    return None


def _attention_decision(path, child, predicate):
    """`(fuse, reason)` for one module; `(False, None)` when not a candidate."""
    if not _qwen3_attention_candidate(child):
        return False, None
    if predicate is not None:
        excluded = [n for n in _QKV_FUSED if not predicate(f"{path}.{n}", getattr(child, n))]
        if excluded:
            return False, f"the predicate excludes {excluded}, and fusing would lower them anyway"
    reason = _qwen3_attention_refusal(child)
    return reason is None, reason


def _host_prenorm(x, weight, eps):
    """`with_input_rmsnorm`'s arithmetic on the host, rows rounded to f16 after."""
    torch = _torch()
    f = torch.float32
    var = x.pow(2).mean(-1, keepdim=True)
    normed = (x * torch.rsqrt(var + eps)).to(torch.float16).to(f)
    return (normed * weight.detach().to(f)).to(torch.float16).to(f)


class _NPUNormedMLP(_NPUGatedMLP):
    """A gated MLP with the layer's `post_attention_layernorm` inside its graph (#472)."""

    def __init__(self, mod, norm, device: str = "NPU", library: str | None = None,
                 core: "OpenVINO | None" = None):
        torch = _torch()
        super().__init__(mod, device=device, library=library, core=core)
        self.pre_norm_weight = torch.nn.Parameter(norm.weight.detach().to(torch.float16))
        self.pre_eps = float(_rmsnorm_eps(norm))
        self.host = False

    def _core_blob(self) -> bytes:
        return _NPUGatedMLP._weights_blob(self)

    def _weights_blob(self) -> bytes:
        return self._core_blob() + prenorm_tail(f16_bytes(self.pre_norm_weight), self.pre_eps)

    def _ir(self, batch):
        return with_input_rmsnorm(mlp_ir(self.hidden, self.intermediate, batch),
                                  self.hidden, self.pre_eps, len(self._core_blob()))

    def _host_reference(self, x):
        x = _host_prenorm(x.to(_torch().float32).reshape(-1, self.hidden),
                          self.pre_norm_weight, self.pre_eps)
        return _NPUGatedMLP._host_reference(self, x)

    def forward(self, x):
        if self.host:
            shape = tuple(x.shape)
            return self._host_reference(x).reshape(*shape).to(x.dtype)
        return _NPULinear.forward(self, x)


#: A pre-norm decoder layer's children (Qwen3, #472).
DECODER_LAYER_CHILDREN = ("input_layernorm", "self_attn", "post_attention_layernorm", "mlp")


def _decoder_layer_candidate(mod) -> bool:
    names = {n for n, _ in mod.named_children()}
    return set(DECODER_LAYER_CHILDREN) <= names


def _fold_qwen3_layer(layer, device, library, core, host=False):
    """Fuse the attention with `input_layernorm` and the MLP with
    `post_attention_layernorm`, in place; the norms become markers."""
    _, norm_cls = _qkv_part_class()
    leader = _fuse_qwen3_attention(layer.self_attn, device, library, core, host=host)
    leader.fold_input_norm(layer.input_layernorm)
    mlp = _NPUNormedMLP(layer.mlp, layer.post_attention_layernorm, device, library, core=core)
    mlp.host = host
    layer.add_module("mlp", mlp)
    layer.add_module("input_layernorm", norm_cls("input_layernorm"))
    layer.add_module("post_attention_layernorm", norm_cls("post_attention_layernorm"))
    return leader, mlp


def _decoder_layer_refusal(layer):
    """`None` if both norms of `layer` can run inside the graphs they feed;
    otherwise the reason. Structure, then a probe of the layer's own forward:
    folding is right only when each norm's output feeds exactly that graph, and
    a forward that reuses the normed rows (e.g. as the residual) differs."""
    torch = _torch()
    for name in ("input_layernorm", "post_attention_layernorm"):
        child = getattr(layer, name)
        if not _rmsnorm_candidate(child):
            return f"`{name}` is {type(child).__name__}, not an RMSNorm leaf"
        why = _rmsnorm_refusal(child)
        if why is not None:
            return f"`{name}`: {why}"
    attn, mlp = layer.self_attn, layer.mlp
    if not _qwen3_attention_candidate(attn):
        return "`self_attn` is not a Qwen3-shaped attention"
    why = _qwen3_attention_refusal(attn)
    if why is not None:
        return f"`self_attn`: {why}"
    if not _gated_mlp_candidate(mlp):
        return "`mlp` is not a gated MLP"
    why = _gated_mlp_refusal(mlp)
    if why is not None:
        return f"`mlp`: {why}"
    hidden = int(attn.q_proj.in_features)
    for name in ("input_layernorm", "post_attention_layernorm"):
        if int(getattr(layer, name).weight.numel()) != hidden:
            return f"`{name}` has {int(getattr(layer, name).weight.numel())} features, hidden is {hidden}"
    head_dim = int(attn.q_norm.weight.numel())
    dtype = attn.q_proj.weight.dtype
    rows = 3
    x = (torch.cos(torch.arange(rows * hidden, dtype=torch.float32) * 0.29 + 0.3) * 3.0
         ).reshape(1, rows, hidden).to(dtype)
    pe = (torch.ones(1, rows, head_dim, dtype=dtype), torch.zeros(1, rows, head_dim, dtype=dtype))
    saved = {n: getattr(layer, n) for n in DECODER_LAYER_CHILDREN}
    saved_attn = {n: getattr(attn, n) for n in _QKV_FUSED}
    try:
        with torch.no_grad():
            want = layer(x, position_embeddings=pe)
            want = want[0] if isinstance(want, tuple) else want
            _fold_qwen3_layer(layer, "NPU", None, None, host=True)
            got = layer(x, position_embeddings=pe)
            got = got[0] if isinstance(got, tuple) else got
    except Exception as exc:  # noqa: BLE001 -- named, not swallowed
        return (f"running it once on a probe input raised {type(exc).__name__}: {exc}, "
                f"so folding its norms could not be checked")
    finally:
        for n, child in saved_attn.items():
            attn.add_module(n, child)
        for n, child in saved.items():
            layer.add_module(n, child)
    scale = float(want.abs().max())
    tolerance = 2e-2 * max(scale, 1e-30)
    error = float((got.to(want.dtype) - want).abs().max())
    if not error <= tolerance:
        return (f"its forward with input_layernorm and post_attention_layernorm folded into "
                f"the graphs they feed differs by {error:.3e} on a probe (tolerance "
                f"{tolerance:.3e}): a norm's output is used elsewhere too")
    return None


def _layer_decision(path, child, predicate):
    """`(fuse, reason)` for a decoder layer; `(False, None)` when not a candidate."""
    if not _decoder_layer_candidate(child):
        return False, None
    if predicate is not None:
        names = ["input_layernorm", "post_attention_layernorm"]
        excluded = [n for n in names if not predicate(f"{path}.{n}", getattr(child, n))]
        if excluded:
            return False, f"the predicate excludes {excluded}, and folding would lower them anyway"
    reason = _decoder_layer_refusal(child)
    return reason is None, reason


def _layer_numel(layer):
    attn = layer.self_attn
    return (sum(getattr(attn, n).weight.numel() for n in _QKV_FUSED)
            + sum(getattr(layer.mlp, n).weight.numel() for n in GATED_MLP_CHILDREN)
            + layer.input_layernorm.weight.numel() + layer.post_attention_layernorm.weight.numel())


def _rmsnorm_candidate(mod) -> bool:
    """Whether `mod` is shaped like an RMSNorm leaf (e.g. `LlamaRMSNorm`,
    `Qwen2RMSNorm`, `Qwen3RMSNorm`, `MistralRMSNorm`, `torch.nn.RMSNorm`).

    Must be a leaf (no children) whose class name ends with `"RMSNorm"` and
    that holds a 1-D `weight` parameter. `LayerNorm` is not an RMSNorm and is
    never treated as a candidate.
    """
    if list(mod.named_children()):
        return False
    if not type(mod).__name__.endswith("RMSNorm"):
        return False
    w = getattr(mod, "weight", None)
    return w is not None and hasattr(w, "dim") and w.dim() == 1


def _rmsnorm_eps(mod) -> "float | None":
    for attr in ("variance_epsilon", "eps"):
        val = getattr(mod, attr, None)
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _rmsnorm_refusal(mod) -> "str | None":
    """`None` if `mod` computes `x * rsqrt(mean(x^2, -1) + eps) * weight`;
    otherwise the reason, naming what is missing.
    """
    torch = _torch()
    if list(mod.named_children()):
        return "it has child modules and is not a leaf RMSNorm"
    w = getattr(mod, "weight", None)
    if w is None or not hasattr(w, "dim") or w.dim() != 1:
        return "it has no 1-D `weight` parameter"
    if getattr(mod, "bias", None) is not None:
        return "it has a `bias`, and `rmsnorm_ir` emits none"
    if not w.dtype.is_floating_point:
        return f"`weight` has dtype {w.dtype}, not floating-point"
    eps = _rmsnorm_eps(mod)
    if eps is None or eps < 0:
        return "it has no non-negative `variance_epsilon` or `eps` float attribute"
    hidden = int(w.shape[0])
    try:
        rmsnorm_ir(hidden, 1, eps)
    except IntelNPUUnsupported as exc:
        return str(exc).split("torchnative intelnpu: ", 1)[-1]

    dtype = w.dtype
    probe = (torch.sin(torch.arange(2 * hidden, dtype=torch.float32) * 0.41 + 0.3)
             * 1.5 + 0.5).reshape(2, hidden).to(dtype)
    try:
        with torch.no_grad():
            got = mod(probe)
            pf = probe.to(torch.float32)
            var = pf.pow(2).mean(-1, keepdim=True)
            normed = (pf * torch.rsqrt(var + eps)).to(dtype)
            reference = normed * w
            centered = pf - pf.mean(-1, keepdim=True)
            layernorm_like = (
                (centered * torch.rsqrt(centered.pow(2).mean(-1, keepdim=True) + eps)).to(dtype) * w
            )
    except Exception as exc:  # noqa: BLE001
        return (f"running it once on a probe input raised "
                f"{type(exc).__name__}: {exc}, so what it computes could not be checked")
    if not hasattr(got, "shape") or tuple(got.shape) != tuple(reference.shape):
        return (f"its forward returned {type(got).__name__} "
                f"{tuple(getattr(got, 'shape', ()))}, not shape {tuple(reference.shape)}")
    scale = float(reference.abs().max())
    try:
        feps = float(torch.finfo(dtype).eps)
    except Exception:  # noqa: BLE001
        feps = 2.0 ** -10
    tolerance = 64 * feps * max(scale, 1e-30)
    distinct = float((reference - layernorm_like).abs().max())
    if not distinct > 10 * tolerance:
        return (f"the probe cannot tell RMSNorm from mean-subtracting LayerNorm on "
                f"these weights (diff {distinct:.3e}, tolerance {tolerance:.3e})")
    error = float((got.to(reference.dtype) - reference).abs().max())
    if not error <= tolerance:
        return (f"it does not compute x * rsqrt(mean(x^2) + eps) * weight -- its "
                f"forward differs from that by {error:.3e} on a probe "
                f"(tolerance {tolerance:.3e})")
    return None


class _NPURMSNorm(_NPULinear):
    """An RMSNorm leaf (`x * rsqrt(mean(x^2) + eps) * weight`) lowered to OpenVINO IR."""

    def __init__(self, mod, device: str = "NPU", library: str | None = None,
                 core: "OpenVINO | None" = None):
        torch = _torch()
        torch.nn.Module.__init__(self)
        reason = _rmsnorm_refusal(mod)
        if reason is not None:
            raise IntelNPUUnsupported(
                f"torchnative intelnpu: {type(mod).__name__} is not lowered as "
                f"an RMSNorm: {reason}."
            )
        self.hidden = int(mod.weight.shape[0])
        self.eps = float(_rmsnorm_eps(mod))
        self.weight = torch.nn.Parameter(mod.weight.detach().to(torch.float16))
        self.in_features = self.out_features = self.hidden
        self.bias = None
        self.device_name = device
        self.library = library
        self._compiled = {}
        self._ov = core
        self.execution_devices = None
        self._init_shape_state()

    @classmethod
    def from_torch(cls, mod, device: str = "NPU", library: str | None = None,
                   core: "OpenVINO | None" = None):
        return cls(mod, device=device, library=library, core=core)

    def _weights_blob(self) -> bytes:
        return f16_bytes(self.weight) + struct.pack("<qff", -1, float(self.eps), -0.5)

    def _ir(self, batch):
        return rmsnorm_ir(self.hidden, batch, self.eps)

    def _host_reference(self, x):
        torch = _torch()
        x = x.to(torch.float32)
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight.detach().to(torch.float32)

    def extra_repr(self) -> str:
        return (
            f"hidden={self.hidden}, eps={self.eps}, device={self.device_name!r}, "
            f"execution_devices={self.execution_devices}, shapes={self.shape_mode!r}"
        )


def _embedding_refusal(mod) -> "str | None":
    """`None` if `mod` is a standard `torch.nn.Embedding` that `embedding_ir` can lower."""
    torch = _torch()
    if not isinstance(mod, torch.nn.Embedding):
        return f"it is {type(mod).__name__}, not torch.nn.Embedding"
    if getattr(mod, "max_norm", None) is not None:
        return f"max_norm={mod.max_norm} is set, and embedding_ir does not renormalise rows"
    if getattr(mod, "sparse", False):
        return "sparse=True is not supported by embedding_ir"
    w = getattr(mod, "weight", None)
    if w is None or w.dim() != 2 or not w.dtype.is_floating_point:
        return "weight is not a 2-D floating-point tensor"
    try:
        embedding_ir(int(mod.num_embeddings), int(mod.embedding_dim), 1)
    except IntelNPUUnsupported as exc:
        return str(exc).split("torchnative intelnpu: ", 1)[-1]
    return None


class _NPUEmbedding(_NPULinear):
    """A `torch.nn.Embedding` replacement lowered to OpenVINO `Gather` (`embedding_ir`)."""

    def __init__(self, mod, device: str = "NPU", library: str | None = None,
                 core: "OpenVINO | None" = None):
        torch = _torch()
        torch.nn.Module.__init__(self)
        reason = _embedding_refusal(mod)
        if reason is not None:
            raise IntelNPUUnsupported(
                f"torchnative intelnpu: {type(mod).__name__} is not lowered as "
                f"an Embedding: {reason}."
            )
        self.num_embeddings = int(mod.num_embeddings)
        self.embedding_dim = int(mod.embedding_dim)
        self.padding_idx = getattr(mod, "padding_idx", None)
        self.out_dtype = mod.weight.dtype
        self.weight = torch.nn.Parameter(mod.weight.detach().to(torch.float16))
        self.in_features = 1
        self.out_features = self.embedding_dim
        self.bias = None
        self.device_name = device
        self.library = library
        self._compiled = {}
        self._ov = core
        self.execution_devices = None
        self._init_shape_state()

    @classmethod
    def from_torch(cls, mod, device: str = "NPU", library: str | None = None,
                   core: "OpenVINO | None" = None):
        return cls(mod, device=device, library=library, core=core)

    def _weights_blob(self) -> bytes:
        return f16_bytes(self.weight) + struct.pack("<q", 0)

    def _ir(self, batch):
        return embedding_ir(self.num_embeddings, self.embedding_dim, batch)

    def _probe_input(self, rows):
        return _torch().arange(rows, dtype=_torch().int64) % self.num_embeddings

    def _probe_bytes(self, ids):
        rows = int(ids.shape[0])
        return struct.pack(f"<{rows}q", *[int(v) for v in ids.tolist()]), (rows,)

    def _host_reference(self, ids):
        return self.weight.detach().to(_torch().float32).index_select(0, ids)

    def forward(self, x):
        torch = _torch()
        shape = tuple(int(d) for d in x.shape)
        rows = 1
        for dim in shape:
            rows *= dim
        compiled = self._compile_for(rows)
        ids = [int(v) for v in x.detach().reshape(-1).tolist()]
        raw = struct.pack(f"<{rows}q", *ids)
        if self.shape_mode == "dynamic" and rows <= MAX_DYNAMIC_ROWS:
            blob = self._ov.infer(compiled, raw, (rows,))
        elif self.shape_mode == "static-block":
            blob = _run_row_blocks(self._ov, compiled, raw, rows, 8)
        elif self.shape_mode == "static-per-length" or rows == 1:
            blob = self._ov.infer(compiled, raw)
        else:
            blob = b"".join(
                self._ov.infer(compiled, raw[i * 8 : (i + 1) * 8])
                for i in range(rows)
            )
        result = f16_tensor(blob, (rows, self.embedding_dim))
        return result.to(self.out_dtype).reshape(*shape, self.embedding_dim)

    def extra_repr(self) -> str:
        return (
            f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
            f"device={self.device_name!r}, execution_devices={self.execution_devices}, "
            f"shapes={self.shape_mode!r}"
        )


def _fusion_decision(path, child, predicate):
    """`(fuse, reason)` for one module in the walk. `reason` is None when fusing.

    Shared by `plan_lowering` and `_compile_model` so the plan and the
    lowering cannot disagree. Returns `(False, None)` for a module that is not
    a candidate at all -- nothing to report.
    """
    if not _gated_mlp_candidate(child):
        return False, None
    if predicate is not None:
        excluded = [n for n in GATED_MLP_CHILDREN
                    if not predicate(f"{path}.{n}", getattr(child, n))]
        if excluded:
            return False, (f"the predicate excludes {excluded}, and fusing would "
                           f"lower them anyway")
    reason = _gated_mlp_refusal(child)
    return reason is None, reason


def plan_lowering(model, predicate=None):
    """What `_compile_model` would lower and what it would leave, without OpenVINO.

    The lowering itself needs an OpenVINO runtime and, for a real claim, an
    Intel NPU. **The selection does not**, and the selection is where the
    granularity defect lived: a Qwen3-4B was refused whole because one leaf was
    oversized. This answers "what would happen" on any machine, which is what
    makes that defect testable on a host with neither.

    It is **not** evidence that anything ran on an NPU, and nothing here should
    be read as saying so --- `probe()` and `assert_execution_device()` are the
    functions that answer that question. This answers a different one: which
    leaves are eligible, which are not, and how much of the model that is.

    **The eligibility check is not a second copy.** It calls `linear_ir`, the
    same pure function `_NPULinear.__init__` calls to decide, so the plan and
    the real lowering cannot drift apart --- a test asserts they agree.

    `predicate(name, module) -> bool` narrows the selection, matching
    `torchnative.quant.quantize_` and `_compile_model`.

    Returns a dict with `eligible`, `skipped` (`(name, reason)`),
    `left_on_cpu`, `fully_offloaded`, `parameters_moved`, `parameters_total`
    and `fraction_moved`.
    """
    torch = _torch()
    eligible, skipped, left = [], [], {}
    fused, unfused = [], []
    fused_attention, unfused_attention = [], []
    fused_layers, unfused_layers = [], []
    moved = 0

    def walk(parent, prefix, skip=()):
        nonlocal moved
        for name, child in list(parent.named_children()):
            if name in skip:
                continue
            path = f"{prefix}{name}"
            lfuse, lwhy = _layer_decision(path, child, predicate)
            if lfuse:
                eligible.append(f"{path}.self_attn.q_proj")
                eligible.append(f"{path}.mlp")
                fused_layers.append(path)
                fused_attention.append(f"{path}.self_attn")
                fused.append(f"{path}.mlp")
                moved += _layer_numel(child)
                walk(child.self_attn, f"{path}.self_attn.", skip=_QKV_FUSED)
                continue
            if lwhy is not None:
                unfused_layers.append((path, lwhy))
            afuse, awhy = _attention_decision(path, child, predicate)
            if afuse:
                eligible.append(f"{path}.q_proj")
                fused_attention.append(path)
                moved += sum(getattr(child, n).weight.numel() for n in _QKV_FUSED)
                walk(child, f"{path}.", skip=_QKV_FUSED)
                continue
            if awhy is not None:
                unfused_attention.append((path, awhy))
            fuse, why = _fusion_decision(path, child, predicate)
            if fuse:
                eligible.append(path)
                fused.append(path)
                moved += sum(getattr(child, n).weight.numel() for n in GATED_MLP_CHILDREN)
                continue
            if why is not None:
                unfused.append((path, why))
            if isinstance(child, torch.nn.Linear):
                if predicate is not None and not predicate(path, child):
                    skipped.append((path, "excluded by predicate"))
                    continue
                try:
                    linear_ir(
                        int(child.in_features), int(child.out_features), 1,
                        getattr(child, "bias", None) is not None,
                    )
                except IntelNPUUnsupported as exc:
                    skipped.append((
                        path,
                        f"Linear(out_features={child.out_features}, "
                        f"in_features={child.in_features}) stays on the CPU: "
                        f"{str(exc).split(chr(10))[0]}",
                    ))
                    continue
                eligible.append(path)
                moved += child.weight.numel() + (
                    child.bias.numel() if getattr(child, "bias", None) is not None else 0
                )
                continue
            if isinstance(child, torch.nn.Embedding):
                if predicate is not None and not predicate(path, child):
                    skipped.append((path, "excluded by predicate"))
                    continue
                reason = _embedding_refusal(child)
                if reason is not None:
                    skipped.append((
                        path,
                        f"Embedding(num_embeddings={child.num_embeddings}, "
                        f"embedding_dim={child.embedding_dim}) stays on the CPU: {reason}",
                    ))
                    continue
                eligible.append(path)
                moved += child.weight.numel()
                continue
            if _rmsnorm_candidate(child):
                if predicate is not None and not predicate(path, child):
                    skipped.append((path, "excluded by predicate"))
                    continue
                reason = _rmsnorm_refusal(child)
                if reason is not None:
                    skipped.append((
                        path,
                        f"{type(child).__name__} stays on the CPU: {reason}",
                    ))
                    continue
                eligible.append(path)
                moved += child.weight.numel()
                continue
            grandchildren = list(child.named_children())
            if not grandchildren:
                left[type(child).__name__] = left.get(type(child).__name__, 0) + 1
            else:
                walk(child, f"{path}.")

    walk(model, "")
    total = sum(p.numel() for p in model.parameters())
    moved = min(moved, total) if total else 0
    return {
        "eligible": eligible,
        "fused": fused,
        "unfused": unfused,
        "fused_attention": fused_attention,
        "unfused_attention": unfused_attention,
        # Decoder layers whose two norms run inside the graphs they feed (#472).
        "fused_layers": fused_layers,
        "unfused_layers": unfused_layers,
        "skipped": skipped,
        "left_on_cpu": dict(sorted(left.items())),
        "fully_offloaded": not left and not skipped,
        "parameters_moved": moved,
        "parameters_total": total,
        "fraction_moved": moved / total if total else 0.0,
    }


def _compile_model(model, device: str = "NPU", library: str | None = None,
                   predicate=None, eager: bool = True, progress=None):
    """Swap every `torch.nn.Linear` in `model` for an `_NPULinear`. In place.

    `predicate(name, module) -> bool` narrows which leaves are lowered; the
    default takes all of them. **This is deliberately the same signature as
    `torchnative.quant.quantize_`**, and for the same reason that function
    gives: `lm_head` is both the largest single weight in a small model and the
    layer whose error lands directly on the logits with nothing after it to
    attenuate. Both facts are real and pull opposite ways, so the choice is the
    caller's. One idea, one spelling -- a second one here would be a second
    thing to learn for no gain.

    This is `intel_npu_acceleration_library.compile` minus everything that is not
    the mechanism: no `torch.compile`, no dynamo, no tracing, no fx, no
    neural-compressor. Just `named_children()` + `add_module()`, which is all
    `compiler.py:103-141` ever did.

    Returns `(model, report)`. **The report is not decoration.** It names every
    leaf module type left behind, because "the model is on the NPU" is false for
    any model with a `LayerNorm` in it, and the archived library does not say so:
    `lower_linear` returns `None` for anything it does not recognise
    (`compiler.py:173`) and the caller gets a model it believes is offloaded.
    docs/graph/NPU2.md is a whole document about a partial offload that went unnoticed
    because the answers were right.

    **An oversized leaf is left behind and named, not fatal.** A `Linear` whose
    dimensions exceed `MAX_DIM` used to raise out of the walk and take the whole
    model with it, which made every real LLM unreachable: `lm_head` in
    Qwen3-4B-Instruct-2507 is 151936 x 2560 and 151936 > MAX_DIM (131072), so a
    36-layer model was refused for one layer. Every model with a large
    vocabulary has that layer and it is usually the single largest weight.

    The archived Intel library draws the same limit (`nn/linear.py:66`) and
    responds by **silently returning the torch layer unchanged**, which leaves
    an unannounced CPU layer inside a model the caller believes is on the NPU.
    That is precisely docs/graph/NPU2.md's failure. So this takes the same
    outcome and the opposite epistemics: the layer stays on the CPU and the
    report says so **by name, with its shape and the limit it exceeded**, and
    `fully_offloaded` goes False.

    That last part is the load-bearing one. A caller who ignores the report
    must not be able to conclude the model is fully offloaded, so `report`
    carries `fraction_moved` -- a **value**, parameters lowered over parameters
    total -- rather than only prose. For Qwen3-4B, dropping `lm_head` alone is
    about 10% of the parameters, and a number says that where a list of names
    does not.

    **One `ov::Core` for the whole model.** `_NPULinear._compile_for` used to
    build its own on first forward, so a 252-leaf Qwen3-4B constructed 252 of
    them -- 252 dlopens of OpenVINO's plugin set, 252 device enumerations, 252
    cache-directory resolutions, and 252 model caches that could not share
    OpenVINO's per-hash write guard with each other. `open_core` is built once
    here and handed to every leaf.

    **`eager=True` compiles the batch=1 decode shape for every leaf before
    returning**, and `progress(done, total, name)` reports it. That is not a
    speed-up -- the same compiles happen either way -- it is a change of
    *placement*: `generate()` uses the prompt-length shape once and then batch=1
    per token, so lazily those 252 compiles land inside the second generated
    token and look like a hang. A leaf that will not compile eagerly is reported
    in `eager_failed` by name and keeps its lazy path; only the first leaf's
    failure is fatal, because that one is the assertion that the device exists.

    **These compiles are serial and stay serial.** docs/devices/NPUPAR.md is the
    record of why: two of the four things that would have to hold before running
    them concurrently are UNVERIFIED, and one of the two fails as a corrupted
    cache entry rather than as slowness.

    Raises:
        IntelNPUUnsupported: if `device` is not NPU or CPU, or if no
            `torch.nn.Linear` was lowered at all -- returning an untouched model
            and calling it compiled is the silent fallback wearing a bow tie.
        IntelNPUUnavailable: if OpenVINO does not list `device`, or if the first
            lowered leaf will not compile.
    """
    torch = _torch()
    if device not in ("NPU", "CPU"):
        raise IntelNPUUnsupported(
            f"torchnative intelnpu: device {device!r} is not supported. This module "
            f"targets 'NPU'; 'CPU' exists only as the negative control that proves "
            f"the EXECUTION_DEVICES reading moves when the request moves. OpenVINO's "
            f"'AUTO', 'HETERO' and 'MULTI' are deliberately excluded -- each of them "
            f"may place part of the graph elsewhere, which is precisely the outcome "
            f"verdict_execution_devices() refuses."
        )
    swapped, left, skipped = [], {}, []
    fused, unfused = [], []
    fused_attention, unfused_attention = [], []
    fused_layers, unfused_layers = [], []
    moved_parameters = 0
    # None during the walk, deliberately. The walk needs no OpenVINO -- it is
    # `named_children()` plus the pure `linear_ir` eligibility check -- and
    # building the core first would move the "OpenVINO is not installed here"
    # failure ahead of the "nothing was lowered" refusal below, reordering two
    # errors that say different things. The core is built once, after the walk,
    # and handed to every leaf then.
    core = None
    # Embedding and RMSNorm leaves keep their original module here: they are the
    # lowerings no Intel NPU has compiled yet (Gather over i64 ids, f32
    # Power/ReduceMean), so a leaf the device refuses at its eager compile goes
    # back to the CPU instead of failing every later forward().
    reverts = {}

    def walk(parent, prefix):
        nonlocal moved_parameters
        for name, child in list(parent.named_children()):
            path = f"{prefix}{name}"
            if isinstance(child, _NPULinear) or _is_fused_attention_part(child):
                continue
            lfuse, lwhy = _layer_decision(path, child, predicate)
            if lfuse:
                numel = _layer_numel(child)
                _fold_qwen3_layer(child, device, library, core)
                swapped.append(f"{path}.self_attn.q_proj")
                swapped.append(f"{path}.mlp")
                fused_layers.append(path)
                fused_attention.append(f"{path}.self_attn")
                fused.append(f"{path}.mlp")
                moved_parameters += numel
                walk(child.self_attn, f"{path}.self_attn.")
                continue
            if lwhy is not None:
                unfused_layers.append((path, lwhy))
            afuse, awhy = _attention_decision(path, child, predicate)
            if afuse:
                numel = sum(getattr(child, n).weight.numel() for n in _QKV_FUSED)
                _fuse_qwen3_attention(child, device, library, core)
                swapped.append(f"{path}.q_proj")
                fused_attention.append(path)
                moved_parameters += numel
                walk(child, f"{path}.")
                continue
            if awhy is not None:
                unfused_attention.append((path, awhy))
            # A gated MLP is tested BEFORE recursing into it, so it is lowered
            # as one graph rather than as its three projections. Order is the
            # mechanism: recursing first would silently produce the slower
            # lowering, with a report that looked better (more swapped) for it.
            # A candidate that is refused is named in `unfused` with the
            # reason, and the walk then descends into it as before, so its
            # Linears are still lowered as leaves.
            fuse, why = _fusion_decision(path, child, predicate)
            if fuse:
                numel = sum(getattr(child, n).weight.numel() for n in GATED_MLP_CHILDREN)
                parent.add_module(
                    name, _NPUGatedMLP.from_torch(child, device, library, core=core)
                )
                swapped.append(path)
                fused.append(path)
                moved_parameters += numel
                continue
            if why is not None:
                unfused.append((path, why))
            if isinstance(child, torch.nn.Linear):
                if predicate is not None and not predicate(path, child):
                    skipped.append((path, "excluded by predicate"))
                    continue
                # Counted before the swap: after `add_module` the original
                # tensors are no longer reachable through `parent`.
                numel = child.weight.numel() + (
                    child.bias.numel() if child.bias is not None else 0
                )
                try:
                    lowered = _NPULinear.from_torch(child, device, library, core=core)
                except IntelNPUUnsupported as exc:
                    # Left behind and NAMED. Not fatal: one oversized leaf must
                    # not make the whole model unreachable. See this function's
                    # docstring for why, and what the archived library does
                    # instead.
                    skipped.append((
                        path,
                        f"{type(child).__name__}"
                        f"(out_features={child.out_features}, "
                        f"in_features={child.in_features}) stays on the CPU: "
                        f"{str(exc).split(chr(10))[0]}",
                    ))
                    continue
                parent.add_module(name, lowered)
                swapped.append(path)
                moved_parameters += numel
                continue
            if isinstance(child, torch.nn.Embedding):
                if predicate is not None and not predicate(path, child):
                    skipped.append((path, "excluded by predicate"))
                    continue
                numel = child.weight.numel()
                try:
                    lowered = _NPUEmbedding.from_torch(child, device, library, core=core)
                except IntelNPUUnsupported as exc:
                    skipped.append((
                        path,
                        f"Embedding(num_embeddings={child.num_embeddings}, "
                        f"embedding_dim={child.embedding_dim}) stays on the CPU: "
                        f"{str(exc).split(chr(10))[0]}",
                    ))
                    continue
                parent.add_module(name, lowered)
                swapped.append(path)
                moved_parameters += numel
                reverts[path] = (parent, name, child, numel)
                continue
            if _rmsnorm_candidate(child):
                if predicate is not None and not predicate(path, child):
                    skipped.append((path, "excluded by predicate"))
                    continue
                numel = child.weight.numel()
                try:
                    lowered = _NPURMSNorm.from_torch(child, device, library, core=core)
                except IntelNPUUnsupported as exc:
                    skipped.append((
                        path,
                        f"{type(child).__name__} stays on the CPU: "
                        f"{str(exc).split(chr(10))[0]}",
                    ))
                    continue
                parent.add_module(name, lowered)
                swapped.append(path)
                moved_parameters += numel
                reverts[path] = (parent, name, child, numel)
                continue
            grandchildren = list(child.named_children())
            if not grandchildren:
                left[type(child).__name__] = left.get(type(child).__name__, 0) + 1
            else:
                walk(child, f"{path}.")

    walk(model, "")
    if not swapped:
        raise IntelNPUUnsupported(
            f"torchnative intelnpu: nothing was lowered, so nothing runs on "
            f"{device}. Leaf module types found: {sorted(left) or ['<none>']}. "
            f"{len(skipped)} Linear(s) were skipped: {skipped[:4]}. If that list "
            f"is non-empty the model does have Linears and your predicate "
            f"excluded all of them, or every one exceeded MAX_DIM={MAX_DIM}. "
            f"Returning the model unchanged with a "
            f"success message would be the silent CPU fallback this module exists to "
            f"prevent -- see docs/devices/INTELNPU.md section 3.1. Linear is the only leaf "
            f"lowered at this stage; intel_npu_acceleration_library's own lowering "
            f"starts at the same place (compiler.py:144-160)."
        )

    # ONE ov::Core for the whole model, built here and shared by every leaf.
    # Not 252 of them, which is what one-per-leaf meant for a Qwen3-4B; see
    # `open_core` for what each of those 252 was actually doing. The
    # device-presence assertion runs once, on this core, rather than once per
    # leaf.
    #
    # LIFETIME. Nothing else holds this name after the function returns, and
    # that is fine: every leaf holds a strong reference in `_ov`, and every
    # compiled model holds one through `_torchnative_core`, so the core is
    # reachable exactly as long as anything made from it is. `close()` is never
    # called here -- a shared core has no single owner who could know when.
    core = open_core(library, device)

    def _leaf(path):
        node = model
        for part in path.split("."):
            node = getattr(node, part) if not part.isdigit() else node[int(part)]
        return node

    leaves = [_leaf(path) for path in swapped]
    for leaf in leaves:
        leaf._ov = core

    # Compile the first swapped layer here, eagerly, rather than at first
    # forward. It is what makes `device="NPU"` on a machine with no NPU a
    # failure of *this call* instead of a model that looks offloaded and only
    # discloses otherwise several layers into a generate() loop -- by which
    # point the answers are correct and nothing draws attention. The
    # EXECUTION_DEVICES assertion happens inside `_compile_for`, so the report
    # below carries OpenVINO's own answer rather than our intention.
    #
    # **This one is not caught by name**, unlike every compile after it. It is
    # different in kind: it is the assertion that the device is real. Absorbing
    # it into a report would turn "there is no NPU on this machine" into 252
    # named warnings attached to a model the caller believes is offloaded --
    # the silent CPU fallback wearing a report.
    # Never an Embedding or an RMSNorm when a Linear or MLP exists: if the
    # device refuses one of those it must be able to go back to the CPU (below),
    # which a failure on this uncaught call would not allow.
    first_path = next((p for p in swapped if p not in reverts), swapped[0])
    first = leaves[swapped.index(first_path)]
    first._compile_for(1)

    # The rest of the decode-shape compiles, up front.
    #
    # The complaint this answers is not that compilation is slow in total; it is
    # that it happens *inside* `generate()`. `generate()` uses two shapes -- the
    # prompt length once, then batch=1 per token with a KV cache -- so with lazy
    # compilation the batch=1 IR for all 252 leaves is compiled during the
    # SECOND generated token, one leaf at a time, and the model appears to hang
    # after producing one word. Compiling batch=1 here moves that cost to the
    # moment the caller asked for it, which is also the only moment at which it
    # can be reported: `progress(done, total, name)`.
    #
    # batch=1 only. The prompt-length shape is not knowable until there is a
    # prompt, and guessing one would compile an IR nothing uses.
    #
    # With a dynamic row axis (docs/devices/NPUFUSE.md section 3) this same
    # call compiles the `-1` IR instead, which serves the prompt length too --
    # so where the device accepts it, these are the ONLY compiles, and
    # `generate()` compiles nothing. `_compile_for` decides; nothing here does.
    #
    # `eager=False` keeps the old lazy behaviour, for a caller who wants to
    # lower and inspect a model without paying minutes of compile.
    #
    # Serially. Whether these could run concurrently is a separate question with
    # four parts, and docs/devices/NPUPAR.md answers two of them UNVERIFIED --
    # so no thread pool ships. `test_ovpar.py` holds that as a standing check.
    eager_failed = []
    eager_compiled = 1
    reverted = set()
    if eager:
        total = len(leaves)
        if progress is not None:
            progress(1, total, first_path)
        rest = [(p, l) for p, l in zip(swapped, leaves) if p != first_path]
        for index, (path, leaf) in enumerate(rest, start=2):
            try:
                leaf._compile_for(1)
                eager_compiled += 1
            except Exception as exc:  # noqa: BLE001
                # Named, not raised and not swallowed. Raising would mean one
                # leaf OpenVINO happens to refuse makes a model that would
                # otherwise run unreachable -- eager compilation turning a
                # working lazy path into a hard failure, which is the one thing
                # it must not do. Swallowing would mean the caller is told the
                # model is fully offloaded when it is not. The leaf keeps its
                # lazy path, so it still compiles at first forward if the
                # refusal was transient.
                if path in reverts:
                    parent, name, original, numel = reverts[path]
                    parent.add_module(name, original)
                    moved_parameters -= numel
                    reverted.add(path)
                    first_line = str(exc).splitlines()[0] if str(exc) else ""
                    skipped.append((
                        path,
                        f"{type(original).__name__} stays on the CPU: the device "
                        f"refused it at compile ({type(exc).__name__}: {first_line})",
                    ))
                else:
                    eager_failed.append((path, f"{type(exc).__name__}: {exc}"))
            if progress is not None:
                progress(index, total, path)

    if reverted:
        pairs = [(p, l) for p, l in zip(swapped, leaves) if p not in reverted]
        swapped = [p for p, _ in pairs]
        leaves = [l for _, l in pairs]
    total_parameters = sum(p.numel() for p in model.parameters())
    shape_modes = {}
    for leaf in leaves:
        if leaf.shape_mode is not None:
            shape_modes[leaf.shape_mode] = shape_modes.get(leaf.shape_mode, 0) + 1
    return model, {
        "device": device,
        "swapped": swapped,
        # Gated-MLP subtrees lowered as one graph each (`_NPUGatedMLP`). Every
        # entry is also in `swapped`.
        "fused": fused,
        # Qwen3-shaped attentions whose q/k/v and q_norm/k_norm run as one graph
        # (`_NPUQKVNorm` at `<path>.q_proj`, #470), and `(path, reason)` for
        # those refused by name; a refused one's leaves are still lowered.
        "fused_attention": fused_attention,
        "unfused_attention": unfused_attention,
        # Decoder layers whose two norms run inside the graphs they feed (#472).
        "fused_layers": fused_layers,
        "unfused_layers": unfused_layers,
        # `(path, reason)` for modules shaped like a gated MLP that were NOT
        # fused, with what is missing. Their Linears were still offered to the
        # leaf path, so they may well be in `swapped`; this says why they are
        # three compiled models instead of one.
        "unfused": unfused,
        # How many lowered modules compiled a dynamic row axis and how many fell
        # back to a model per row count, as of the eager compiles. A lazy
        # (eager=False) module that has not compiled yet is not counted.
        "shape_modes": dict(sorted(shape_modes.items())),
        # `(path, reason)` for every module whose dynamic compile the DEVICE
        # refused -- OpenVINO's own refusal text, verbatim. Non-empty means
        # generate() WILL recompile per prompt length on this device, and
        # `to()` warns. (A runtime object that never offered a dynamic axis is
        # counted in `shape_modes` and carries its reason on the module, but
        # is not a device refusal and is not listed here.)
        "shape_fallbacks": [
            (p, leaf.shape_fallback_reason)
            for p, leaf in zip(swapped, leaves)
            if leaf.shape_fallback_refused
        ],
        "left_on_cpu": dict(sorted(left.items())),
        # `(name, reason)`, the same shape `torchnative.quant.quantize_`'s
        # report uses. Predicate exclusions and oversized leaves both land
        # here, and each reason distinguishes which it was.
        "skipped": skipped,
        # False if ANYTHING stayed behind -- a non-Linear leaf, a predicate
        # exclusion, an oversized Linear, or a leaf whose eager compile failed.
        # A caller who reads only this flag must not be told a partially
        # offloaded model is complete.
        "fully_offloaded": not left and not skipped and not eager_failed,
        # "How much actually moved", as a value rather than prose, so that a
        # caller who skims the report still cannot mistake a 90% offload for a
        # whole one.
        "parameters_moved": moved_parameters,
        "parameters_total": total_parameters,
        "fraction_moved": (
            moved_parameters / total_parameters if total_parameters else 0.0
        ),
        "execution_devices": list(first.execution_devices),
        # How many leaves have their batch=1 decode shape already compiled when
        # this returns. 1 with `eager=False` -- the device assertion -- and
        # `len(swapped) - len(eager_failed)` with it on.
        "eager_compiled": eager_compiled,
        # `(name, reason)`, the same shape as `skipped`, and for the same
        # reason: a leaf that did not compile has to be nameable. These are NOT
        # `skipped` entries -- they were lowered, they are on the NPU path, and
        # they will try again at first forward. An oversized leaf never reaches
        # here; it was refused at `from_torch` and is in `skipped` with its
        # shape and MAX_DIM (docs/graph/NPU2.md).
        "eager_failed": eager_failed,
    }


# --------------------------------------------------------------------------
# What this file can answer for. Each of these has a test.
# --------------------------------------------------------------------------


#: The module types the (now private) `_compile_model` lowers, and nothing else.
#: One entry. Kept public because it answers a question about this file's reach
#: rather than offering a way to run anything --- the same reason `supported_ops`
#: is kept.
#:
#: Deliberately not the same question as "what does OpenVINO's NPU plugin
#: accept" -- `coreml.py` calls that distinction out by name, and conflating the
#: two would report coverage this module does not have. OpenVINO's opset is
#: enormous; the archived library's own reflected op table is 61 entries
#: (`backend/ops.py`, `get_supported_ops()`); what *this* file can emit is
#: `MatMul` and `Add` arranged as one Linear, and `MatMul`, `Swish` and
#: `Multiply` arranged as one gated MLP.
SUPPORTED_MODULES = frozenset({
    "torch.nn.Linear",
    "torch.nn.Embedding",
    # A subtree, matched by `_gated_mlp_refusal` (children by name, then the
    # function by behaviour) rather than by class, so it is spelled as the
    # pattern: transformers' LlamaMLP, Qwen2MLP, Qwen3MLP, MistralMLP, ...
    "gated MLP: down_proj(silu(gate_proj(x)) * up_proj(x))",
    "RMSNorm: x * rsqrt(mean(x^2) + eps) * weight",
})


def supported_ops() -> frozenset:
    """OpenVINO ops this module can emit: `MatMul` and `Add` as one Linear
    (`linear_ir`), `MatMul`, `Swish` and `Multiply` as one gated MLP
    (`mlp_ir`, docs/devices/NPUFUSE.md), `Convert`, `Multiply`, `ReduceMean`,
    `Add` and `Power` as one RMSNorm (`rmsnorm_ir`), and `Gather` as one
    Embedding (`embedding_ir`).

    There is no captured-graph lowering table here, and the withdrawn
    `compile_module` said so by name. This module reaches the device by *module
    replacement*, the mechanism docs/devices/INTELNPU.md section 1.2 found
    underneath `NPUModelForCausalLM`, not by serialising a `decompose` ->
    `refold` trace. Both doors are now shut to callers --- one because it was
    never written, the other because it was withdrawn --- and this function
    still answers honestly for what the emitters in this file can produce.
    """
    return frozenset({
        "MatMul", "Add", "Swish", "Multiply", "Convert", "ReduceMean", "Power", "Gather",
    })


# --------------------------------------------------------------------------
# Withdrawn user-facing entry points.
#
# Everything above this line is kept: the device-reading and verdict logic, the
# IR emitters, the C bindings, `probe`, and every refusal. That machinery is how
# this project tells "it ran on the NPU" from "the answer happened to be right",
# and it is reusable for CoreML and QNN.
#
# What was withdrawn is the part that presented itself as "call this to run your
# model". It was wrong in two ways at once. Its *name* copied the archived
# `intel_npu_acceleration_library`, where the ecosystem convention names the
# project (`OVModelForCausalLM`, `ORTModelForCausalLM`, `IPEXModelForCausalLM`),
# and its *shape* -- `compile_model(model, device="NPU") -> (model, report)` --
# was a second in-place module-replacement API beside this repository's own
# `torchnative.quant.quantize_(model, format=...)`, which already had torchao's
# spelling for the same move.
#
# The implementations survive privately as `_compile_model` and `_NPULinear`.
# They are not deleted because the measured claims in docs/devices/INTELNPU.md
# rest on them and the OpenVINO-gated tests still exercise them; they are
# private because they are evidence, not an API.
# --------------------------------------------------------------------------

#: The replacement, named in one place so that one line changes when it lands.
REPLACEMENT = "torchnative.transformers.AutoModelForCausalLM"

_WITHDRAWN = {
    "compile_model": (
        "it was a second in-place module-replacement entry point beside "
        "torchnative.quant.quantize_(model, format=...), which already had "
        "torchao's spelling (`_` for in-place) for the same move -- replacing "
        "leaves. Two shapes for one operation in one codebase. It also returned "
        "`(model, report)` rather than the model, so it was not in-place in the "
        "way its own mechanism was. The lowering it did survives privately as "
        "`_compile_model`, and the report it produced -- which named every leaf "
        "left on the CPU -- is the part worth keeping"
    ),
    "NPULinear": (
        "it is the leaf `compile_model` swapped in, and it reached the device "
        "for `torch.nn.Linear` only, with static shapes and element-at-a-time "
        "FFI. It survives privately as `_NPULinear` because the numbers in "
        "docs/devices/INTELNPU.md were measured through it"
    ),
    "compile_module": (
        "captured-graph lowering was never implemented here -- there is no "
        "decompose->refold trace serialised to OpenVINO IR, the way coreml.py "
        "and nnapi.py do for their targets -- and the leaf-replacement door it "
        "used to point at (compile_model) is itself now withdrawn. It refused "
        "rather than silently redirecting, because the two cover different "
        "amounts of the model and docs/graph/NPU2.md is about being told a "
        "model was offloaded when part of it was not"
    ),
    "quantize_": (
        "there is no quantizer here. intel_npu_acceleration_library routes "
        "int4/int8 through Intel neural-compressor (quantization.py:90-109, "
        "PostTrainingQuantConfig(approach='weight_only', algorithm='RTN')), "
        "which reaches deep into PyTorch internals and is not hostable on "
        "torchnative's shim. This name also collided with the real one: "
        "torchnative.quant.quantize_(model, format='q8_0') is this "
        "repository's one existing user-facing API and is unaffected by this "
        "withdrawal -- use it. See docs/graph/QUANT2.md section 3, which cites "
        "that library's module-replacement approach as the precedent. Note "
        "that the archived library also carries a dependency-free per-row "
        "symmetric quantizer (quantization.py:15-64) that needs no "
        "neural-compressor; docs/devices/INTELNPU.md section 1.4 has the details"
    ),
    "dynamo_backend": (
        "there is no torch.compile backend and there will not be one. Dynamo "
        "needs CPython's PEP 523 frame-evaluation hook "
        "(_PyInterpreterState_SetEvalFrameFunc plus the _PyInterpreterFrame "
        "layout), neither of which is reachable from an abi3 extension -- see "
        "docs/graph/COMPILE.md. This costs nothing: docs/devices/INTELNPU.md "
        "section 1.2 establishes that intel_npu_acceleration_library's own NPU "
        "path does not use torch.compile either. Its compile() "
        "(compiler.py:42-81) is plain nn.Module subtree replacement; the "
        "@register_backend npu at compiler.py:270 is a separate, optional entry "
        "point that NPUModelForCausalLM never touches. This refusal is "
        "permanent and is not lifted by the replacement API"
    ),
}


def _withdrawal_message(name):
    """The refusal text for a withdrawn `name`: what went, why, what instead."""
    return (
        f"torchnative intelnpu: {name} was withdrawn and is not available. It "
        f"was withdrawn because {_WITHDRAWN[name]}.\n"
        f"The replacement is {REPLACEMENT}, and it now EXISTS:\n"
        f"\n"
        f"    import torchnative\n"
        f"    from torchnative.transformers import AutoModelForCausalLM\n"
        f"    model = AutoModelForCausalLM.from_pretrained(model_id)\n"
        f"    model.to(torchnative.device.npu)\n"
        f"\n"
        f"`from_pretrained` returns the real model -- a genuine nn.Module that "
        f"backprops -- not a wrapper. The device is torchnative.device.npu, "
        f"which RESOLVES per host (Intel NPU on Windows) and says which. It is "
        f"NOT torch.device(\"npu\"): that spelling still raises on this shim "
        f"because torch._C._rename_privateuse1_backend is a stub, and it is a "
        f"stub on purpose -- PyTorch has no npu device type and this project "
        f"will not pretend it does (docs/devices/DEVICE_NS.md section 1).\n"
        f"\n"
        f"**Recompiling for the accelerator is still not implemented.** "
        f"model.to(torchnative.device.npu) resolves the NPU, names the unit, "
        f"and then refuses at the compile step rather than handing back an "
        f"unchanged model. `export=` and `load_in_4bit=` refuse by name too. "
        f"So the capability this name reached for is still not here; what "
        f"changed is where the wall is and that it now has a name on it.\n"
        f"\n"
        f"If what you need is int4 on an Intel NPU today, the answer is not in "
        f"this repository -- it is optimum-intel, which HuggingFace and Intel "
        f"maintain and which already ships what this module was reaching for:\n"
        f"\n"
        f"    from optimum.intel import OVModelForCausalLM\n"
        f"    model = OVModelForCausalLM.from_pretrained(model_id, export=True, load_in_4bit=True).to(\"npu\")\n"
        f"\n"
        f"Its runtime model is an OpenVINO graph rather than a real nn.Module, "
        f"so it cannot backprop. optimum DOES reach mobile -- "
        f"optimum-executorch exports for Android and iOS -- but it exports "
        f"FROM a desktop and the artefact runs in ExecuTorch's C++ runtime, "
        f"with no Python on the device. This project runs Python ON the "
        f"device, which is the difference it exists for, and not NPU "
        f"coverage. docs/devices/INTELNPU.md records the comparison."
    )


def __getattr__(name):
    """Refuse a withdrawn name by name; leave every other miss as an AttributeError."""
    if name in _WITHDRAWN:
        raise IntelNPUWithdrawn(_withdrawal_message(name))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":  # pragma: no cover - this is the Windows entry point
    import json

    device = sys.argv[1] if len(sys.argv) > 1 else "NPU"
    try:
        report = probe(device=device)
    except (IntelNPUUnavailable, IntelNPUExecutionError, IntelNPUUnsupported) as exc:
        print(f"REFUSED: {type(exc).__name__}: {exc}")
        raise SystemExit(1)
    print(json.dumps(report, indent=2))
    if report.get("verdict") != device.lower():
        print(
            f"\nNOT PROVEN: verdict is {report.get('verdict')!r}, not {device.lower()!r}. "
            f"Missing: {report.get('missing')!r}. See docs/devices/INTELNPU.md section 4."
        )
        raise SystemExit(2)
    print(
        f"\nPROVEN: OpenVINO reports EXECUTION_DEVICES={report['execution_devices']} "
        f"for a model compiled for {device}, the control compiled for "
        f"{'CPU' if device != 'CPU' else 'NPU'} reports "
        f"{report['execution_devices_control']}, and the Linear it ran agrees with "
        f"the reference to {report['agreement']:g} while a different input moves the "
        f"answer by {report['control_diff']:g}."
    )
