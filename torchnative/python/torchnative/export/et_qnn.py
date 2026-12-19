"""The Qualcomm (QNN) HTP delegate of `.to(torchnative.device.npu)` (issue #21).

Owner direction 2026-11-07: `.to(device.npu)` compiles on the device, through
ExecuTorch, and the delegates come in the order XNNPACK, Vulkan, Qualcomm HTP.
This module is the Qualcomm one: it says whether the back end can run here
(`refusal`), builds its compile options for the phone's chipset, and lowers an
exported program with the Qualcomm partitioner first and XNNPACK for what it
leaves (`lower`). `et_device` calls it; nothing here is public API.

What has to be true for the back end to run, each asked of the process itself:

* `QnnBackend` is registered in the linked ExecuTorch runtime (the
  `executorch-qnn` feature of `torch._C`, aarch64 Android only);
* the ahead-of-time extension `PyQnnManagerAdaptor` imports (built per Python
  version for Android) and numpy with it, which the adaptor's arguments are;
* `libQnnHtp.so` and `libQnnSystem.so` load. torchnative ships neither (owner
  decision 2026-12-12: the Qualcomm libraries are never in the repository or
  the wheel); they come from the device or from the application, for instance
  the Gradle artifact `com.qualcomm.qti:qnn-runtime`;
* the chipset (`ro.soc.model`) is one upstream's table knows.

A float32 model runs on the HTP as fp16 (`use_fp16=True`): measured on a
Galaxy Z Flip4 (SM8475, HTP v69) on 2026-12-13, a float32 Linear/SiLU/Linear
block is one `QnnBackend` delegate with a largest difference of 0.002 from the
CPU result. HTP takes static shapes only, so the programs lowered here have
none symbolic; `et_device` exports the KV cache step for one token.
"""

import contextlib
import os
import ctypes
import importlib

__all__ = ["DELEGATE", "UNIT", "chipset", "lower", "refusal"]

DELEGATE = "QnnBackend"
UNIT = "NPU (ExecuTorch Qualcomm HTP delegate, fp16)"
VENDORED = "torchnative._vendor.executorch.backends.qualcomm"
#: Loaded by the back end at run time; asked for here first so that a missing
#: one is this module's sentence and not a line in logcat.
LIBRARIES = ("libQnnHtp.so", "libQnnSystem.so")

_STATE = {}


def _module(name):
    return importlib.import_module(f"{VENDORED}.{name}")


def soc_model():
    """`ro.soc.model` (Android 12 and later), or "" where there is none."""
    try:
        get = ctypes.CDLL(None).__system_property_get
    except (AttributeError, OSError):
        return ""
    buf = ctypes.create_string_buffer(92)  # PROP_VALUE_MAX
    get.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    get.restype = ctypes.c_int
    return buf.value.decode("ascii", "replace") if get(b"ro.soc.model", buf) > 0 else ""


def chipset():
    """Upstream's `QcomChipset` for this device, or None with the model it read."""
    model = soc_model()
    table = _module("utils.utils").get_soc_to_chipset_map()
    return table.get(model), model


def refusal():
    """Why the Qualcomm HTP delegate cannot run in this process, or None.

    Computed once: every piece is a property of the build or of the device."""
    if "refusal" not in _STATE:
        _STATE["refusal"] = _refusal()
    return _STATE["refusal"]


def _refusal():
    import torch

    backends = list(getattr(torch._C, "_et_registered_backends", lambda: [])())
    if DELEGATE not in backends:
        return (f"the linked ExecuTorch runtime has no {DELEGATE} (registered: {backends}); it is "
                f"built into torch._C for aarch64 Android with the executorch-qnn feature")
    if not hasattr(torch._C, "_et_flatc_binary_to_json"):
        return "torch._C has no _et_flatc_binary_to_json, which reads the back end's compile options"
    try:
        import numpy  # noqa: F401 - the adaptor's tensors and parameters are numpy arrays
    except ImportError as exc:
        return (f"numpy is not importable ({exc}); the Qualcomm lowering hands its tensors to "
                f"PyQnnManagerAdaptor as numpy arrays")
    try:
        _module("python.PyQnnManagerAdaptor")
    except ImportError as exc:
        return (f"the ahead-of-time extension {VENDORED}.python.PyQnnManagerAdaptor does not import "
                f"({type(exc).__name__}: {str(exc)[:200]})")
    for name in LIBRARIES:
        try:
            ctypes.CDLL(name)
        except OSError as exc:
            return (f"{name} does not load ({str(exc)[:200]}); torchnative ships no Qualcomm library: "
                    f"the application provides them, for instance with the Gradle artifact "
                    f"com.qualcomm.qti:qnn-runtime")
    found, model = chipset()
    if found is None:
        return (f"the chipset {model or '(ro.soc.model is empty)'} is not in ExecuTorch's table of "
                f"Qualcomm chipsets")
    return None


def _specs():
    utils = _module("utils.utils")
    found, _ = chipset()
    options = utils.generate_htp_compiler_spec(use_fp16=True)
    shared = os.environ.get("TORCHNATIVE_QNN_SHARED_BUFFER", "1") not in ("", "0")
    return utils.generate_qnn_executorch_compiler_spec(soc_model=found, backend_options=options,
                                                       shared_buffer=shared)


@contextlib.contextmanager
def _quiet():
    """The Qualcomm preprocess logs one INFO line per node it visits."""
    import logging

    logger = logging.getLogger()
    before = logger.level
    if before < logging.WARNING:
        logger.setLevel(logging.WARNING)
    try:
        yield
    finally:
        logger.setLevel(before)


def lower(ep, transform_passes, fallback):
    """`exir.to_edge_transform_and_lower` with the Qualcomm partitioner first.

    What `backends/qualcomm/utils/utils.py::to_edge_transform_and_lower_to_qnn`
    does to a program it exported itself, applied to `ep`: the pass manager's
    export-pipeline transform, its edge passes, the partitioner, and upstream's
    edge configuration, inside the context that keeps one QNN manager for the
    lowering. `transform_passes` run after upstream's; `fallback` partitioners
    take what the Qualcomm one leaves. Returns the edge program manager."""
    from torchnative._vendor.executorch import exir

    utils = _module("utils.utils")
    schema = _module("serialization.qc_schema")
    manager = _module("_passes.qnn_pass_manager").get_qnn_pass_manager_cls(
        schema.QnnExecuTorchBackendType.kHtpBackend)()
    partitioner = _module("partition.qnn_partitioner").QnnPartitioner
    lifecycle = _module("utils.qnn_manager_lifecycle")
    specs = _specs()
    with _quiet():
        transformed = manager.transform_for_export_pipeline(ep)
        passes = list(manager.get_to_edge_transform_passes(ep, compiler_specs=specs))
        with lifecycle.QnnManagerContext({"forward": specs}):
            return exir.to_edge_transform_and_lower(
                transformed, transform_passes=passes + list(transform_passes),
                partitioner=[partitioner(specs), *fallback], compile_config=utils.qnn_edge_config())


def delegates(lowered):
    """{backend id: number of delegate subgraphs} of a lowered exported program."""
    counts = {}
    for node in lowered.graph.nodes:
        if node.op == "get_attr" and node.name.startswith("lowered_module"):
            backend = getattr(lowered.graph_module, node.target).backend_id
            counts[backend] = counts.get(backend, 0) + 1
    return counts


def held_buffers(lowered):
    """{buffer name: whether it starts as zeros} for the mutated buffers the Qualcomm delegates of
    a lowered exported program took. The partitioner moves a mutated buffer into its delegate
    (`tag_mutated_buffer`), the lowered program then no longer names it, and at run time the
    delegate owns its memory and nothing writes initial data there (QnnManager::AllocateTensor)."""
    import torch

    held = {}
    for node in lowered.graph.nodes:
        if node.op != "get_attr" or not node.name.startswith("lowered_module"):
            continue
        module = getattr(lowered.graph_module, node.target)
        if module.backend_id != DELEGATE:
            continue
        inner = module.original_module
        start = {**inner.constants, **inner.state_dict}
        for name in set(inner.graph_signature.buffers_to_mutate.values()):
            value = start.get(name)
            held[name] = value is not None and not bool(torch.any(value != 0))
    return held
