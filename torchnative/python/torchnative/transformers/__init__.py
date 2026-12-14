"""`torchnative.transformers` --- the `Auto*` family, keeping transformers' names.

    - from transformers import AutoModelForCausalLM
    + from torchnative.transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained("google/gemma-3-4b-it")
    model(**batch, labels=labels).loss.backward()   # a real nn.Module
    model.to(torchnative.device.npu)                # recompiles for the accelerator

**The class keeps transformers' own name.** The module path already
disambiguates, so a user's diff is the import line and nothing else. `optimum`
prefixes (`OVModelForCausalLM`) because `optimum.intel` hosts several backends
in one namespace; that pressure does not exist here.

**What is inherited, and why it is the whole point.** `AutoModelForCausalLM`
and its siblings are **factories, not `nn.Module`s** ---
`_BaseAutoModelClass.__init__` raises `OSError` telling you to use
`from_pretrained`. So subclassing does not subclass a model; it inherits the
config-to-architecture dispatch (`_model_mapping`, `from_config`,
`from_pretrained`'s resolution), which is the entire value of `Auto*`. The
object that comes back is upstream's real model class, unmodified and
unwrapped.

**`from_pretrained` returns the real model.** Not a wrapper. `optimum` returns
an inference object and therefore cannot backprop; it has no choice, because it
runs on somebody else's `torch`. This project ships its own, so the model that
trains and the model that runs on an accelerator are one `nn.Module`, and
`loss.backward()` works on it. See `torchnative/device/_module_to.py`.

**How the family is enumerated.** Not by hand. `_auto_classes()` walks
`transformers.models.auto.modeling_auto` and takes every public name bound to a
`_BaseAutoModelClass` subclass --- 49 of them in the pinned transformers ---
so a transformers release that adds one is covered without an edit here. A
hand-written list is the AGENTS.md section 17.4 trap: it answers "which did I
think of", not "which exist".

**The shadowing hazard.** Because the class name is identical to
transformers', a module that imports both silently keeps whichever came last:

    from transformers import AutoModelForCausalLM
    from torchnative.transformers import AutoModelForCausalLM   # rebinds

`__module__` tells them apart in a traceback but not while reading the source.
This module **detects the case it can detect**: attribute access here inspects
the importing frame's globals, and if the name is already bound to the
transformers counterpart it emits a `ShadowedAutoClassWarning` naming both.
That catches `transformers` first, `torchnative` second.

It does **not** catch the reverse order --- ours first, transformers second ---
because at that point nothing of ours runs; CPython's import machinery rebinds
the global directly. There is no cheap hook for it (it would need an audit hook
or a module-globals proxy), and it is stated here rather than left undiscussed.
`docs/api/TRANSFORMERS.md` section 4 records both directions and which one is
covered.

**One loader option beyond the `Auto*` family**: `load_layer_subset(path,
layers=(start, stop))` loads only a contiguous range of a decoder's layers, for
a pipeline-parallel rank (BACKEND.md D12, `docs/distributed/PPINFER.md`).
"""

import sys
import threading
import warnings

_CACHE = {}
_CACHE_LOCK = threading.Lock()
_MODELING_AUTO = "transformers.models.auto.modeling_auto"


class ShadowedAutoClassWarning(UserWarning):
    """Both this module's and transformers' class of the same name are in scope."""


class UnsupportedArgument(NotImplementedError):
    """An argument this build cannot honour, refused by name rather than dropped."""


def _modeling_auto():
    import importlib

    return importlib.import_module(_MODELING_AUTO)


def _base():
    from transformers.models.auto.auto_factory import _BaseAutoModelClass

    return _BaseAutoModelClass


def _auto_classes():
    """`{name: transformers class}` for every `Auto*` factory, enumerated."""
    module = _modeling_auto()
    base = _base()
    out = {}
    for name in dir(module):
        if name.startswith("_"):
            continue
        obj = getattr(module, name)
        if isinstance(obj, type) and issubclass(obj, base) and obj is not base:
            out[name] = obj
    return out


# --------------------------------------------------------------------------
# The refusals
# --------------------------------------------------------------------------


def _refuse_unsupported(cls_name, kwargs):
    """Refuse `export=` and `load_in_4bit=` by name, before anything else.

    Both appear in this project's README example. Neither is implementable in
    this build, and AGENTS.md section 18 is explicit that a promised refusal
    which does not happen is worse than no refusal: an argument accepted and
    silently dropped leaves the caller believing something that is not true.
    So they are checked here, ahead of the delegation, and named.
    """
    if "export" in kwargs:
        raise UnsupportedArgument(
            f"torchnative.transformers.{cls_name}.from_pretrained: `export=` is "
            f"not implemented in this build and is refused rather than ignored.\n"
            f"\n"
            f"`export=True` would mean 'lower this checkpoint to an accelerator "
            f"graph while loading it'. The capture layer it needs exists "
            f"(torchnative.export.decompose / refold), and the step that turns a "
            f"captured graph into a module leaf does not.\n"
            f"\n"
            f"What does exist, and is not this: "
            f"`model.to(torchnative.device.npu)` on a host that resolves to the "
            f"openvino backend lowers every eligible torch.nn.Linear leaf and "
            f"hands back the same nn.Module. That is leaf replacement on an "
            f"eager module, not a captured graph, and it happens after loading "
            f"rather than during it -- so it is the thing to reach for here, "
            f"not the thing `export=` would have done. The coreml and qnn "
            f"backends still refuse by name. See "
            f"docs/api/TRANSFORMERS.md section 5."
        )
    if "load_in_4bit" in kwargs:
        raise UnsupportedArgument(
            f"torchnative.transformers.{cls_name}.from_pretrained: "
            f"`load_in_4bit=` is not implemented in this build and is refused "
            f"rather than ignored.\n"
            f"\n"
            f"There is no 4-bit path here: torchnative's quantisation is "
            f"module replacement, not a dtype (docs/graph/QUANT.md section 2.1 "
            f"-- candle-core 0.11's DType has no I8, so the storage does not "
            f"exist). What does work today is 8-bit, after loading:\n"
            f"    import torchnative.quant as q; q.quantize_(model, format='q8_0')\n"
            f"or transformers' own quantizer hook, "
            f"torchnative.quant.TorchnativeConfig. See "
            f"docs/api/TRANSFORMERS.md section 5."
        )


# --------------------------------------------------------------------------
# The subclasses
# --------------------------------------------------------------------------


def _local_checkpoint(path, kwargs):
    """The local directory of a checkpoint for `cold_device="disk"`: the path itself, or the cached snapshot of a hub id."""
    import os

    if path is not None and os.path.isdir(str(path)):
        return str(path)
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(str(path), local_files_only=True, revision=kwargs.get("revision"),
                                 cache_dir=kwargs.get("cache_dir"))
    except Exception:
        from .device_map import DeviceMapRefused

        raise DeviceMapRefused(f"cold_device=\"disk\" needs a local checkpoint directory; {path!r} is not one "
                               f"and is not in the local hub cache") from None


def _build(name):
    upstream = _auto_classes().get(name)
    if upstream is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    def from_pretrained(cls, *args, **kwargs):
        _refuse_unsupported(name, kwargs)
        if kwargs.get("gguf_file") is not None:
            # Upstream's GGUF path dequantises in numpy and crosses with
            # `torch.from_numpy`, which this shim refuses by name. The route
            # keeps upstream's config mapping, name tables and loader, and
            # replaces that one step -- torchnative/gguf/hf.py, docs/graph/GGUF.md §1.
            from torchnative.gguf import hf as _gguf_hf

            return _gguf_hf.from_pretrained(cls, *args, **kwargs)
        device_map = kwargs.pop("device_map", None)
        max_memory = kwargs.pop("max_memory", None)
        tier_kw = {k: kwargs.pop(k) for k in ("expert_map", "hot_experts", "expert_budget", "hotness",
                                              "cold_device", "overlap", "cold_cache_bytes") if k in kwargs}
        if device_map is None:
            if tier_kw:
                raise UnsupportedArgument(
                    f"torchnative.transformers.{name}.from_pretrained: `{sorted(tier_kw)[0]}=` "
                    f"only applies with `device_map=`.")
            if max_memory is not None:
                raise UnsupportedArgument(
                    f"torchnative.transformers.{name}.from_pretrained: `max_memory=` "
                    f"only applies with `device_map=\"auto\"`.")
            return super(subclass, cls).from_pretrained(*args, **kwargs)
        # Upstream's device_map needs `accelerate`, which is not a dependency
        # (SPEC S6.13). Load on the host, then place; see device_map.py.
        from . import device_map as _dm

        if isinstance(device_map, str) and device_map not in ("auto", "cpu", "mps", "cuda", "npu") \
                and ":" not in device_map:
            raise _dm.DeviceMapRefused(
                f"device_map={device_map!r} is not supported; use \"auto\", a device or a "
                f"dict of module prefix to device (docs/api/TRANSFORMERS.md section 8)")
        if tier_kw.get("cold_device") == "disk":
            tier_kw["checkpoint"] = _local_checkpoint(args[0] if args else kwargs.get("pretrained_model_name_or_path"),
                                                      kwargs)
        model = super(subclass, cls).from_pretrained(*args, **kwargs)
        return _dm.dispatch_model(model, device_map, max_memory=max_memory, **tier_kw)

    def from_config(cls, *args, **kwargs):
        _refuse_unsupported(name, kwargs)
        return super(subclass, cls).from_config(*args, **kwargs)

    subclass = type(
        name,
        (upstream,),
        {
            "__module__": __name__,
            "__qualname__": name,
            "__doc__": (
                f"torchnative's {name}.\n\n"
                f"Subclasses `{upstream.__module__}.{name}`, so the "
                f"config-to-architecture dispatch is upstream's. "
                f"`from_pretrained` returns the real model --- a genuine "
                f"nn.Module on which loss.backward() works --- and refuses "
                f"`export=` and `load_in_4bit=` by name.\n\n"
                f"Note the name is identical to transformers'; importing both "
                f"in one module silently keeps one. See "
                f"docs/api/TRANSFORMERS.md section 4."
            ),
            "_torchnative_upstream": upstream,
            "from_pretrained": classmethod(from_pretrained),
            "from_config": classmethod(from_config),
        },
    )
    return subclass


def _warn_if_shadowing(name):
    """Warn when the importing module already has transformers' class bound.

    Catches `transformers` first, `torchnative` second. Cannot catch the
    reverse; see this module's docstring.
    """
    try:
        frame = sys._getframe(2)
    except ValueError:
        return
    existing = frame.f_globals.get(name)
    if existing is None or not isinstance(existing, type):
        return
    upstream = _auto_classes().get(name)
    if upstream is not None and existing is upstream:
        warnings.warn(
            f"{frame.f_globals.get('__name__', '<unknown>')} already binds "
            f"{name!r} to {upstream.__module__}.{name}; importing "
            f"{__name__}.{name} rebinds it. Both classes have the same name, "
            f"so nothing downstream will look wrong. Import the module "
            f"instead -- `import torchnative.transformers as tnt` and use "
            f"`tnt.{name}` -- or alias one of them.",
            ShadowedAutoClassWarning,
            stacklevel=3,
        )


def __getattr__(name):
    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    cls = _CACHE.get(name)
    if cls is None:
        with _CACHE_LOCK:
            cls = _CACHE.get(name)
            if cls is None:
                cls = _build(name)
                _CACHE[name] = cls
    _warn_if_shadowing(name)
    return cls


def __dir__():
    try:
        return sorted(set(list(globals()) + list(_auto_classes())))
    except Exception:  # noqa: BLE001
        return sorted(globals())


def load_layer_subset(pretrained_model_name_or_path, layers, **kwargs):
    """Load only layers `start..stop-1` of a causal LM (BACKEND.md D12).

    The pipeline-parallel loader option: transformers' own `from_pretrained`
    reads the checkpoint, and only this subset's tensors are materialised.
    See `torchnative/transformers/layer_subset.py` for what is kept, what is
    refused by name, and what was read off the installed loader to build it.
    Imported here lazily, so `import torchnative.transformers` stays cheap.
    """
    from torchnative.transformers.layer_subset import load_layer_subset as _load

    return _load(pretrained_model_name_or_path, layers, **kwargs)


def dispatch_model(model, device_map, max_memory=None, **expert_tiers):
    """Place a loaded model across devices (issue #531); see `device_map.py`.

    Expert-tier keywords (`expert_map`, `hot_experts`, `expert_budget`, `hotness`,
    `cold_device`, `overlap`) are described in `expert_tiers.py`.
    """
    from .device_map import dispatch_model as _d

    return _d(model, device_map, max_memory=max_memory, **expert_tiers)


def tier_experts(model, *args, **kwargs):
    """Demote the cold experts of a placed MoE model to host memory (issue #531, stage 2)."""
    from .expert_tiers import tier_experts as _t

    return _t(model, *args, **kwargs)


def expert_hotness(model, *args, **kwargs):
    """Per-expert router token counts of one calibration pass; feeds `hotness=`."""
    from .expert_tiers import expert_hotness as _h

    return _h(model, *args, **kwargs)


def infer_device_map(model, max_memory=None):
    """The `"auto"` map as a dict of module prefix to device string."""
    from .device_map import infer_device_map as _i

    return _i(model, max_memory=max_memory)


def covered():
    """The `Auto*` names this module provides, as enumerated from transformers."""
    return tuple(sorted(_auto_classes()))
