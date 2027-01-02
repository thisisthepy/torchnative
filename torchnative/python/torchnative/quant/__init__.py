"""Quantisation by module replacement.

    import torchnative.quant as q
    report = q.quantize_(model, format="q8_0")
    print(report)     # what was replaced, what was not, and why not

**Why replacement and not a dtype.** `torch.int8` tensors cannot be built on
this stack at all -- candle-core 0.11's `DType` has no `I8`, so the storage
does not exist (docs/graph/QUANT.md §2.1) -- and candle's quantisation is not a
`DType` either: `QTensor`/`GgmlDType` is a separate type system that
`Tensor`/`DType` never sees (§5.1). Teaching `aten.mm` a new element type
would therefore reach none of candle's fast kernels. Swapping the leaf reaches
them, and it is the same move `torchao` and `bitsandbytes` make, and the same
one Intel's (now archived) NPU library offered beside `torch.compile`:

    intel_npu_acceleration_library.compile(model, dtype=torch.int8)

The model stays real `transformers`; nothing is rewritten, subclassed or
patched. Instances are exchanged.

**The ceiling that comes with it.** A replaced leaf is all this covers. There
is no fusion, no view of the surrounding graph, and nothing inside a module
boundary is reachable -- an attention block handed over whole needs a graph,
which is docs/graph/DECOMP.md's path and not this one. The two are not exclusive.

**What this module does not do.** It does not quantise activations (the
activation stays `float32`, and candle quantises it per call inside `vec_dot`),
it does not calibrate, and it has no importance matrix. Every scale comes from
the block it belongs to and nothing else.
"""

import itertools
import weakref

import torch

__all__ = [
    "QuantizedLinear",
    "quantize_",
    "storage_bytes",
    "FORMATS",
    "TorchnativeConfig",
    "TorchnativeHfQuantizer",
]


def __getattr__(name):
    """`TorchnativeConfig` is fetched lazily, and that is what keeps this import cheap.

    `torchnative.quant.hf` imports `transformers` and, on import, registers
    the name `"torchnative"` in transformers' quantizer tables. Two rules make
    that an attribute lookup rather than a top-level import:

      * **`transformers` is not a hard dependency.** `import torchnative.quant`
        has to keep working on a machine that has never installed it, because
        `quantize_` does not need it. A top-level `from .hf import ...` would
        make the whole module fail to import on that machine.
      * **Registration must be something you ask for.** Registering a name is
        inert -- nothing dispatches to `"torchnative"` unless a
        `TorchnativeConfig` is handed to `from_pretrained` -- but it should
        still not happen behind the back of someone who imported this module
        for `quantize_` alone. `from torchnative.quant import TorchnativeConfig`
        is the ask; PEP 562 routes it here.
    """
    if name in ("TorchnativeConfig", "TorchnativeHfQuantizer"):
        from . import hf

        return getattr(hf, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# All formats `_C._quantize` / `_C._quantized_formats` report (`quant.rs`,
# `ALL_FORMATS`), kept here as a fallback so `FORMATS()` can validate format
# strings even when imported in a bare worktree before the vendored `torch/_C`
# shim is installed (where `import torch` falls through to upstream PyTorch).
_STATIC_FORMATS = [
    "f32",
    "f16",
    "bf16",
    "q4_0",
    "q4_1",
    "q5_0",
    "q5_1",
    "q8_0",
    "q8_1",
    "q2_k",
    "q3_k",
    "q4_k",
    "q5_k",
    "q6_k",
    "q8_k",
]


def FORMATS():
    """The formats `_C` will accept, in GGUF's spelling."""
    c = getattr(torch, "_C", None)
    if c is not None and hasattr(c, "_quantized_formats"):
        return c._quantized_formats()
    return list(_STATIC_FORMATS)


# Under `torch.compile` a block-quantised weight cannot be traced: dynamo makes a
# fake tensor of every tensor it reads, and a quantised tensor has no dense
# storage to describe (issue #540). So a compiled forward does not read
# `qweight` at all. It calls the custom op below with the layer's handle, an int
# that dynamo treats as a constant, and the op looks the layer up when it runs.
# What runs is `_C._quantized_linear`, which a capture records as one node, so
# the replay back end replays the quantised product itself.
_LAYERS = {}  # handle -> the layers that hold this weight, weakly, the oldest first
_HANDLES = itertools.count(1)


def _take_handle(layer):
    layer._handle = next(_HANDLES)
    _LAYERS[layer._handle] = weakref.WeakKeyDictionary({layer: None})


def _layer(handle):
    for layer in tuple(_LAYERS[handle]):
        return layer
    raise KeyError(handle)


def _copy_by_handle(layer, state):
    """`__setstate__` of a layer that a compiled forward finds by its handle. A copy on the same tensors, as
    `compile.in_background` makes, shares the handle, for which graphs may be kept, and answers for it once the original is gone
    (#741). Any other copy, and a layer that was pickled, takes a handle of its own: this one may be another layer's here.
    A function and not a base class, which would keep `module.__class__ =` from turning a layer into one."""
    torch.nn.Module.__setstate__(layer, state)
    if "_handle" not in vars(layer):
        return
    held = lambda x: [vars(x).get("qweight"), *x._parameters.values(), *x._buffers.values()]
    holders = _LAYERS.get(layer._handle, {})
    for first in tuple(holders):
        mine, its = held(layer), held(first)
        if any(x is not None for x in mine) and len(mine) == len(its) and all(x is y for x, y in zip(mine, its)):
            holders[layer] = None
            return
        break
    _take_handle(layer)


@torch.library.custom_op("torchnative::quantized_linear", mutates_args=())
def _quantized_linear_op(x: torch.Tensor, handle: int) -> torch.Tensor:
    layer = _layer(handle)
    return torch._C._quantized_linear(x, layer.qweight, layer.bias)


@_quantized_linear_op.register_fake
def _(x, handle):
    return x.new_empty((*x.shape[:-1], _layer(handle).out_features))


@torch.library.custom_op("torchnative::quantized_linear_srq", mutates_args=())
def _quantized_linear_srq_op(x: torch.Tensor, handle: int) -> torch.Tensor:
    """A layer with fixed ranges for its input and its output, as transformers' Gemma has."""
    layer = _layer(handle)
    return torch._C._quantized_linear_srq(
        x, layer.qweight, layer.input_activation_scale, layer.weight_scale, layer.output_activation_scale, layer.bias
    )


@_quantized_linear_srq_op.register_fake
def _(x, handle):
    return x.new_empty((*x.shape[:-1], _layer(handle).out_features))


class QuantizedLinear(torch.nn.Module):
    """`nn.Linear` with a block-quantised weight.

    Interface-compatible with what a transformer actually calls: `forward`,
    `in_features`, `out_features`, `bias`. Not compatible with what tooling
    calls -- see the two deliberate gaps below.

    **`weight` is not a `Parameter` and not a buffer.** It is a plain
    attribute, so it is absent from `parameters()`, `buffers()` and
    `state_dict()`. That is not an oversight to fix later:

      * `parameters()` feeds optimisers, and there is no gradient for a packed
        4-bit block -- appearing there would offer training that cannot happen.
      * `state_dict()` feeds `torch.save`, and `_apply`/`.to()` walks buffers
        calling dense ops on them, which a quantised tensor refuses by name
        (`Repr::Quantized` has no dense storage). Registering it would turn
        `model.to(...)` -- which `from_pretrained` calls -- into a failure.

    So a quantised model here is a runtime object, not a serialisable one.
    Writing one out means writing GGUF, which is `_C._quantized_blob()` plus a
    container this repository does not have (docs/graph/QUANT2.md §7).

    **The bias stays dense `float32`.** It is `out_features` numbers against a
    weight of `in_features * out_features`, so quantising it would buy a
    fraction of a percent and cost the one part of the layer where an absolute
    error is not attenuated by a dot product.
    """

    __setstate__ = _copy_by_handle

    def __init__(self, in_features, out_features, qweight, bias, fmt):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.format = fmt
        # Assigned before `bias` on purpose: `nn.Module.__setattr__` routes a
        # `Parameter` into `_parameters` and anything else into `__dict__`, and
        # `qweight` must take the second path. It does, because `_C._quantize`
        # returns a plain `torch.Tensor` and never a `Parameter`.
        self.qweight = qweight
        self.bias = bias
        _take_handle(self)

    @classmethod
    def from_linear(cls, mod, fmt):
        """Build the replacement, or raise saying why the layer cannot take it.

        The raise is the point. A silent skip on a shape the format cannot hold
        would report a quantised model that is mostly dense -- and the shape in
        question is not exotic: SmolLM2-135M is 576 wide, which no 256-element
        k-quant can hold (docs/graph/QUANT2.md §5.2).
        """
        weight = mod.weight
        out_features, in_features = weight.shape
        qweight = torch._C._quantize(weight, fmt)
        return cls(in_features, out_features, qweight, mod.bias, fmt)

    @classmethod
    def pending_from_linear(cls, mod, fmt):
        """The same swap as `from_linear`, made *before* the weight exists.

        This is what lets the replacement happen ahead of the checkpoint
        instead of after it. `from_pretrained` builds the model on the meta
        device and only then streams weights in, so at replacement time
        `mod.weight` is a shape and a dtype and no storage. This keeps that
        meta `Parameter` registered under the name `weight` and leaves
        `qweight` as `None` until `adopt` is called with the real tensor.

        **The placeholder is not a design change to `QuantizedLinear`.** It
        exists for exactly as long as loading does. transformers matches
        checkpoint keys against `model.state_dict()`, so a module with no
        `weight` entry makes `...q_proj.weight` an *unexpected key* -- the
        tensor is then never read, never routed anywhere, and the layer is
        silently left without a weight. `adopt` removes the placeholder again,
        so a loaded model has the `state_dict` this class documents.
        """
        out_features, in_features = mod.weight.shape
        self = cls(in_features, out_features, None, mod.bias, fmt)
        # Reuse the very `Parameter` the loader will look at, rather than a
        # new meta tensor of the same shape: the shape check in
        # `set_param_for_module` reads `getattr(module, "weight").shape`, and
        # anything that made the two disagree would be a bug this class
        # invented for itself.
        self.register_parameter("weight", mod.weight)
        return self

    def adopt(self, weight):
        """Quantise `weight` (or adopt an already block-quantised tensor) into this layer.

        Called once per layer, by the conversion op that transformers runs on
        the tensor as it comes off disk. Quantising here rather than after the
        load is the whole point of the pre-load swap: the dense tensor is the
        op's only reference, so it is freed as soon as this returns and the
        dense model never exists all at once.

        When `weight` is already a block-quantised tensor (or a GGUF block
        carrier holding one), its own blocks and format are adopted directly
        without decoding or re-quantising.
        """
        if self.qweight is not None:
            raise ValueError(
                f"{type(self).__name__} already holds a quantised weight; "
                "adopt() is for the loading placeholder and runs once."
            )
        if hasattr(weight, "qweight"):
            weight = weight.qweight
        qfmt = None
        if hasattr(torch._C, "_quantized_format"):
            try:
                qfmt = torch._C._quantized_format(weight)
            except (NotImplementedError, TypeError, RuntimeError):
                qfmt = None
        if qfmt is not None:
            if tuple(weight.shape) != (self.out_features, self.in_features):
                raise ValueError(
                    f"pre-quantised weight shape {tuple(weight.shape)} does not match "
                    f"({self.out_features}, {self.in_features})"
                )
            self.qweight = weight
            self.format = qfmt
        else:
            self.qweight = torch._C._quantize(weight, self.format)
        del self._parameters["weight"]

    def _apply(self, fn, recurse=True):
        """`module.to(device)` moves `qweight` too, byte for byte (issue #175).

        `qweight` is a plain attribute (see the class docstring), so
        `nn.Module._apply` walks the bias and never sees it: a kept-block GGUF
        model moved to `mps` left every weight on the CPU, and the first
        forward panicked inside candle. The target device is read off `fn`
        applied to an empty dense tensor, because `_apply` receives a function
        and not a device; a dtype change in `fn` is ignored on purpose, since
        the blocks have their own format and the activation must be float32.
        """
        result = super()._apply(fn, recurse)
        if isinstance(self.qweight, torch.Tensor):  # and not mapped integers, which stay in their file
            target = fn(torch.empty(0)).device
            if self.qweight.device != target:
                self.qweight = torch._C._quantized_to(self.qweight, target)
        return result

    def forward(self, x):
        if torch.compiler.is_compiling():
            return _quantized_linear_op(x, self._handle)
        if self.qweight is None:
            raise RuntimeError(
                "QuantizedLinear was asked to run before its weight arrived. "
                "This instance is still the loading placeholder built by "
                "`pending_from_linear`; nothing called `adopt`."
            )
        return torch._C._quantized_linear(x, self.qweight, self.bias)

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, format={self.format}"
        )


@torch.library.custom_op("torchnative::quantized_embedding", mutates_args=())
def _quantized_embedding_op(ids: torch.Tensor, handle: int) -> torch.Tensor:
    return torch._C._quantized_embedding(ids, _layer(handle).qweight)


@_quantized_embedding_op.register_fake
def _(ids, handle):
    return ids.new_empty((*ids.shape, _layer(handle).embedding_dim), dtype=torch.float32)


class QuantizedEmbedding(torch.nn.Embedding):
    """`nn.Embedding` that reads its rows from a block-quantised weight.

    A tied model needs its table once: `lm_head` multiplies by the blocks and
    this module reads the rows it is asked for from the same ones, so no dense
    copy stays alive. The blocks are a plain attribute, as in `QuantizedLinear`,
    and for the same reasons.

    `over(module, qweight)` turns an embedding into one in place. A subclass
    with its own `forward` (Gemma scales the rows) keeps it: its
    `super().forward` lands here.

    `module.to(device)` leaves the blocks on the CPU, where rows are read, and
    the rows go to the device of the ids.
    """

    __setstate__ = _copy_by_handle

    _kinds = {}

    @classmethod
    def pending(cls, module, fmt=None, readers=()):
        """`module` as a `QuantizedEmbedding` whose table is still to come (`adopt`).

        `fmt` is what a dense table is quantised to, and `readers` are the tied
        `QuantizedLinear`s that get the same blocks."""
        kind = type(module)
        if kind is torch.nn.Embedding:
            quantised = cls
        else:
            quantised = cls._kinds.get(kind)
            if quantised is None:
                quantised = cls._kinds[kind] = type(f"Quantized{kind.__name__}", (kind, cls), {})
        module.__class__ = quantised
        module.qweight = None
        module._adopted = False
        module._pending = (fmt, tuple(readers))
        _take_handle(module)
        return module

    @classmethod
    def over(cls, module, qweight):
        """`module`, reading its rows from `qweight` from now on."""
        cls.pending(module).adopt(qweight)
        return module

    @staticmethod
    def takes(module):
        """Whether the rows alone are what `module` computes from its weight."""
        return (
            isinstance(module, torch.nn.Embedding)
            and not isinstance(module, QuantizedEmbedding)
            and module.max_norm is None
        )

    def adopt(self, qweight):
        """Take the blocks, or a dense table to quantise."""
        fmt, readers = self._pending
        qweight = getattr(qweight, "qweight", qweight)
        if fmt is not None:
            qweight = torch._C._quantize(qweight, fmt)
        if tuple(qweight.shape) != (self.num_embeddings, self.embedding_dim):
            raise ValueError(
                f"quantised table of shape {tuple(qweight.shape)} for an embedding of "
                f"({self.num_embeddings}, {self.embedding_dim})"
            )
        self.qweight = qweight
        self._adopted = True
        for reader in readers:
            reader.qweight = qweight
        self._pending = (None, ())
        self._parameters.pop("weight", None)
        # transformers initialises what a checkpoint left empty. That is not the table,
        # but it can be a buffer beside it (Gemma's `embed_scale`).
        qweight._is_hf_initialized = True

    def __getattr__(self, name):
        # Callers ask the table for its device, dtype and shape, which the blocks
        # answer; a dense operation on them is refused by name.
        # `_adopted` and not `qweight`, which Dynamo would have to describe to look at.
        if name == "weight" and self.__dict__.get("_adopted"):
            if torch.compiler.is_compiling():
                # Dynamo cannot describe the blocks. NaN: only the description is meant.
                return torch.full((1, 1), float("nan")).expand(self.num_embeddings, self.embedding_dim)
            return self.qweight
        return super().__getattr__(name)

    def forward(self, input):
        if torch.compiler.is_compiling():
            return _quantized_embedding_op(input, self._handle)
        if self.qweight is None:
            raise RuntimeError("QuantizedEmbedding was asked to run before its table arrived.")
        return torch._C._quantized_embedding(input, self.qweight)

    def extra_repr(self):
        blocks = None if self.qweight is None else torch._C._quantized_format(self.qweight)
        return f"{self.num_embeddings}, {self.embedding_dim}, format={blocks}"


class _Report:
    """What `quantize_` did, and what it refused to do.

    A count of replacements on its own is the metric AGENTS.md §17.3 warns
    about: it goes up whether or not anything was gained. So this also carries
    the bytes on both sides and every skip with its reason, and `__str__`
    prints all three.
    """

    def __init__(self, fmt):
        self.format = fmt
        self.replaced = []
        self.shared = []  # embeddings that read the blocks of a replaced, tied layer
        self.skipped = []
        self.dense_bytes = 0
        self.quantized_bytes = 0

    @property
    def ratio(self):
        if self.quantized_bytes == 0:
            return float("nan")
        return self.dense_bytes / self.quantized_bytes

    def __str__(self):
        lines = [
            f"format={self.format} replaced={len(self.replaced)} "
            f"skipped={len(self.skipped)}",
            # Say which bytes. This counts the weights that were *replaced*,
            # and nothing else in the model shrank -- SmolLM2's embedding is
            # 113 MB that stays dense, so a reader who takes this ratio for the
            # model's is off by nearly two (3.76x here against 2.10x all-in,
            # docs/graph/QUANT2.md §8). A true number that reads as a bigger claim
            # than it supports is the failure this repository keeps paying for.
            f"replaced weight bytes {self.dense_bytes} -> {self.quantized_bytes} "
            f"({self.ratio:.2f}x); unreplaced parameters are unchanged"
            if self.replaced else "weight bytes 0 -> 0",
        ]
        if self.shared:
            lines.append(f"  reading a replaced layer's blocks: {', '.join(self.shared)}")
        reasons = {}
        for name, why in self.skipped:
            reasons.setdefault(why, []).append(name)
        for why, names in sorted(reasons.items()):
            lines.append(f"  skipped ({len(names)}): {why}")
            lines.append(f"    e.g. {names[0]}")
        return "\n".join(lines)


def quantize_(model, format="q8_0", predicate=None):
    """Replace every `nn.Linear` in `model` with a `QuantizedLinear`, in place.

    `predicate(name, module) -> bool` narrows it; the default takes all of
    them. Returns a `_Report`; the model is modified in place and also
    returned by `.model`-free convention (the caller already has it).

    **`lm_head` is not special-cased.** It is the largest single weight in a
    small model (49152 x 576 in SmolLM2-135M, 63% of the parameters) and also
    the one whose error lands directly on the logits with no further layer to
    attenuate it. Both facts are real and pull opposite ways, so the choice is
    left to `predicate` rather than made here silently -- docs/graph/QUANT2.md §5.3
    has the measurement of what skipping it costs and buys.
    """
    report = _Report(format)
    targets = []
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            if not isinstance(child, torch.nn.Linear):
                continue
            full = f"{name}.{child_name}" if name else child_name
            if predicate is not None and not predicate(full, child):
                report.skipped.append((full, "excluded by predicate"))
                continue
            targets.append((module, child_name, full, child))

    # A tied table is read from the blocks its `lm_head` got: the dense one would
    # stay alive for the embedding alone.
    tables = {}
    for name, module in model.named_modules():
        if QuantizedEmbedding.takes(module):
            tables.setdefault(id(module.weight), []).append((name, module))

    for parent, child_name, full, child in targets:
        try:
            replacement = QuantizedLinear.from_linear(child, format)
        except NotImplementedError as exc:
            report.skipped.append((full, _reason(exc)))
            continue
        setattr(parent, child_name, replacement)
        report.replaced.append(full)
        report.dense_bytes += child.weight.numel() * 4
        report.quantized_bytes += torch._C._quantized_nbytes(replacement.qweight)
        for name, table in tables.pop(id(child.weight), ()):
            QuantizedEmbedding.over(table, replacement.qweight)
            report.shared.append(name)

    # **A no-op is an error, not an empty report.** This walks `named_children`
    # and rebinds with `setattr`, so it can only replace a module that has a
    # parent -- Python gives no way to rebind the caller's own reference. Hand
    # it a bare `nn.Linear`, or one layer picked out of a model
    # (`quantize_(model.lm_head)`, which is a natural thing to try), and it
    # walks nothing, replaces nothing, and returns a report whose `replaced`
    # and `skipped` are both empty and whose `ratio` is `nan`.
    #
    # That reads as success. The caller has to notice an empty list to find out
    # otherwise, and the shape of the mistake -- reaching for one layer rather
    # than the model -- is exactly the case where they are least likely to look.
    #
    # `skipped` being non-empty is a different thing and stays quiet: the
    # predicate excluded them, or `from_linear` refused them by name, and both
    # are answers rather than silence.
    if not report.replaced and not report.skipped:
        if isinstance(model, torch.nn.Linear):
            raise ValueError(
                "quantize_ cannot replace the module it was handed, only that "
                "module's children -- rebinding the caller's own reference is "
                "not something Python allows. Assign it instead: "
                "`parent.name = QuantizedLinear.from_linear(parent.name, "
                f'"{format}")`, or pass the model that contains this layer.'
            )
        raise ValueError(
            "quantize_ found no nn.Linear to replace in "
            f"{type(model).__name__}. Nothing was quantised."
        )
    return report


def _reason(exc):
    """The refusal, shortened to its distinguishing clause.

    Kept as the message rather than an error code because the messages are the
    discovery mechanism this shim is built around (DESIGN.md §6): grouping
    skips by their text is how a new wall shows up as a new line in the report
    instead of as a number that got smaller.
    """
    text = str(exc)
    marker = "must have their last dim divisible by block size"
    if marker in text:
        return "in_features is not a multiple of the format's block size"
    return text.split("\n")[0][:120]


def storage_bytes(model):
    """`(dense, quantised)` weight bytes over the whole model.

    Counts `QuantizedLinear.qweight` through `_C._quantized_nbytes` and
    everything else through `numel() * element_size()`. It has to be counted
    this way round: `element_size()` *refuses* on a quantised tensor, because
    answering from the dtype tag would report 4 bytes per element for a weight
    that stores 0.5625 (tensor.rs, `element_size`).

    **Tied weights are counted once**, by object identity, and that is not
    bookkeeping pedantry -- it changes the answer. SmolLM2-135M has
    `tie_word_embeddings=True`, so `lm_head.weight is embed_tokens.weight` and
    the dense model is 538 MB rather than the 651 MB a naive walk reports.
    Measured: without the dedupe this function claimed 226 MB of dense weight
    for a model holding 113 MB of it.

    A quantised tied `lm_head` keeps the tie: the embedding reads its rows from
    the same blocks (`QuantizedEmbedding`), which are counted once as well.
    """
    dense = 0
    quantised = 0
    seen = set()
    for module in model.modules():
        if isinstance(module, (QuantizedLinear, QuantizedEmbedding)):
            if id(module.qweight) not in seen:
                seen.add(id(module.qweight))
                quantised += torch._C._quantized_nbytes(module.qweight)
            tensors = [p for p in module.parameters(recurse=False)]
        else:
            tensors = list(module.parameters(recurse=False)) + list(
                module.buffers(recurse=False)
            )
        for t in tensors:
            if id(t) in seen:
                continue
            seen.add(id(t))
            dense += t.numel() * t.element_size()
    return dense, quantised
