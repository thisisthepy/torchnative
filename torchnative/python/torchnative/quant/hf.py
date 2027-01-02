"""`from_pretrained(..., quantization_config=TorchnativeConfig("q8_0"))`.

    from torchnative.quant import TorchnativeConfig
    m = AutoModelForCausalLM.from_pretrained(name, quantization_config=TorchnativeConfig("q8_0"))

**`dtype=torch.int8` alone, and `dtype=torch.int8` with this config.** They are
not the same question, and only the second one is ours.

*Alone* it is closed, and not by us::

    AutoModelForCausalLM.from_pretrained(name, dtype=torch.int8)
    ValueError: LlamaForCausalLM cannot be instantiated under `dtype=torch.int8`
                as it's not a floating-point dtype

That is raised by `modeling_utils.local_torch_dtype`, which guards
`torch.set_default_dtype` and is entered from `from_pretrained` *after*
`get_hf_quantizer` has already decided there is no quantizer. `get_hf_quantizer`
reads only `quantization_config` and `config.quantization_config` -- nothing in
transformers is keyed on `dtype`, so there is no public hook that a bare
`dtype=torch.int8` could reach. Opening it means editing transformers, which is
the one thing this project does not do (`docs/design/DESIGN.md` §1: a facade defeats
the reason an embedded CPython is worth having). See `docs/numerics/INT8B.md` §1.

*With this config* it is ours, because `_get_dtype` calls
`hf_quantizer.update_dtype(dtype)` before that guard is reached, so a quantizer
can widen it. `update_dtype` below accepts `torch.int8` there, reads it as a
statement about weights rather than activations, and says so. It is not honoured
literally: `docs/graph/QUANT.md` §2.1 and `docs/numerics/INT8.md` §1 close that door
independently -- candle-core 0.11's `DType` has no `I8`, at any version
including `main`, so there is no `torch.int8` *tensor* on this stack to load
into. What the caller gets is `q8_0` weights and `float32` activations, and
`model.torchnative_quantization` records that they asked for something else.

The slot transformers does provide is `quantization_config`, and it is a public
plugin API -- `transformers.quantizers.auto.register_quantizer` and
`register_quantization_config`. That is what this module fills.

**What it buys over `quantize_`.** `quantize_(model, ...)` runs after
`from_pretrained` returns, so the dense model exists in full before anything
shrinks; peak memory is the dense model no matter what format you pick. That is
survivable at 135M and self-defeating at 7B, and on-device is the premise of
this repository. `HfQuantizer._process_model_before_weight_loading` runs while
the model is still a meta-device skeleton, so the leaves can be swapped *before*
the checkpoint is read, and each weight is quantised as it comes off disk. The
dense tensor's only reference is the conversion op's local, so it is freed
immediately and the dense model is never assembled. `docs/graph/HFQUANT.md` has the
measurement.

**What it does not change.** Everything in `torchnative/quant/__init__.py`'s
docstring still holds: this is module replacement, not a dtype; a replaced leaf
is all it covers; activations stay dense; there is no calibration and no
importance matrix. This module adds a door, not a method.
"""

import re

import torch

from . import (
    FORMATS, QuantizedEmbedding, QuantizedLinear, _copy_by_handle, _quantized_embedding_op, _quantized_linear_srq_op,
    _take_handle,
)

# transformers is imported at module scope on purpose. `torchnative.quant`
# reaches this module only through its PEP 562 `__getattr__`, so a machine
# without transformers never gets here and `import torchnative.quant` keeps
# working there (`__init__.py` `__getattr__` says why).
from transformers.core_model_loading import ConversionOps
from transformers.quantizers.auto import register_quantization_config, register_quantizer
from transformers.quantizers.base import HfQuantizer
from transformers.quantizers.quantizers_utils import get_module_from_name, should_convert_module
from transformers.utils import logging
from transformers.utils.quantization_config import QuantizationConfigMixin

logger = logging.get_logger(__name__)

__all__ = ["TorchnativeConfig", "TorchnativeHfQuantizer", "QUANT_METHOD"]

QUANT_METHOD = "torchnative"

_MISSING_SHIM = (
    "torch._C has no `_quantize`. torchnative's quantisation lives in this "
    "repository's `torch._C` shim, not in upstream torch -- the import that is "
    "live is {module}. Put `python` on PYTHONPATH "
    "(docs/platform/VENDOR.md), or use a format-free load."
)


_TIED = (
    "{name}.weight is tied to a parameter that is not an nn.Embedding's table, so the "
    "checkpoint has no tensor for this layer and there is nothing to quantise before the load."
)

_TIED_WAY_OUT = (
    "Leave it in modules_to_not_convert -- that is what the default does -- or call "
    "torchnative.quant.quantize_ on the loaded model."
)

# Integer dtypes a caller may reasonably put in `dtype=` meaning "quantise the
# weights". Only `int8` is here: `q8_0` is a *signed* 8-bit block format, so
# `torch.uint8` would not be the same request and is left to the refusal below.
# There is no `torch.int8` tensor on this stack either way (docs/numerics/INT8.md §1),
# which is why this widens rather than honouring the spelling literally.
_WEIGHT_DTYPES = (torch.int8,)


_SHAPE_WAY_OUT = (
    "Either pick a format whose block size divides this width, or name these layers "
    "in TorchnativeConfig(modules_to_not_convert=[...]) to load them dense on purpose."
)


def _require_shim():
    if not hasattr(torch._C, "_quantize"):
        raise RuntimeError(_MISSING_SHIM.format(module=getattr(torch, "__file__", "?")))


def _probe_shape(fmt, in_features, _cache={}):
    """Ask the real gate whether `fmt` can hold a weight this wide.

    The block-size rule lives in `quant.rs` (`{fmt} stores {n} elements per
    block, so it must have their last dim divisible by block size`) and this
    does not restate it. It quantises a one-row tensor of the candidate width
    and lets the same refusal come back, so the check cannot drift from the
    thing it is checking -- and when a future format arrives with a block size
    nobody here has heard of, this keeps working with no edit.

    The wall is not exotic. SmolLM2-135M is 576 wide and `576 % 256 == 64`, so
    every 256-element k-quant (`q2_k` `q3_k` `q4_k` `q5_k` `q6_k`) is
    unavailable for it -- docs/graph/QUANT2.md §5.2.

    `device="cpu"` is not decoration: this runs inside `from_pretrained`'s
    `torch.device("meta")` context, and a meta probe would have no storage to
    quantise.
    """
    key = (fmt, in_features)
    if key not in _cache:
        try:
            torch._C._quantize(torch.zeros(1, in_features, device="cpu"), fmt)
            _cache[key] = None
        except NotImplementedError as exc:
            _cache[key] = str(exc)
    return _cache[key]


class TorchnativeConfig(QuantizationConfigMixin):
    """`quantization_config=` for torchnative's block-quantised linear layers.

    Args:
        format: a GGML block format, in GGUF's spelling. `FORMATS()` lists what
            the loaded build accepts. Defaults to `"q8_0"`, which is the only
            format measured to leave SmolLM2-135M's greedy generation unchanged
            (docs/graph/QUANT2.md §5.3 -- `q4_0` collapses at 29.5% relative RMS on
            the same model).
        modules_to_not_convert: layer names to leave dense, transformers'
            spelling of the choice `quantize_` leaves to its `predicate`.

            **`None` is not "convert everything".** It means transformers' own
            convention, `HfQuantizer.get_modules_to_not_convert` ->
            `get_keys_to_not_convert`, which excludes the output embedding, the
            last parameter, and every tied weight. On SmolLM2-135M that is
            `lm_head`, and the choice is not arbitrary in either direction:
            `lm_head` is 63% of the parameters and the layer whose error lands
            straight on the logits. Converted, a head tied to the embedding stays
            tied: both read the same blocks (`QuantizedEmbedding`).
            Pass `[]` to convert everything including it, or a list of names to
            choose exactly. The resolved list is recorded on the quantizer and
            reported by `model.torchnative_quantization`, so which behaviour
            ran is inspectable rather than assumed.

    Refuses an unknown format at construction rather than at load: a typo would
    otherwise surface a few gigabytes of download later, and `quant.rs` already
    refuses by name rather than picking a default.
    """

    def __init__(self, format="q8_0", modules_to_not_convert=None, **kwargs):
        self.quant_method = QUANT_METHOD
        self.format = format
        self.modules_to_not_convert = modules_to_not_convert
        for key, value in kwargs.items():
            setattr(self, key, value)
        self.post_init()

    def post_init(self):
        if not isinstance(self.format, str):
            raise ValueError(f"format must be a string, got {type(self.format).__name__}")
        _require_shim()
        known = FORMATS()
        if self.format not in known:
            raise ValueError(
                f"unknown quantisation format {self.format!r}. This build has: "
                + ", ".join(known)
            )
        if self.modules_to_not_convert is not None:
            if isinstance(self.modules_to_not_convert, str):
                raise ValueError(
                    "modules_to_not_convert is a list of names, not a single string -- "
                    f"pass [{self.modules_to_not_convert!r}]."
                )
            self.modules_to_not_convert = list(self.modules_to_not_convert)


class _QuantizeOnLoad(ConversionOps):
    """Quantise one weight as it arrives, and hand nothing back to the loader.

    Returning `{}` is the load-bearing part. transformers' default is to route
    the op's result through `set_param_for_module`, which wraps a plain tensor
    in `torch.nn.Parameter` -- and a quantised tensor must not become one
    (`QuantizedLinear`'s docstring: `parameters()` feeds optimisers and
    `_apply`/`.to()` walks buffers calling dense ops, which
    `Repr::Quantized` refuses by name). So this assigns into the module itself
    and returns an empty mapping, discarding the key from `missing_keys` so the
    loader does not then report the layer as unfilled.
    """

    def __init__(self, quantizer):
        self.quantizer = quantizer

    def convert(self, input_dict, model=None, missing_keys=None, **kwargs):
        for param_name, value in input_dict.items():
            value = value[0] if isinstance(value, list) else value
            module, _ = get_module_from_name(model, param_name)
            module.adopt(value)
            if missing_keys is not None:
                missing_keys.discard(param_name)
            self.quantizer.adopted.add(param_name)
        return {}


class TorchnativeHfQuantizer(HfQuantizer):
    """Swaps `nn.Linear` for `QuantizedLinear` before the weights land.

    The three hooks that matter:

    | hook | when | what |
    |---|---|---|
    | `_process_model_before_weight_loading` | model is a meta skeleton | replace the leaves, refuse the combinations that cannot work |
    | `get_quantize_ops` / `param_needs_quantization` | per weight, as it is read | quantise it and drop the dense tensor |
    | `_process_model_after_weight_loading` | model is loaded | check every placeholder was filled, publish the report |

    `requires_calibration` stays `False` -- every scale comes from the block it
    belongs to, so there is no calibration pass to have skipped.
    """

    requires_calibration = False

    def __init__(self, quantization_config, **kwargs):
        super().__init__(quantization_config, **kwargs)
        self.modules_to_not_convert = []
        self.converted = []
        self.skipped = []
        self.adopted = set()
        # What the caller spelled in `dtype=`, kept only when it was an integer
        # dtype we widened (see `update_dtype`). `None` means the caller asked
        # for a float dtype and got it, so there is nothing to disclose.
        self.widened_from = None
        # Recorded rather than asserted, and published on the report. The
        # claim this plugin makes is that the swap happens *before* the
        # weights exist, and a machine too noisy to measure peak RSS can still
        # check that: every weight replaced below had no storage. A post-hoc
        # swap wearing this plugin's clothes cannot make this True.
        self.swapped_before_weights = True

    # -- environment ------------------------------------------------------

    def validate_environment(self, *args, **kwargs):
        _require_shim()
        if self.pre_quantized:
            raise ValueError(
                "this checkpoint declares quant_method='torchnative', but a "
                "torchnative-quantised model cannot be serialised in the first "
                "place: `QuantizedLinear.qweight` is deliberately absent from "
                "`state_dict()` (docs/graph/QUANT2.md §4), and writing one out means "
                "writing GGUF, which this repository has no container for (§7). "
                "So there is no such checkpoint, and this config only applies to "
                "a dense one."
            )
        device_map = kwargs.get("device_map")
        if isinstance(device_map, dict):
            devices = {str(d) for d in device_map.values()}
            if devices - {"cpu"}:
                raise ValueError(
                    "torchnative quantisation is CPU-only -- candle's `QMatMul` is "
                    f"reached through the host build. Got device_map={device_map}."
                )

    def update_dtype(self, dtype):
        """Deal with `bfloat16` here rather than at the first forward.

        candle's `QMatMul::forward` takes `f32` and `f16` activations and
        nothing else (docs/graph/QUANT2.md §7, wall 4). `bfloat16` is not an exotic
        request -- it is what SmolLM2-135M's own `config.json` asks for, so it
        is the default path and not a corner. Left alone it would load fine and
        fail inside the first matmul with candle's phrasing, which names
        neither the activation dtype nor this decision.

        So it is widened to `float32` with a warning, which is the same move
        `Bnb8BitHfQuantizer.update_dtype` makes for the same reason. **The
        warning is not decoration**: widening doubles the dense remainder (on a
        tied model that is the embedding, and it is the largest thing left),
        and a reader comparing memory against a `bfloat16` dense load has to
        know the two are not the same activation dtype. Anything that is
        neither `float32`, `float16` nor `bfloat16` is refused by name instead
        of quietly widened -- a `float64` request means the caller believes
        something about this model that is not true.
        """
        if isinstance(dtype, dict) or dtype is None:
            return dtype
        if dtype == torch.bfloat16:
            logger.warning_once(
                "torchnative quantisation cannot run bfloat16 activations (candle's "
                "QMatMul accepts float32 and float16 only, docs/graph/QUANT2.md §7 wall 4), "
                "so the model is being loaded in float32 instead. Every tensor that is "
                "not replaced -- the embedding above all -- is therefore twice the size "
                "it would have been. Pass dtype=torch.float16 to avoid that."
            )
            return torch.float32
        if dtype in _WEIGHT_DTYPES:
            self.widened_from = dtype
            logger.warning_once(
                f"dtype={dtype} was read as a request about *weights*, not activations. "
                f"The weights are being quantised to "
                f"{self.quantization_config.format} by the quantization_config, which is "
                "the nearest thing this stack has to it -- there is no torch.int8 tensor "
                "here at all, because candle-core 0.11 has no I8 dtype (docs/numerics/INT8.md §1). "
                "Activations are loaded in float32, so model.dtype will report "
                "torch.float32 and not the dtype you passed; model.torchnative_quantization "
                "records what actually happened."
            )
            return torch.float32
        if dtype not in (torch.float32, torch.float16):
            raise ValueError(
                f"torchnative quantisation cannot run {dtype} activations: candle's "
                "QMatMul accepts float32 and float16 only (docs/graph/QUANT2.md §7, wall 4). "
                "Pass dtype=torch.float32 to from_pretrained."
            )
        return dtype

    # -- before the weights ------------------------------------------------

    def _process_model_before_weight_loading(self, model, **kwargs):
        config = self.quantization_config
        fmt = config.format
        gguf_formats = getattr(config, "_gguf_block_formats", None)

        skip = HfQuantizer.get_modules_to_not_convert(model, config.modules_to_not_convert)
        self.modules_to_not_convert = sorted(skip)

        tied_keys = getattr(model, "all_tied_weights_keys", None) or {}
        tied = {}
        for a, b in tied_keys.items():
            a, b = a.removesuffix(".weight"), b.removesuffix(".weight")
            tied[a], tied[b] = b, a
        modules = dict(model.named_modules())

        refused = []
        for parent_name, parent in list(model.named_modules()):
            for child_name, child in list(parent.named_children()):
                full = f"{parent_name}.{child_name}" if parent_name else child_name
                if gguf_formats and f"{full}.weight" in gguf_formats and QuantizedEmbedding.takes(child):
                    QuantizedEmbedding.pending(child)
                    self.converted.append(full)
                    continue
                if not isinstance(child, torch.nn.Linear):
                    continue
                if not should_convert_module(full, skip):
                    self.skipped.append((full, "modules_to_not_convert"))
                    continue
                if gguf_formats is not None:
                    layer_fmt = gguf_formats.get(f"{full}.weight")
                    if layer_fmt is None:
                        self.skipped.append((full, "dense in GGUF"))
                        continue
                else:
                    layer_fmt = fmt
                    why = _probe_shape(layer_fmt, child.in_features)
                    if why is not None:
                        refused.append((full, why, _SHAPE_WAY_OUT))
                        continue
                    if full in tied:
                        table = modules.get(tied[full])
                        if not QuantizedEmbedding.takes(table):
                            refused.append((full, _TIED.format(name=full), _TIED_WAY_OUT))
                            continue
                        # One tensor arrives, for the table; the head gets its blocks.
                        head = QuantizedLinear(child.in_features, child.out_features, None, child.bias, fmt)
                        setattr(parent, child_name, head)
                        QuantizedEmbedding.pending(table, fmt, [head])
                        model.all_tied_weights_keys = {
                            k: v for k, v in tied_keys.items() if f"{full}.weight" not in (k, v)
                        }
                        self.converted += [full, tied[full]]
                        continue
                if child.weight.device.type != "meta":
                    self.swapped_before_weights = False
                setattr(parent, child_name, QuantizedLinear.pending_from_linear(child, layer_fmt))
                if isinstance(getattr(model, "all_tied_weights_keys", None), dict):
                    weight_key = f"{full}.weight"
                    for k, v in list(model.all_tied_weights_keys.items()):
                        if k == weight_key or v == weight_key:
                            model.all_tied_weights_keys.pop(k, None)
                self.converted.append(full)

        if refused:
            raise ValueError(self._refusal(refused))
        if not self.converted:
            raise ValueError(
                f"quantization_config asked for {fmt} but nothing was converted in "
                f"{type(model).__name__}: {len(self.skipped)} nn.Linear excluded by "
                f"modules_to_not_convert={self.modules_to_not_convert}, and no other "
                "nn.Linear was found. A model that loads dense under a quantisation "
                "config is the failure that reads as success."
            )

    def _refusal(self, refused):
        """Refuse the load, rather than quietly leaving those layers dense.

        This is where the plugin has to differ from `quantize_`, and the reason
        is the channel and not the judgement. `quantize_` returns a `_Report`
        that groups its skips by reason, so a caller who reads it sees the wall
        by name. `from_pretrained` returns a model and nothing else, so the
        same "skip it and say so" would land in a log line beside a model that
        looks quantised and mostly is not -- for `q4_k` on a 576-wide model
        that is *every* layer. So the refusal is raised, and it names the way
        forward.
        """
        by_reason = {}
        for name, why, way_out in refused:
            by_reason.setdefault((why, way_out), []).append(name)
        lines = [
            f"format={self.quantization_config.format!r} cannot be applied to "
            f"{len(refused)} layer(s), so nothing was loaded:"
        ]
        for (why, way_out), names in sorted(by_reason.items()):
            lines.append(f"  {len(names)} layer(s), e.g. {names[0]}:")
            lines.append(f"    {why}")
            lines.append(f"    {way_out}")
        return "\n".join(lines)

    # -- during the load ---------------------------------------------------

    def param_needs_quantization(self, model, param_name, **kwargs):
        module, tensor_name = get_module_from_name(model, param_name)
        return tensor_name == "weight" and isinstance(module, (QuantizedLinear, QuantizedEmbedding))

    def get_quantize_ops(self):
        return _QuantizeOnLoad(self)

    # -- after the load ----------------------------------------------------

    def _process_model_after_weight_loading(self, model, **kwargs):
        unfilled = [
            name
            for name, module in model.named_modules()
            if isinstance(module, (QuantizedLinear, QuantizedEmbedding)) and module.qweight is None
        ]
        if unfilled:
            raise RuntimeError(
                f"{len(unfilled)} layer(s) were replaced but never received a weight "
                f"(e.g. {unfilled[0]}). The checkpoint had no tensor for them, so the "
                "model would fail at its first forward instead of here."
            )
        model.torchnative_quantization = _LoadReport(
            format=self.quantization_config.format,
            converted=list(self.converted),
            skipped=list(self.skipped),
            modules_to_not_convert=list(self.modules_to_not_convert),
            default_skips=self.quantization_config.modules_to_not_convert is None,
            swapped_before_weights=self.swapped_before_weights,
            widened_from=self.widened_from,
        )
        return model

    # -- capabilities ------------------------------------------------------

    def is_serializable(self, safe_serialization=None):
        """No. `qweight` is not in `state_dict()`, by design -- see `validate_environment`."""
        return False

    @property
    def is_trainable(self):
        """No. There is no gradient for a packed block (`QuantizedLinear`'s docstring)."""
        return False


class _LoadReport:
    """What the plugin replaced, what it left alone, and on whose say-so.

    Published as `model.torchnative_quantization`. `quantize_` returns its
    `_Report` to the caller; `from_pretrained` returns only a model, so the
    same information has to be reachable from the model or it is not reachable
    at all -- and "how many layers were replaced" is exactly the number
    AGENTS.md §17.3 warns about reading on its own.
    """

    def __init__(
        self,
        format,
        converted,
        skipped,
        modules_to_not_convert,
        default_skips,
        swapped_before_weights,
        widened_from=None,
    ):
        self.format = format
        self.converted = converted
        self.skipped = skipped
        self.modules_to_not_convert = modules_to_not_convert
        self.default_skips = default_skips
        self.swapped_before_weights = swapped_before_weights
        self.widened_from = widened_from

    def __str__(self):
        origin = (
            "transformers' default (get_keys_to_not_convert: output embedding, "
            "last parameter, tied weights)"
            if self.default_skips
            else "given by the caller"
        )
        lines = [
            f"format={self.format} converted={len(self.converted)} "
            f"left dense={len(self.skipped)}",
            f"  modules_to_not_convert={self.modules_to_not_convert} -- {origin}",
            "  every replaced leaf was swapped before its weight had storage"
            if self.swapped_before_weights
            else "  WARNING: at least one leaf was replaced after its weight existed",
        ]
        if self.widened_from is not None:
            lines.append(
                f"  caller asked for dtype={self.widened_from}; there is no such tensor on "
                f"this stack, so the weights are {self.format} and the activations are "
                "torch.float32 (model.dtype says float32)"
            )
        reasons = {}
        for name, why in self.skipped:
            reasons.setdefault(why, []).append(name)
        for why, names in sorted(reasons.items()):
            lines.append(f"  left dense ({len(names)}): {why}")
            lines.append(f"    e.g. {names[0]}")
        return "\n".join(lines)

    __repr__ = __str__


# -- Gemma's QAT checkpoints (issue #596) -----------------------------------
#
# `google/gemma-4-E4B-it-qat-mobile-transformers` stores its weights in 2, 4 and 8
# bits. transformers' `gemma` quantizer keeps them packed and unpacks a whole weight
# in every forward, which for the head of that model takes several gigabytes.
# The same integers fit into the blocks that `_C._quantized_linear` multiplies.

_ONE = 0x3C00  # 1.0 as a float16


def _q4_0_blocks(packed):
    """`(rows, columns / 2)` bytes of two 4-bit values each, as `q4_0` blocks of scale 1."""
    import numpy as np

    half = packed.reshape(-1, 2, 8)
    first, second = half[:, 0], half[:, 1]  # values 0 to 15 and 16 to 31 of a block
    blocks = np.empty((len(half), 18), np.uint8)
    blocks[:, 0], blocks[:, 1] = _ONE & 0xFF, _ONE >> 8
    blocks[:, 2::2] = (first & 0x0F) | (second << 4)
    blocks[:, 3::2] = (first >> 4) | (second & 0xF0)
    return blocks


def _q2_k_blocks(packed):
    """`(rows, columns / 4)` bytes of four 2-bit values each, as `q2_k` blocks of scale 1."""
    import numpy as np

    quarter = packed.reshape(-1, 2, 4, 8)  # a block is two groups of 128 values, which it stores 32 apart
    blocks = np.empty((len(quarter), 84), np.uint8)
    blocks[:, :16] = 0x21  # of every 16 values: scale 1, and 2 is taken off
    values = blocks[:, 16:80].reshape(-1, 2, 8, 4)
    for place in range(4):
        byte = np.zeros(quarter.shape[:2] + (8,), np.uint8)
        for part in range(4):
            byte |= ((quarter[:, :, part] >> (2 * place)) & 3) << (2 * part)
        values[:, :, :, place] = byte
    blocks[:, 16:80] = values.reshape(-1, 64)
    blocks[:, 80::2], blocks[:, 81::2] = _ONE & 0xFF, _ONE >> 8
    return blocks


def _q8_0_blocks(values):
    """`(rows, columns)` 8-bit values as `q8_0` blocks of scale 1."""
    import numpy as np

    values = values.reshape(-1, 32)
    blocks = np.empty((len(values), 34), np.uint8)
    blocks[:, 0], blocks[:, 1] = _ONE & 0xFF, _ONE >> 8
    blocks[:, 2:] = values.view(np.uint8)
    return blocks


# bits: the format that holds them, its block size, and the conversion
_GEMMA_FORMATS = {2: ("q2_k", 256, _q2_k_blocks), 4: ("q4_0", 32, _q4_0_blocks), 8: ("q8_0", 32, _q8_0_blocks)}
_ROWS_AT_ONCE = 4096


class GemmaQuantizedLinear(QuantizedLinear):
    """transformers' `gemma_quant.QuantizedLinear`, multiplying its integers in blocks.

    The blocks hold the integers of the checkpoint, exactly: their own scale is 1. The
    scale of each output is applied to the product, in float32, so no scale is rounded
    to the float16 of a block. The kernel multiplies the 8-bit integers of the input as they are.
    """

    def __init__(self, layer):
        fmt, _, self._to_blocks = _GEMMA_FORMATS[layer.num_bits]
        super().__init__(layer.in_features, layer.out_features, None, layer.bias, fmt)
        self.num_bits = layer.num_bits
        for name in ("weight", "weight_scale", "input_activation_scale", "output_activation_scale"):
            self.register_parameter(name, getattr(layer, name))

    @staticmethod
    def takes(layer):
        """Whether every row of `layer` is a whole number of blocks."""
        known = _GEMMA_FORMATS.get(layer.num_bits)
        return known is not None and layer.in_features % known[1] == 0

    def map(self, path, offset):
        """Leave the packed weight in its file: the kernel multiplies from there."""
        self.qweight = torch._C._PackedIntegers(path, offset, (self.out_features, self.in_features), self.num_bits, False)
        self.format = f"{self.num_bits} bits, in the file"
        del self._parameters["weight"]

    def adopt(self, weight):
        """Take the packed weight, some rows at a time and never unpacked."""
        import io

        if self.qweight is not None:
            raise ValueError("this layer has its weight already")
        if weight.shape != self.weight.shape:
            raise ValueError(f"a packed weight of shape {tuple(weight.shape)} for {tuple(self.weight.shape)}")
        packed = weight.detach().numpy()
        blob = io.BytesIO()
        for start in range(0, len(packed), _ROWS_AT_ONCE):
            blob.write(self._to_blocks(packed[start:start + _ROWS_AT_ONCE]))
        self.qweight = torch._C._quantized_from_blob(
            blob.getvalue(), [self.out_features, self.in_features], self.format
        )
        del self._parameters["weight"]

    def forward(self, x):
        from transformers.integrations.gemma_quant import apply_srq

        if x.dtype is torch.float32:
            return self._multiply(x)
        # transformers divides by the scale in the dtype of `x`. The kernel finds the same integers again.
        return self._multiply(apply_srq(x, self.input_activation_scale).to(torch.float32)).to(x.dtype)

    def _multiply(self, x):
        if torch.compiler.is_compiling():
            return _quantized_linear_srq_op(x, self._handle)
        return torch._C._quantized_linear_srq(
            x, self.qweight, self.input_activation_scale, self.weight_scale, self.output_activation_scale, self.bias
        )


class _MappedLinear(QuantizedLinear):
    """A layer whose dense weight stays in its file."""

    # Gemma 4 asks a layer for the dtype of its weight before it converts an image to it.
    weight = property(lambda self: self.qweight)


class _PackedTable:
    """The table of a packed embedding, unpacked only in the rows that are read.

    Gemma 4 reads `embed_tokens.weight[pad_token_id, :]` in every forward, for which
    transformers unpacks all of the table.
    """

    def __init__(self, embedding):
        self._embedding = embedding

    shape = property(lambda self: torch.Size((self._embedding.num_embeddings, self._embedding.embedding_dim)))
    dtype = property(lambda self: self._embedding.output_dtype)
    device = property(lambda self: self._embedding.embedding_scale.device)

    def __getitem__(self, index):
        row, *rest = index if isinstance(index, tuple) else (index,)
        if type(row) is not int:
            return self._whole()[index]
        values = self._embedding.rows(torch.tensor(range(self.shape[0])[row]))
        return values[tuple(rest)] if rest else values

    def _whole(self):
        return self._embedding.rows(torch.arange(self.shape[0]))

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._whole(), name)


def _tensors_in_files(model, files, conversions):
    """`{parameter: (path, offset, dtype, shape)}` of a model's safetensors files.

    `conversions` is what the loader renames the names in the files with.
    """
    import copy
    import json

    from transformers.core_model_loading import WeightRenaming, rename_source_key

    if not files or not all(str(path).endswith(".safetensors") for path in files):
        return {}
    conversions = copy.deepcopy(conversions)  # they note what they were used for
    if not all(isinstance(conversion, WeightRenaming) for conversion in conversions):
        return {}  # what is stored is not what the model holds
    names, prefix, found = model.state_dict(), model.base_model_prefix, {}
    for path in files:
        with open(path, "rb") as file:
            size = int.from_bytes(file.read(8), "little")
            header = json.loads(file.read(size))
        for key, tensor in header.items():
            if key != "__metadata__":
                name = rename_source_key(key, conversions, [], prefix, names)[0]
                found[name if name in names else key] = (
                    str(path), 8 + size + tensor["data_offsets"][0], tensor["dtype"], tuple(tensor["shape"]))
    return found


def _gemma_quantizer(base):
    """transformers' `GemmaQuantizer`, `base`, with the products done in blocks where they hold the weight."""
    from transformers.integrations import gemma_quant

    class PackedEmbedding(gemma_quant.QuantizedEmbedding):
        weight = property(_PackedTable)
        qweight = None  # the table, if it stays in its file
        __setstate__ = _copy_by_handle

        def map(self, path, offset):
            """Leave the table in its file, where a token reads one row."""
            self.qweight = torch._C._PackedIntegers(path, offset, tuple(self.weight.shape), self.num_bits)
            _take_handle(self)
            del self._parameters["embedding_quantized"]

        def rows(self, ids):
            """Rows of the table, without `scalar_embed_scale`."""
            scale = self.embedding_scale[ids]
            if self.qweight is None:
                return self._dequantize_weights(self.embedding_quantized[ids], scale)
            if torch.compiler.is_compiling():
                values = _quantized_embedding_op(ids, self._handle)
            else:
                values = torch._C._quantized_embedding(ids, self.qweight)
            scale = scale.repeat_interleave(self.embedding_dim // scale.shape[-1], dim=-1)
            return values.to(self.output_dtype) * scale.to(self.output_dtype)

        def forward(self, input_ids):
            return (self.rows(input_ids) * self.scalar_embed_scale).to(self.output_dtype)

        def adopt(self, scale):
            """Take the scales, of which a row may have several, one for each stretch of its values.

            transformers' forward applies them, but a newer loader (5.23) refuses the checkpoint for
            them: the layer is made for one. Gemma 4 E4B has 42, one for each of its layers.
            """
            rows, stretches = scale.shape
            if rows != self.num_embeddings or self.embedding_dim % stretches:
                raise ValueError(f"scales of shape {tuple(scale.shape)} for a table of {tuple(self.weight.shape)}")
            self.embedding_scale = torch.nn.Parameter(scale, requires_grad=False)
            self.embedding_scale._is_hf_initialized = True

    class TorchnativeGemmaQuantizer(base):
        def __init__(self, quantization_config, **kwargs):
            super().__init__(quantization_config, **kwargs)
            self.converted, self.left, self.adopted, self.mapped = [], [], set(), []
            self._devices = {"cpu"}
            self._model = None  # while it is loaded
            self._to_map = None  # the names of tied weights and the files, until the names in them are known

        def validate_environment(self, *args, **kwargs):
            super().validate_environment(*args, **kwargs)
            device_map = kwargs.get("device_map")
            if device_map is not None:
                places = device_map.values() if isinstance(device_map, dict) else [device_map]
                self._devices = {str(place) for place in places}

        def _process_model_before_weight_loading(self, model, **kwargs):
            super()._process_model_before_weight_loading(model, **kwargs)
            reason = None
            if self._devices != {"cpu"}:
                reason = f"the model goes to {sorted(self._devices)}, not to the CPU"
            tied = {name for pair in (getattr(model, "all_tied_weights_keys", None) or {}).items() for name in pair}
            for name, module in list(model.named_modules()):
                if type(module) is gemma_quant.QuantizedEmbedding:
                    module.__class__ = PackedEmbedding
                elif type(module) is gemma_quant.QuantizedLinear:
                    if reason or f"{name}.weight" in tied or not GemmaQuantizedLinear.takes(module):
                        self.left.append(name)
                    else:
                        model.set_submodule(name, GemmaQuantizedLinear(module))
                        self.converted.append(name)
            if self.left:
                reason = reason or "their widths, bits or a tied weight do not fit into blocks without loss"
                logger.warning(
                    f"{len(self.left)} of {len(self.left) + len(self.converted)} quantized Gemma layers run in "
                    f"transformers' own code, which unpacks the whole weight in every forward ({reason}), "
                    f"e.g. {self.left[0]}"
                )
            self._to_map = None if self._devices != {"cpu"} else (tied, kwargs.get("checkpoint_files"))
            self._model = model
            if not hasattr(base, "get_new_dtype"):
                # An older loader (5.15) does not ask that, and does not cast what is converted.
                self.pre_quantized = False

        def update_weight_conversions(self, weight_conversions, *model):  # transformers 5.23 passes the model too
            # The first place that is told all the names, with the `key_mapping` of the caller:
            # one who loads the text part of a larger model alone renames its tensors with that.
            conversions = super().update_weight_conversions(weight_conversions, *model)
            if self._to_map is not None:
                (tied, files), self._to_map = self._to_map, None
                self._map_all(self._model, tied, _tensors_in_files(self._model, files, conversions))
            return conversions

        def _map_all(self, model, tied, stored):
            for name, module in list(model.named_modules()):
                if type(module) is PackedEmbedding:
                    self._map_table(name, module, stored)
                elif type(module) is GemmaQuantizedLinear:
                    self._map_packed(name, module, stored)
                elif type(module) is torch.nn.Linear and f"{name}.weight" not in tied:
                    self._map_linear(model, name, module, stored)
            if self.mapped:
                # The loader finds these in the checkpoint and no longer in the model.
                known = set(model._keys_to_ignore_on_load_unexpected or ())
                model._keys_to_ignore_on_load_unexpected = known | {f"{re.escape(name)}$" for name in self.mapped}

        def _map_table(self, name, module, stored):
            name = f"{name}.embedding_quantized"
            path, offset, dtype, shape = stored.get(name, (None, 0, None, None))
            if (path and dtype in ("U8", "I8") and shape == tuple(module.embedding_quantized.shape)
                    and module.embedding_dim * module.num_bits % 8 == 0):
                module.map(path, offset)
                self.mapped.append(name)

        def _map_packed(self, name, module, stored):
            path, offset, dtype, shape = stored.get(f"{name}.weight", (None, 0, None, None))
            if (path and dtype in ("U8", "I8") and shape == tuple(module.weight.shape)
                    and torch._C._PackedIntegers.kernel() != "plain"):
                module.map(path, offset)
                self.mapped.append(f"{name}.weight")

        def _map_linear(self, model, name, module, stored):
            """A layer that is stored in bfloat16 and would be widened to twice its bytes."""
            path, offset, stored_as, shape = stored.get(f"{name}.weight", (None, 0, None, None))
            if path and stored_as == "BF16" and module.weight.dtype == torch.float32 and shape == tuple(module.weight.shape):
                weight = torch._C._quantized_mapped(path, offset, shape, "bf16", False)
                model.set_submodule(
                    name, _MappedLinear(module.in_features, module.out_features, weight, module.bias, "bf16"))
                self.mapped.append(f"{name}.weight")

        def get_quantize_ops(self):
            return _QuantizeOnLoad(self)

        def param_needs_quantization(self, model, param_name, **kwargs):
            module, tensor_name = get_module_from_name(model, param_name)
            return (tensor_name == "weight" and isinstance(module, GemmaQuantizedLinear)
                    or tensor_name == "embedding_scale" and isinstance(module, PackedEmbedding))

        def get_new_dtype(self, converter, param, dtype):
            # The loader gives an operation only to tensors that a quantizer makes out of
            # a dense checkpoint, and casts those to the dtype of the model. This is
            # where it asks about each tensor of a quantized checkpoint before it reads it.
            if self.param_needs_quantization(self._model, converter.target_patterns[0]):
                converter.quantization_operation = self.get_quantize_ops()
                return None
            return super().get_new_dtype(converter, param, dtype)

        def _process_model_after_weight_loading(self, model, **kwargs):
            self._model = None
            self.pre_quantized = True
            missing = [name for name in self.converted if model.get_submodule(name).qweight is None]
            if missing:
                raise RuntimeError(f"the checkpoint has no weight for {len(missing)} quantized layers, e.g. {missing[0]}")
            return super()._process_model_after_weight_loading(model, **kwargs)

        @property
        def is_serializable(self):
            return not (self.converted or self.mapped)  # those are not in `state_dict()`

    return TorchnativeGemmaQuantizer


def _register_gemma():
    """Take over transformers' `gemma` quantizer, where there is one and this torch has the block products."""
    from transformers.quantizers.auto import AUTO_QUANTIZER_MAPPING

    base = AUTO_QUANTIZER_MAPPING.get("gemma")
    if base is None or not hasattr(torch._C, "_quantized_from_blob") or base.__name__ == "TorchnativeGemmaQuantizer":
        return
    AUTO_QUANTIZER_MAPPING["gemma"] = _gemma_quantizer(base)


def _register():
    """Put the name in transformers' tables. Idempotent, and inert until used.

    `register_quantizer` raises on a duplicate name, which is right for a
    registry and wrong for a module that may be imported twice under different
    paths (this package is reached both as `torchnative.quant.hf` and, in the
    vendored tree, through a `PYTHONPATH` that can differ per process). The
    guard checks the table rather than a module-level flag for that reason.

    Registering changes no default. `AutoHfQuantizer.from_config` dispatches on
    `quantization_config.quant_method`, so nothing reaches this quantizer
    unless a `TorchnativeConfig` was passed; a load that never mentions
    torchnative behaves exactly as it did before this import.
    """
    from transformers.quantizers.auto import AUTO_QUANTIZATION_CONFIG_MAPPING, AUTO_QUANTIZER_MAPPING

    if QUANT_METHOD not in AUTO_QUANTIZATION_CONFIG_MAPPING:
        register_quantization_config(QUANT_METHOD)(TorchnativeConfig)
    if QUANT_METHOD not in AUTO_QUANTIZER_MAPPING:
        register_quantizer(QUANT_METHOD)(TorchnativeHfQuantizer)


_register()
_register_gemma()
