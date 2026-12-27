"""A static cache that keeps its keys and values in float16 (issue #638).

Reading the keys and values is most of what attention does in a long conversation, and in float16
that is half the bytes. A model computes in float32 as before: the layer rounds what it is given
when it writes, and gives float32 back. In a compiled graph the attention kernel reads the float16
numbers where they are, so nothing is widened as a whole.

float16 ends at 65,504. A larger key or value is kept as 65,504 and not as an infinity, which would
turn the answer into NaN. NaN stays NaN.
"""

import functools
import os
import platform

#: The largest float16. `capture.rs` looks for this clamp.
MOST = 65504.0
#: Models whose answers have not been compared yet with a cache in float16.
_NOT_COMPARED = ("gemma4", "gemma4_text")


def kept_type(config, dtype=None):
    """The type a `static_cache` keeps float32 keys and values in.

    `dtype`, if given. Then `TORCHNATIVE_KV_FLOAT16`: 0 is float32, 1 is float16. Then float16 on
    a processor whose float16 conversion was measured (64-bit ARM), but float32 for a model of
    `_NOT_COMPARED`."""
    import torch

    if dtype is not None:
        if dtype not in (torch.float16, torch.float32):
            raise ValueError(f"a static cache keeps torch.float16 or torch.float32, not {dtype}")
        return dtype
    asked = os.environ.get("TORCHNATIVE_KV_FLOAT16", "").strip()
    if asked in ("0", "1"):
        return torch.float16 if asked == "1" else torch.float32
    half = platform.machine().lower() in ("arm64", "aarch64") and getattr(config, "model_type", None) not in _NOT_COMPARED
    return torch.float16 if half else torch.float32


@functools.cache
def half_layer():
    """The class of a layer in float16. A graph is good for the class it was traced with, so none that was
    made for a `StaticLayer` is run on it, nor the other way round."""
    import torch
    from transformers.cache_utils import StaticLayer

    class HalfStaticLayer(StaticLayer):
        def lazy_initialization(self, key_states, value_states):
            if key_states.dtype == torch.float32 and key_states.device.type == "cpu":
                # Of no length: the sizes, the type and the device are all that is read.
                key_states, value_states = key_states[:, :, :0].to(torch.float16), value_states[:, :, :0].to(torch.float16)
            super().lazy_initialization(key_states, value_states)

        def update(self, key_states, value_states, *args, **kwargs):
            if not self.is_initialized:
                self.lazy_initialization(key_states, value_states)
            given = key_states.dtype
            if given == self.keys.dtype:
                return super().update(key_states, value_states, *args, **kwargs)
            half = self.keys.dtype
            key_states = key_states.clamp(-MOST, MOST).to(half)
            value_states = value_states.clamp(-MOST, MOST).to(half)
            keys, values = super().update(key_states, value_states, *args, **kwargs)
            return keys.to(given), values.to(given)

    return HalfStaticLayer


def is_static(layer):
    """Whether this layer keeps all tokens in one preallocated buffer, of either type."""
    from transformers.cache_utils import StaticLayer

    return type(layer) is StaticLayer or type(layer) is half_layer()
