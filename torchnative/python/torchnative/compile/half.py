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

#: The largest float16. `capture.rs` looks for this clamp.
MOST = 65504.0
#: Where a compiled graph reads float16 keys and values as they are.
_DEVICES = ("cpu", "mps")
#: Where it does so only if the user asks: on `mps` no gain has been measured (#726).
_ON_REQUEST = ("mps",)
#: Models whose answers have not been compared yet with a cache in float16.
_NOT_COMPARED = ("gemma4", "gemma4_text")


def asked_type():
    """What `TORCHNATIVE_KV_FLOAT16` says, or None."""
    import torch

    return {"0": torch.float32, "1": torch.float16}.get(os.environ.get("TORCHNATIVE_KV_FLOAT16", "").strip())


def kept_type(config, dtype=None, device=None):
    """The type a `static_cache` keeps float32 keys and values in.

    `dtype`, if given. Then `TORCHNATIVE_KV_FLOAT16`: 0 is float32, 1 is float16. Then float16 on
    a processor that multiplies float16 numbers without widening them first (64-bit ARM with FEAT_FHM;
    elsewhere it is slower than float32 once a phone is hot), but float32 for a model of `_NOT_COMPARED`
    and on a device of `_ON_REQUEST`. A cache does not know its device before its first call: `plain_on`."""
    import torch

    if dtype is not None:
        if dtype not in (torch.float16, torch.float32):
            raise ValueError(f"a static cache keeps torch.float16 or torch.float32, not {dtype}")
        return dtype
    if asked_type() is not None:
        return asked_type()
    if device is not None and torch.device(device).type in _ON_REQUEST:
        return torch.float32
    half = torch._C._sdpa_decode_counters()["multiplies_float16"] and getattr(config, "model_type", None) not in _NOT_COMPARED
    return torch.float16 if half else torch.float32


@functools.cache
def half_layer():
    """The class of a layer in float16. A graph is good for the class it was traced with, so none that was
    made for a `StaticLayer` is run on it, nor the other way round."""
    import torch
    from transformers.cache_utils import StaticLayer

    class HalfStaticLayer(StaticLayer):
        #: Whether it starts in float32, for calls that no graph is for (`settle`).
        wide = False
        #: Whether nobody chose the type (`plain_on`).
        unasked = False

        def lazy_initialization(self, key_states, value_states):
            if self.unasked and key_states.device.type in _ON_REQUEST:
                self.__class__ = StaticLayer
                return self.lazy_initialization(key_states, value_states)
            if not self.wide and key_states.dtype == torch.float32 and key_states.device.type in _DEVICES:
                # Of no length: the sizes, the type and the device are all that is read.
                key_states, value_states = key_states[:, :, :0].to(torch.float16), value_states[:, :, :0].to(torch.float16)
            super().lazy_initialization(key_states, value_states)

        def update(self, key_states, value_states, *args, **kwargs):
            if not self.is_initialized:
                self.lazy_initialization(key_states, value_states)
                if type(self) is StaticLayer:
                    return self.update(key_states, value_states, *args, **kwargs)
            given = key_states.dtype
            if given == self.keys.dtype:
                return super().update(key_states, value_states, *args, **kwargs)
            half = self.keys.dtype
            key_states = key_states.clamp(-MOST, MOST).to(half)
            value_states = value_states.clamp(-MOST, MOST).to(half)
            keys, values = super().update(key_states, value_states, *args, **kwargs)
            return keys.to(given), values.to(given)

    return HalfStaticLayer


def plain_on(cache, device):
    """Before the first call on a cache, on `device`: where float16 is for those who ask, the layers of a cache
    that nobody chose the type of become plain ones, so that it finds the graphs made for these."""
    from transformers.cache_utils import StaticLayer

    if device.type in _ON_REQUEST:
        for layer in getattr(cache, "layers", ()):
            if getattr(layer, "unasked", False) and not layer.is_initialized:
                layer.__class__ = StaticLayer


def settle(cache, compiled):
    """Before a call on a cache of `static_cache` that nobody chose the type of: float16 if the call is `compiled`.

    Without a graph a layer in float16 widens its whole room for each token. So a cache that is used before the
    graphs are there starts in float32, and is turned once they are. Where two tokens are practically tied,
    the one or the other may come out. On a device that is not in `_DEVICES` it stays in float32, as it starts."""
    import torch

    if not getattr(cache, "torchnative_settles", False):
        return
    for layer in cache.layers:
        if type(layer) is not half_layer():
            continue
        layer.wide = not compiled
        if not compiled or not layer.is_initialized or layer.keys.dtype != torch.float32 or layer.keys.device.type not in _DEVICES:
            continue
        held = torch.arange(int(layer.cumulative_length), device=layer.keys.device)
        for name in ("keys", "values"):
            old = getattr(layer, name)
            new = torch.zeros(old.shape, dtype=torch.float16, device=old.device)
            new.index_copy_(2, held, old[:, :, : len(held)].clamp(-MOST, MOST).to(torch.float16))
            torch._dynamo.mark_static_address(new)
            setattr(layer, name, new)
            del old


def is_static(layer):
    """Whether this layer keeps all tokens in one preallocated buffer, of either type."""
    from transformers.cache_utils import StaticLayer

    return type(layer) is StaticLayer or type(layer) is half_layer()
