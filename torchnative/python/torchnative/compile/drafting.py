"""transformers' `generate(assistant_model=...)` on a compiled model (issue #623).

A drafter proposes some tokens, the model checks them in one call, and the cache is
cut back by the tokens that were wrong. transformers refuses to do that with a
`StaticCache`, because it cannot be cut back, and a compiled model needs one. Here it
can: the keys and values past its length are written over by the next call anyway, so
only the length changes. The loop, the drafters and all names are transformers'.
"""

import contextlib
import functools
import threading
import weakref


def wanted(model, kwargs):
    """Whether this `generate` call checks drafted tokens."""
    if kwargs.get("assistant_model") is not None:
        return True
    configs = (kwargs.get("generation_config"), getattr(model, "generation_config", None))
    asked = kwargs.get("prompt_lookup_num_tokens")
    return any(n is not None for n in (asked, *(getattr(c, "prompt_lookup_num_tokens", None) for c in configs if c)))


def _crop(cache, tokens_to_remove):
    """`Cache.crop`: take back the last `abs(tokens_to_remove)` tokens."""
    for layer in cache.layers:
        if _is_static(layer) and layer.is_initialized and tokens_to_remove:
            # In place: a graph holds on to this tensor.
            layer.cumulative_length.sub_(min(abs(int(tokens_to_remove)), int(layer.cumulative_length)))


class _CropOf:
    """`_crop` of one cache, which it does not keep alive. A bound method on the cache itself is a
    cycle: the keys and values of a finished answer, 50 MB in Gemma 4 E4B, stayed until Python's
    collector next looked, which it seldom does while graphs run (issue #623)."""

    def __init__(self, cache):
        self._cache = weakref.ref(cache)

    def __call__(self, tokens_to_remove):
        _crop(self._cache(), tokens_to_remove)

    def __deepcopy__(self, memo):
        # A copy of a cache cuts back itself. It is in `memo` before its attributes are copied.
        cache = self._cache()
        return _CropOf(memo.get(id(cache), cache))


def _is_static(layer):
    from transformers.cache_utils import StaticLayer

    return type(layer) is StaticLayer


def let_crop(cache):
    """Give a `StaticCache` whose layers keep all tokens a `crop`; whether it is one.
    On the object: a graph is good for the class it was traced with."""
    from transformers.cache_utils import StaticCache

    # A layer without keys of its own, as Gemma 4 has, brings a `crop` that does nothing.
    if type(cache) is not StaticCache or not all(_is_static(x) or hasattr(x, "crop") for x in cache.layers):
        return False
    cache.crop = _CropOf(cache)
    return True


@functools.cache
def cache_argument():
    """What transformers calls the cache in `generate` and `forward`: `cache` since 5.24, before `past_key_values`."""
    import inspect

    from transformers import GenerationMixin

    named = inspect.signature(GenerationMixin.prepare_inputs_for_generation).parameters
    return "cache" if "cache" in named else "past_key_values"


def cache_name(kwargs):
    """The name under which these arguments hold the cache: a caller may still use the old one."""
    return "cache" if kwargs.get("cache") is not None else "past_key_values"


@functools.cache
def _entering():
    from transformers.cache_utils import StaticCache

    class DraftingStaticCache(StaticCache):
        """What a `StaticCache` is while `generate` asks for its class, until it starts to draft."""

        def activate_past_recording(self, **_):  # since 5.25 with how many states a recurrent layer keeps
            self.__class__ = StaticCache

    return DraftingStaticCache


def _only_accepted(_, args, kwargs):
    """A drafter that reads the model's keys and values (Gemma 4's) gets those of accepted
    tokens. transformers leaves it one more, which here can be one that was never written.
    It works at the position of the newest token, which the model has not read yet."""
    states, positions = kwargs.get("shared_kv_states"), kwargs.get("position_ids")
    if states is None or positions is None:
        return None
    held = int(positions.flatten()[-1])
    kwargs["shared_kv_states"] = {
        kind: tuple(state[:, :, :held] for state in pair) for kind, pair in states.items()}
    return args, kwargs


def _keep_as_shape(_, args, kwargs):
    """`logits_to_keep` counts the checked tokens in a Python integer. A compile that sees
    it change takes it for a variable, and what is made of it for a graph of each size. So
    it is left out where it is all tokens, which is what a model does without it, and else,
    in a prompt with the first drafted tokens, it is their places: a tensor, as
    transformers allows, whose size may vary. One is as in a plain `generate`."""
    import torch

    ids, keep = kwargs.get("input_ids"), kwargs.get("logits_to_keep")
    if ids is None or not isinstance(keep, int) or keep < 2 or keep > ids.shape[-1]:
        return None
    if keep == ids.shape[-1]:
        return args, {name: value for name, value in kwargs.items() if name != "logits_to_keep"}
    places = torch.arange(ids.shape[-1] - keep, ids.shape[-1], device=ids.device)
    return args, {**kwargs, "logits_to_keep": places}


def _prompt_first(model, args, kwargs):
    """Where a model's last layers have no keys of their own (18 of Gemma 4 E4B's 42), transformers runs them
    for the last row of a prompt only, but not with `output_hidden_states`, which Gemma's drafter asks for, nor
    with places for `logits_to_keep` (`_keep_as_shape`). Both want the last rows alone. So the rows before them
    are read first, by a call as in a plain `generate`, and this call has the last ones."""
    import torch

    ids, keep, masks = (kwargs.get(name) for name in ("input_ids", "logits_to_keep", "attention_mask"))
    if ids is None or not isinstance(keep, int) or not 0 < keep < ids.shape[-1] or not isinstance(masks, dict):
        return None
    hidden = kwargs.get("output_hidden_states")
    if (keep == 1 and not hidden) or (hidden and not kwargs.get("return_shared_kv_states")):
        return None  # already so, or another drafter, which reads all rows
    rows = ids.shape[-1]
    if any(getattr(mask, "ndim", 0) != 4 or mask.shape[2] != rows for mask in masks.values()):
        return None

    def part(which):  # copies: a compile takes no view whose base it cannot see
        own = functools.partial(torch.clone, memory_format=torch.contiguous_format)
        out = dict(kwargs, attention_mask={kind: own(mask[:, :, which]) for kind, mask in masks.items()})
        for name in ("input_ids", "position_ids", "token_type_ids", "mm_token_type_ids", "cache_position"):
            if getattr(kwargs.get(name), "ndim", 0) and kwargs[name].shape[-1] == rows:
                out[name] = own(kwargs[name][..., which])
        return out

    first = part(slice(None, -keep))
    for name in ("output_hidden_states", "return_shared_kv_states"):
        first.pop(name, None)
    model(*args, **{**first, "logits_to_keep": 1})
    return args, part(slice(-keep, None))


def on_this_thread(hook):
    """`hook`, a forward pre-hook with `kwargs`, for the calls of the thread that is here now. The compile in the
    background shares the model and the drafter with the requests. torch enters a hook before it notes that the hook
    takes `kwargs`, so a call of another thread in between comes without them, and raised a `TypeError` there."""
    own = threading.get_ident()

    @functools.wraps(hook)
    def only_here(module, args, kwargs=None):
        return hook(module, args, kwargs) if threading.get_ident() == own else None

    return only_here


@contextlib.contextmanager
def drafting(model, cache, assistant_model):
    """Around a `generate` call with drafted tokens on `cache`, which `let_crop` accepted."""
    from transformers.cache_utils import StaticCache

    hooks = [model.register_forward_pre_hook(on_this_thread(_keep_as_shape), with_kwargs=True)]
    if getattr(model.config.get_text_config(), "num_kv_shared_layers", 0):
        hooks.insert(0, model.register_forward_pre_hook(on_this_thread(_prompt_first), with_kwargs=True, prepend=True))
    if hasattr(assistant_model, "register_forward_pre_hook"):
        hooks.append(assistant_model.register_forward_pre_hook(on_this_thread(_only_accepted), with_kwargs=True))
    cache.__class__ = _entering()
    try:
        yield
    finally:
        cache.__class__ = StaticCache
        for hook in hooks:
            hook.remove()


def unread(input_ids, kwargs):
    """`next_sequence_length` for the first call of a `generate` whose cache holds a part of
    the prompt already. With drafted tokens transformers (5.15 to 5.27) leaves it out and
    the model would read that part twice. `None` where nothing is to be put right."""
    cache = kwargs.get(cache_name(kwargs))
    if cache is None or not kwargs.get("is_first_iteration") or kwargs.get("inputs_embeds") is not None:
        return None
    if kwargs.get("next_sequence_length") is not None:
        return None
    # How long the prompt is with what is read of it. `input_ids` may be the rest only.
    positions, mask = kwargs.get("position_ids"), kwargs.get("attention_mask")
    if positions is not None:
        whole = int(positions.flatten()[-1]) + 1
    elif getattr(mask, "ndim", 0) == 2:
        whole = mask.shape[-1]
    else:
        return None
    new = whole - int(cache.get_seq_length())
    return new if 0 < new < input_ids.shape[-1] else None
