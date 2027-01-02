"""A model that answers at once and gets faster when its graphs are ready (issue #582).

Compiling takes seconds, on a phone tens of seconds, and a request should not
wait for it. `in_background(model)` returns a second model on the same weights.
A thread compiles it by running short `generate` calls of its own. A call from
any other thread that has no graph yet runs uncompiled: it neither waits nor
starts a compile, so a shape the thread did not foresee costs speed and nothing
else.

The two would share the cores: on a phone an answer during the compile took five
times as long per token. So the thread rests while a call runs (`_GiveWay`).
"""

import contextlib
import copy
import functools
import logging
import sys
import threading
import time

from .drafter import _HELD, CompiledDrafter
from .drafting import cache_argument, cache_name, let_crop, on_this_thread, unread
from .half import asked_type, half_layer, is_static, kept_type, plain_on, settle

logger = logging.getLogger(__name__)

#: So many calls in a row without a graph are worth a line in the log (`_say_uncompiled`).
_UNCOMPILED = 16

# Prompt lengths and rooms of the cache. A size seen to change becomes symbolic, and
# one graph then serves every length and room: the first two pairs. The graph is
# recorded once for each pair it runs with, and from the four corners of a rectangle
# and one more record off their diagonals to check them, the replay makes all others (issue #586). So a
# caller's own sizes are never recorded, which in a room of 40,960 took gigabytes.
_PROMPTS = ((5, 64), (9, 96), (13, 96), (9, 128), (13, 128), (20, 160))
# New tokens of a turn with a drafter. Near the end it drafts fewer: with 4 the first check
# has at most three tokens, with 3 two. So for each room the number of tokens in a check is
# seen to change, whatever is accepted (issue #623). With 2 the last check has one token.
_DRAFTED = (9, 4, 3)
# At least so many tokens are drafted during the compile, whatever the drafter is set to. With two, a
# check has two or three tokens, and a third length is what shows that records hold for all (#639). Not more than three:
# transformers 5.15.1 fails in the drafter's own `generate` when four are wrong.
_DRAFTS = 3


# How long after a call the thread still waits: the next token's call follows at once.
_LINGER = 0.05
# The longest one compile rests in all. Under calls that never end it must still finish.
_PATIENCE = 60.0

_resting = {}  # thread id -> the `_GiveWay` of the compile that thread runs


class _TraceLock:
    """Dynamo's `compile_lock`, which also knows who waits for it.

    A compiling thread rests with this lock held: another trace must not start in the
    middle of its own. So it does not rest while a foreground compile waits. That may be
    part of the very call it rests for."""

    def __init__(self, lock):
        self._lock, self._count, self.waiting = lock, threading.Lock(), 0

    def acquire(self, blocking=True, timeout=-1):
        if self._lock.acquire(blocking=False):
            return True
        if not blocking:
            return False
        if threading.get_ident() in _resting:  # it can wait as long as the other rests
            return self._lock.acquire(timeout=timeout)
        self._add(1)
        try:
            for gate in list(_resting.values()):
                gate.wake()
            return self._lock.acquire(timeout=timeout)
        finally:
            self._add(-1)

    def _add(self, n):
        with self._count:
            self.waiting += n

    def release(self):
        self._lock.release()

    __enter__ = acquire

    def __exit__(self, *_):
        self.release()


@functools.cache
def _trace_lock():
    from torch._dynamo import convert_frame

    convert_frame.compile_lock = lock = _TraceLock(convert_frame.compile_lock)
    return lock


class _GiveWay:
    """Counts the calls that are running, and holds the compiling thread while there are any."""

    def __init__(self):
        self._idle = threading.Condition()
        self._running, self._ended, self._left = 0, float("-inf"), _PATIENCE
        self._over = False

    def __enter__(self):
        with self._idle:
            self._running += 1

    def __exit__(self, *_):
        with self._idle:
            self._running -= 1
            self._ended = time.monotonic()
            self._idle.notify_all()

    def rest(self):
        """In the compiling thread, between two pieces of work."""
        if not self._running and time.monotonic() - self._ended >= _LINGER:
            return
        with self._idle:
            while not self._over and self._left > 0 and not _trace_lock().waiting:
                now = time.monotonic()
                wait = None if self._running else _LINGER - (now - self._ended)
                if wait is not None and wait <= 0:
                    return
                self._idle.wait(self._left if wait is None else wait)
                self._left -= time.monotonic() - now

    def wake(self):
        """Look again whether to rest."""
        with self._idle:
            self._idle.notify_all()

    def end(self):
        """Rest no more."""
        with self._idle:
            self._over = True
            self._idle.notify_all()


@functools.cache
def _rest_between_steps():
    """Let a compiling thread rest at each bytecode instruction it traces and each
    guard it builds, which is where most of a compile goes. Other threads and
    foreground compiles pass through."""
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch._guards import Guard

    def resting(work):
        @functools.wraps(work)
        def rest_and_work(*args, **kwargs):
            if _resting and (gate := _resting.get(threading.get_ident())) is not None:
                gate.rest()
            return work(*args, **kwargs)

        return rest_and_work

    InstructionTranslatorBase.step = resting(InstructionTranslatorBase.step)
    Guard.create = resting(Guard.create)


class _OnThisThread:
    """True for the thread that made it."""

    def __init__(self):
        self._thread = threading.get_ident()

    def __bool__(self):
        return threading.get_ident() == self._thread


@functools.cache
def _compiling_for_itself():
    """Let `torch.compiler.is_compiling()` be true for a compiling thread only. Dynamo sets it for the whole
    process, and what a caller runs meanwhile would take the ways of a trace: `kernels`, which transformers'
    layers are wrapped in since 5.24, then writes into a variable that the trace has just read.

    The name is private to torch: without it the compile goes on as torch has it, with one line in the log."""
    import torch

    session = getattr(torch.compiler, "_compile_session_context", None)
    if session is None:
        logger.warning("this torch marks a compile in a way that is not known here; "
                       "a caller during the compile may spoil it, and the model then runs uncompiled")
        return

    @contextlib.contextmanager
    @functools.wraps(session)
    def of_this_thread():
        with session():
            if threading.get_ident() in _resting:
                torch.compiler._is_compiling_flag = _OnThisThread()
            yield

    torch.compiler._compile_session_context = of_this_thread


@functools.cache
def _leaving_the_seed():
    """Let a compiling thread leave torch's random state alone. Dynamo saves it before each trace and puts it back
    after it, and a `torch.manual_seed` or a draw of a caller in between was undone (#688). This thread's own calls
    are greedy, so there is nothing to put back.

    Dynamo asks for `torch.random.set_rng_state` by that name each time. `torch.set_rng_state` stays torch's own."""
    import torch

    put_back = torch.random.set_rng_state

    @functools.wraps(put_back)
    def set_rng_state(new_state):
        if threading.get_ident() not in _resting:
            put_back(new_state)

    torch.random.set_rng_state = set_rng_state


# The room a cache starts with; it doubles from there.
_FIRST_ROOM = 1024


def _layer_class(config, dtype=None, device=None):
    """What a `static_cache` is made of."""
    import torch
    from transformers.cache_utils import StaticLayer

    return half_layer() if kept_type(config, dtype, device) == torch.float16 else StaticLayer


def static_cache(config, max_cache_len, dtype=None):
    """transformers' `StaticCache` for `generate` with a compiled model, with room for
    `max_cache_len` tokens and at least for a sliding window.

    **It starts small.** transformers makes a mask of prompt times room before each call.
    2,000 tokens in a room of 40,960 are 80 MB for each step of making it. So the
    room doubles when the tokens need it, up to `max_cache_len`. `generate` of a model
    from `in_background` does that, compiled or not; another model finds the first room only.

    **A sliding layer keeps all tokens**, as the others do, and the mask, which
    transformers makes either way, keeps to the window. transformers' own gives such a
    layer a buffer as long as the window and counts its tokens with a Python integer. A
    graph is good for one value of it, so each token needed a graph of its own. The
    answers are the same. The cache can also be cut back, after the window is full too:
    `cache.crop(-n)` takes back the last `n` tokens, as in transformers' other caches.

    A model whose last layers share keys and values (Gemma 4) computes those layers for
    the last token of a prompt only, but not in a prompt that starts an empty static
    cache. `generate` of a model from `in_background` does it there too (`_spell_out`); for
    another model, feed the first token of such a prompt in a call of its own.

    **float32 keys and values are kept in float16** on the CPU of 64-bit ARM (on `mps` only if you ask, with
    `dtype=torch.float16` or `TORCHNATIVE_KV_FLOAT16=1`), which halves the memory of a
    conversation and what attention reads of it. A cache that `generate` of a model from
    `in_background` uses before the graphs are there is in float32 until then. `dtype=torch.float32` or `TORCHNATIVE_KV_FLOAT16=0`
    keeps them as they are; `half.kept_type` has the whole rule."""
    from transformers.cache_utils import StaticCache, StaticLayer, StaticSlidingWindowLayer

    limit = max(max_cache_len, _longest_window(config))
    room = min(limit, max(_FIRST_ROOM, _longest_window(config)))
    cache = StaticCache(config=config, max_cache_len=room)
    kind = _layer_class(config, dtype)
    cache.layers = [kind(room) if type(layer) in (StaticLayer, StaticSlidingWindowLayer) else layer for layer in cache.layers]
    if dtype is None and asked_type() is None:
        for layer in cache.layers:
            if type(layer) is half_layer():
                layer.unasked = True
    cache.torchnative_most = limit
    cache.torchnative_settles = dtype is None
    let_crop(cache)
    return cache


def _make_room(cache, length):
    """Let a `static_cache` have room for `length` tokens in all, and for one more if it may grow so far:
    the graph is not good for a prompt that is exactly as long as the room (#622)."""
    import torch

    most = getattr(cache, "torchnative_most", 0)
    layers = [layer for layer in getattr(cache, "layers", ()) if is_static(layer)]
    if not layers or not layers[0].max_cache_len < min(length + 1, most):
        return
    room = layers[0].max_cache_len
    while room <= length:
        room *= 2
    room = min(room, most)
    for layer in layers:
        layer.max_cache_len = room
        if not layer.is_initialized:
            continue
        # `index_copy_` copies whole rows. `copy_` into a slice takes five times as long, and all
        # layers are copied between two tokens of an answer (#622).
        held = torch.arange(int(layer.cumulative_length), device=layer.keys.device)
        for name in ("keys", "values"):
            old = getattr(layer, name)
            new = torch.zeros((*old.shape[:2], room, old.shape[3]), dtype=old.dtype, device=old.device)
            new.index_copy_(2, held, old[:, :, : len(held)])
            torch._dynamo.mark_static_address(new)
            setattr(layer, name, new)
            del old


def check_room(cache, rows, whole=False):
    """Refuse `rows` more tokens than a static cache has room for, before anything is written: else
    `index_copy_` names an index and a dimension. `whole`: `rows` counts the held tokens too."""
    layer = next((layer for layer in getattr(cache, "layers", ()) if is_static(layer)), None)
    if layer is None:
        return
    room, held = layer.max_cache_len, 0
    # On another device the count would be waited for, at each token.
    if not whole and layer.is_initialized and layer.cumulative_length.device.type == "cpu":
        held = int(layer.cumulative_length)
    if held + rows <= room:
        return
    most = getattr(cache, "torchnative_most", room)
    wanted = f"{held + rows} tokens do not fit into this cache" + (f", which holds {held}" if held else "")
    if most > room:
        hint = (f"it has room for {room} now and may grow to {most}, but only in `generate` of a model from "
                "`torchnative.compile.in_background`. Read the prompt with that, or use transformers' `StaticCache`")
    else:
        hint = f"it has room for {room}. Make it larger: `max_cache_len` of at least {held + rows}, and the tokens of the answer"
    raise ValueError(f"{wanted}: {hint}.")


def _note_sizes(seen, layers):
    """What an engine calls while it is `watching`: write into `seen` the sizes of a call's
    tensors, as Dynamo would, and into `layers` what the keys and values of a cache are.

    Dynamo makes a size a variable once it has seen two values of it. So it compiled
    each graph for the sizes of the first prompt, and again for all sizes (issue #611).
    Two short prompts that run uncompiled show it the sizes beforehand."""
    import torch
    from torch._dynamo.pgo import CodeId, FrameStateSizeEntry

    def note(code, closure, frame_locals):
        state = seen[CodeId.make(code, closure)].automatic_dynamic
        found = {f"L[{name!r}]": value for name, value in frame_locals.items()}
        held = [(name, value) for name, value in found.items() if type(value) is dict]
        for name, value in held:  # `kwargs`, and in it a mask, or keys and values, for each kind of layer
            inside = {f"{name}[{key!r}]": item for key, item in (value.items() if type(value) is dict else enumerate(value))}
            found.update(inside)
            held += [(key, item) for key, item in inside.items() if type(item) in (dict, tuple)]
        for name, value in list(found.items()):
            for i, layer in enumerate(getattr(value, "layers", ()) if hasattr(value, "get_seq_length") else ()):
                if is_static(layer) and layer.is_initialized:
                    found.update({f"{name}.layers[{i}].{part}": getattr(layer, part) for part in ("keys", "values", "max_cache_len")})
                    layers[i] = [(*x.shape[:2], 0, x.shape[3], x.dtype, x.device) for x in (layer.keys, layer.values)]
        for name, value in found.items():
            if isinstance(value, torch.Tensor):
                state[name] |= FrameStateSizeEntry.make_size(tuple(value.shape))
                if value._base is not None:
                    state[f"{name}._base"] |= FrameStateSizeEntry.make_size(tuple(value._base.shape))
            elif name.endswith(".max_cache_len"):
                state[name] |= FrameStateSizeEntry.make_scalar(value)

    return note


def _start(cache, layers):
    """Give an unused cache its keys and values before the first call, as that call would. So a
    prompt that starts a cache runs from the graph of one that goes on in it."""
    import torch

    mine = [(i, layer) for i, layer in enumerate(getattr(cache, "layers", ())) if is_static(layer)]
    if not mine or [i for i, _ in mine] != sorted(layers) or any(layer.is_initialized for _, layer in mine):
        return
    for i, layer in mine:
        layer.lazy_initialization(*(torch.zeros(shape, dtype=dtype, device=device) for *shape, dtype, device in layers[i]))


def _spell_out(masks, rows, room):
    """The masks of `generate` with the ones transformers left out. For a prompt on an empty cache it may give
    None and rely on SDPA's `is_causal`. But Gemma 4 then runs all prompt rows through the layers that
    borrow their keys and values (18 of E4B's 42), where the last row is enough: it takes that row only
    where there is a mask to take it from. The answer of a layer is the same bits with either."""
    import torch

    given = next((mask for mask in masks.values() if mask is not None), None)
    batch, device, dtype = (given.shape[0], given.device, given.dtype) if given is not None else (1, None, torch.bool)
    seen = torch.arange(room, device=device) <= torch.arange(rows, device=device)[:, None]
    if dtype != torch.bool:
        seen = torch.zeros(seen.shape, dtype=dtype, device=device).masked_fill(~seen, torch.finfo(dtype).min)
    # Of its own, as transformers' masks are: for a view Dynamo makes a graph that no later prompt takes.
    whole = seen.new_empty((batch, 1, rows, room)).copy_(seen)
    return {kind: whole if mask is None else mask for kind, mask in masks.items()}


def _with_room(prepare, background=None, borrows=False):
    """`prepare_inputs_for_generation`, which makes the mask, after the cache has room for the coming tokens
    and, once `background` knows how they look, its keys and values. `borrows`: the model has layers without keys
    and values of their own (`_spell_out`).
    Not in the cache's class: a graph is good for the classes it was traced with, and a plain
    `StaticCache` is to find the same graphs."""
    @functools.wraps(prepare)
    def prepare_inputs_for_generation(input_ids, *args, **kwargs):
        cache = kwargs.get(cache_name(kwargs))
        if cache is not None:
            mask = kwargs.get("attention_mask")
            length = mask.shape[-1] if getattr(mask, "ndim", 0) == 2 else 0
            _make_room(cache, max(input_ids.shape[-1], length))
            check_room(cache, input_ids.shape[-1], whole=True)
            if background is not None:
                plain_on(cache, background.model.device)
                layers = background.layers_for(cache) if input_ids.shape[0] == 1 else None
                compiled = bool(layers) and background.serves(cache)
                settle(cache, compiled)
                if compiled:
                    _start(cache, layers)
            if (new := unread(input_ids, kwargs)) is not None:
                kwargs["next_sequence_length"] = new
        rows = kwargs.get("next_sequence_length")
        away = background is not None and input_ids.device != background.model.device and bool(getattr(cache, "layers", None))
        if away and hasattr(rows, "device"):  # what a static cache counts in
            rows = kwargs["next_sequence_length"] = int(rows)
        counted = away and hasattr(cache, "get_query_offset") and kwargs.get("inputs_embeds") is None and all(map(is_static, cache.layers))
        with _counted(
            cache, rows or input_ids.shape[-1], kwargs.get("is_first_iteration", False), kwargs.get("attention_mask"),
        ) if counted else contextlib.nullcontext():
            inputs = prepare(input_ids, *args, **kwargs)
        masks = inputs.get("attention_mask")
        ids = next((inputs[name] for name in ("input_ids", "inputs_embeds") if inputs.get(name) is not None), None)
        if away and ids is not None and inputs.get("input_ids") is ids:
            # A quantised table is read on the CPU, and would ask the GPU for the ids.
            _known_ids(ids, input_ids[:, -ids.shape[1]:])
        if isinstance(masks, dict) and ids is not None:
            # With the token ids on the CPU and the model elsewhere, transformers (5.15) makes the masks on the CPU
            # and moves the tensors of a call to the model, but not the ones inside a dict.
            # A view as they are there: a graph is good for a mask that is one.
            masks = inputs["attention_mask"] = {
                kind: mask if mask is None or mask.device == ids.device else mask.to(ids.device).expand(mask.shape)
                for kind, mask in masks.items()
            }
        if borrows and getattr(cache, "is_compileable", False) and isinstance(masks, dict) and None in masks.values():
            rows = next((inputs[name].shape[1] for name in ("input_ids", "inputs_embeds") if inputs.get(name) is not None), 1)
            if rows > 1:
                inputs["attention_mask"] = _spell_out(masks, rows, cache.get_max_length())
        return inputs

    return prepare_inputs_for_generation


def _known_ids(there, here):
    import torch

    if there.device != here.device:
        torch._C._known_ids(there, here)


@contextlib.contextmanager
def _counted(cache, rows, first, mask):
    """Tell transformers how many tokens `cache` holds, for the mask of the next `rows`, without asking the GPU.

    A static layer counts in a tensor beside its keys. With the mask made on the CPU each step would read it
    back. So it is read at the start of an answer and counted here from then on. Where the 2-D mask
    does not say the same length, or `_crop` has taken tokens back, it is read again."""
    held = None if first else getattr(cache, "torchnative_held", None)
    whole = mask.shape[-1] if getattr(mask, "ndim", 0) == 2 else None
    if held is None or held + rows != whole:
        held = int(cache.get_seq_length())
    cache.get_query_offset = lambda *_, **__: held
    try:
        yield
    finally:
        del cache.get_query_offset
    cache.torchnative_held = held + rows


def _steps_on_the_cpu(model, args, kwargs):
    """The arguments of a `generate` call with the token ids on the CPU, and where they were; or the same and None.

    On a GPU everything between two steps is small integer work (the mask, the stop test, the ids so far),
    and the GPU waited for it and for the CPU's reads: 3 of 14 ms a token (#724). transformers keeps that
    where the ids are, and moves to the model what it needs.

    Only where the caller cannot notice: not with code of theirs that gets the ids or scores. Who
    passes ids on the CPU gets this for that too. A sampled token comes from the CPU's generator either way."""
    import torch

    config = kwargs.get("generation_config") or getattr(model, "generation_config", None)

    def asks(name):
        value = kwargs.get(name)
        return value if value is not None else getattr(config, name, None)

    names = ("inputs", "input_ids", "attention_mask", "position_ids", "token_type_ids")
    ids = next((x for x in (*args[:1], kwargs.get("inputs"), kwargs.get("input_ids")) if x is not None), None)
    if (
        not isinstance(ids, torch.Tensor) or ids.is_floating_point() or ids.device.type == "cpu" or ids.device != model.device
        or len(args) > 1  # a config, processors or criteria by place
        or asks("return_dict_in_generate") or (asks("num_beams") or 1) > 1
        or asks("guidance_scale") not in (None, 1)  # a processor that calls the model with the ids
        or any(kwargs.get(name) for name in (
            "logits_processor", "stopping_criteria", "prefix_allowed_tokens_fn", "custom_generate", "synced_gpus"))
        or any(isinstance(value, torch.Tensor) for name, value in kwargs.items() if name not in names)
        or getattr(model.config, "is_encoder_decoder", False)
    ):
        return args, kwargs, None
    cpu = lambda x: x.cpu() if isinstance(x, torch.Tensor) else x  # noqa: E731
    return tuple(map(cpu, args)), {k: cpu(v) if k in names else v for k, v in kwargs.items()}, ids.device


def _longest_window(config):
    """The tokens the longest sliding layer looks back on; 0 without such a layer."""
    from transformers.cache_utils import StaticCache, StaticSlidingWindowLayer

    # With endless room a sliding layer's buffer is its window. Nothing is allocated yet.
    layers = StaticCache(config=config, max_cache_len=sys.maxsize).layers
    return max((layer.max_cache_len for layer in layers if type(layer) is StaticSlidingWindowLayer), default=0)


def _twin(model):
    """A copy of the modules and the config on the same tensors.

    Its own config, because another user of `model` may switch the attention
    there while this one is being traced."""
    import torch

    memo = {}
    for module in model.modules():
        for value in list(module._parameters.values()) + list(module._buffers.values()) + list(vars(module).values()):
            if isinstance(value, torch.Tensor):
                memo[id(value)] = value
    return copy.deepcopy(model, memo)


def _eager(drafter):
    """`drafter` with settings of its own, for at least `_DRAFTS` tokens at a time."""
    if drafter is None:
        return None
    eager = copy.copy(drafter)
    eager.generation_config = config = copy.deepcopy(drafter.generation_config)
    config.num_assistant_tokens = max(getattr(config, "num_assistant_tokens", None) or 0, _DRAFTS)
    config.num_assistant_tokens_schedule, config.assistant_confidence_threshold = "constant", 0
    return eager


class BackgroundCompile:
    """The state of one `in_background` call: `ready`, `error`, `wait()`, `busy()`, `stop()`.

    A graph is good for one class of cache layers. The thread makes the set of graphs for the caches
    of `static_cache`. When `generate` is given a cache in the other type, as a `StaticCache` of transformers is
    beside float16, a second set is made in the same way (`layers_for`), and one that no call has
    used by then is let go. So a program pays for the types it uses."""

    def __init__(self, model, engine, assistant_model=None, cache_dir=None):
        self.model, self.engine, self.assistant_model, self.cache_dir = model, engine, assistant_model, cache_dir
        self.drafter = _eager(assistant_model)
        self.compiled_drafter = None  # `drafter.CompiledDrafter` of a drafter that has one
        self.kept = False  # whether the graphs were read from `cache_dir`
        self.error = None
        # The class of the layers -> layer -> the shape, dtype and device of its keys and values (`_note_sizes`).
        self.sets = {}
        self._making = _layer_class(model.config.get_text_config(decoder=True), device=model.device)  # the set the thread is at
        self._asked = [self._making]  # those it comes to next
        self._made, self._used, self._failed = {}, set(), set()  # class -> its entries in the engine; classes
        self._lock = threading.Lock()  # of the above
        self._done, self._stop = threading.Event(), threading.Event()
        self._passed, engine.passed = (0, -1), self._say_uncompiled  # calls without a graph in a row, and the hits before them
        self._new_thread()

    def serves(self, cache):
        """Whether there are graphs for such a cache now, or this thread is making them."""
        kind = next((type(layer) for layer in cache.layers if is_static(layer)), None)
        return self.engine.translator == threading.get_ident() or (self.ready and kind in self._made)

    def _new_thread(self):
        self._gate = self.engine.gate = _GiveWay()
        self._thread = threading.Thread(target=self._run, name="torchnative-compile", daemon=True)

    def layers_for(self, cache):
        """What is known of the keys and values of such a cache, or None. A call from outside with a cache
        that no graphs are for has them made."""
        if self.engine.translator == threading.get_ident():
            return self.sets.get(self._making)
        held = [layer for layer in getattr(cache, "layers", ()) if type(layer).__name__ != "DummyLayer"]
        if len(kinds := {type(layer) for layer in held}) != 1 or not is_static(held[0]):
            return None
        (kind,) = kinds
        with self._lock:
            self._used.add(kind)
            if not (kind in self.sets or kind in self._asked or kind in self._failed or self._stop.is_set()):
                self._asked.append(kind)
                if self._done.is_set():
                    self._done.clear()
                    self._new_thread()
                    self._thread.start()
            return self.sets.get(kind)

    @property
    def ready(self):
        """Whether there are graphs. False after a failure, which `error` holds."""
        return bool(self._made) and not self._stop.is_set()

    def wait(self, timeout=None):
        """Wait for the end of the compile; whether the graphs are there."""
        self._done.wait(timeout)
        return self.ready

    def _say_uncompiled(self):
        """After `_UNCOMPILED` calls in a row that no graph took, though there are graphs, say so in the log, once."""
        if not self.ready or not self._done.is_set():
            return
        count, hits = self._passed
        now = self.engine.stats["hit"]
        self._passed = count, hits = (count + 1 if hits == now else 1), now
        if count == _UNCOMPILED:
            self.engine.passed = None
            logger.warning("the last %d calls of the model ran uncompiled: none of its compiled graphs fits them. They are "
                           "for `generate` of one sequence with a cache of `torchnative.compile.static_cache`", count)

    def busy(self):
        """A context in which the compile rests, for work it cannot see: calls of the
        returned model are seen, those of the model it was made from are not."""
        return contextlib.nullcontext() if self._done.is_set() else self._gate

    def stop(self):
        """Compile no further than the graph being made, and let go of the graphs,
        which hold the weights. The model runs uncompiled from here on."""
        self._stop.set()
        self._gate.end()
        if self._done.is_set():
            self._drop()

    def _drop(self):
        from . import _all_engines

        for engine in self._engines():
            engine.kept = None
            engine.entries.clear()
            engine.frame_state.clear()
            if engine in _all_engines:
                _all_engines.remove(engine)

    def _engines(self):
        return [self.engine] + ([self.compiled_drafter.engine] if self.compiled_drafter is not None else [])

    def _run(self):
        me = threading.get_ident()
        try:
            _rest_between_steps()
            _compiling_for_itself()
            _leaving_the_seed()
            _resting[me] = self._gate
            self.engine.translator = me
            while self._next():
                self._make()
        except BaseException:
            self._finish()
            raise
        finally:
            _resting.pop(me, None)

    def _next(self):
        """Go to the next set that is asked for; without one, the thread ends."""
        with self._lock:
            if self._asked and not self._stop.is_set():
                self._making = self._asked.pop(0)
                self.sets[self._making] = {}
                return True
            self._finish()
            return False

    def _finish(self):
        for engine in self._engines():
            engine.translator, engine.gate = -1, None  # no thread has this id
        self._done.set()
        if self._stop.is_set():
            self._drop()

    def _make(self):
        """The graphs for one class of layers: from their file, or compiled."""
        import torch

        kind = self._making
        before = {id(entry) for entry in self._entries()}
        try:
            folder = self._folder()
            if folder is None or not self._read(folder):
                if self._made:
                    torch._dynamo.config.recompile_limit += 8  # for this thread: the first set stays beside it
                with torch.no_grad():
                    self._compile(torch)
                    if folder is not None and not self._stop.is_set():
                        self._keep(torch, folder, before)
        except Exception as error:  # the model goes on uncompiled
            logger.warning("compiling in the background failed; the model runs uncompiled%s: %s",
                           f" with a cache of {kind.__name__}" if self._made else "", error)
            with self._lock:
                self.error = None if self._made else error
                self._failed.add(kind)
                self._forget(kind, [entry for entry in self._entries() if id(entry) not in before])
            return
        with self._lock:
            self._made[kind] = [entry for entry in self._entries() if id(entry) not in before]
            for other in [k for k in self._made if k is not kind and k not in self._used]:
                self._forget(other, self._made.pop(other))

    def _forget(self, kind, entries):
        """Let a set of graphs go. Its file stays, and it is made again when a call needs it."""
        gone = {id(entry) for entry in entries}
        with self.engine._ordering:
            for code, held in self.engine.entries.items():
                held[:] = [entry for entry in held if id(entry) not in gone]
        if self.engine.kept is not None:
            self.engine.kept.sets.pop(kind, None)
        self.sets.pop(kind, None)

    def _entries(self):
        return [entry for held in list(self.engine.entries.values()) for entry in tuple(held)]

    def _compile(self, torch):
        self._watch(torch)
        for at, (length, room) in enumerate(_PROMPTS):
            self._converse(torch, length, room, 3 if at < 2 else 2)
        if self.assistant_model is not None:
            # The plain calls leave no room for these graphs. The setting is this thread's own.
            torch._dynamo.config.recompile_limit += 8
            for at, (length, room) in enumerate(_PROMPTS):
                for steps in (*_DRAFTED, 2) if at in (0, 1, 3) else _DRAFTED:
                    self._converse(torch, length, room, steps, assistant_model=self.drafter)
            if self.compiled_drafter is not None and not self._drafter_is_made():
                self._with_drafter(torch, self.compiled_drafter.compile)

    def _drafter_is_made(self):
        """The drafter computes in float32 with either set, so its graphs are made once."""
        engine = self.compiled_drafter.engine
        return engine.kept is not None or any(engine.entries.values())

    def _folder(self):
        """`cache_dir` for this model, or None: without one, or for a model whose files are not known."""
        from . import kept

        if self.cache_dir is None:
            return None
        try:
            return kept.Folder(self.cache_dir, self.model, self.assistant_model, [_PROMPTS, _DRAFTED, _HELD],
                               self._making.__name__)
        except Exception as error:
            logger.warning("the compiled graphs are not kept: %s", error)

    def _read(self, folder):
        """Take the graphs of an earlier start. Whatever does not hold means a compile."""
        import torch

        from . import kept

        try:
            data = folder.read()
            if data is None:
                return False
            graphs = [kept.KeptGraph(graph, self.model) for graph in data["graphs"]]
            for layer, held in data["cache"]:
                self.sets[self._making][layer] = [(*shape, getattr(torch, dtype), torch.device(device)) for *shape, dtype, device in held]
            if self.engine.kept is None:
                self.engine.kept = kept.KeptSets()
            self.engine.kept.sets[self._making] = kept.KeptGraphs(graphs, type(self.model).forward)
            if self.compiled_drafter is not None and not self._drafter_is_made():
                inner = self.compiled_drafter.inner
                self.compiled_drafter.engine.kept = kept.KeptGraphs(
                    [kept.KeptGraph(graph, inner) for graph in data["drafter"]], type(inner).forward)
            # One prompt, so that the weights come from their file now, as they do in a compile,
            # and not in the first answer: for Gemma 4 E4B its first step took four times as long.
            with torch.no_grad():
                self._converse(torch, *_PROMPTS[0], 1)
                if not self.engine.kept.sets[self._making].met and not self._stop.is_set():
                    raise kept.NotKept("none of them takes a prompt")
                if (drafter := self.compiled_drafter) is not None and drafter.engine.kept is not None and not self._made:
                    self._with_drafter(torch, lambda call, stopped: drafter.run(call, _HELD[1], stopped), None)
                    if not drafter.engine.kept.met and not self._stop.is_set():
                        raise kept.NotKept("none of them takes a call of the drafter")
        except Exception as error:
            if self.engine.kept is not None:
                self.engine.kept.sets.pop(self._making, None)
            if self.compiled_drafter is not None and not self._made:
                self.compiled_drafter.engine.kept = None
            self.sets[self._making].clear()
            logger.warning("the kept graphs in %s are not used, the model is compiled: %s", folder.path, error)
            return False
        self.kept = True
        return True

    def _keep(self, torch, folder, before):
        """Let every graph answer once more beside its copy read back from data, and write them."""
        from . import kept

        if self.compiled_drafter is not None and self.compiled_drafter.engine.kept is not None:
            return  # the drafter's graphs came from the file of the other set, and are not written twice
        keeping = self.engine.keeping = kept.Keeping(self.model)
        try:
            for drafter in ({}, {"assistant_model": self.drafter}) if self.assistant_model is not None else ({},):
                for steps in (*_DRAFTED, 2) if drafter else (3,):
                    self._converse(torch, *_PROMPTS[1], steps, **drafter)
            made = sum(id(entry) not in before for entry in self._entries())
            if len(keeping.graphs) != made:
                raise kept.NotKept(f"{made} graphs, of which {len(keeping.graphs)} were seen again")
            folder.write({
                "graphs": list(keeping.graphs.values()),
                "drafter": self._keep_drafter(torch, kept),
                "cache": [[layer, [(*held[:4], str(held[4]).removeprefix("torch."), str(held[5])) for held in pair]]
                          for layer, pair in self.sets[self._making].items()],
            })
        except Exception as error:  # the graphs of this start are fine
            logger.warning("the compiled graphs are not kept: %s", error)
        finally:
            self.engine.keeping = None

    def _with_drafter(self, torch, work, translator=threading.get_ident):
        """`work` with what the drafter is called with and whether to stop, while this thread compiles for it."""
        calls, drafter = [], self.compiled_drafter
        hook = self.drafter.register_forward_pre_hook(
            on_this_thread(lambda _, args, kwargs: calls.append(kwargs)), with_kwargs=True)
        try:
            self._converse(torch, *_PROMPTS[0], 4, assistant_model=self.drafter)
        finally:
            hook.remove()
        if calls:
            if translator is not None:
                drafter.engine.translator = translator()
            work(calls[-1], self._stop.is_set)

    def _keep_drafter(self, torch, kept):
        """The drafter's graphs as data, each beside its copy as in `_keep`."""
        if self.compiled_drafter is None:
            return []
        drafter, keeping = self.compiled_drafter, kept.Keeping(self.compiled_drafter.inner)
        drafter.engine.keeping = keeping
        try:
            self._with_drafter(torch, lambda call, stopped: drafter.run(call, _HELD[1], stopped))
        finally:
            drafter.engine.keeping = None
        made = sum(map(len, drafter.engine.entries.values()))
        if len(keeping.graphs) != made:
            raise kept.NotKept(f"{made} graphs of the drafter, of which {len(keeping.graphs)} were seen again")
        return list(keeping.graphs.values())

    def _watch(self, torch):
        """Two short prompts of different sizes, uncompiled, so that Dynamo knows what varies."""
        import collections

        from torch._dynamo.pgo import CodeState

        self.engine.seen = collections.defaultdict(CodeState)
        self.engine.watching = _note_sizes(self.engine.seen, self.sets[self._making])
        try:
            for length, room in _PROMPTS[:2]:
                self._converse(torch, length, room, 1)
            if self.assistant_model is not None:
                # The first call that asks for hidden states puts transformers' hooks on the layers,
                # under a lock, which no graph can hold.
                self._converse(torch, *_PROMPTS[0], 2, assistant_model=self.drafter)
        finally:
            self.engine.watching = None

    def _converse(self, torch, length, room, steps, **drafter):
        """A prompt, steps, and a second turn on the same cache."""
        config = self.model.config.get_text_config(decoder=True)
        cache = static_cache(config, _longest_window(config) + room,
                             torch.float16 if self._making is half_layer() else torch.float32)
        ids = torch.zeros((1, length), dtype=torch.long, device=self.model.device)
        for more in (0, length - 2):
            if self._stop.is_set():
                return
            ids = torch.cat([ids, ids[:, :1].expand(1, more)], dim=-1)
            ids = self.model.generate(
                ids, attention_mask=torch.ones_like(ids), **{cache_argument(): cache}, max_new_tokens=steps,
                min_new_tokens=steps, do_sample=False, pad_token_id=0, **drafter,
            )


def in_background(model, *, assistant_model=None, backend="replay", cache_dir=None):
    """A model on `model`'s weights that is compiled in a thread and usable at once.

    `model` is left as it is. The result's `torchnative_compile["background"]` is
    the `BackgroundCompile`. The graphs are for `generate` on one unpadded
    sequence with a `static_cache`, which `generate` makes where the call brings no cache, or, for a
    model without sliding windows, with a `StaticCache` of transformers. That one keeps float32: where
    `static_cache` keeps float16, the first such call runs uncompiled and has graphs made for its
    kind. Any other call runs uncompiled.

    With `assistant_model`, transformers' name for a drafter, the check of its tokens is
    compiled as well, for `generate(assistant_model=...)`. So is the drafter itself if it reads
    the model's keys and values and has no cache (Gemma 4's); `generate` then finds its graphs
    when it is given the same drafter, which is left as it is.

    With `cache_dir`, a folder of the app's own, the graphs are kept there, and the next start
    reads them instead of compiling. The file is for these weights files, this build and this
    machine; for anything else, or when it is damaged, the model is compiled as without it.
    The folder is trusted like the app's own files: who can write there can change the answers.
    """
    from . import attach_to_module

    _trace_lock()
    twin = attach_to_module(_twin(model), backend=backend)
    engine = twin.torchnative_compile["engine"]
    engine.translator = -1
    background = BackgroundCompile(twin, engine, assistant_model, cache_dir)
    background.compiled_drafter = CompiledDrafter.of(assistant_model, backend, background._gate)
    twin.prepare_inputs_for_generation = _with_room(
        twin.prepare_inputs_for_generation, background,
        borrows=bool(getattr(model.config.get_text_config(), "num_kv_shared_layers", 0)),
    )
    twin.torchnative_compile["background"] = background
    background._thread.start()
    return twin
