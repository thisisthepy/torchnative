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
import threading
import time

logger = logging.getLogger(__name__)

# Prompt lengths and rooms of the cache. A size seen to change becomes symbolic, and
# one graph then serves every length and room: the first two pairs. The graph is
# recorded once for each pair it runs with, and from the four corners of a rectangle
# and one more record off their diagonals to check them, the replay makes all others (issue #586). So a
# caller's own sizes are never recorded, which in a room of 40,960 took gigabytes.
_PROMPTS = ((5, 64), (9, 96), (13, 96), (9, 128), (13, 128), (20, 160))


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


class BackgroundCompile:
    """The state of one `in_background` call: `ready`, `error`, `wait()`, `busy()`, `stop()`."""

    def __init__(self, model, engine):
        self.model, self.engine = model, engine
        self.error = None
        self._gate = engine.gate = _GiveWay()
        self._done, self._stop = threading.Event(), threading.Event()
        self._thread = threading.Thread(target=self._run, name="torchnative-compile", daemon=True)

    @property
    def ready(self):
        """Whether the graphs are there. False after a failure, which `error` holds."""
        return self._done.is_set() and self.error is None and not self._stop.is_set()

    def wait(self, timeout=None):
        """Wait for the end of the compile; whether the graphs are there."""
        self._done.wait(timeout)
        return self.ready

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

        self.engine.entries.clear()
        self.engine.frame_state.clear()
        if self.engine in _all_engines:
            _all_engines.remove(self.engine)

    def _run(self):
        import torch

        self.engine.translator = me = threading.get_ident()
        try:
            _rest_between_steps()
            _resting[me] = self._gate
            with torch.no_grad():
                for at, (length, room) in enumerate(_PROMPTS):
                    self._converse(torch, length, room, 3 if at < 2 else 2)
        except Exception as error:  # the model goes on uncompiled
            self.error = error
            logger.warning("compiling in the background failed; the model runs uncompiled: %s", error)
        finally:
            _resting.pop(me, None)
            self.engine.translator = -1  # no thread has this id
            self.engine.gate = None
            self._done.set()
            if self._stop.is_set():
                self._drop()

    def _converse(self, torch, length, room, steps):
        """A prompt, steps, and a second turn on the same cache."""
        from transformers.cache_utils import StaticCache

        cache = StaticCache(config=self.model.config.get_text_config(decoder=True), max_cache_len=room)
        ids = torch.zeros((1, length), dtype=torch.long)
        for more in (0, length - 2):
            if self._stop.is_set():
                return
            ids = torch.cat([ids, ids[:, :1].expand(1, more)], dim=-1)
            ids = self.model.generate(
                ids, attention_mask=torch.ones_like(ids), past_key_values=cache, max_new_tokens=steps,
                min_new_tokens=steps, do_sample=False, pad_token_id=0,
            )


def in_background(model, *, backend="replay"):
    """A model on `model`'s weights that is compiled in a thread and usable at once.

    `model` is left as it is. The result's `torchnative_compile["background"]` is
    the `BackgroundCompile`. The graphs are for `generate` on one unpadded
    sequence with a `StaticCache`; any other call runs uncompiled.
    """
    from . import attach_to_module

    _trace_lock()
    twin = attach_to_module(_twin(model), backend=backend)
    engine = twin.torchnative_compile["engine"]
    engine.translator = -1
    background = BackgroundCompile(twin, engine)
    twin.torchnative_compile["background"] = background
    background._thread.start()
    return twin
