"""A model that answers at once and gets faster when its graphs are ready (issue #582).

Compiling takes seconds, on a phone tens of seconds, and a request should not
wait for it. `in_background(model)` returns a second model on the same weights.
A thread compiles it by running short `generate` calls of its own. A call from
any other thread that has no graph yet runs uncompiled: it neither waits nor
starts a compile, so a shape the thread did not foresee costs speed and nothing
else.
"""

import copy
import logging
import threading

logger = logging.getLogger(__name__)

# Two sizes of everything: a size seen to change becomes symbolic, and one graph
# then serves every prompt and cache length.
_PROMPTS = ((5, 64), (9, 96))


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
    """The state of one `in_background` call: `ready`, `error`, `wait()`, `stop()`."""

    def __init__(self, model, engine):
        self.model, self.engine = model, engine
        self.error = None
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

    def stop(self):
        """Compile no further than the graph being made, and let go of the graphs,
        which hold the weights. The model runs uncompiled from here on."""
        self._stop.set()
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

        self.engine.translator = threading.get_ident()
        try:
            with torch.no_grad():
                for length, room in _PROMPTS:
                    self._converse(torch, length, room)
        except Exception as error:  # the model goes on uncompiled
            self.error = error
            logger.warning("compiling in the background failed; the model runs uncompiled: %s", error)
        finally:
            self.engine.translator = -1  # no thread has this id
            self._done.set()
            if self._stop.is_set():
                self._drop()

    def _converse(self, torch, length, room):
        """A prompt, steps, and a second turn on the same cache."""
        from transformers.cache_utils import StaticCache

        cache = StaticCache(config=self.model.config.get_text_config(decoder=True), max_cache_len=room)
        ids = torch.zeros((1, length), dtype=torch.long)
        for more in (0, length - 2):
            if self._stop.is_set():
                return
            ids = torch.cat([ids, ids[:, :1].expand(1, more)], dim=-1)
            ids = self.model.generate(
                ids, attention_mask=torch.ones_like(ids), past_key_values=cache, max_new_tokens=3,
                min_new_tokens=3, do_sample=False, pad_token_id=0,
            )


def in_background(model, *, backend="replay"):
    """A model on `model`'s weights that is compiled in a thread and usable at once.

    `model` is left as it is. The result's `torchnative_compile["background"]` is
    the `BackgroundCompile`. The graphs are for `generate` on one unpadded
    sequence with a `StaticCache`; any other call runs uncompiled.
    """
    from . import attach_to_module

    twin = attach_to_module(_twin(model), backend=backend)
    engine = twin.torchnative_compile["engine"]
    engine.translator = -1
    background = BackgroundCompile(twin, engine)
    twin.torchnative_compile["background"] = background
    background._thread.start()
    return twin
