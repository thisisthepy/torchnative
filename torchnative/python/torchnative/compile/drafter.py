"""The compile of a drafter that has no cache of its own (issue #623).

Gemma 4's drafter reads the keys and values of the model it drafts for, cut to the tokens that
are accepted. So its graphs need no conversation of the large model: they are made with keys and
values of zeros, in the sizes of the model's cache. What is compiled is the text model inside the
drafter. The part after it reads a number out of a tensor, which no graph can hold.
"""

import copy
import inspect

# Tokens held and the room they are cut from. As `background._PROMPTS`: two that differ show what
# varies, four corners make all others, and the last one checks them: it lies on no line through two others,
# which would hold for that line alone.
_HELD = ((5, 64), (9, 96), (13, 96), (9, 128), (13, 128), (11, 192))


class CompiledDrafter:
    """The compiled inner model of `drafter`, on its weights. `drafter` itself is left as it is."""

    def __init__(self, drafter, backend, gate):
        from . import attach_to_module
        from .background import _twin

        self.drafter = drafter
        self.inner = attach_to_module(_twin(drafter.model), backend=backend)
        self.engine = self.inner.torchnative_compile["engine"]
        self.engine.translator, self.engine.gate = -1, gate
        # From the config: the layers have no keys and values, so a cache for them has no window.
        window = getattr(drafter.config.get_text_config(), "sliding_window", None)
        # Past a sliding window there is a mask, and with it another graph.
        self.starts = (0, window) if window else (0,)

    @staticmethod
    def of(drafter, backend, gate):
        """For a drafter of this kind, else None."""
        import torch

        takes = inspect.signature(type(drafter).forward).parameters if isinstance(drafter, torch.nn.Module) else ()
        inner = getattr(drafter, "model", None)
        if "shared_kv_states" not in takes or not isinstance(inner, torch.nn.Module):
            return None
        return CompiledDrafter(drafter, backend, gate)

    def view(self):
        """`drafter` with the compiled model inside; its settings and hooks are the drafter's own."""
        seen = copy.copy(self.drafter)
        seen._modules = {**self.drafter._modules, "model": self.inner}
        return seen

    def compile(self, call, stopped):
        """Make the graphs, in the thread that compiles. `call`: what the drafter was last called with."""
        import collections

        from torch._dynamo.pgo import CodeState

        from .background import _note_sizes

        self.engine.seen = collections.defaultdict(CodeState)
        self.engine.watching = _note_sizes(self.engine.seen, {})
        try:
            for held in _HELD[:2]:
                self.run(call, held, stopped)
        finally:
            self.engine.watching = None
        for held in _HELD:
            self.run(call, held, stopped)

    def run(self, call, held, stopped):
        import torch

        for start in self.starts:
            if stopped():
                return
            count, room = (start + n for n in held)
            states = {
                kind: tuple(torch.zeros((*x.shape[:2], room, x.shape[3]), dtype=x.dtype)[:, :, :count] for x in pair)
                for kind, pair in call["shared_kv_states"].items()}
            self.view()(**dict(
                call, shared_kv_states=states, position_ids=torch.full_like(call["position_ids"], count),
                attention_mask=None if call.get("attention_mask") is None else torch.ones((1, count + 1), dtype=torch.long)))
