"""The compile of a drafter that has no cache of its own (issue #623).

Gemma 4's drafter reads the keys and values of the model it drafts for, cut to the tokens that
are accepted. So its graphs need no conversation of the large model: they are made with keys and
values of zeros, in the sizes of the model's cache. What is compiled is the text model inside the
drafter. The part after it reads a number out of a tensor, which no graph can hold.
"""

import copy
import inspect
import threading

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


def _table_head(table):
    """What takes the place of a drafter's `lm_head`: `weight[ids]` reads those rows from the file."""
    import torch

    class TableHead(torch.nn.Module):
        weight = property(lambda self: self)
        shape = property(lambda self: self.table.shape)

        def __getitem__(self, ids):
            return torch._C._quantized_embedding(ids, self.table)

    head = TableHead()
    head.table = table  # an attribute and no parameter: nothing may convert it
    return head


def _table_of(folder):
    """(path, offset, dtype, shape) of the table that a drafter's safetensors file in `folder` holds."""
    import json
    import pathlib

    for path in sorted(pathlib.Path(folder).glob("*.safetensors")):
        with open(path, "rb") as file:
            size = int.from_bytes(file.read(8), "little")
            header = json.loads(file.read(size))
        for name in ("model.embed_tokens.weight", "lm_head.weight"):
            if name in header:
                found = header[name]
                return str(path), 8 + size + found["data_offsets"][0], found["dtype"], tuple(found["shape"])
    return None


def _read_once(path, offset, size):
    """Read these bytes and drop them: the system keeps their pages and may let them go again."""
    try:
        with open(path, "rb", buffering=0) as file:
            file.seek(offset)
            buffer = memoryview(bytearray(1 << 20))
            while size > 0 and (read := file.readinto(buffer[:size])):
                size -= read
    except OSError:
        pass  # a call reads the rows it needs from the file itself


def table_in_file(drafter, dtype=None):
    """Leave the table of Gemma 4's drafter in its file, and give the other weights `dtype`.

    A call reads 4,096 rows of 262,144 from it, and in `float32` it takes 268 MB of the 314 of
    the E4B drafter. The rows are read in `bfloat16`, as they are stored, and widened to
    `float32`, which loses nothing: the drafts stay the same.

    Load the drafter in the type of its file (`dtype=torch.bfloat16`), so that the table is not
    widened first, and pass the type of the large model here. Changes `drafter` and returns
    whether the table is in the file; one of another kind, or whose table is not the one in its
    file, only gets `dtype`. The file must stay as it is while the drafter lives.

    The table is read once in the background. Its pages come back one at a time otherwise, and on a
    phone the drafter's calls in the first answer took 86 ms instead of 11 (Galaxy Z Flip4).
    """
    import torch

    from ..quant import QuantizedEmbedding
    from . import kept

    head, table = getattr(drafter, "lm_head", None), None
    if dtype in (None, torch.float32) and getattr(drafter, "masked_embedding", None) is not None and type(head) is torch.nn.Linear:
        rows = drafter.model.get_input_embeddings()
        try:
            found = _table_of(kept._files_of(drafter)[0])
        except kept.NotKept:
            found = None
        if (found is not None and found[2:] == ("BF16", tuple(head.weight.shape)) and head.weight.device.type == "cpu"
                and rows.weight is head.weight and QuantizedEmbedding.takes(rows)):
            table = torch._C._quantized_mapped(*found[:2], found[3], "bf16", True)
            some = torch.arange(0, len(head.weight), max(1, len(head.weight) // 256))
            if not torch.equal(torch._C._quantized_embedding(some, table), head.weight[some].float()):
                table = None  # trained since, or another file
    with torch.no_grad():
        if table is not None:
            drafter.lm_head = _table_head(table)
            QuantizedEmbedding.over(rows, table)
            dtype = torch.float32
            size = 2 * found[3][0] * found[3][1]
            threading.Thread(target=_read_once, args=(*found[:2], size), name="torchnative-table", daemon=True).start()
        for module in drafter.modules() if dtype is not None else ():
            # New parameters: the compile cannot describe one whose `data` was given another type.
            for name, held in module._parameters.items():
                if held is not None and held.is_floating_point() and held.dtype != dtype:
                    module._parameters[name] = torch.nn.Parameter(held.to(dtype), requires_grad=held.requires_grad)
            for name, held in module._buffers.items():
                if held is not None and held.is_floating_point() and held.dtype != dtype:
                    module._buffers[name] = held.to(dtype)
    return table is not None
