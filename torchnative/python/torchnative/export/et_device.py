"""`.to(device.npu)` through ExecuTorch, on the device, in memory (issue #423, steps R5a and R5b).

Owner's direction (docs/devices/ETDEVICE.md section 2): the Android NPU back end
is ExecuTorch run on the device at `.to(device.npu)` time, JIT, with programs
held in memory only and never a `.pte` file (owner, 2026-11-08, relayed
2026-11-14; no offline or CI per-model pipeline, owner 2026-11-07). Delegate
order XNNPACK, then Vulkan, then Qualcomm HTP, then Samsung/MediaTek (owner,
2026-11-08). The sequence length is symbolic (owner, 2026-11-13), marked with a
range at `.to(device)` (owner, 2026-11-21, #231 Q4). Only exir's passes are
vendored and the serializer is the Rust one (owner, 2026-11-21, "Rust로 재구현").

The shape of this module is the agent proposal (i) to (iv) of ETDEVICE section 2
(relayed as standing by the leader, 2026-11-21):

* `_compile_model(model, max_seq_len=...)` keeps the same `nn.Module` and swaps
  its `forward` for an `ExecuTorchForward`. Nothing is lowered at `.to()`: the
  first call captures with `torch.export` on that call's arguments, lowers
  through the vendored exir with the XNNPACK partitioner, serialises in memory
  through `torch._C._et_serialize_pte` / `_et_serialize_xnnpack`, loads the
  bytes with `torch._C._et_load`, and runs the method. Later calls whose
  arguments fit a compiled program's guards run it; others compile again.
* XNNPACK runs on the **CPU**. The resolution says so ("CPU (ExecuTorch XNNPACK
  delegate)") and so does every report; nothing here says NPU until the HTP
  delegate is wired.
* Step R5a is the forward without a KV cache. `generate(..., use_cache=False)`
  runs every step as a full forward through the program.
* Step R5b is the KV cache: a call with `use_cache=True` (what `generate` passes)
  or a `past_key_values` runs the **cache program**, transformers' StaticCache
  held in the ExecuTorch program's mutable buffers, so the prefill takes the
  prompt and each decode step one token. The recipe is upstream's
  `transformers.integrations.executorch.TorchExportableModuleWithStaticCache`,
  with one change non-strict export needs: each StaticLayer's tensors are read
  from the module's own buffers at the start of forward. Without it torch
  2.13.0 itself (upstream, measured) records no buffer mutation and
  `run_decompositions` fails ("expected compiled_fn to be GraphModule"); the
  shim answers the same. The mutated buffers are serialised with their initial
  data (`et_init_buffer`, which upstream's `InitializedMutableBufferPass` sets):
  planned memory starts uninitialised, and the masked attention turned that
  into NaN logits (measured locally). The cache starts at `INITIAL_CACHE_LEN`
  positions (or the first doubling that holds the prefill) and, when a step
  would pass its end, is compiled again at twice the length, up to
  `max_seq_len`, and refilled with the sequence's earlier tokens (issue #443).
  Batch 1, no padding, consecutive positions, else a refusal by name. The
  `past_key_values` object generate passes is returned untouched: the cache
  is the program's, not that object's.

What is an agent proposal, not confirmed: which inputs get the symbolic length
(integer tensors' last dimension equal to the first integer 2-D input's, that is
token ids, masks and positions), the default `max_seq_len` (the model config's
`max_position_embeddings`, else 512), recompiling with a doubled range for a
longer input, and falling back to static shapes when export refuses the
symbolic one. The growing cache is the leader's choice (2026-12-11, #443 step 4
A2) among agent proposals; its starting length and refill chunk are agent
choices.

Runtime evidence, never inferred from a right answer (AGENTS section 16): each
program's method counters (`delegate_calls`, `operator_calls`) are read after
every call and kept on the report, so "ran in the XNNPACK delegate" is a count.
"""

import contextlib
import threading
import warnings

__all__ = [
    "BACKEND",
    "DELEGATE",
    "UNIT",
    "ExecuTorchForward",
    "ExecuTorchUnsupported",
    "runtime_refusal",
]

BACKEND = "executorch"
DELEGATE = "XnnpackBackend"
UNIT = "CPU (ExecuTorch XNNPACK delegate)"
VENDORED = "torchnative._vendor.executorch"
DEFAULT_MAX_SEQ_LEN = 512
# Issue #443 step 4, option A2 (leader, 2026-12-11; not the owner's words): the
# KV cache program starts this long and doubles, up to max_seq_len, when a step
# would pass its end. Every decode step attends over the whole cache, so its
# length is the decode cost: SmolLM2-135M's 8192 against 512 measured 2.42 ->
# 28.24 tok/s on the host (load 8 to 32, not alone).
INITIAL_CACHE_LEN = 512
# A grown cache is refilled with the sequence's earlier tokens in calls of at
# most this many: each call returns logits for every token it takes.
REFILL_CHUNK = 256


class ExecuTorchUnsupported(NotImplementedError):
    """What the ExecuTorch path does not do, by name."""


def runtime_refusal():
    """Why this build cannot run `.to(device.npu)` through ExecuTorch, or None.

    Each piece is asked of the build itself: the runtime (`torch._C._et_load`),
    its XNNPACK backend registered (`_et_runtime_info()["xnnpack_available"]`),
    both Rust serializers, and the vendored exir importable."""
    import importlib.util

    import torch

    info = getattr(torch._C, "_et_runtime_info", None)
    if info is None:
        return "torch._C has no _et_runtime_info: this build has no ExecuTorch binding"
    got = dict(info())
    if not got.get("available"):
        return f"the ExecuTorch runtime is not built here: {got.get('reason', 'no reason given')}"
    if not hasattr(torch._C, "_et_load"):
        return "torch._C has no _et_load, so no program can be loaded"
    if not got.get("xnnpack_available"):
        return (f"the runtime has no {DELEGATE} registered "
                f"(registered: {got.get('backends')})")
    for name in ("_et_serialize_pte", "_et_serialize_pte_load", "_et_serialize_xnnpack"):
        if not hasattr(torch._C, name):
            return f"torch._C has no {name}, so no program can be serialised in memory"
    try:
        spec = importlib.util.find_spec(VENDORED + ".exir")
    except ImportError as exc:
        spec, why = None, f"{type(exc).__name__}: {exc}"
    else:
        why = "not found"
    if spec is None:
        return f"the vendored exir ({VENDORED}) is not importable: {why}"
    return None


# ------------------------------------------------------------------ guards

def _flatten_call(args, kwargs):
    import torch
    from torch.utils import _pytree as pytree

    leaves, spec = pytree.tree_flatten((tuple(args), dict(kwargs)))
    tensor_pos = [i for i, x in enumerate(leaves) if isinstance(x, torch.Tensor)]
    consts = [None if i in set(tensor_pos) else x for i, x in enumerate(leaves)]
    return leaves, spec, tensor_pos, consts


def _seq_dims(leaves, tensor_pos):
    """{leaf index: dim} for the inputs that take the symbolic sequence length.

    Agent proposal: integer tensors (token ids, attention masks, positions)
    whose last dimension equals the last dimension of the first integer 2-D
    input. Float inputs keep static shapes: a feature dimension is never a
    sequence length here."""
    ints = [i for i in tensor_pos if not leaves[i].is_floating_point() and not leaves[i].is_complex()]
    first = next((i for i in ints if leaves[i].dim() == 2), None)
    if first is None:
        return {}, None
    length = int(leaves[first].shape[-1])
    return {i: leaves[i].dim() - 1 for i in ints
            if leaves[i].dim() >= 1 and int(leaves[i].shape[-1]) == length}, length


def _same_consts(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is None and y is None:
            continue
        try:
            if type(x) is not type(y) or not bool(x == y):
                return False
        except Exception:  # noqa: BLE001 - an uncomparable constant never matches
            return False
    return True


class _Program:
    """One compiled program and the guards its inputs must meet."""

    def __init__(self, spec, tensor_pos, consts, metas, out_spec, out_tensor_pos,
                 out_consts, method, info):
        self.spec = spec
        self.tensor_pos = tensor_pos
        self.consts = consts
        self.metas = metas            # per tensor input: (dtype, [int | (lo, hi)])
        self.out_spec = out_spec
        self.out_tensor_pos = out_tensor_pos
        self.out_consts = out_consts
        self.method = method
        self.info = info

    def fits(self, spec, tensor_pos, consts, leaves):
        if spec != self.spec or tensor_pos != self.tensor_pos or not _same_consts(consts, self.consts):
            return False
        for i, (dtype, dims) in zip(self.tensor_pos, self.metas):
            t = leaves[i]
            if t.dtype != dtype or t.dim() != len(dims):
                return False
            for size, want in zip(t.shape, dims):
                if isinstance(want, tuple):
                    if not want[0] <= int(size) <= want[1]:
                        return False
                elif int(size) != want:
                    return False
        return True


# ------------------------------------------------------------------ lowering

def _bound_module(model, forward, spec, tensor_pos, consts, record):
    """A module whose forward takes only the call's tensors, in leaf order.

    The non-tensor arguments are this call's constants, baked into the
    program; a call with different constants does not fit its guards. Outputs
    are flattened; their tree and non-tensor leaves are recorded at trace time
    and put back after every run."""
    import torch
    from torch.utils import _pytree as pytree

    class _Bound(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, *tensors):
            leaves = list(consts)
            for i, t in zip(tensor_pos, tensors):
                leaves[i] = t
            a, kw = pytree.tree_unflatten(leaves, spec)
            out = forward(*a, **kw)
            flat, out_spec = pytree.tree_flatten(out)
            pos = [i for i, x in enumerate(flat) if isinstance(x, torch.Tensor)]
            record["out_spec"] = out_spec
            record["out_tensor_pos"] = pos
            record["out_consts"] = [None if i in set(pos) else x for i, x in enumerate(flat)]
            return tuple(flat[i] for i in pos)

    return _Bound()


def _graph_report(ep):
    """Which ops the partitioner left outside the delegate, from the edge graph."""
    delegated, left = 0, {}
    for node in ep.graph.nodes:
        if node.op != "call_function":
            continue
        name = getattr(node.target, "__name__", str(node.target))
        if name == "executorch_call_delegate":
            delegated += 1
        elif name == "getitem":
            continue
        else:
            left[name] = left.get(name, 0) + 1
    return delegated, left


_PROVENANCE = {"lock": threading.Lock(), "users": 0}


@contextlib.contextmanager
def _shared_provenance():
    """While lowering, a node's provenance chain is shared, not deep-copied (issue #443).

    torch.fx gives every node a pass creates a `NodeSource` holding a deep copy
    of its origin's whole chain (`meta["from_node"]`), and exir's passes each
    rebuild every node, so the chains grow by one link per pass and are copied
    again by the next: 101 of 651 samples of the Flip4's lowering. A
    `NodeSource` is never changed after it is made (exir only reads the chain,
    for debug handles), so the copy is replaced by the object itself for the
    duration; the emitted program is byte for byte the same."""
    from torch.fx.traceback import NodeSource

    with _PROVENANCE["lock"]:
        _PROVENANCE["users"] += 1
        if _PROVENANCE["users"] == 1:
            NodeSource.__deepcopy__ = lambda self, memo: self
    try:
        yield
    finally:
        with _PROVENANCE["lock"]:
            _PROVENANCE["users"] -= 1
            if _PROVENANCE["users"] == 0:
                del NodeSource.__deepcopy__


def _edge_config():
    """XNNPACK's own edge configuration (issue #443).

    exir's default checks the edge program's operator dtypes by running every
    node again, after each pass of each delegate's preprocess: 168 of 838
    samples of the Flip4's lowering. The backend's recipe
    (`get_xnnpack_edge_compile_config`) turns that check off; an operator the
    runtime cannot run is still refused, by name, when the method is loaded."""
    from torchnative._vendor.executorch.backends.xnnpack.utils.configs import (
        get_xnnpack_edge_compile_config,
    )

    return get_xnnpack_edge_compile_config()


def _delegable_shapes(counts):
    """A pass for the edge program: shapes written so the delegate takes them (issue #443).

    With a symbolic sequence length, two kinds of node kept most of each layer
    outside the delegate and cut it into seven delegates (SmolLM2-135M: 213
    delegates, 240 `view_copy` and 120 `expand_copy` on portable kernels):

    - a `view_copy` whose shape names the symbolic length. XNNPACK's reshape
      takes one inferred dimension, so where exactly one dimension of the
      result is symbolic the shape is rewritten with that one as -1 and the
      others as the integers the result already has. A reshape keeps the number
      of elements, so the inferred dimension is the symbolic one.
    - an `expand_copy` to the shape its input already has (`torch.matmul`'s
      broadcast of two operands of equal batch shape), which is removed. This
      is what XNNPACK's own `RemoveNoopExpandCopyPass` does, compared here
      dimension by dimension without evaluating a symbol (that pass compares
      the shapes with `==`, which asks the shape environment).

    `counts` receives how many of each were rewritten."""
    import torch

    from torchnative._vendor.executorch.exir.dialects._ops import ops as exir_ops
    from torchnative._vendor.executorch.exir.pass_base import PassResult

    view = exir_ops.edge.aten.view_copy.default
    expand = exir_ops.edge.aten.expand_copy.default

    def static(d):
        # An inferred dimension of a symbolic view is a SymInt holding a number.
        return d if isinstance(d, int) else d.node.maybe_as_int()

    def same(a, b):
        x, y = static(a), static(b)
        if x is not None or y is not None:
            return x == y
        return a is b or a.node.expr == b.node.expr

    def run(graph_module):
        modified = False
        for node in list(graph_module.graph.nodes):
            if node.op != "call_function" or node.target not in (view, expand):
                continue
            val = node.meta.get("val")
            if not isinstance(val, torch.Tensor):
                continue
            shape = tuple(val.shape)
            if node.target is view:
                if all(isinstance(d, int) for d in node.args[1]):
                    continue
                dims = [static(d) for d in shape]
                if dims.count(None) != 1 or any(d is not None and d <= 0 for d in dims):
                    continue
                node.args = (node.args[0], [-1 if d is None else d for d in dims])
                counts["view_copy"] = counts.get("view_copy", 0) + 1
                modified = True
            else:
                source = node.args[0]
                given = source.meta.get("val") if isinstance(source, torch.fx.Node) else None
                if not isinstance(given, torch.Tensor) or given.dtype != val.dtype:
                    continue
                before = tuple(given.shape)
                if len(before) != len(shape) or not all(same(a, b) for a, b in zip(before, shape)):
                    continue
                node.replace_all_uses_with(source)
                graph_module.graph.erase_node(node)
                counts["expand_copy"] = counts.get("expand_copy", 0) + 1
                modified = True
        if modified:
            graph_module.graph.eliminate_dead_code()
            graph_module.recompile()
        return PassResult(graph_module, modified)

    return run


def _emit_and_load(hand):
    """Serialise the lowered program into the runtime and load it there.

    Issue #443 (Flip4, SmolLM2-135M float32). `hand` is a one-item list holding
    the caller's only reference to the `EdgeProgramManager`, so it is dropped
    here, once it is emitted. The program is written straight into the buffer
    the loaded program owns (`et_serialize.loading_into_runtime`): as a Python
    `bytes` it was 622 MB that stayed resident after it was freed, under a
    second 622 MB copy made by `torch._C._et_load`. It is loaded with
    `release=True`: `load_method` is called once per program here, and the
    delegate's unpacked weights (427 MB) go back to the system as each
    subgraph is packed. FX graphs hold reference
    cycles, so a collection is what actually frees the emitted stages. Returns
    the loaded program and its byte count."""
    import gc

    from . import et_serialize

    with et_serialize.loading_into_runtime(release=True) as sink:
        et = hand.pop().to_executorch()
    del et
    prog = sink.program
    if prog is None:
        raise ExecuTorchUnsupported(
            "nn.Module.to(torchnative.device.npu): to_executorch serialised no program "
            "(issue #443), so there is nothing to load.")
    gc.collect()
    return prog, prog.nbytes


def _lower(model, forward, leaves, spec, tensor_pos, consts, max_seq_len):
    import torch

    from torchnative._vendor.executorch import exir
    from torchnative._vendor.executorch.backends.xnnpack.partition.xnnpack_partitioner import (
        XnnpackPartitioner,
    )

    record = {}
    attention, rope = {}, {}
    bound = _bound_module(model, forward, spec, tensor_pos, consts, record)
    sample = tuple(leaves[i] for i in tensor_pos)
    seq, length = _seq_dims(leaves, tensor_pos)
    shapes_mode = "static"
    ep = None
    export_refusal = None
    if seq and length is not None and length <= max_seq_len:
        # The shim's tensors hold concrete sizes; the symbolic ones ride beside
        # them through the bridge `torchnative.compile` installs (#262, SPEC
        # S1.9). Without it torch.export's fakify asks `empty_strided` for
        # SymInt sizes and no overload takes them, so every length compiled
        # a static program (measured locally on #430 @ e4409071).
        from .. import _dynamo_symbolic

        _dynamo_symbolic.install()
        dim = torch.export.Dim("seq", min=1, max=max_seq_len)
        dynamic = tuple({seq[i]: dim} if i in seq else None for i in tensor_pos)
        try:
            # `_Bound.forward(self, *tensors)`: export binds the tensors to one
            # parameter, so the shapes are given per parameter, by its name
            # (a flat tuple of per-tensor specs is refused as a structure
            # mismatch; measured locally on #430 @ e4409071).
            ep = _export(model, (attention, rope), bound, sample, dynamic_shapes={"tensors": dynamic})
            shapes_mode = "symbolic-seq"
        except Exception as exc:  # noqa: BLE001 - recorded, then static shapes
            export_refusal = f"{type(exc).__name__}: {str(exc)[:400]}"
            ep = None
    if ep is None:
        ep = _export(model, (attention, rope), bound, sample)
    # Read before lowering, which runs its own passes over the program.
    metas = _guards(ep, leaves, tensor_pos)
    reshaped = {}
    with _shared_provenance():
        edge = exir.to_edge_transform_and_lower(ep, transform_passes=[_delegable_shapes(reshaped)],
                                                partitioner=[XnnpackPartitioner()],
                                                compile_config=_edge_config())
    delegated, left = _graph_report(edge.exported_program())
    if delegated == 0:
        raise ExecuTorchUnsupported(
            f"nn.Module.to(torchnative.device.npu): the {DELEGATE} partitioner took no "
            f"part of this graph (ops left: {sorted(left)}), so nothing would run in "
            f"the delegate. Refusing rather than running the whole program on "
            f"ExecuTorch's portable kernels under an npu label.")
    # Issue #443: from here on only the bytes are needed. The exported program
    # goes now, the edge program inside `_emit_and_load` once it is serialised.
    del ep
    hand = [edge]
    del edge
    prog, nbytes = _emit_and_load(hand)
    method = prog.load_method("forward")
    meta = dict(prog.method_meta("forward"))
    info = {
        "shapes": shapes_mode,
        "max_seq_len": max_seq_len if shapes_mode == "symbolic-seq" else None,
        "export_refusal": export_refusal,
        "attention": attention,
        "rope": rope,
        "reshaped": reshaped,
        "program_bytes": nbytes,
        # Read after load_method: what the delegate packed and gave back (#443).
        "released_bytes": prog.released_bytes,
        "delegated_subgraphs": delegated,
        "left_outside_delegate": left,
        "method_backends": list(meta.get("backends") or []),
        "counters": None,
    }
    return _Program(spec, tensor_pos, consts, metas, record["out_spec"], record["out_tensor_pos"],
                    record["out_consts"], method, info)


class _CacheProgram:
    """R5b's cache program: its method keeps the StaticCache in mutable buffers."""

    def __init__(self, method, info):
        self.method = method
        self.info = info


def _cache_module(model, forward, max_cache_len):
    """transformers' `TorchExportableModuleWithStaticCache` (5.15.1), as a module
    built here so the user's `generation_config` is not touched, plus the
    rebinding non-strict export needs (module docstring). `forward(input_ids,
    cache_position) -> logits`."""
    import torch
    from transformers.cache_utils import StaticCache, StaticSlidingWindowLayer
    from transformers.integrations.executorch import get_head_shapes

    config = model.config.get_text_config()
    cache = StaticCache(max_cache_len=max_cache_len, config=config)
    sliding = [i for i, layer in enumerate(cache.layers) if isinstance(layer, StaticSlidingWindowLayer)]
    if sliding:
        # Upstream's recipe replaces these with full layers, which is wrong past
        # the window; refused instead.
        raise ExecuTorchUnsupported(
            f"nn.Module.to(torchnative.device.npu): the KV cache path (issue #423, step R5b) "
            f"has no sliding-window cache; layers {sliding[:8]} of this model use one.")
    num_heads, head_dim = get_head_shapes(config)
    cache.early_initialization(1, num_heads, head_dim, model.dtype, torch.device("cpu"))

    class _Cached(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.static_cache = cache
            for i, layer in enumerate(cache.layers):
                self.register_buffer(f"key_cache_{i}", layer.keys, persistent=False)
                self.register_buffer(f"value_cache_{i}", layer.values, persistent=False)
                self.register_buffer(f"cumulative_length_{i}", layer.cumulative_length, persistent=False)

        def forward(self, input_ids, cache_position):
            for i, layer in enumerate(self.static_cache.layers):
                layer.keys = getattr(self, f"key_cache_{i}")
                layer.values = getattr(self, f"value_cache_{i}")
                layer.cumulative_length = getattr(self, f"cumulative_length_{i}")
                # Upstream's reset: a step at position 0 starts a new sequence.
                layer.cumulative_length.copy_(cache_position[0])
            out = forward(input_ids=input_ids, attention_mask=None, past_key_values=self.static_cache,
                          use_cache=True)
            return out.logits

    return _Cached()


def _lower_cache(model, forward, max_cache_len, qnn=False):
    """The KV cache program for `max_cache_len` positions.

    `qnn=False`: a symbolic sequence length (1 to `max_cache_len - 1` tokens a
    call) through the XNNPACK partitioner. `qnn=True` (issue #21): one token a
    call with every shape static, which is what the Qualcomm HTP takes, through
    the Qualcomm partitioner first and XNNPACK for what it leaves
    (`et_qnn.lower`); a prefill is then one call per token."""
    import torch

    from torchnative._vendor.executorch import exir
    from torchnative._vendor.executorch.backends.xnnpack.partition.xnnpack_partitioner import (
        XnnpackPartitioner,
    )

    from .. import _dynamo_symbolic

    if max_cache_len < 3:
        raise ExecuTorchUnsupported(f"nn.Module.to(torchnative.device.npu): the KV cache path needs "
                                    f"max_seq_len of at least 3, got {max_cache_len}")
    wrapped = _cache_module(model, forward, max_cache_len).eval()
    _dynamo_symbolic.install()
    seq = torch.export.Dim("seq", min=1, max=max_cache_len - 1)
    sample = {"input_ids": torch.zeros((1, 2), dtype=torch.long),
              "cache_position": torch.arange(2, dtype=torch.long)}
    if qnn:
        sample = {"input_ids": torch.zeros((1, 1), dtype=torch.long),
                  "cache_position": torch.arange(1, dtype=torch.long)}
    with torch.no_grad():
        attention, rope = {}, {}
        if qnn:
            _HALF_RANGE[0] = True
            try:
                ep = _export(model, (attention, rope), wrapped, (), sample, strict=False)
            finally:
                _HALF_RANGE[0] = False
        else:
            ep = _export(model, (attention, rope), wrapped, (), sample, strict=False,
                         dynamic_shapes={"input_ids": {1: seq}, "cache_position": {0: seq}})
    reshaped = {}
    with _shared_provenance():
        if qnn:
            from . import et_qnn

            edge = et_qnn.lower(ep, [_delegable_shapes(reshaped)], [XnnpackPartitioner()])
        else:
            edge = exir.to_edge_transform_and_lower(ep, transform_passes=[_delegable_shapes(reshaped)],
                                                    partitioner=[XnnpackPartitioner()],
                                                    compile_config=_edge_config())
    lowered = edge.exported_program()
    delegated, left = _graph_report(lowered)
    if delegated == 0:
        raise ExecuTorchUnsupported(
            f"nn.Module.to(torchnative.device.npu): the {DELEGATE} partitioner took no part of "
            f"the KV cache program (ops left: {sorted(left)}).")
    by_backend = None
    if qnn:
        by_backend = et_qnn.delegates(lowered)
        if not by_backend.get(et_qnn.DELEGATE):
            raise ExecuTorchUnsupported(
                f"nn.Module.to(torchnative.device.npu): the {et_qnn.DELEGATE} partitioner took no "
                f"part of the KV cache program (delegates: {by_backend}; ops left: {sorted(left)}).")
    sig = lowered.graph_signature
    mutated = set(sig.buffers_to_mutate.values())
    for node in lowered.graph.nodes:
        if node.op == "placeholder" and sig.inputs_to_buffers.get(node.name) in mutated:
            node.meta["et_init_buffer"] = True
    # Read back from the graph the emitter reads, not from the loop above.
    initialized = [sig.inputs_to_buffers[n.name] for n in lowered.graph.nodes
                   if n.op == "placeholder" and n.meta.get("et_init_buffer")
                   and n.name in sig.inputs_to_buffers]
    # Issue #21: the Qualcomm partitioner takes mutated buffers into its delegate, which then
    # owns their memory; the lowered program no longer names them. That memory starts as zeros
    # (scripts/vendor/vendor_qnn.py PATCHES), the only initial data it can be given.
    held = et_qnn.held_buffers(lowered) if qnn else {}
    if held and not mutated:
        nonzero_start = sorted(name for name, zeros in held.items() if not zeros)
        if nonzero_start:
            raise ExecuTorchUnsupported(
                f"nn.Module.to(torchnative.device.npu): the {et_qnn.DELEGATE} delegate holds the "
                f"KV cache program's mutated buffers, whose memory starts as zeros, and "
                f"{nonzero_start} do not start as zeros.")
    elif not initialized or set(initialized) != mutated:
        raise ExecuTorchUnsupported(
            f"nn.Module.to(torchnative.device.npu): the KV cache program's mutated buffers "
            f"{sorted(mutated)} are not all serialised with initial data (marked: "
            f"{sorted(initialized)}; held by a delegate: {sorted(held)}); an empty mutation "
            f"set means torch.export recorded none, and the program would not keep the cache "
            f"between calls.")
    ep = lowered = sig = node = None  # issue #443: no stage outlives its use
    hand = [edge]
    del edge
    prog, nbytes = _emit_and_load(hand)
    method = prog.load_method("forward")
    meta = dict(prog.method_meta("forward"))
    info = {
        "max_cache_len": max_cache_len,
        "attention": attention,
        "rope": rope,
        "reshaped": reshaped,
        "program_bytes": nbytes,
        # Read after load_method: what the delegate packed and gave back (#443).
        "released_bytes": prog.released_bytes,
        "delegated_subgraphs": delegated,
        "left_outside_delegate": left,
        "method_backends": list(meta.get("backends") or []),
        "initialized_buffers": sorted(initialized),
        # Issue #21: mutated buffers the Qualcomm delegate took; it keeps their memory.
        "delegate_held_buffers": sorted(held),
        # Issue #21: tokens a call takes (None: 1 to max_cache_len - 1, symbolic)
        # and, for the Qualcomm lowering, the subgraphs each back end took.
        "step_tokens": 1 if qnn else None,
        "delegates": by_backend,
        "calls": [],
        "counters": None,
    }
    return _CacheProgram(method, info)


def _guards(ep, leaves, tensor_pos):
    """Per tensor input, its dtype and each dimension as an int or the
    (lower, upper) range the exported program holds for it, read from
    `ep.range_constraints`, not from what was asked for."""
    placeholders = {n.name: n for n in ep.graph.nodes if n.op == "placeholder"}
    names = list(ep.graph_signature.user_inputs)
    metas = []
    for k, i in enumerate(tensor_pos):
        t = leaves[i]
        val = placeholders[names[k]].meta.get("val") if k < len(names) else None
        dims = []
        for d, size in enumerate(t.shape):
            got = val.shape[d] if val is not None else int(size)
            if isinstance(got, int):
                dims.append(int(got))
                continue
            rng = ep.range_constraints.get(got.node.expr)
            lo = int(rng.lower) if rng is not None else int(size)
            up = rng.upper if rng is not None else int(size)
            try:
                up = int(up)
            except (TypeError, ValueError, OverflowError):
                up = int(size)  # an unbounded range: keep only what was seen
            dims.append((lo, up))
        metas.append((t.dtype, dims))
    return metas


# ------------------------------------------------------------------ forward

class ExecuTorchForward:
    """The `forward` `.to(device.npu)` installs: compile on first fit, then run.

    Holds the class's own forward, bound to the module, so the module is
    captured through the code it was written with. `programs` is the list of
    compiled programs; `report` (also the module's `.torchnative_offload`) is
    updated after each compile and each call."""

    def __init__(self, model, report, max_seq_len):
        import functools
        import inspect

        self._model = model
        self._forward = type(model).forward.__get__(model)
        # transformers reads `inspect.signature(model.forward)` to decide what
        # generate passes (cache_position, logits_to_keep, ...): it must see
        # the module's own signature, not `*args, **kwargs`.
        functools.update_wrapper(self, self._forward)
        self.__signature__ = inspect.signature(self._forward)
        self._max_seq_len = int(max_seq_len)
        self.programs = []
        self._cache = None       # R5b's cache program, compiled on the first cache call
        self._cache_next = 0     # the next position the cache program's buffers expect
        self._cache_owner = None # the past_key_values object of the sequence in the buffers
        self._cache_len = 0      # positions the cache program holds
        self._cache_ids = []     # the token ids of the sequence in the buffers, for a refill
        self._cache_compiles = 0
        self.report = report

    def __call__(self, *args, **kwargs):
        import torch
        from torch.utils import _pytree as pytree

        if kwargs.get("use_cache") or kwargs.get("past_key_values") is not None:
            return self._call_cache(args, kwargs)
        if "use_cache" not in kwargs and "use_cache" in self.__signature__.parameters:
            # Unset, a transformers forward reads `config.use_cache` (True for
            # a causal LM) and builds a DynamicCache inside the traced forward
            # (run 44980924096: Qwen3's `past_key_values.update` was in the
            # graph). A plain call runs the full forward, R5a's program: the
            # output's `past_key_values` is None where upstream's is a
            # DynamicCache. `use_cache=True` takes the cache program (R5b).
            kwargs = dict(kwargs, use_cache=False)
        leaves, spec, tensor_pos, consts = _flatten_call(args, kwargs)
        for i in tensor_pos:
            if leaves[i].requires_grad and torch.is_grad_enabled():
                raise ExecuTorchUnsupported(
                    "nn.Module.to(torchnative.device.npu): an ExecuTorch program has no "
                    "backward; input requires grad. Call under torch.no_grad().")
        program = next((p for p in self.programs if p.fits(spec, tensor_pos, consts, leaves)), None)
        if program is None:
            program = self._compile(leaves, spec, tensor_pos, consts)
        outs = program.method.execute([leaves[i].contiguous() for i in tensor_pos])
        program.info["counters"] = dict(program.method.counters())
        flat = list(program.out_consts)
        for i, t in zip(program.out_tensor_pos, outs):
            flat[i] = t
        return pytree.tree_unflatten(flat, program.out_spec)

    def _call_cache(self, args, kwargs):
        """R5b: run one prefill or decode step through the cache program."""
        import torch

        bound = self.__signature__.bind_partial(*args, **kwargs).arguments
        extra = bound.pop("kwargs", None) or {}
        bound.update(extra)

        def refuse(why):
            raise ExecuTorchUnsupported(
                f"nn.Module.to(torchnative.device.npu): the KV cache path (issue #423, step R5b) "
                f"{why}. Refusing rather than answering from a cache that does not hold it.")

        for name in ("inputs_embeds", "token_type_ids"):
            if bound.get(name) is not None:
                refuse(f"takes input_ids only, not {name}")
        for name in ("output_attentions", "output_hidden_states"):
            if bound.get(name):
                refuse(f"returns logits only, not {name.replace('output_', '')}")
        ids = bound.get("input_ids")
        if ids is None or ids.dim() != 2:
            refuse("needs input_ids of shape [batch, length]")
        if ids.shape[0] != 1:
            refuse(f"runs batch size 1 (the StaticCache is allocated for one sequence); got batch "
                   f"{ids.shape[0]}")
        if ids.requires_grad and torch.is_grad_enabled():
            refuse("has no backward; input requires grad. Call under torch.no_grad()")
        length = int(ids.shape[1])
        mask = bound.get("attention_mask")
        if mask is not None and not bool((mask != 0).all()):
            refuse("runs without padding; attention_mask has zeros (left or right padding)")
        # Where this step sits in the sequence. transformers 5.15.1's generate
        # passes no cache_position (the model derives it from
        # `past_key_values.get_seq_length()`, which stays 0 here because the
        # cache is the program's), but it passes position_ids: [[0..L-1]] for
        # the prefill, then [[L]], [[L+1]], ... (measured). Without either,
        # the past_key_values object stands for the sequence: a new object
        # starts at 0, the same object continues.
        past = bound.get("past_key_values")
        pos = bound.get("cache_position")
        if pos is None and bound.get("position_ids") is not None:
            pos = bound["position_ids"].reshape(-1)
        if pos is None:
            start = self._cache_next if (past is not None and past is self._cache_owner) else 0
            pos = torch.arange(start, start + length, dtype=torch.long)
        pos = pos.to(torch.long)
        start = int(pos[0]) if pos.numel() else 0
        if pos.dim() != 1 or pos.numel() != length or not bool(
                (pos == torch.arange(start, start + length, dtype=torch.long)).all()):
            refuse(f"takes consecutive cache positions matching input_ids' {length} tokens; got "
                   f"{pos.tolist()[:8]}")
        if start not in (0, self._cache_next):
            refuse(f"continues from position {self._cache_next} or restarts at 0; got {start}")
        position_ids = bound.get("position_ids")
        if position_ids is not None and not bool((position_ids.reshape(-1).to(torch.long) == pos).all()):
            refuse(f"takes position_ids equal to the cache positions; got position_ids "
                   f"{position_ids.reshape(-1).tolist()[:8]} for positions {pos.tolist()[:8]}")
        if start + length > self._max_seq_len:
            refuse(f"holds max_seq_len={self._max_seq_len} positions and this step needs "
                   f"{start + length}; pass .to(device.npu, max_seq_len=...) with a larger value")
        if start == 0:
            self._cache_ids = []
        if self._cache is None or start + length > self._cache_len:
            self._grow_cache(start, length)
        keep = bound.get("logits_to_keep", 0)
        logits = self._run_cache(ids, pos, keep if isinstance(keep, int) else 0)
        self._cache_next = start + length
        self._cache_owner = past
        self._cache_ids.append(ids.detach().clone())
        info = self._cache.info
        info["calls"].append([length, start])
        info["counters"] = dict(self._cache.method.counters())
        if isinstance(keep, int) and keep > 0:
            logits = logits[:, -keep:, :]
        from transformers.modeling_outputs import CausalLMOutputWithPast

        return CausalLMOutputWithPast(logits=logits, past_key_values=bound.get("past_key_values"))

    def _run_cache(self, ids, pos, keep=0):
        """The cache program on `ids` at positions `pos`; the logits of every
        token, or of the last `keep` when the caller wants no more. A program
        with static shapes (the Qualcomm lowering, issue #21) takes one token
        a call, so a longer input is that many calls."""
        import torch

        method = self._cache.method
        if self._cache.info.get("step_tokens") != 1:
            return method.execute([ids.contiguous(), pos.contiguous()])[0]
        length = int(ids.shape[1])
        first = length - keep if 0 < keep < length else 0
        rows = []
        for i in range(length):
            row = method.execute([ids[:, i:i + 1].contiguous(), pos[i:i + 1].contiguous()])[0]
            if i >= first:
                rows.append(row)
        return rows[0] if len(rows) == 1 else torch.cat(rows, dim=1)

    def _grow_cache(self, start, length):
        """Compile the cache program long enough for positions up to
        `start + length`, and refill it with the sequence's tokens before `start`.

        The length doubles from `INITIAL_CACHE_LEN` (or from the current one)
        until it holds the step, and a call's tokens fit the program's symbolic
        range, which is one shorter; at most `max_seq_len`. The old program is
        dropped before the new one is lowered: the lowering's peak is the
        device's limit (issue #443), and the old buffers cannot be copied over,
        so the refill recomputes them from the token ids."""
        import torch

        n = self._cache_len or int(INITIAL_CACHE_LEN)
        while n < start + length or length > n - 1:
            n *= 2
        n = min(n, self._max_seq_len)
        history = torch.cat(self._cache_ids, dim=1) if (start and self._cache_ids) else None
        if start and (history is None or history.shape[1] != start):
            raise ExecuTorchUnsupported(
                f"nn.Module.to(torchnative.device.npu): the KV cache must grow at position {start} "
                f"but holds the token ids of {0 if history is None else history.shape[1]} positions; "
                f"refusing rather than refilling it wrongly.")
        self._cache = None
        self._compile_cache(n)
        if history is None:
            return
        chunk = max(1, min(int(REFILL_CHUNK), n - 1))
        calls = 0
        for lo in range(0, start, chunk):
            part = history[:, lo:lo + chunk].contiguous()
            where = torch.arange(lo, lo + part.shape[1], dtype=torch.long)
            self._run_cache(part, where, keep=1)
            calls += 1
        self.report.setdefault("cache_refills", []).append([start, calls])

    def _lower_cache_for_this_device(self, max_cache_len):
        """The Qualcomm HTP lowering where its back end can run (issue #21;
        owner 2026-11-07: Qualcomm HTP after XNNPACK and Vulkan), else XNNPACK.

        `report["npu_delegate"]` names the delegate the program was lowered
        for and `report["qnn_refusal"]` why the Qualcomm one was not used: the
        back end's own reason (`et_qnn.refusal`), or what its lowering of this
        model raised, in which case the XNNPACK program is compiled instead
        and a warning says so. TORCHNATIVE_NPU_DELEGATE=xnnpack skips the
        Qualcomm lowering; =qnn makes its refusal an error."""
        import os

        from . import et_qnn

        asked = os.environ.get("TORCHNATIVE_NPU_DELEGATE", "").strip().lower()
        if asked not in ("", "qnn", "xnnpack"):
            raise ExecuTorchUnsupported(
                f"nn.Module.to(torchnative.device.npu): TORCHNATIVE_NPU_DELEGATE={asked!r} is not "
                f"one of 'qnn', 'xnnpack'.")
        why = "TORCHNATIVE_NPU_DELEGATE=xnnpack" if asked == "xnnpack" else et_qnn.refusal()
        if why is None:
            try:
                program = _lower_cache(self._model, self._forward, max_cache_len, qnn=True)
            except Exception as exc:  # noqa: BLE001 - named in the report, then XNNPACK
                if asked == "qnn":
                    raise
                why = f"its lowering of this model raised {type(exc).__name__}: {str(exc)[:400]}"
                warnings.warn(
                    f"nn.Module.to(torchnative.device.npu): the {et_qnn.DELEGATE} lowering failed, so "
                    f"the KV cache program runs in the {DELEGATE} (on the CPU) instead: {why}",
                    UserWarning, stacklevel=5)
            else:
                self.report["npu_delegate"] = et_qnn.DELEGATE
                self.report["qnn_refusal"] = None
                return program
        elif asked == "qnn":
            raise ExecuTorchUnsupported(
                f"nn.Module.to(torchnative.device.npu): TORCHNATIVE_NPU_DELEGATE=qnn, and the "
                f"{et_qnn.DELEGATE} cannot run here: {why}")
        self.report["npu_delegate"] = DELEGATE
        self.report["qnn_refusal"] = why
        return _lower_cache(self._model, self._forward, max_cache_len)

    def _compile_cache(self, max_cache_len):
        holders = [k for k, v in self._model.__dict__.items() if v is self.report]
        try:
            program = self._lower_cache_for_this_device(max_cache_len)
        finally:
            for k in holders:
                self._model.__dict__[k] = self.report
        self._cache = program
        self._cache_len = max_cache_len
        self._cache_compiles += 1
        self.report["cache"] = program.info
        self.report.setdefault("cache_lens", []).append(max_cache_len)
        self.report["compiles"] = len(self.programs) + self._cache_compiles
        if program.info["left_outside_delegate"]:
            self.report["fully_delegated"] = False
            left = ", ".join(f"{k} x{v}" for k, v in sorted(program.info["left_outside_delegate"].items()))
            where = (f"{DELEGATE} (on the CPU)" if not program.info["delegates"] else
                     ", ".join(f"{k} x{v}" for k, v in sorted(program.info["delegates"].items())))
            warnings.warn(
                f"nn.Module.to(torchnative.device.npu): the KV cache program is a PARTIAL "
                f"delegation. {program.info['delegated_subgraphs']} subgraph(s) run in the "
                f"{where}; ops left on ExecuTorch's portable kernels: {left}.",
                UserWarning,
                stacklevel=4,
            )

    def _compile(self, leaves, spec, tensor_pos, consts):
        max_seq_len = self._max_seq_len
        _, length = _seq_dims(leaves, tensor_pos)
        while length is not None and length > max_seq_len:
            max_seq_len *= 2
        # Non-strict `torch.export` snapshots every module attribute with
        # `pytree.tree_map` and puts the snapshot back with `__dict__.update`
        # (`torch/_functorch/_aot_autograd/frontend_utils.py`,
        # `_detect_attribute_assignment`). tree_map rebuilds a plain dict, so
        # `.torchnative_offload` came back as a copy that no later compile
        # updates: the report said 0 compiles after one (measured locally on
        # #430 @ e4409071). The attributes holding the report are pointed back at it.
        holders = [k for k, v in self._model.__dict__.items() if v is self.report]
        try:
            program = _lower(self._model, self._forward, leaves, spec, tensor_pos, consts, max_seq_len)
        finally:
            for k in holders:
                self._model.__dict__[k] = self.report
        self.programs.append(program)
        self.report["programs"].append(program.info)
        self.report["compiles"] = len(self.programs) + self._cache_compiles
        if program.info["left_outside_delegate"]:
            self.report["fully_delegated"] = False
            left = ", ".join(f"{k} x{v}" for k, v in sorted(program.info["left_outside_delegate"].items()))
            warnings.warn(
                f"nn.Module.to(torchnative.device.npu): a PARTIAL delegation. "
                f"{program.info['delegated_subgraphs']} subgraph(s) run in the {DELEGATE} "
                f"(on the CPU); ops left on ExecuTorch's portable kernels: {left}. The "
                f"report is on the model as `.torchnative_offload`.",
                UserWarning,
                stacklevel=4,
            )
        if program.info["export_refusal"]:
            warnings.warn(
                f"nn.Module.to(torchnative.device.npu): torch.export refused a symbolic "
                f"sequence length for this call ({program.info['export_refusal'][:200]}), "
                f"so this program has static shapes and another length compiles again.",
                UserWarning,
                stacklevel=4,
            )
        return program

    def counters(self):
        """Each program's method counters, read now (the cache program last, if compiled)."""
        out = [dict(p.method.counters()) for p in self.programs]
        if self._cache is not None:
            out.append(dict(self._cache.method.counters()))
        return out


def _rmsnorm_eps(mod):
    for attr in ("variance_epsilon", "eps"):
        val = getattr(mod, attr, None)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
            return float(val)
    return None


def _rmsnorm_refusal(mod, eps):
    """`None` if the leaf computes `weight * f(x * rsqrt(mean(x^2, -1) + eps))`
    (accumulated in float32), else why not. The same probe and tolerance as
    `intelnpu._rmsnorm_refusal` (64 ulp of the weight's dtype times the scale,
    and the probe must tell RMSNorm from a mean-subtracting LayerNorm)."""
    import torch

    w = mod.weight
    if not w.dtype.is_floating_point:
        return f"`weight` has dtype {w.dtype}"
    if getattr(mod, "bias", None) is not None:
        return "it has a `bias`"
    hidden = int(w.shape[0])
    probe = (torch.sin(torch.arange(6 * hidden, dtype=torch.float32) * 0.41 + 0.3)
             * 1.5 + 0.5).reshape(2, 3, hidden).to(w.dtype)
    try:
        with torch.no_grad():
            got = mod(probe)
            pf = probe.to(torch.float32)
            ref = (pf * torch.rsqrt(pf.pow(2).mean(-1, keepdim=True) + eps)).to(w.dtype) * w
            c = pf - pf.mean(-1, keepdim=True)
            ln = (c * torch.rsqrt(c.pow(2).mean(-1, keepdim=True) + eps)).to(w.dtype) * w
    except Exception as exc:  # noqa: BLE001
        return f"a probe call raised {type(exc).__name__}: {exc}"
    if tuple(getattr(got, "shape", ())) != tuple(ref.shape):
        return f"it returned shape {tuple(getattr(got, 'shape', ()))}, not {tuple(ref.shape)}"
    tol = 64 * float(torch.finfo(w.dtype).eps) * max(float(ref.abs().max()), 1e-30)
    if not float((ref - ln).abs().max()) > 10 * tol:
        return "the probe cannot tell it from a mean-subtracting LayerNorm"
    err = float((got.to(ref.dtype) - ref).abs().max())
    if not err <= tol:
        return f"it differs from x * rsqrt(mean(x^2) + eps) * weight by {err:.3e} (tolerance {tol:.3e})"
    return None


def _delegable_rmsnorm_forward(mod, eps):
    """The leaf's arithmetic in ops XNNPACK's partitioner takes under a symbolic
    sequence length.

    Issue #443, measured on SmolLM2-135M (host, 2026-12-11): the leaf's
    `pow(2).mean(-1, keepdim=True) + eps` left two cuts in every norm: XNNPACK
    takes `mean.dim` only on rank 4 over dims (2, 3) (`MeanDimConfig`), and
    `add.Scalar` has no XNNPACK config at all. A rank-4 view does not help,
    because a reshape with a symbolic size is refused too (`ViewCopyConfig`).
    So the mean of `x * x` over the last axis is a `linear` with a `[1, H]`
    weight of `1/H`, and eps is a one-element tensor (`add.Tensor`). Both
    constants are float32, as the leaf's own accumulation is."""
    import torch

    width = int(mod.weight.shape[0])
    inv_width = torch.full((1, width), 1.0 / width, dtype=torch.float32)
    eps_t = torch.tensor([eps], dtype=torch.float32)
    eps_root_t = torch.tensor([eps ** 0.5], dtype=torch.float32)

    def forward(hidden_states):
        dtype = hidden_states.dtype
        h = hidden_states.to(torch.float32)
        if _HALF_RANGE[0]:
            # Issue #21: the Qualcomm HTP computes a float32 graph in float16, where `h * h`
            # is infinite past |h| = 256, and one position of a decoder goes far beyond
            # (SmolLM2-135M: 19279 after the fourth layer; Galaxy Z Flip4, 2026-12-13, the
            # logits were wrong from four layers on). Only the mean square is taken of the
            # vector divided by its largest magnitude, where it lies in [1/H, 1]; `h` itself
            # is multiplied as it is, because the small elements of such a vector would fall
            # under float16's smallest normal number once divided:
            # h * rsqrt(mean(h^2) + eps) == h * rsqrt(mean(y^2) + eps / peak^2) / peak.
            peak = h.abs().amax(dim=-1, keepdim=True).clamp_min(_HALF_PEAK_FLOOR)
            y = h / peak
            var = torch.nn.functional.linear(y * y, inv_width)
            e = eps_root_t / peak
            return mod.weight * (h * (torch.rsqrt(var + e * e) / peak)).to(dtype)
        var = torch.nn.functional.linear(h * h, inv_width)
        return mod.weight * (h * torch.rsqrt(var + eps_t)).to(dtype)

    return forward


#: Set while a program is traced for a back end that computes in float16 (the Qualcomm HTP):
#: the RMSNorm leaves then trace the form that stays inside float16's range.
_HALF_RANGE = [False]
#: Below this magnitude a vector is treated as this large, so that `sqrt(eps) / peak` and
#: `1 / peak` stay finite in float16.
_HALF_PEAK_FLOOR = 1e-3


def _export(model, stats, *args, **kwargs):
    """`torch.export.export`, with transformers' sdpa attention and rotary
    embedding swapped for delegable ones while it traces; `stats` is the
    (attention, rope) pair of dicts that get this trace's counts."""
    import torch

    attention, rope = stats
    with _DelegableAttention(model, attention), _DelegableRope(model, rope):
        return torch.export.export(*args, **kwargs)


class _DelegableRope:
    """Issue #443 step 4, option C (leader, 2026-12-11; the form is an agent
    proposal). transformers' `apply_rotary_pos_emb` reaches the program as
    `rotate_half`'s two `slice_copy` per tensor, refused under a symbolic
    length, and the non-trailing `unsqueeze(1)` of cos and sin (120 slices and
    60 unsqueezes in SmolLM2-135M, measured on the host 2026-12-11).

    While exporting, each modeling module that defines `apply_rotary_pos_emb`
    and holds one of the model's submodules gets this instance in its place
    (restored on exit), only if a probe on real tensors gives the original's
    answer exactly; a module whose rotary differs (partial, interleaved, other
    arguments) keeps its own and is named in `refused`. The same arithmetic:
    `rotate_half(x)` is `linear(x, R)` with `R` the signed permutation it
    applies, and cos and sin broadcast from `[1, s, d]` to `[1, h, s, d]`
    without the unsqueeze, which is the same only for batch 1; another batch,
    `unsqueeze_dim` or rank goes to the original and is counted."""

    def __init__(self, model, stats):
        import sys

        import torch

        self.stats = stats
        self.rot = {}
        cfg = getattr(model, "config", None)
        cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        dims = set()
        for mod in model.modules():
            dim = getattr(mod, "head_dim", None)
            if isinstance(dim, int) and dim > 0 and dim % 2 == 0:
                dims.add(dim)
        dim = getattr(cfg, "head_dim", None)
        if isinstance(dim, int) and dim > 0 and dim % 2 == 0:
            dims.add(dim)
        for d in dims:
            half = d // 2
            r = torch.zeros((d, d), dtype=torch.float32)
            for i in range(half):
                r[i, i + half] = -1.0
                r[i + half, i] = 1.0
            # one constant for q and one for k (see _DelegableAttention)
            self.rot[d] = (r, r.clone())
        names = {type(m).__module__ for m in model.modules()}
        self.targets = [sys.modules[n] for n in sorted(names)
                        if n in sys.modules and callable(getattr(sys.modules[n], "apply_rotary_pos_emb", None))]
        self.saved = []

    def _probe(self, original):
        """`None` if this computes the original's answer on a probe, else why not."""
        import torch

        if not self.rot:
            return "no head_dim"
        for d in self.rot:
            q = torch.sin(torch.arange(2 * 3 * d, dtype=torch.float32) * 0.37 + 0.1).reshape(1, 2, 3, d)
            k = torch.cos(torch.arange(2 * 3 * d, dtype=torch.float32) * 0.23 + 0.4).reshape(1, 2, 3, d)
            ang = torch.arange(3 * d, dtype=torch.float32).reshape(1, 3, d) * 0.11
            try:
                want = original(q, k, torch.cos(ang), torch.sin(ang))
            except Exception as exc:  # noqa: BLE001 - a different signature is a reason
                return f"the original raised {type(exc).__name__} on the probe"
            got = self._apply(q, k, torch.cos(ang), torch.sin(ang))
            if not (isinstance(want, tuple) and len(want) == 2
                    and all(torch.equal(w, g) for w, g in zip(want, got))):
                return f"the probe's answer differs at head_dim {d}"
        return None

    def _apply(self, q, k, cos, sin):
        import torch

        r_q, r_k = self.rot[q.shape[-1]]
        q_embed = q * cos + torch.nn.functional.linear(q, r_q) * sin
        k_embed = k * cos + torch.nn.functional.linear(k, r_k) * sin
        return q_embed, k_embed

    def __enter__(self):
        self.stats.clear()
        self.stats.update({"delegable": 0, "fallback": {}, "swapped": [], "refused": {}})
        for ns in self.targets:
            original = ns.apply_rotary_pos_emb
            why = self._probe(original)
            if why is not None:
                self.stats["refused"][ns.__name__] = why
                continue
            self.saved.append((ns, original))
            ns.apply_rotary_pos_emb = self._wrap(original)
            self.stats["swapped"].append(ns.__name__)
        return self

    def __exit__(self, *exc):
        for ns, original in self.saved:
            ns.apply_rotary_pos_emb = original
        self.saved = []
        return False

    def _wrap(self, original):
        def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1, **kwargs):
            why = None
            if kwargs or unsqueeze_dim != 1:
                why = "arguments"
            elif q.dim() != 4 or k.dim() != 4 or cos.dim() != 3 or sin.dim() != 3:
                why = "rank"
            elif cos.shape[0] != 1 or q.shape[0] != 1:
                why = "batch"
            elif q.shape[-1] not in self.rot or k.shape[-1] != q.shape[-1]:
                why = "head_dim"
            if why is not None:
                self.stats["fallback"][why] = self.stats["fallback"].get(why, 0) + 1
                return original(q, k, cos, sin, unsqueeze_dim, **kwargs)
            self.stats["delegable"] += 1
            return self._apply(q, k, cos, sin)

        return apply_rotary_pos_emb


class _DelegableAttention:
    """Issue #443 step 4, option B (leader, 2026-12-11; the form is an agent
    proposal). transformers' `sdpa_attention_forward` reaches the program as
    repeat_kv's `expand_copy`, the bool mask's `where` in every layer and
    `_safe_softmax`'s guard (`eq`, `any`, `logical_not`, `full_like`,
    `where`): XNNPACK has a config for none of them, so every layer's attention
    left the delegate, and the expand copied the whole cache (18.9 MB per copy
    in SmolLM2-135M at 8192 positions). Measured on the host, 2026-12-11.

    While exporting, the shared `ALL_ATTENTION_FUNCTIONS["sdpa"]` is this
    instance (a local override on that one object, removed on exit; a model
    with its own interface object keeps upstream's). The same arithmetic in ops
    XNNPACK takes: the KV heads expanded by a `linear` with a one-hot weight,
    the bool mask made additive once per program and added, a plain softmax
    (a causal row always sees its own position, so `_safe_softmax`'s all-masked
    guard cannot fire), the scale a tensor `mul`. Anything else goes to
    upstream's function and is counted by reason: no mask, dropout, a dtype but
    float32, position bias, a sliding window, softcap, attention sinks,
    `output_attentions`, an unexpected head count or scale. Constants are made
    here, before the trace, so export lifts them instead of tracing their
    construction."""

    def __init__(self, model, stats):
        import math

        import torch

        self.stats = stats
        cfg = getattr(model, "config", None)
        cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        n_q = getattr(cfg, "num_attention_heads", None)
        n_kv = getattr(cfg, "num_key_value_heads", None) or n_q
        self.heads = (n_q, n_kv)
        self.expand = None
        if n_q and n_kv and n_q % n_kv == 0 and n_q != n_kv:
            rep = n_q // n_kv
            one_hot = torch.tensor([[1.0 if h // rep == g else 0.0 for g in range(n_kv)]
                                    for h in range(n_q)], dtype=torch.float32)
            # One constant per use: a constant feeding two nodes of one delegate
            # subgraph made exir's later fake-tensor run of that delegate fail
            # ("lifted_tensor_6 is not a buffer"; the rotary swap, 2026-12-11).
            self.expand = (one_hot, one_hot.clone())
        scales = set()
        for mod in model.modules():
            val = getattr(mod, "scaling", None)
            if isinstance(val, float):
                scales.add(val)
            dim = getattr(mod, "head_dim", None)
            if isinstance(dim, int) and dim > 0:
                scales.add(1.0 / math.sqrt(dim))
        self.scales = {v: torch.tensor(v, dtype=torch.float32) for v in scales}
        self.zero = torch.tensor(0.0, dtype=torch.float32)
        self.ninf = torch.tensor(float("-inf"), dtype=torch.float32)
        self.masks = {}
        self.saved = None

    def __enter__(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        self.stats.clear()
        self.stats.update({"delegable": 0, "fallback": {}})
        local = ALL_ATTENTION_FUNCTIONS._local_mapping
        self.saved = ("sdpa" in local, local.get("sdpa"))
        self.upstream = ALL_ATTENTION_FUNCTIONS["sdpa"]
        ALL_ATTENTION_FUNCTIONS["sdpa"] = self
        return self

    def __exit__(self, *exc):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        had, old = self.saved
        if had:
            ALL_ATTENTION_FUNCTIONS["sdpa"] = old
        else:
            del ALL_ATTENTION_FUNCTIONS["sdpa"]
        self.masks.clear()
        return False

    def _why_not(self, query, key, mask, dropout, scale, kwargs):
        import torch

        if mask is None:
            return "no mask"
        if dropout:
            return "dropout"
        if query.dtype != torch.float32 or key.dtype != torch.float32:
            return "dtype"
        for name in ("position_bias", "sliding_window", "softcap", "s_aux"):
            if kwargs.get(name) is not None:
                return name
        if kwargs.get("output_attentions"):
            return "output_attentions"
        if query.dim() != 4 or mask.dim() != 4 or (query.shape[1], key.shape[1]) != self.heads:
            return "heads"
        if scale not in self.scales:
            return "scale"
        if mask.dtype not in (torch.bool, torch.float32):
            return "mask dtype"
        return None

    def __call__(self, module, query, key, value, attention_mask, dropout=0.0, scaling=None,
                 is_causal=None, **kwargs):
        import math

        import torch

        scale = scaling if scaling is not None else 1.0 / math.sqrt(query.shape[-1])
        why = self._why_not(query, key, attention_mask, dropout, scale, kwargs)
        if why is not None:
            self.stats["fallback"][why] = self.stats["fallback"].get(why, 0) + 1
            return self.upstream(module, query, key, value, attention_mask, dropout=dropout,
                                 scaling=scaling, is_causal=is_causal, **kwargs)
        self.stats["delegable"] += 1
        if self.expand is not None:
            # [b, kv, L, d] -> [b, L, d, kv] @ one-hot^T -> [b, L, d, q] -> [b, q, L, d]
            key = torch.nn.functional.linear(key.permute(0, 2, 3, 1), self.expand[0]).permute(0, 3, 1, 2)
            value = torch.nn.functional.linear(value.permute(0, 2, 3, 1), self.expand[1]).permute(0, 3, 1, 2)
        held = self.masks.get(id(attention_mask))
        if held is None or held[0] is not attention_mask:
            add = (torch.where(attention_mask, self.zero, self.ninf)
                   if attention_mask.dtype == torch.bool else attention_mask)
            held = (attention_mask, add)
            self.masks[id(attention_mask)] = held
        scores = torch.matmul(query, key.transpose(-1, -2)) * self.scales[scale] + held[1]
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, value)
        return out.transpose(1, 2).contiguous(), None


def _swap_rmsnorm_leaves(model):
    """Give every RMSNorm leaf the delegable forward; return the names swapped.

    A leaf qualifies by shape (no children, class name ending in `RMSNorm`, a
    1-D `weight`, a float `variance_epsilon`/`eps`) and then by a probe that
    it computes RMSNorm (`_rmsnorm_refusal`). The forward is set on the
    instance, so parameters, `state_dict()` and the module tree are untouched;
    a leaf the probe rejects keeps its own forward."""
    swapped = []
    for name, mod in model.named_modules():
        # The root's forward becomes `ExecuTorchForward` itself.
        if mod is model or list(mod.named_children()) or not type(mod).__name__.endswith("RMSNorm"):
            continue
        w = getattr(mod, "weight", None)
        eps = _rmsnorm_eps(mod)
        if w is None or not hasattr(w, "dim") or w.dim() != 1 or eps is None:
            continue
        if "forward" in mod.__dict__ or _rmsnorm_refusal(mod, eps) is not None:
            continue
        mod.forward = _delegable_rmsnorm_forward(mod, eps)
        swapped.append(name)
    return swapped


def _compile_model(model, *, max_seq_len=None):
    """Swap `model.forward` for an `ExecuTorchForward`; return `(model, report)`.

    In place, as the openvino and coreml arms are: the same `nn.Module` comes
    back with its parameters, `state_dict()` and children."""
    refusal = runtime_refusal()
    if refusal:
        raise ExecuTorchUnsupported(f"nn.Module.to(torchnative.device.npu) through ExecuTorch: {refusal}")
    if isinstance(model.__dict__.get("forward"), ExecuTorchForward):
        raise ExecuTorchUnsupported("nn.Module.to(torchnative.device.npu): this module is already "
                                    "on the ExecuTorch path")
    if max_seq_len is None:
        cfg = getattr(model, "config", None)
        max_seq_len = getattr(cfg, "max_position_embeddings", None) or DEFAULT_MAX_SEQ_LEN
    if int(max_seq_len) < 1:
        raise ValueError(f"max_seq_len must be at least 1, got {max_seq_len!r}")
    report = {
        "backend": BACKEND,
        "delegate": DELEGATE,
        "unit": UNIT,
        "max_seq_len": int(max_seq_len),
        "compiles": 0,
        "fully_delegated": True,
        "programs": [],
    }
    model.eval()
    report["rmsnorm_leaves"] = len(_swap_rmsnorm_leaves(model))
    model.forward = ExecuTorchForward(model, report, max_seq_len)
    return model, report
