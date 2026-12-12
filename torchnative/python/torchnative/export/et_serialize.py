"""exir's serializer step, in Rust (issue #423, step R5-S1).

Owner, 2026-11-21 (asked by the leader, option (c) of decision 4): "Rust로
재구현": the serializer step is re-implemented in Rust and only exir's passes
are vendored, so no executorch Python package goes into the wheel.

Two functions keep exir 1.4.1's signatures and return what exir's return, byte
for byte:

* `serialize_pte_binary(pte_file, *, extract_delegate_segments=False,
  segment_alignment=128, constant_tensor_alignment=None,
  delegate_alignment=None)`: exir's `exir/_serialize/_program.py` function of
  that name. The work is `torch._C._et_serialize_pte` (`et_pte.rs`): segments,
  the extended header, and the program packed by a port of the `flatbuffers`
  Python `Builder` in the generated `Pack` order of `program.fbs`.
* `serialize_xnnpack_binary(xnnpack_graph, constant_data_bytes)`: exir's
  `backends/xnnpack/serialization/xnnpack_graph_serialize.py` function. The work
  is `torch._C._et_serialize_xnnpack` (`et.rs`): exir's JSON text of the graph,
  reproduced in Rust (`et_json.rs`), converted by the linked flatbuffers parser
  (#357) with the vendored `schema.fbs`, framed with the `XH00` header. It
  exists only where the runtime is built (`torch._C._et_runtime_info()`).

`serialize_pte_binary` returns exir's `Cord` when exir is importable (exir's
callers take `bytes(cord)` or `cord.write_to_file`), else `bytes`.

`install_serializer_hook()` puts both into exir in place of its own, wherever a
module holds them by name (the measured holders in executorch 1.4.1:
`exir._serialize._program`, `exir._serialize._serialize`, the package
`exir._serialize` as `_serialize_pte_binary`, `exir.lowered_backend_module`,
`backends.xnnpack.serialization.xnnpack_graph_serialize` and
`backends.xnnpack.xnnpack_preprocess`). With the hook installed, a lowering
runs no flatc and no exir serializer code.
"""

import sys
import threading

__all__ = [
    "TensorBytes",
    "loading_into_runtime",
    "SerializerNotLinked",
    "serialize_pte_binary",
    "serialize_xnnpack_binary",
    "install_serializer_hook",
    "uninstall_serializer_hook",
    "HOLDERS",
]


class SerializerNotLinked(RuntimeError):
    """The Rust serializer is not in this `torch._C`."""


#: (module, attribute, which) of every name exir 1.4.1 binds a serializer to.
HOLDERS = (
    ("executorch.exir._serialize._program", "serialize_pte_binary", "pte"),
    ("executorch.exir._serialize._serialize", "serialize_pte_binary", "pte"),
    ("executorch.exir._serialize", "_serialize_pte_binary", "pte"),
    ("executorch.exir.lowered_backend_module", "_serialize_pte_binary", "pte"),
    ("executorch.backends.xnnpack.serialization.xnnpack_graph_serialize", "serialize_xnnpack_binary", "xnnpack"),
    ("executorch.backends.xnnpack.xnnpack_preprocess", "serialize_xnnpack_binary", "xnnpack"),
)

_state = {"installed": None}
_sink = threading.local()


def _c(name):
    import torch

    fn = getattr(torch._C, name, None)
    if fn is None:
        why = ""
        info = getattr(torch._C, "_et_runtime_info", None)
        if info is not None:
            why = ": " + str(info().get("reason", ""))
        raise SerializerNotLinked(f"torch._C.{name} is not in this build (issue #423){why}")
    return fn


def _cord(data):
    try:
        from executorch.exir._serialize._cord import Cord
    except ImportError:
        return data
    return Cord(data)


def serialize_pte_binary(
    pte_file,
    *,
    extract_delegate_segments=False,
    segment_alignment=128,
    constant_tensor_alignment=None,
    delegate_alignment=None,
):
    """exir's `serialize_pte_binary`, computed by `torch._C._et_serialize_pte`."""
    return _cord(serialize_pte_bytes(
        pte_file,
        extract_delegate_segments=extract_delegate_segments,
        segment_alignment=segment_alignment,
        constant_tensor_alignment=constant_tensor_alignment,
        delegate_alignment=delegate_alignment,
    ))


def serialize_pte_bytes(
    pte_file,
    *,
    extract_delegate_segments=False,
    segment_alignment=128,
    constant_tensor_alignment=None,
    delegate_alignment=None,
):
    """`serialize_pte_binary`'s bytes, without wrapping them in an installed
    executorch's `Cord`. The vendored exir (issue #423, R5-V) wraps them in its
    own `Cord`."""
    mutable = None
    if getattr(pte_file, "mutable_data", None) is not None:
        mutable = []
        for i, buf in enumerate(pte_file.mutable_data):
            if not isinstance(buf.storage, bytes):
                # Cord.append's refusal in exir, kept so both fail alike.
                raise TypeError(f"Can only append bytes or Cords, received {type(buf.storage)} (mutable_data[{i}])")
            mutable.append(buf.storage)
    buffers = entries = None
    named = getattr(pte_file, "named_data", None)
    if named is not None:
        buffers = list(named.buffers)
        entries = [(key, entry.buffer_index, entry.alignment) for key, entry in named.pte_data.items()]
    sink = getattr(_sink, "active", None)
    if sink is not None:
        # Issue #443: the program goes straight into the runtime's own buffer.
        return sink.take(_c("_et_serialize_pte_load")(
            pte_file.program,
            mutable,
            buffers,
            entries,
            extract_delegate_segments=bool(extract_delegate_segments),
            segment_alignment=segment_alignment,
            constant_tensor_alignment=constant_tensor_alignment,
            delegate_alignment=delegate_alignment,
            release_loaded_data=sink.release,
            # The store is not read again: `to_executorch`'s result is dropped.
            consume_named_buffers=True,
        ))
    data = _c("_et_serialize_pte")(
        pte_file.program,
        mutable,
        buffers,
        entries,
        extract_delegate_segments=bool(extract_delegate_segments),
        segment_alignment=segment_alignment,
        constant_tensor_alignment=constant_tensor_alignment,
        delegate_alignment=delegate_alignment,
    )
    return data


class TensorBytes:
    """A tensor's storage as a bytes-like object, read in place (issue #443).

    exir's XNNPACK preprocess copied every delegated weight into a Python
    `bytes` for the named-data store (540 MB for SmolLM2-135M float32); on the
    Flip4 the free-threaded build's allocator keeps that memory resident after
    the bytes are freed. This object exposes the storage through the buffer
    protocol instead and keeps the tensor alive, so the weight is copied once,
    by the serializer, into the program. It answers what `NamedDataStore` asks
    of a `bytes`: `len`, a slice (as `bytes`), equality by content, and
    `hashlib` reading it as a buffer. `release()` drops the tensor once the
    serializer has copied it; the object is then empty."""

    __slots__ = ("_tensor", "_view")
    __hash__ = None

    def __init__(self, tensor):
        import ctypes

        # The shim's `untyped_storage()` is a snapshot, a copy made on every
        # call, whose `data_ptr()` is the address of the tensor's own buffer.
        # It is asked once, for the address and the size, and not kept: kept,
        # every weight was resident twice (measured on the Flip4, 1030 MB for
        # 538 MB of weights). The tensor is what keeps the buffer alive.
        storage = tensor.untyped_storage()
        size, address = storage.nbytes(), storage.data_ptr()
        del storage
        array = (ctypes.c_char * size).from_address(address) if size else b""
        self._tensor = tensor
        self._view = memoryview(array).cast("B").toreadonly()

    def __buffer__(self, flags):
        return memoryview(self._view)

    def __len__(self):
        return len(self._view)

    def __getitem__(self, index):
        got = self._view[index]
        return bytes(got) if isinstance(index, slice) else got

    def __eq__(self, other):
        try:
            return self._view == memoryview(other).cast("B")
        except TypeError:
            return NotImplemented

    def __ne__(self, other):
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    def __bytes__(self):
        return bytes(self._view)

    def release(self):
        self._view = memoryview(b"")
        self._tensor = None


class loading_into_runtime:
    """Within this context, the one program this thread serialises is loaded
    instead of returned (issue #443).

    `torch._C._et_serialize_pte_load` writes the program into the aligned
    buffer the loaded `EtProgram` owns, so it is never a Python `bytes` (which
    the free-threaded build's allocator keeps resident after it is freed;
    measured on the Flip4, 600 MB) and never copied by `_et_load`. The
    serializer then returns empty bytes, and `program` holds the result. A
    second program serialised inside the same context is refused by name: the
    caller asked for one, and taking the wrong one would load a different
    program without a word.

    `release=True` loads it so that the delegates' weights go back to the
    system once `load_method` has packed them (`EtProgram.released_bytes`);
    each method of such a program can be loaded once."""

    def __init__(self, release=False):
        self.program = None
        self.release = bool(release)

    def take(self, program):
        if self.program is not None:
            raise RuntimeError(
                "et_serialize.loading_into_runtime: a second program was serialised inside "
                "one context (issue #443); the context loads exactly one")
        self.program = program
        return b""

    def __enter__(self):
        if getattr(_sink, "active", None) is not None:
            raise RuntimeError("et_serialize.loading_into_runtime: already active on this thread")
        _sink.active = self
        return self

    def __exit__(self, *exc):
        _sink.active = None
        return False


def serialize_xnnpack_binary(xnnpack_graph, constant_data_bytes):
    """exir's `serialize_xnnpack_binary`, computed by `torch._C._et_serialize_xnnpack`."""
    return _c("_et_serialize_xnnpack")(xnnpack_graph, bytes(constant_data_bytes))


def install_serializer_hook(replacements=None):
    """Bind the Rust serializers wherever exir holds its own; returns what was replaced.

    `replacements` maps "pte" / "xnnpack" to the function to install (defaults:
    this module's two); it is a parameter only so a test can install stand-ins.
    The XNNPACK one is installed only when `torch._C._et_serialize_xnnpack`
    exists or a replacement is given. Idempotent.
    """
    import importlib

    if _state["installed"] is not None:
        return {"replaced": list(_state["installed"]["replaced"])}
    new = {"pte": serialize_pte_binary, "xnnpack": serialize_xnnpack_binary}
    if replacements:
        new.update(replacements)
    else:
        import torch

        if getattr(torch._C, "_et_serialize_xnnpack", None) is None:
            new.pop("xnnpack")
    originals = {}
    for module, attr, which in HOLDERS:
        if which not in new:
            continue
        try:
            mod = importlib.import_module(module)
        except ImportError:
            continue
        fn = getattr(mod, attr, None)
        if fn is not None and which not in originals:
            originals[which] = fn
    replaced = []
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        try:
            items = list(mod.__dict__.items())
        except Exception:  # noqa: BLE001 - a lazy module that refuses introspection
            continue
        for attr, value in items:
            for which, original in originals.items():
                if value is original:
                    setattr(mod, attr, new[which])
                    replaced.append((name, attr, which))
    _state["installed"] = {"originals": originals, "replaced": sorted(replaced)}
    return {"replaced": sorted(replaced)}


def uninstall_serializer_hook():
    """Put back what `install_serializer_hook` replaced."""
    installed = _state["installed"]
    if not installed:
        return
    for name, attr, which in installed["replaced"]:
        mod = sys.modules.get(name)
        if mod is not None:
            setattr(mod, attr, installed["originals"][which])
    _state["installed"] = None
