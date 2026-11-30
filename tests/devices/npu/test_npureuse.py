"""One infer request per compiled model, not one per call (torchnative #21, speed).

Measured on the Intel NPU (Core Ultra 7 155H, 2026-11-30, s1): with every module
static-1-row, decode ran at 0.84 tok/s against the CPU's 7.99. That is about
4.7 ms per lowered-module call over 253 calls per token. Each call created an
infer request, borrowed its input and output tensors, and freed the request again.

These tests drive the real ctypes `OpenVINO.infer` against a fake C library that
counts the calls, so they run on any host. They hold:

- N inferences on one compiled model create one request.
- A static model's tensors are borrowed once, so a call is memmove, infer and copy-out.
- `free_compiled` frees the request and its tensors before the compiled model.
- Two compiled models get two requests.
- The results are still each call's own output.

What these tests cannot find: whether reuse is faster on the NPU. That is the
device probe s2 (A: new request per call, B: reused) and s1 after it.
"""

import ctypes
import os
import sys

_ROOT = str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "AGENTS.md").is_file()))
sys.path.insert(0, os.path.join(_ROOT, "torchnative", "python"))

from torchnative.export import intelnpu  # noqa: E402


class _FakeLib:
    """The subset of the OpenVINO C API `infer` and `free_compiled` call. Each
    compiled model `y = 2 * x` over raw bytes, so outputs can be checked."""

    def __init__(self, nbytes=8):
        self.nbytes = nbytes
        self.calls = {}
        self._next = 1000
        self._buffers = {}   # tensor handle -> ctypes buffer
        self.live = set()    # handles not yet freed
        self.order = []

    def _count(self, name):
        self.calls[name] = self.calls.get(name, 0) + 1
        self.order.append(name)

    def _new(self):
        self._next += 1
        self.live.add(self._next)
        return self._next

    @staticmethod
    def _out(ref, value):
        ref._obj.value = value

    def ov_compiled_model_create_infer_request(self, compiled, ref):
        self._count("create_request")
        h = self._new()
        self._buffers[("in", h)] = ctypes.create_string_buffer(self.nbytes)
        self._buffers[("out", h)] = ctypes.create_string_buffer(self.nbytes)
        self._out(ref, h)
        return 0

    def _tensor(self, kind, request, ref):
        self._count(f"get_{kind}_tensor")
        t = self._new()
        self._buffers[t] = self._buffers[(kind, request)]
        self._out(ref, t)
        return 0

    def ov_infer_request_get_input_tensor(self, request, ref):
        return self._tensor("in", _v(request), ref)

    def ov_infer_request_get_output_tensor(self, request, ref):
        return self._tensor("out", _v(request), ref)

    def ov_tensor_get_byte_size(self, tensor, ref):
        ref._obj.value = self.nbytes
        return 0

    def ov_tensor_data(self, tensor, ref):
        ref._obj.value = ctypes.addressof(self._buffers[_v(tensor)])
        return 0

    def ov_tensor_set_shape(self, tensor, shape):
        return 0

    def ov_infer_request_infer(self, request):
        self._count("infer")
        r = _v(request)
        src, dst = self._buffers[("in", r)], self._buffers[("out", r)]
        for i in range(self.nbytes):
            dst[i] = bytes([(src.raw[i] * 2) % 256])
        return 0

    def ov_tensor_free(self, tensor):
        self._count("tensor_free")
        self.live.discard(_v(tensor))

    def ov_infer_request_free(self, request):
        self._count("request_free")
        self.live.discard(_v(request))

    def ov_compiled_model_free(self, compiled):
        self._count("compiled_free")


def _v(handle):
    return handle.value if isinstance(handle, ctypes.c_void_p) else handle


def _openvino(lib):
    ov = object.__new__(intelnpu.OpenVINO)  # no dlopen: the fake is the library
    ov._lib = lib
    return ov


def test_n_inferences_on_one_compiled_model_create_one_request():
    lib = _FakeLib()
    ov = _openvino(lib)
    compiled = ctypes.c_void_p(7)
    for _ in range(5):
        ov.infer(compiled, b"\x01" * 8)
    assert lib.calls.get("create_request") == 1, lib.calls
    assert lib.calls.get("infer") == 5, lib.calls
    assert lib.calls.get("request_free", 0) == 0, "the request is freed with the model, not per call"


def test_a_static_model_borrows_its_tensors_once():
    lib = _FakeLib()
    ov = _openvino(lib)
    compiled = ctypes.c_void_p(7)
    for _ in range(4):
        ov.infer(compiled, b"\x01" * 8)
    assert lib.calls.get("get_in_tensor") == 1, lib.calls
    assert lib.calls.get("get_out_tensor") == 1, lib.calls


def test_each_call_returns_its_own_output():
    lib = _FakeLib()
    ov = _openvino(lib)
    compiled = ctypes.c_void_p(7)
    a = ov.infer(compiled, bytes(range(8)))
    b = ov.infer(compiled, bytes(range(10, 18)))
    assert a == bytes(2 * i for i in range(8)), a
    assert b == bytes(2 * i for i in range(10, 18)), b


def test_free_compiled_frees_the_request_and_its_tensors_first():
    lib = _FakeLib()
    ov = _openvino(lib)
    compiled = ctypes.c_void_p(7)
    ov.infer(compiled, b"\x01" * 8)
    ov.infer(compiled, b"\x01" * 8)
    ov.free_compiled(compiled)
    assert lib.live == set(), f"leaked handles {lib.live}"
    assert lib.order[-1] == "compiled_free", lib.order[-4:]
    assert lib.calls.get("request_free") == 1, lib.calls
    # A new model after the free gets a fresh request, never the freed one.
    ov.infer(ctypes.c_void_p(7), b"\x01" * 8)
    assert lib.calls.get("create_request") == 2, lib.calls


def test_two_compiled_models_get_two_requests():
    lib = _FakeLib()
    ov = _openvino(lib)
    one, two = ctypes.c_void_p(7), ctypes.c_void_p(8)
    for _ in range(3):
        ov.infer(one, b"\x01" * 8)
        ov.infer(two, b"\x02" * 8)
    assert lib.calls.get("create_request") == 2, lib.calls


def test_a_dynamic_call_reuses_the_request_too():
    lib = _FakeLib()
    ov = _openvino(lib)
    compiled = ctypes.c_void_p(7)
    for _ in range(3):
        ov.infer(compiled, b"\x01" * 8, (1, 4))
    assert lib.calls.get("create_request") == 1, lib.calls


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(list(globals().items())):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print(f"ok   {name}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    raise SystemExit(1 if failures else 0)
