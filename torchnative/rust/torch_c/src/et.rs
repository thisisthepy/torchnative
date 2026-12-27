//! `torch._C._et_*`: the ExecuTorch runtime bound into this extension
//! (issue #315, step R1, SPEC S5.9; issue #337, step R2b, SPEC S5.12).
//!
//! The runtime is the ATen-free ExecuTorch v1.4.1 core plus the whole
//! portable kernel library and the XNNPACK delegate (backend runtime,
//! threadpool, XNNPACK, cpuinfo, pthreadpool), compiled by the
//! `executorch_rt` crate and linked
//! here behind the cargo feature `executorch`, on aarch64-apple-darwin and
//! aarch64-linux-android only (step R3, issue #350; `cfg(torch_c_executorch)`,
//! set by `build.rs`). Everything else builds
//! exactly as before, and there `_et_runtime_info()` is the one entry point
//! and says why the runtime is absent.
//!
//! This is not an operator, so it does not go through `_aten_dispatch`: a
//! program is a whole graph the runtime executes with its own kernels. The
//! door it does respect is the tensor one: inputs are read only from
//! `Repr::Dense` CPU tensors through `PyTensorBase::tensor()` (every other
//! representation refuses there, by name), and outputs come back through
//! `PyTensorBase::new` / `PyTensorBase::boolean`, the constructors every
//! dense tensor passes through.
//!
//! Copies: one in (into the method's planned arena, inside the shim) and one
//! out (from the arena into a fresh candle tensor). Both happen with the GIL
//! released, together with `execute`.
//!
//! GIL and locking: the method's `Mutex` is only ever taken inside
//! `py.detach`, and released before the closure returns, so a thread waiting
//! for the lock never holds the GIL a running execution would need. Nothing
//! inside the closure touches a Python object.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};

#[cfg(torch_c_executorch)]
pub use enabled::register;

#[cfg(not(torch_c_executorch))]
pub use disabled::register;

/// Why the runtime is not in this artefact, for `_et_runtime_info()`.
#[cfg(not(torch_c_executorch))]
fn absent_reason() -> String {
    let target = env!("TORCH_C_TARGET");
    if cfg!(feature = "executorch") {
        format!(
            "torch._C was built with the `executorch` feature for {target}, where the runtime \
             is not built (issues #315, #350); only aarch64-apple-darwin and \
             aarch64-linux-android are"
        )
    } else {
        format!(
            "torch._C was built without the cargo feature `executorch` (target {target}); \
             scripts/vendor/install_shim.sh and tests/run.sh enable it on macOS arm64"
        )
    }
}

#[cfg(not(torch_c_executorch))]
mod disabled {
    use super::*;

    /// `torch._C._et_runtime_info()` on a build without the runtime.
    #[pyfunction]
    #[pyo3(name = "_et_runtime_info")]
    fn et_runtime_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("available", false)?;
        d.set_item("reason", super::absent_reason())?;
        d.set_item("target", env!("TORCH_C_TARGET"))?;
        Ok(d.unbind())
    }

    pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(et_runtime_info, m)?)?;
        Ok(())
    }
}

#[cfg(torch_c_executorch)]
mod enabled {
    use super::*;
    use crate::dtype::TorchDType;
    use crate::tensor::{promote, PyTensorBase};
    use candle_core::{CpuStorage, DType, Device, Storage, Tensor};
    use executorch_rt as rt;
    use pyo3::sync::PyOnceLock;
    use pyo3::types::{PyList, PyType};
    use std::ffi::CString;
    use std::sync::{Arc, Mutex};

    // -------------------------------------------------------- exceptions

    /// `torch._C.EtError` (a `RuntimeError`) and one subclass per runtime
    /// code, `torch._C.Et<Name>`, built once at module init.
    static ET_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    static ET_ERRORS: PyOnceLock<Vec<(i32, Py<PyType>)>> = PyOnceLock::new();

    fn make_exceptions(m: &Bound<'_, PyModule>) -> PyResult<()> {
        let py = m.py();
        let base = PyErr::new_type(
            py,
            c"torch._C.EtError",
            Some(c"A call into the ExecuTorch runtime failed; the subclass names the runtime's error code."),
            Some(&py.get_type::<pyo3::exceptions::PyRuntimeError>()),
            None,
        )?;
        m.add("EtError", base.clone_ref(py))?;
        let mut subclasses = Vec::with_capacity(rt::ERROR_NAMES.len());
        for (code, name) in rt::ERROR_NAMES {
            let qualified = CString::new(format!("torch._C.Et{name}"))?;
            let ty = PyErr::new_type(py, qualified.as_c_str(), None, Some(base.bind(py)), None)?;
            m.add(format!("Et{name}").as_str(), ty.clone_ref(py))?;
            subclasses.push((*code, ty));
        }
        // A second module init in one process (subinterpreters are not
        // supported by this crate) would keep the first set; either is fine.
        let _ = ET_ERROR.set(py, base);
        let _ = ET_ERRORS.set(py, subclasses);
        Ok(())
    }

    fn raise(py: Python<'_>, code: i32, message: String) -> PyErr {
        let ty = ET_ERRORS
            .get(py)
            .and_then(|all| all.iter().find(|(c, _)| *c == code).map(|(_, t)| t))
            .or_else(|| ET_ERROR.get(py));
        match ty {
            Some(ty) => PyErr::from_type(ty.bind(py).clone(), message),
            None => pyo3::exceptions::PyRuntimeError::new_err(message),
        }
    }

    fn runtime_err(py: Python<'_>, e: rt::Error) -> PyErr {
        raise(py, e.code, e.to_string())
    }

    const INVALID_ARGUMENT: i32 = 0x12;
    const NOT_SUPPORTED: i32 = 0x10;

    /// What can go wrong with the GIL released; turned into a Python
    /// exception after reattaching.
    enum Fail {
        Runtime(rt::Error),
        Refused(i32, String),
    }

    impl From<rt::Error> for Fail {
        fn from(e: rt::Error) -> Self {
            Fail::Runtime(e)
        }
    }

    fn into_py(py: Python<'_>, f: Fail) -> PyErr {
        match f {
            Fail::Runtime(e) => runtime_err(py, e),
            Fail::Refused(code, msg) => raise(py, code, msg),
        }
    }

    // ------------------------------------------------------------- dtypes

    /// torchnative's dtype -> ExecuTorch `ScalarType` (c10 numbering,
    /// runtime/core/portable_type/scalar_type.h). Only the tags candle can
    /// hold; anything else refuses by name rather than being reinterpreted.
    fn et_scalar_type(tag: TorchDType) -> Option<i8> {
        Some(match tag {
            TorchDType::UInt8 => 0,
            TorchDType::Int8 => 1,
            TorchDType::Int16 => 2,
            TorchDType::Int32 => 3,
            TorchDType::Int64 => 4,
            TorchDType::Float16 => 5,
            TorchDType::Float32 => 6,
            TorchDType::Float64 => 7,
            TorchDType::Bool => 11,
            TorchDType::BFloat16 => 15,
            TorchDType::UInt32 => 28,
            _ => return None,
        })
    }

    /// The inverse, for outputs: (torch name, candle storage, is bool).
    fn from_et_scalar_type(code: i8) -> Option<(&'static str, DType, bool)> {
        Some(match code {
            0 => ("uint8", DType::U8, false),
            1 => ("int8", DType::I8, false),
            2 => ("int16", DType::I16, false),
            3 => ("int32", DType::I32, false),
            4 => ("int64", DType::I64, false),
            5 => ("float16", DType::F16, false),
            6 => ("float32", DType::F32, false),
            7 => ("float64", DType::F64, false),
            11 => ("bool", DType::U8, true),
            15 => ("bfloat16", DType::BF16, false),
            28 => ("uint32", DType::U32, false),
            _ => return None,
        })
    }

    fn et_dtype_name(code: i8) -> String {
        match from_et_scalar_type(code) {
            Some((name, _, _)) => name.to_string(),
            None => format!("executorch ScalarType {code}"),
        }
    }

    /// The bytes of a contiguous CPU tensor, without copying.
    fn host_bytes<'a>(cpu: &'a CpuStorage, start: usize, count: usize) -> Option<&'a [u8]> {
        fn view<T>(v: &[T], start: usize, count: usize) -> Option<&[u8]> {
            if count == 0 {
                return Some(&[]);
            }
            let end = start.checked_add(count)?;
            let s = v.get(start..end)?;
            // SAFETY: reinterpreting an initialized slice of plain numbers as
            // bytes; the length is exactly its size in bytes.
            Some(unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) })
        }
        match cpu {
            CpuStorage::U8(v) => view(v, start, count),
            CpuStorage::U32(v) => view(v, start, count),
            CpuStorage::I16(v) => view(v, start, count),
            CpuStorage::I8(v) => view(v, start, count),
            CpuStorage::I32(v) => view(v, start, count),
            CpuStorage::I64(v) => view(v, start, count),
            CpuStorage::BF16(v) => view(v, start, count),
            CpuStorage::F16(v) => view(v, start, count),
            CpuStorage::F32(v) => view(v, start, count),
            CpuStorage::F64(v) => view(v, start, count),
            // float8 and candle's MX formats have no ExecuTorch counterpart the
            // binding passes; their tags already refused in et_scalar_type.
            _ => None,
        }
    }

    // --------------------------------------------------------------- info

    /// `torch._C._et_runtime_info()`: what is compiled in, read from the
    /// runtime itself (kernel and backend registries), not from a list.
    #[pyfunction]
    #[pyo3(name = "_et_runtime_info")]
    fn et_runtime_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("available", true)?;
        d.set_item("version", rt::UPSTREAM_VERSION)?;
        d.set_item("commit", rt::UPSTREAM_COMMIT)?;
        d.set_item("target", env!("TORCH_C_TARGET"))?;
        d.set_item("pal", rt::PAL)?;
        d.set_item("kernels", rt::registered_kernels().len())?;
        d.set_item("backends", rt::registered_backends())?;
        d.set_item("event_tracer", rt::event_tracer_enabled())?;
        d.set_item("program_verification", rt::program_verification_enabled())?;
        // The pool the XNNPACK backend runs on. Asking for its size creates
        // it (as the first delegate init would); the number is the pool's
        // own answer, with upstream's default sizing (performance cores).
        let threads = py.detach(rt::threadpool_threads);
        d.set_item("threadpool", threads.is_some())?;
        d.set_item("threadpool_threads", threads)?;
        d.set_item("xnnpack_available", rt::backend_available("XnnpackBackend").unwrap_or(false))?;
        d.set_item("xnnpack_weight_cache", rt::XNNPACK_WEIGHT_CACHE)?;
        d.set_item("xnnpack_shared_workspace", rt::XNNPACK_SHARED_WORKSPACE)?;
        Ok(d.unbind())
    }

    /// `torch._C._et_registered_kernels()`: the operator registry's names, in
    /// registration order. Empty would mean the static registration objects
    /// were dropped by the linker (executorch_rt's build.rs, whole-archive).
    #[pyfunction]
    #[pyo3(name = "_et_registered_kernels")]
    fn et_registered_kernels() -> Vec<String> {
        rt::registered_kernels()
    }

    #[pyfunction]
    #[pyo3(name = "_et_registered_backends")]
    fn et_registered_backends() -> Vec<String> {
        rt::registered_backends()
    }

    // ----------------------------------------------- flatc, linked (R4)

    /// `torch._C._et_flatc_json_to_binary(schema_text, json_text,
    /// schema_name="schema.fbs", json_name="schema.json") -> bytes`
    /// (issue #357; leader decision 2026-11-14 item 4). Exactly what
    /// `flatc --binary -o DIR SCHEMA JSON` (flatc 24.3.25, default options)
    /// writes to `DIR/<json stem>.bin`, computed in process by the linked
    /// flatbuffers v24.3.25 parser: the only flatc mode exir's XNNPACK
    /// lowering uses (measured). No other mode exists here (no decompile, no
    /// `--strict-json`, no `--defaults-json`, no includes: an `include` in the
    /// schema is refused by the parser, nothing is read from disk). A refusal
    /// raises `torch._C.EtFlatcError` with the parser's own message. The
    /// names appear in messages only.
    #[pyfunction]
    #[pyo3(name = "_et_flatc_json_to_binary", signature = (schema_text, json_text, schema_name = "schema.fbs", json_name = "schema.json"))]
    fn et_flatc_json_to_binary(
        py: Python<'_>,
        schema_text: &str,
        json_text: &str,
        schema_name: &str,
        json_name: &str,
    ) -> PyResult<Py<pyo3::types::PyBytes>> {
        let (schema, json, sn, jn) =
            (schema_text.to_owned(), json_text.to_owned(), schema_name.to_owned(), json_name.to_owned());
        let out = py.detach(move || rt::flatc_json_to_binary(&schema, &json, &sn, &jn));
        match out {
            Ok(bytes) => Ok(pyo3::types::PyBytes::new(py, &bytes).unbind()),
            Err(e) => Err(runtime_err(py, e)),
        }
    }

    /// `torch._C._et_flatc_binary_to_json(schema_text, data, schema_name="schema.fbs") -> str`
    /// (issue #21): the JSON `flatc --json --defaults-json --strict-json
    /// --raw-binary` writes for a flatbuffer of the schema's root type, which
    /// is exir's `_flatc_decompile`, computed in process. The Qualcomm back
    /// end reads its compile options back this way
    /// (`qc_schema_serialize.flatbuffer_to_option`). The bytes are verified
    /// against the schema first; a buffer that is not one raises
    /// `torch._C.EtFlatcError`.
    #[pyfunction]
    #[pyo3(name = "_et_flatc_binary_to_json", signature = (schema_text, data, schema_name = "schema.fbs"))]
    fn et_flatc_binary_to_json(py: Python<'_>, schema_text: &str, data: &[u8], schema_name: &str) -> PyResult<String> {
        let (schema, bytes, sn) = (schema_text.to_owned(), data.to_vec(), schema_name.to_owned());
        py.detach(move || rt::flatc_binary_to_json(&schema, &bytes, &sn)).map_err(|e| runtime_err(py, e))
    }

    /// `torch._C._et_serialize_xnnpack(xnnpack_graph, constant_data) -> bytes`
    /// (issue #423, step R5-S1; owner 2026-11-21, "Rust로 재구현"): what
    /// `backends/xnnpack/serialization/xnnpack_graph_serialize.py::serialize_xnnpack_binary`
    /// of executorch 1.4.1 returns. The graph's sanity check and JSON text
    /// are `et_json`'s ports of exir's; the JSON goes through the linked
    /// parser with the vendored `schema.fbs` (XN01) instead of a flatc
    /// subprocess; the framing is `et_pte::xnnpack_frame`.
    #[pyfunction]
    #[pyo3(name = "_et_serialize_xnnpack")]
    fn et_serialize_xnnpack(
        py: Python<'_>,
        xnnpack_graph: &Bound<'_, PyAny>,
        constant_data: &Bound<'_, PyAny>,
    ) -> PyResult<Py<pyo3::types::PyBytes>> {
        crate::et_json::sanity_check(py, xnnpack_graph, "")?;
        let json = crate::et_json::dataclass_json(py, xnnpack_graph)?;
        let constant = crate::et_pte::coerce_bytes(constant_data)?;
        let schema = crate::et_pte::XNN_SCHEMA_FBS;
        let fb = py.detach(move || rt::flatc_json_to_binary(schema, &json, "schema.fbs", "schema.json"));
        let fb = fb.map_err(|e| runtime_err(py, e))?;
        let out = crate::et_pte::xnnpack_frame(&fb, &constant)?;
        Ok(pyo3::types::PyBytes::new(py, &out).unbind())
    }

    // ------------------------------------------------------------ program

    #[pyclass(name = "EtProgram", module = "torch._C", frozen)]
    pub struct PyEtProgram {
        inner: rt::Program,
    }

    /// `torch._C._et_load(buf)`: copies `buf` once into an aligned buffer the
    /// program owns, and loads it with full verification
    /// (`Program::Verification::InternalConsistency`). A truncated or garbage
    /// buffer raises `EtInvalidProgram`.
    #[pyfunction]
    #[pyo3(name = "_et_load")]
    fn et_load(py: Python<'_>, buf: &[u8]) -> PyResult<PyEtProgram> {
        let loaded = py.detach(|| rt::Program::load(buf));
        loaded.map(|inner| PyEtProgram { inner }).map_err(|e| runtime_err(py, e))
    }

    /// `torch._C._et_serialize_pte_load(...)`, `_et_serialize_pte`'s
    /// arguments (issue #443): serialises the program straight into the
    /// aligned buffer the loaded program owns and loads it there, so the
    /// program is never a Python `bytes` and never copied. The bytes are
    /// `_et_serialize_pte`'s; the load is `_et_load`'s, with the same
    /// verification and the same errors. `release_loaded_data=True` gives
    /// the delegates' weights back to the system once they are packed
    /// (`executorch_rt::Program::load_owned`); `EtProgram.released_bytes`
    /// counts them, and a second `load_method` of a method is then refused.
    /// `consume_named_buffers=True` calls `release()` on each named buffer
    /// that is not a `bytes` (`et_serialize.TensorBytes`) as soon as it is
    /// copied into the program; the caller's named-data store is spent.
    #[pyfunction]
    #[pyo3(name = "_et_serialize_pte_load", signature = (program, mutable_data = None, named_buffers = None, named_entries = None, *, extract_delegate_segments = false, segment_alignment = 128, constant_tensor_alignment = None, delegate_alignment = None, release_loaded_data = false, consume_named_buffers = false))]
    #[allow(clippy::too_many_arguments)]
    fn et_serialize_pte_load(
        py: Python<'_>,
        program: &Bound<'_, PyAny>,
        mutable_data: Option<Vec<Bound<'_, PyAny>>>,
        named_buffers: Option<Vec<Bound<'_, PyAny>>>,
        named_entries: Option<Vec<(String, usize, Option<usize>)>>,
        extract_delegate_segments: bool,
        segment_alignment: i64,
        constant_tensor_alignment: Option<i64>,
        delegate_alignment: Option<i64>,
        release_loaded_data: bool,
        consume_named_buffers: bool,
    ) -> PyResult<PyEtProgram> {
        let args = crate::et_serialize::PteArgs {
            program: program.clone(),
            mutable_data,
            named_buffers,
            named_entries,
            extract_delegate_segments,
            segment_alignment,
            constant_tensor_alignment,
            delegate_alignment,
        };
        let bytes = crate::et_serialize::with_pte_image(args, consume_named_buffers, |image, copied| {
            let mut bytes = rt::ProgramBytes::zeroed(image.len()).ok_or_else(|| {
                pyo3::exceptions::PyMemoryError::new_err(format!(
                    "cannot allocate {} bytes for the program",
                    image.len()
                ))
            })?;
            image.write_to_with(bytes.as_mut_slice(), copied);
            Ok(bytes)
        })?;
        let loaded = py.detach(move || rt::Program::load_owned(bytes, release_loaded_data));
        loaded.map(|inner| PyEtProgram { inner }).map_err(|e| runtime_err(py, e))
    }

    fn slot_dict<'py>(py: Python<'py>, s: &rt::SlotMeta) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let tag = match s.tag {
            0 => "None",
            1 => "Tensor",
            2 => "String",
            3 => "Double",
            4 => "Int",
            5 => "Bool",
            _ => "Other",
        };
        d.set_item("tag", tag)?;
        if s.tag == 1 {
            d.set_item("dtype", et_dtype_name(s.scalar_type))?;
            d.set_item("sizes", s.sizes.clone())?;
            d.set_item("dim_order", s.dim_order.clone())?;
            d.set_item("nbytes", s.nbytes)?;
            d.set_item("memory_planned", s.memory_planned)?;
        }
        Ok(d)
    }

    #[pymethods]
    impl PyEtProgram {
        fn method_names(&self) -> Vec<String> {
            self.inner.method_names()
        }

        /// What the program declares. `backends` is a declaration, never
        /// evidence that a backend ran (AGENTS.md section 16).
        fn method_meta(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyDict>> {
            let meta = self.inner.method_meta(name).map_err(|e| runtime_err(py, e))?;
            let d = PyDict::new(py);
            d.set_item("name", &meta.name)?;
            let inputs = PyList::empty(py);
            for s in &meta.inputs {
                inputs.append(slot_dict(py, s)?)?;
            }
            let outputs = PyList::empty(py);
            for s in &meta.outputs {
                outputs.append(slot_dict(py, s)?)?;
            }
            d.set_item("inputs", inputs)?;
            d.set_item("outputs", outputs)?;
            d.set_item("planned_buffers", meta.planned_buffers.clone())?;
            d.set_item("backends", meta.backends.clone())?;
            d.set_item("num_instructions", meta.num_instructions)?;
            Ok(d.unbind())
        }

        /// `Program::load_method`: arenas sized from `MethodMeta`, the
        /// counting tracer attached, `Method::init` run (a kernel missing
        /// from the registry raises `EtOperatorMissing` here, a delegate
        /// whose backend is not registered `EtBackendNotRegistered`).
        fn load_method(&self, py: Python<'_>, name: &str) -> PyResult<PyEtMethod> {
            let meta = self.inner.method_meta(name).map_err(|e| runtime_err(py, e))?;
            let program = &self.inner;
            let method = py.detach(|| program.load_method(name)).map_err(|e| runtime_err(py, e))?;
            Ok(PyEtMethod { inner: Arc::new(Mutex::new(method)), meta })
        }

        #[getter]
        fn nbytes(&self) -> usize {
            self.inner.nbytes()
        }

        /// Bytes of the program given back to the system after its delegates
        /// packed them (issue #443); 0 unless loaded with
        /// `release_loaded_data=True`.
        #[getter]
        fn released_bytes(&self) -> usize {
            self.inner.released_bytes()
        }

        fn __repr__(&self) -> String {
            format!(
                "<torch._C.EtProgram {} bytes, methods {:?}>",
                self.inner.nbytes(),
                self.inner.method_names()
            )
        }
    }

    // ------------------------------------------------------------- method

    #[pyclass(name = "EtMethod", module = "torch._C", frozen)]
    pub struct PyEtMethod {
        inner: Arc<Mutex<rt::Method>>,
        meta: rt::MethodMeta,
    }

    /// An output copied out of the arena, with the GIL released.
    enum Out {
        Tensor(Tensor, bool),
        Int(i64),
        Double(f64),
        Bool(bool),
        None,
    }

    fn lock(m: &Mutex<rt::Method>) -> std::sync::MutexGuard<'_, rt::Method> {
        m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn copy_out(index: usize, value: rt::Value<'_>) -> Result<Out, Fail> {
        Ok(match value {
            rt::Value::Tensor(view) => {
                let identity = view.dim_order.iter().enumerate().all(|(i, d)| *d as usize == i);
                if !identity {
                    return Err(Fail::Refused(
                        NOT_SUPPORTED,
                        format!(
                            "EtMethod.execute: output {index} has dim order {:?}; the binding \
                             returns contiguous (identity dim order) tensors only",
                            view.dim_order
                        ),
                    ));
                }
                let (name, dtype, is_bool) = from_et_scalar_type(view.scalar_type).ok_or_else(|| {
                    Fail::Refused(
                        NOT_SUPPORTED,
                        format!(
                            "EtMethod.execute: output {index} is {}, which torch._C shim cannot hold",
                            et_dtype_name(view.scalar_type)
                        ),
                    )
                })?;
                let shape: Vec<usize> = view.sizes.iter().map(|s| *s as usize).collect();
                let tensor = if is_bool {
                    // ExecuTorch's bool is C++ bool (0/1); reduce anyway so the
                    // shim's bool invariant holds by construction.
                    let bytes: Vec<u8> = view.data.iter().map(|b| u8::from(*b != 0)).collect();
                    Tensor::from_vec(bytes, shape.clone(), &Device::Cpu)
                } else {
                    Tensor::from_raw_buffer(view.data, dtype, &shape, &Device::Cpu)
                }
                .map_err(|e| {
                    Fail::Refused(
                        NOT_SUPPORTED,
                        format!("EtMethod.execute: output {index} ({name}, {shape:?}): candle: {e}"),
                    )
                })?;
                Out::Tensor(tensor, is_bool)
            }
            rt::Value::Int(v) => Out::Int(v),
            rt::Value::Double(v) => Out::Double(v),
            rt::Value::Bool(v) => Out::Bool(v),
            rt::Value::None => Out::None,
        })
    }

    #[pymethods]
    impl PyEtMethod {
        /// Run the method on `inputs` (CPU tensors, in program order) and
        /// return its outputs as new tensors. One copy in, one copy out, with
        /// the GIL released for both and for the execution.
        fn execute(&self, py: Python<'_>, inputs: Vec<Bound<'_, PyAny>>) -> PyResult<Vec<Py<PyAny>>> {
            let want = self.meta.inputs.len();
            if inputs.len() != want {
                return Err(raise(
                    py,
                    INVALID_ARGUMENT,
                    format!(
                        "EtMethod.execute: method {:?} takes {want} inputs, got {}",
                        self.meta.name,
                        inputs.len()
                    ),
                ));
            }
            // With the GIL: read each input's dense candle tensor (an Arc
            // clone, no data copied) and its torch dtype.
            let mut staged: Vec<(i8, Vec<i64>, Tensor)> = Vec::with_capacity(inputs.len());
            for (i, obj) in inputs.iter().enumerate() {
                let base = obj.extract::<PyRef<'_, PyTensorBase>>().map_err(|_| {
                    raise(
                        py,
                        INVALID_ARGUMENT,
                        format!(
                            "EtMethod.execute: input {i} is a {}, not a tensor",
                            obj.get_type().name().map(|n| n.to_string()).unwrap_or_default()
                        ),
                    )
                })?;
                let tag = base.tag();
                let code = et_scalar_type(tag).ok_or_else(|| {
                    raise(
                        py,
                        NOT_SUPPORTED,
                        format!(
                            "EtMethod.execute: input {i} is torch.{}, which the ExecuTorch binding \
                             does not pass",
                            tag.name()
                        ),
                    )
                })?;
                // Meta, quantized, Vulkan and complex tensors refuse here, by name.
                let tensor = base.tensor()?.clone();
                if !tensor.device().is_cpu() {
                    return Err(raise(
                        py,
                        NOT_SUPPORTED,
                        format!(
                            "EtMethod.execute: input {i} is on {:?}; the ExecuTorch runtime reads \
                             host memory, move it with .cpu() first",
                            tensor.device().location()
                        ),
                    ));
                }
                let sizes: Vec<i64> = tensor.dims().iter().map(|d| *d as i64).collect();
                staged.push((code, sizes, tensor));
            }

            let method = &self.inner;
            let result: Result<Vec<Out>, Fail> = py.detach(move || {
                let mut m = lock(method);
                for (i, (code, sizes, tensor)) in staged.iter().enumerate() {
                    let tensor = tensor.contiguous().map_err(|e| {
                        Fail::Refused(NOT_SUPPORTED, format!("EtMethod.execute: input {i}: candle: {e}"))
                    })?;
                    let (guard, layout) = tensor.storage_and_layout();
                    let Storage::Cpu(cpu) = &*guard else {
                        return Err(Fail::Refused(
                            NOT_SUPPORTED,
                            format!("EtMethod.execute: input {i} has no host storage"),
                        ));
                    };
                    let bytes = host_bytes(cpu, layout.start_offset(), tensor.elem_count()).ok_or_else(|| {
                        Fail::Refused(
                            NOT_SUPPORTED,
                            format!("EtMethod.execute: input {i}: cannot read its {:?} storage", tensor.dtype()),
                        )
                    })?;
                    m.set_input(i, *code, sizes, bytes)?;
                }
                m.execute()?;
                let mut outs = Vec::with_capacity(m.num_outputs());
                for i in 0..m.num_outputs() {
                    let value = m.output(i)?;
                    outs.push(copy_out(i, value)?);
                }
                Ok(outs)
            });
            let outs = result.map_err(|f| into_py(py, f))?;

            let mut objects = Vec::with_capacity(outs.len());
            for out in outs {
                objects.push(match out {
                    Out::Tensor(t, true) => {
                        promote(py, PyTensorBase::boolean(t)?.into_pyobject(py)?.into_any().unbind())?
                    }
                    Out::Tensor(t, false) => {
                        promote(py, PyTensorBase::new(t)?.into_pyobject(py)?.into_any().unbind())?
                    }
                    Out::Int(v) => v.into_pyobject(py)?.into_any().unbind(),
                    Out::Double(v) => v.into_pyobject(py)?.into_any().unbind(),
                    Out::Bool(v) => pyo3::types::PyBool::new(py, v).to_owned().into_any().unbind(),
                    Out::None => py.None(),
                });
            }
            Ok(objects)
        }

        /// Runtime evidence of what ran: `operator_calls` counts each kernel
        /// by the name its generated wrapper reports when it is entered
        /// (`addmm.out`), `scopes` every profiling scope the runtime opened
        /// (`OPERATOR_CALL` per kernel instruction, `DELEGATE_CALL` per
        /// delegate instruction), `delegate_calls` the delegate instructions
        /// dispatched, by backend id (`{"XnnpackBackend": 1}`),
        /// `delegate_ops` what the delegate's own profiler reported (for
        /// XNNPACK, its runtime's operators, `"<name> #<n>"`), `executions`
        /// the successful `execute` calls. Since load or `reset_counters()`.
        /// `delegate_calls` proves dispatch; only `delegate_ops` comes from
        /// inside the backend.
        fn counters(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
            let method = &self.inner;
            let (executions, ops, scopes, delegate, delegate_calls) = py.detach(|| {
                let m = lock(method);
                (
                    m.executions(),
                    m.counters(rt::Counter::OperatorCalls),
                    m.counters(rt::Counter::Scopes),
                    m.counters(rt::Counter::DelegateOps),
                    m.counters(rt::Counter::DelegateCalls),
                )
            });
            let d = PyDict::new(py);
            d.set_item("executions", executions)?;
            for (key, list) in [
                ("operator_calls", ops),
                ("scopes", scopes),
                ("delegate_ops", delegate),
                ("delegate_calls", delegate_calls),
            ] {
                let sub = PyDict::new(py);
                for (name, count) in list {
                    sub.set_item(name, count)?;
                }
                d.set_item(key, sub)?;
            }
            Ok(d.unbind())
        }

        fn reset_counters(&self, py: Python<'_>) {
            let method = &self.inner;
            py.detach(|| lock(method).reset_counters());
        }

        #[getter]
        fn name(&self) -> String {
            self.meta.name.clone()
        }

        #[getter]
        fn num_inputs(&self) -> usize {
            self.meta.inputs.len()
        }

        #[getter]
        fn num_outputs(&self) -> usize {
            self.meta.outputs.len()
        }

        fn __repr__(&self) -> String {
            format!(
                "<torch._C.EtMethod {:?}: {} inputs, {} outputs>",
                self.meta.name,
                self.meta.inputs.len(),
                self.meta.outputs.len()
            )
        }
    }

    pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
        rt::init();
        make_exceptions(m)?;
        m.add_class::<PyEtProgram>()?;
        m.add_class::<PyEtMethod>()?;
        m.add_function(wrap_pyfunction!(et_runtime_info, m)?)?;
        m.add_function(wrap_pyfunction!(et_registered_kernels, m)?)?;
        m.add_function(wrap_pyfunction!(et_registered_backends, m)?)?;
        m.add_function(wrap_pyfunction!(et_load, m)?)?;
        m.add_function(wrap_pyfunction!(et_serialize_pte_load, m)?)?;
        m.add_function(wrap_pyfunction!(et_flatc_json_to_binary, m)?)?;
        m.add_function(wrap_pyfunction!(et_flatc_binary_to_json, m)?)?;
        m.add_function(wrap_pyfunction!(et_serialize_xnnpack, m)?)?;
        Ok(())
    }
}
