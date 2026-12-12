//! `torch._C._et_serialize_pte` and `torch._C._et_dataclass_json`: exir's
//! serializer step in Rust (issue #423, step R5-S1; owner 2026-11-21, "Rust로
//! 재구현"). The XNNPACK payload, which also needs the linked flatbuffers
//! parser, is `torch._C._et_serialize_xnnpack` in `et.rs`.
//!
//! The Python face is `torchnative/python/torchnative/export/et_serialize.py`,
//! which keeps exir's signatures and hooks them into exir.

use crate::et_pte::{self, NamedEntry, PteOptions};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyModule};
use std::borrow::Cow;
use std::collections::HashMap;

fn alignment(name: &str, v: Option<i64>) -> PyResult<Option<usize>> {
    match v {
        None => Ok(None),
        Some(x) if x <= 0 => Err(PyValueError::new_err(format!("Bad {name} {x}"))),
        Some(x) => Ok(Some(x as usize)),
    }
}

/// `torch._C._et_serialize_pte(program, mutable_data=None, named_buffers=None,
/// named_entries=None, *, extract_delegate_segments=False,
/// segment_alignment=128, constant_tensor_alignment=None,
/// delegate_alignment=None) -> bytes`.
///
/// `program` is exir's `Program` dataclass; `mutable_data` the storages of
/// `PTEFile.mutable_data` (bytes); `named_buffers` the
/// `NamedDataStoreOutput.buffers` and `named_entries` its `pte_data` as
/// `(key, buffer_index, alignment)` in dict order. The bytes are
/// `bytes(serialize_pte_binary(...))` of executorch 1.4.1.
/// The arguments `_et_serialize_pte` and `_et_serialize_pte_load` share.
pub(crate) struct PteArgs<'py> {
    pub program: Bound<'py, PyAny>,
    pub mutable_data: Option<Vec<Bound<'py, PyAny>>>,
    pub named_buffers: Option<Vec<Bound<'py, PyAny>>>,
    pub named_entries: Option<Vec<(String, usize, Option<usize>)>>,
    pub extract_delegate_segments: bool,
    pub segment_alignment: i64,
    pub constant_tensor_alignment: Option<i64>,
    pub delegate_alignment: Option<i64>,
}

/// Lays the program out and hands the image to `write`, which copies it into
/// its destination. Issue #443: the named buffers (XNNPACK's weights) are
/// borrowed from the Python `bytes` objects, not copied, so the weights are
/// copied once, by `write`.
///
/// A named buffer that is not a `bytes` is read through the buffer protocol,
/// in place (`et_serialize.TensorBytes`: a tensor's own storage). `write`
/// also gets `copied`, to pass to `PteImage::write_to_with`: with
/// `consume_named_buffers` it calls a buffer object's `release()` as soon as
/// its segment is copied, so a weight and its copy in the program are
/// resident together one at a time, not all at once.
pub(crate) fn with_pte_image<T>(
    args: PteArgs<'_>,
    consume_named_buffers: bool,
    write: impl FnOnce(&et_pte::PteImage<'_>, &mut dyn FnMut(&[u8])) -> PyResult<T>,
) -> PyResult<T> {
    if args.segment_alignment <= 0 {
        return Err(PyValueError::new_err(format!("Bad segment_alignment {}", args.segment_alignment)));
    }
    let opt = PteOptions {
        extract_delegate_segments: args.extract_delegate_segments,
        segment_alignment: args.segment_alignment as usize,
        constant_tensor_alignment: alignment("constant_tensor_alignment", args.constant_tensor_alignment)?,
        delegate_alignment: alignment("delegate_alignment", args.delegate_alignment)?,
    };
    let mutable = match &args.mutable_data {
        None => None,
        Some(v) => Some(v.iter().map(et_pte::coerce_bytes).collect::<PyResult<Vec<_>>>()?),
    };
    let named_objs = match (&args.named_buffers, &args.named_entries) {
        (None, None) => None,
        (Some(b), Some(e)) => Some((b, e)),
        _ => return Err(PyValueError::new_err("named_buffers and named_entries go together")),
    };
    let mut borrowed: Vec<Cow<'_, [u8]>> = Vec::new();
    // The exports behind the borrowed slices of non-`bytes` buffers, and
    // where each one's data starts (to find it again in `copied`).
    let mut exports: Vec<Option<(PyBuffer<u8>, Bound<'_, PyAny>)>> = Vec::new();
    let mut export_at: HashMap<usize, usize> = HashMap::new();
    let mut entries: Vec<NamedEntry> = Vec::new();
    let has_named = named_objs.is_some();
    if let Some((b, e)) = &named_objs {
        for o in b.iter() {
            if let Ok(pb) = o.cast::<PyBytes>() {
                borrowed.push(Cow::Borrowed(pb.as_bytes()));
                continue;
            }
            match PyBuffer::<u8>::get(o) {
                Ok(buf) if buf.is_c_contiguous() && buf.item_size() == 1 => {
                    // SAFETY: a C-contiguous export of len_bytes() bytes that
                    // stays valid until the PyBuffer is dropped, which is
                    // after the last read of this slice: at the end of this
                    // function, or in `copied`, right after the one copy.
                    let slice: &[u8] =
                        unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const u8, buf.len_bytes()) };
                    if !slice.is_empty() {
                        export_at.insert(slice.as_ptr() as usize, exports.len());
                    }
                    exports.push(Some((buf, o.clone())));
                    borrowed.push(Cow::Borrowed(slice));
                }
                _ => borrowed.push(Cow::Owned(et_pte::coerce_bytes(o)?)),
            }
        }
        entries = e
            .iter()
            .map(|(key, buffer_index, alignment)| NamedEntry {
                key: key.clone(),
                buffer_index: *buffer_index,
                alignment: alignment.unwrap_or(1),
            })
            .collect();
    }
    let named = if has_named { Some((borrowed.as_slice(), entries)) } else { None };
    let image = et_pte::serialize_pte(&args.program, mutable, named, &opt)?;
    let mut failed: Option<PyErr> = None;
    let mut copied = |data: &[u8]| {
        if !consume_named_buffers || data.is_empty() {
            return;
        }
        let Some(i) = export_at.remove(&(data.as_ptr() as usize)) else { return };
        let Some((buf, obj)) = exports[i].take() else { return };
        // The export goes first: the object cannot free what is still exported.
        drop(buf);
        if let Ok(release) = obj.getattr("release") {
            if let Err(e) = release.call0() {
                failed.get_or_insert(e);
            }
        }
    };
    let out = write(&image, &mut copied)?;
    match failed {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

#[pyfunction]
#[pyo3(name = "_et_serialize_pte", signature = (program, mutable_data = None, named_buffers = None, named_entries = None, *, extract_delegate_segments = false, segment_alignment = 128, constant_tensor_alignment = None, delegate_alignment = None))]
#[allow(clippy::too_many_arguments)]
fn et_serialize_pte(
    py: Python<'_>,
    program: &Bound<'_, PyAny>,
    mutable_data: Option<Vec<Bound<'_, PyAny>>>,
    named_buffers: Option<Vec<Bound<'_, PyAny>>>,
    named_entries: Option<Vec<(String, usize, Option<usize>)>>,
    extract_delegate_segments: bool,
    segment_alignment: i64,
    constant_tensor_alignment: Option<i64>,
    delegate_alignment: Option<i64>,
) -> PyResult<Py<PyBytes>> {
    let args = PteArgs {
        program: program.clone(),
        mutable_data,
        named_buffers,
        named_entries,
        extract_delegate_segments,
        segment_alignment,
        constant_tensor_alignment,
        delegate_alignment,
    };
    with_pte_image(args, false, |image, _copied| {
        let out = PyBytes::new_with(py, image.len(), |dst| {
            image.write_to(dst);
            Ok(())
        })?;
        Ok(out.unbind())
    })
}

/// `torch._C._et_dataclass_json(obj) -> str`: the text of
/// `json.dumps(obj, cls=exir._serialize._dataclass._DataclassEncoder)`.
#[pyfunction]
#[pyo3(name = "_et_dataclass_json")]
fn et_dataclass_json(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<String> {
    crate::et_json::dataclass_json(py, obj)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(et_serialize_pte, m)?)?;
    m.add_function(wrap_pyfunction!(et_dataclass_json, m)?)?;
    Ok(())
}
