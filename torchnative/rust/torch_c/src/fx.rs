//! `torch._C._fx_map_aggregate` and `_fx_map_arg`, walked natively.
//!
//! Upstream's are C++ (`torch/csrc/fx/node.cpp`). `bootstrap.py` had them in
//! Python, and that walk was 34 of 354 profiled seconds of lowering
//! SmolLM2-135M through ExecuTorch (issue #443, host, 2026-12-09): every
//! `fx.Node` construction and every `args` rewrite maps its arguments.
//!
//! The rules are the ones `bootstrap.py` measured against torch 2.13.0
//! (docs/bindings/BIND5.md section 2) and `tests/bindings/test_bind5.py`
//! compares with upstream: a `tuple` (any subclass) maps to a plain `tuple`,
//! except that one with `_fields` (a namedtuple) is rebuilt positionally by
//! its own type; a `list` becomes `immutable_list`, a `dict` `immutable_dict`
//! (in its own order); a `slice` maps its three fields; anything else, a
//! `set` and a `str` included, is a leaf. `_fx_map_arg` calls `fn` only on a
//! leaf that is an `fx.Node` (an instance of `torch._C._NodeBase`, which
//! `bootstrap.py` hands over with `_fx_set_node_base`).

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PySlice, PyTuple, PyType};

static IMMUTABLE: PyOnceLock<(Py<PyAny>, Py<PyAny>)> = PyOnceLock::new();
static NODE_BASE: PyOnceLock<Py<PyType>> = PyOnceLock::new();

/// `torch.fx.immutable_collections`' two types. Imported on first use:
/// `torch.fx` is not importable while `_C` itself is being initialised.
fn immutables(py: Python<'_>) -> PyResult<&(Py<PyAny>, Py<PyAny>)> {
    IMMUTABLE.get_or_try_init(py, || {
        let m = py.import("torch.fx.immutable_collections")?;
        Ok((m.getattr("immutable_list")?.unbind(), m.getattr("immutable_dict")?.unbind()))
    })
}

fn walk<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    leaf: &dyn Fn(&Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(t) = a.cast::<PyTuple>() {
        let mut mapped = Vec::with_capacity(t.len());
        for e in t.iter() {
            mapped.push(walk(py, &e, leaf)?);
        }
        let plain = PyTuple::new(py, mapped)?;
        // namedtuples rebuild positionally, not from an iterable
        if a.hasattr("_fields")? {
            return a.get_type().call1(plain);
        }
        return Ok(plain.into_any());
    }
    if let Ok(l) = a.cast::<PyList>() {
        let mut mapped = Vec::with_capacity(l.len());
        for e in l.iter() {
            mapped.push(walk(py, &e, leaf)?);
        }
        let (immutable_list, _) = immutables(py)?;
        return immutable_list.bind(py).call1((PyList::new(py, mapped)?,));
    }
    if let Ok(d) = a.cast::<PyDict>() {
        let mut pairs = Vec::with_capacity(d.len());
        for (k, v) in d.iter() {
            pairs.push(PyTuple::new(py, [k, walk(py, &v, leaf)?])?);
        }
        let (_, immutable_dict) = immutables(py)?;
        return immutable_dict.bind(py).call1((PyList::new(py, pairs)?,));
    }
    if a.is_instance_of::<PySlice>() {
        let start = walk(py, &a.getattr("start")?, leaf)?;
        let stop = walk(py, &a.getattr("stop")?, leaf)?;
        let step = walk(py, &a.getattr("step")?, leaf)?;
        return py.get_type::<PySlice>().call1((start, stop, step));
    }
    leaf(a)
}

/// `fn` over every leaf of an argument aggregate, structure preserved.
///
/// No `__text_signature__`, as upstream's builtin has none: dynamo's
/// `substitute_in_graph` compares an inspectable signature with its polyfill's
/// `(a, fn)` and raises on a mismatch, and skips the check when there is none.
#[pyfunction]
#[pyo3(text_signature = None)]
pub fn _fx_map_aggregate<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    func: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    walk(py, a, &|x| func.call1((x,)))
}

/// `fn` over every `fx.Node` in an argument aggregate; other leaves pass
/// through untouched.
#[pyfunction]
#[pyo3(text_signature = None)]
pub fn _fx_map_arg<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    func: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let Some(node_base) = NODE_BASE.get(py) else {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "torch._C shim: _fx_map_arg before bootstrap handed over _NodeBase",
        ));
    };
    let node_base = node_base.bind(py);
    walk(py, a, &|x| {
        if x.is_instance(node_base)? {
            func.call1((x,))
        } else {
            Ok(x.clone())
        }
    })
}

/// Called once by `bootstrap.py` with the `_NodeBase` type it builds.
#[pyfunction]
pub fn _fx_set_node_base(py: Python<'_>, cls: Bound<'_, PyType>) -> PyResult<()> {
    NODE_BASE
        .set(py, cls.unbind())
        .map_err(|_| pyo3::exceptions::PyRuntimeError::new_err("_NodeBase was handed over twice"))
}
