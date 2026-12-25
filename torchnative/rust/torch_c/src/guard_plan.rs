//! A guard tree flattened into one walk (issue #505).
//!
//! Dynamo's guard tree for one decode step of SmolLM2-135M is about 2,630
//! managers holding about 3,200 leaf guards, and `torchnative/_dynamo_guards.py`
//! walks it in Python before every call: 1.5 ms a token after the tree's own
//! helper calls were written out. Almost all of it is seven kinds of leaf and
//! eight kinds of accessor, each a pointer comparison, a lookup or a field.
//! `_dynamo_guards.py` lists the tree in walk order (`_plan_ops`) and this
//! module walks the list.
//!
//! **`check` answering `False` is not a verdict.** It means "not established
//! here". The caller then walks the tree in Python, which is the walk that
//! decides, counts the failure and words it. So an operation below has to be
//! right only when it passes, and anything this file does not model exactly is
//! handed back to the Python object it came from (`PyLeaf`, `PyAccessor`,
//! `PyManager`), inside the same walk and in the same order.
//!
//! **The walk is announced to the cache.** A token's matrix products stream the
//! whole model through the caches, so the walk after them found almost nothing
//! it reads still there and waited for memory one object at a time (about 325
//! cycles an operation on a phone). `Hints` keeps the cache lines one passing
//! walk read, and `check` asks for all of them at once before it starts. A hint
//! is an address and nothing else: it is never read through, a stale one costs
//! a wasted fetch, and no answer depends on it.

use std::sync::OnceLock;

use pyo3::exceptions::{PyException, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use crate::tensor::PyTensorBase;

/// The cache lines a passing walk read, in the order it read them.
type Hints = Box<[usize]>;

const LINE: usize = 64;
/// At most this many lines (256 KB), which a phone's big core holds in its L2.
const MAX_LINES: usize = 4096;

/// `TORCHNATIVE_GUARD_PREFETCH=0` walks without asking ahead, for an A/B on the
/// same binary.
fn prefetch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("TORCHNATIVE_GUARD_PREFETCH").as_deref(), Ok("0")))
}

/// Asks for the line at `address`, which need not be mapped.
#[inline(always)]
fn prefetch(address: usize) {
    // SAFETY: a prefetch reads nothing the program sees and never faults.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) address, options(nostack, preserves_flags, readonly));
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(address as *const i8);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = address;
}

/// Collects `Hints` during one walk.
#[derive(Default)]
struct Noted {
    seen: std::collections::HashSet<usize>,
    lines: Vec<usize>,
}

impl Noted {
    fn span(&mut self, from: usize, bytes: usize) {
        if from < 4096 {
            return;
        }
        for line in from / LINE..=(from + bytes.max(1) - 1) / LINE {
            if self.lines.len() < MAX_LINES && self.seen.insert(line) {
                self.lines.push(line * LINE);
            }
        }
    }

    /// The lines reading `v` touches: the object with what CPython keeps just
    /// before it, its type's slots, and of a `dict` the start of its key table.
    fn object(&mut self, v: &Bound<'_, PyAny>) {
        let at = v.as_ptr() as usize;
        let ty = v.get_type();
        let size = ty.getattr("__basicsize__").and_then(|n| n.extract::<usize>()).unwrap_or(LINE);
        self.span(at.saturating_sub(32), 32 + size.clamp(16, 512));
        self.span(ty.as_ptr() as usize, 5 * LINE);
        if v.is_instance_of::<PyDict>() {
            for word in [4, 5] {
                // The pointers to the key table and to split values in CPython's
                // `dict`. The limited API does not promise the place, and need
                // not: whatever is there is used as a hint only.
                // SAFETY: `v` is a live `dict`, which is at least six words long.
                let table = unsafe { std::sync::atomic::AtomicUsize::from_ptr((at as *mut usize).add(word)) }
                    .load(std::sync::atomic::Ordering::Relaxed);
                self.span(table, 8 * LINE);
            }
        }
    }
}

enum Op {
    /// `id(type(v)) == a`
    TypeIs(usize),
    /// `id(v) == a`
    Is(usize),
    IsNone,
    NotNone,
    IsTrue,
    IsFalse,
    /// `EQUALS_MATCH`: the recorded object itself passes; anything else is the
    /// leaf's question (`==` can run arbitrary code).
    Same { value: Py<PyAny>, leaf: Py<PyAny> },
    /// `DICT_CONTAINS` on an exact `dict`; anything else is the leaf's.
    Contains { key: Py<PyAny>, expect: bool, leaf: Py<PyAny> },
    /// `TENSOR_MATCH` through `TensorBase._guard_same`.
    Tensor(Box<TensorWant>),
    /// `DIMENSION_DYNAMIC_MARKING_GUARD` with nothing expected: the marker
    /// attribute is absent.
    Unmarked,
    /// `NO_TENSOR_ALIASING`: the objects reaching guard `a` are all different.
    Distinct(usize),
    /// `leaf.check_nopybind`, called.
    PyLeaf(Py<PyAny>),
    /// `dict.__getitem__(v, key)`
    DictItem(Py<PyAny>),
    /// `object.__getattribute__(v, "__dict__")`
    OwnDict,
    /// `getattr(v, name)`
    Attr(Py<PyString>),
    /// `list.__getitem__(v, index)`, for a `list`.
    ListItem(usize),
    /// `tuple.__getitem__(v, index)`, for a `tuple`.
    TupleItem(usize),
    /// `type(v)`
    TypeOf,
    /// `v.__code__`, of the function where `v` is a bound method.
    Code,
    /// `accessor.get`, called.
    PyAccessor(Py<PyAny>),
    /// `manager._check`, called: a manager of a kind this file does not list.
    PyManager(Py<PyAny>),
    /// `DictGuardManager`: `type(v)` is the recorded one and `dict.__len__(v)`
    /// the recorded size.
    DictShape { type_id: usize, size: usize },
    /// `list(dict.items(v))`, kept until `EndItems`.
    Items,
    /// The key of item `a` of the kept list.
    KeyAt(usize),
    /// The value of item `a` of the kept list.
    ValueAt(usize),
    EndItems,
    /// `len(v) == a`
    Len(usize),
    /// `v` is a `dict` and `dict.__len__(v) == a`
    DictLen(usize),
    /// `v[key]`
    Item(Py<PyAny>),
    /// `v.__defaults__` or `v.__closure__`, of the function where `v` is a bound method.
    OfFunction(Py<PyString>),
    /// `accessor.get`, which finds the dictionary behind a class's `__dict__`
    /// proxy, called once: a class keeps that dictionary for life, so the pair
    /// found first answers for as long as the class is the same object.
    TypeDict { get: Py<PyAny>, held: Box<OnceLock<(Py<PyAny>, Py<PyAny>)>> },
}

/// What `TENSOR_MATCH` recorded. Boxed so that an operation stays small: the
/// walk reads thousands of them in a row before every call.
struct TensorWant {
    ptype: usize,
    dtype: Py<PyAny>,
    device: Py<PyAny>,
    requires_grad: bool,
    sizes: Py<PyTuple>,
    strides: Py<PyTuple>,
}

impl Op {
    fn visit(&self, visit: &pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        match self {
            Op::Same { value, leaf } => {
                visit.call(value)?;
                visit.call(leaf)
            }
            Op::Contains { key, leaf, .. } => {
                visit.call(key)?;
                visit.call(leaf)
            }
            Op::Tensor(want) => {
                visit.call(&want.dtype)?;
                visit.call(&want.device)?;
                visit.call(&want.sizes)?;
                visit.call(&want.strides)
            }
            Op::PyLeaf(o) | Op::DictItem(o) | Op::Item(o) | Op::PyAccessor(o) | Op::PyManager(o) => visit.call(o),
            Op::Attr(name) | Op::OfFunction(name) => visit.call(name),
            Op::TypeDict { get, held } => {
                if let Some((class, dict)) = held.get() {
                    visit.call(class)?;
                    visit.call(dict)?;
                }
                visit.call(get)
            }
            _ => Ok(()),
        }
    }
}

/// The tree of one `RootGuardManager`, in walk order.
#[pyclass(name = "_GuardPlan", module = "torch._C")]
pub struct PyGuardPlan {
    ops: Vec<Op>,
    /// After operation `i`: back over this many accessors, each to the value
    /// it was applied to.
    pops: Vec<u8>,
    distinct_sets: usize,
    marker: Py<PyString>,
    own_dict: Py<PyString>,
    code: Py<PyString>,
    /// `types.MethodType` and the name of what one holds.
    method: (usize, Py<PyString>),
    /// What a passing walk read; empty until one has passed, and for good
    /// where prefetching is off.
    hints: OnceLock<Hints>,
}

/// An accessor that raised: Python's walk catches `Exception` and fails the
/// manager, and lets anything else (`KeyboardInterrupt`) through.
fn swallowed(py: Python<'_>, error: PyErr) -> PyResult<()> {
    if error.is_instance_of::<PyException>(py) {
        Ok(())
    } else {
        Err(error)
    }
}

#[pymethods]
impl PyGuardPlan {
    /// `ops` is a list of tuples `(code, ...)`; the codes are the ones
    /// `_dynamo_guards._plan_ops` writes, and a code this build does not know
    /// is refused so that the two files cannot drift apart silently.
    #[new]
    fn new(py: Python<'_>, ops: &Bound<'_, PyAny>, distinct_sets: usize) -> PyResult<Self> {
        let mut parsed = Vec::new();
        let mut pops: Vec<u8> = Vec::new();
        for item in ops.try_iter()? {
            let item = item?;
            let item = item.cast::<PyTuple>().map_err(|_| {
                PyTypeError::new_err("torch._C._GuardPlan: every operation is a tuple")
            })?;
            let code: u32 = item.get_item(0)?.extract()?;
            let arg = |index: usize| item.get_item(index).map(|a| a.unbind());
            if code == 30 {
                match pops.last_mut() {
                    Some(n) if *n < u8::MAX => *n += 1,
                    _ => return Err(PyValueError::new_err("torch._C._GuardPlan: a step back with nothing before it")),
                }
                continue;
            }
            parsed.push(match code {
                0 => Op::TypeIs(item.get_item(1)?.extract()?),
                1 => Op::Is(item.get_item(1)?.extract()?),
                2 => Op::IsNone,
                3 => Op::NotNone,
                4 => Op::IsTrue,
                5 => Op::IsFalse,
                6 => Op::Same { value: arg(1)?, leaf: arg(2)? },
                7 => Op::Contains { key: arg(1)?, expect: item.get_item(2)?.extract()?, leaf: arg(3)? },
                8 => Op::Tensor(Box::new(TensorWant {
                    ptype: item.get_item(1)?.extract()?,
                    dtype: arg(2)?,
                    device: arg(3)?,
                    requires_grad: item.get_item(4)?.extract()?,
                    sizes: item.get_item(5)?.cast_into::<PyTuple>().map_err(PyErr::from)?.unbind(),
                    strides: item.get_item(6)?.cast_into::<PyTuple>().map_err(PyErr::from)?.unbind(),
                })),
                9 => Op::Unmarked,
                10 => {
                    let set: usize = item.get_item(1)?.extract()?;
                    if set >= distinct_sets {
                        return Err(PyValueError::new_err(
                            "torch._C._GuardPlan: an aliasing guard names a set past distinct_sets",
                        ));
                    }
                    Op::Distinct(set)
                }
                11 => Op::PyLeaf(arg(1)?),
                20 => Op::DictItem(arg(1)?),
                21 => Op::OwnDict,
                22 => Op::Attr(item.get_item(1)?.cast_into::<PyString>().map_err(PyErr::from)?.unbind()),
                23 => Op::ListItem(item.get_item(1)?.extract()?),
                24 => Op::TupleItem(item.get_item(1)?.extract()?),
                25 => Op::TypeOf,
                26 => Op::Code,
                29 => Op::PyAccessor(arg(1)?),
                31 => Op::PyManager(arg(1)?),
                32 => Op::DictShape {
                    type_id: item.get_item(1)?.extract()?,
                    size: item.get_item(2)?.extract()?,
                },
                33 => Op::Items,
                34 => Op::KeyAt(item.get_item(1)?.extract()?),
                35 => Op::ValueAt(item.get_item(1)?.extract()?),
                36 => Op::EndItems,
                37 => Op::Len(item.get_item(1)?.extract()?),
                38 => Op::DictLen(item.get_item(1)?.extract()?),
                39 => Op::Item(arg(1)?),
                40 => Op::OfFunction(item.get_item(1)?.cast_into::<PyString>().map_err(PyErr::from)?.unbind()),
                41 => Op::TypeDict { get: arg(1)?, held: Box::default() },
                other => {
                    return Err(PyValueError::new_err(format!(
                        "torch._C._GuardPlan: operation code {other} is not one this build knows"
                    )))
                }
            });
            pops.push(0);
        }
        Ok(PyGuardPlan {
            ops: parsed,
            pops,
            distinct_sets,
            marker: pyo3::intern!(py, "_dynamo_has_dynamic_marking").clone().unbind(),
            own_dict: pyo3::intern!(py, "__dict__").clone().unbind(),
            code: pyo3::intern!(py, "__code__").clone().unbind(),
            method: (
                py.import("types")?.getattr("MethodType")?.as_ptr() as usize,
                pyo3::intern!(py, "__func__").clone().unbind(),
            ),
            hints: OnceLock::new(),
        })
    }

    /// The operations it was built from, the steps back included.
    fn __len__(&self) -> usize {
        self.ops.len() + self.pops.iter().map(|&n| usize::from(n)).sum::<usize>()
    }

    /// `True`: every guard of the tree holds for `value`. `False`: not
    /// established; walk the tree.
    fn check<'py>(&self, py: Python<'py>, value: &Bound<'py, PyAny>) -> PyResult<bool> {
        let mut noted = None;
        if prefetch_enabled() {
            match self.hints.get() {
                Some(lines) => lines.iter().for_each(|&line| prefetch(line)),
                None => noted = Some(Noted::default()),
            }
        }
        let mut stack: Vec<Bound<'py, PyAny>> = Vec::with_capacity(16);
        stack.push(value.clone());
        let mut seen: Vec<Vec<usize>> = vec![Vec::new(); self.distinct_sets];
        let mut lists: Vec<Bound<'py, PyList>> = Vec::new();
        let none = py.None();
        for (op, &back) in self.ops.iter().zip(&self.pops) {
            let pushed = {
                let Some(v) = stack.last() else {
                    return Ok(false);
                };
                if let Some(noted) = &mut noted {
                    noted.object(v);
                    match op {
                        Op::Contains { key, .. } | Op::DictItem(key) | Op::Item(key) => noted.object(key.bind(py)),
                        Op::Tensor(want) => {
                            noted.span(&**want as *const TensorWant as usize, std::mem::size_of::<TensorWant>());
                            noted.object(want.sizes.bind(py));
                            noted.object(want.strides.bind(py));
                        }
                        _ => {}
                    }
                }
                match op {
                    Op::TypeIs(want) => {
                        if v.get_type().as_ptr() as usize != *want {
                            return Ok(false);
                        }
                        None
                    }
                    Op::Is(want) => {
                        if v.as_ptr() as usize != *want {
                            return Ok(false);
                        }
                        None
                    }
                    Op::IsNone => {
                        if !v.is(&none) {
                            return Ok(false);
                        }
                        None
                    }
                    Op::NotNone => {
                        if v.is(&none) {
                            return Ok(false);
                        }
                        None
                    }
                    Op::IsTrue | Op::IsFalse => {
                        let want = matches!(op, Op::IsTrue);
                        if !v.is(pyo3::types::PyBool::new(py, want).as_any()) {
                            return Ok(false);
                        }
                        None
                    }
                    Op::Same { value, leaf } => {
                        if !v.is(value.bind(py)) && !leaf.bind(py).call1((v,))?.is_truthy()? {
                            return Ok(false);
                        }
                        None
                    }
                    Op::Contains { key, expect, leaf } => {
                        let holds = match v.cast_exact::<PyDict>() {
                            Ok(dict) => match dict.contains(key.bind(py)) {
                                Ok(found) => found == *expect,
                                Err(error) => {
                                    swallowed(py, error)?;
                                    false
                                }
                            },
                            Err(_) => leaf.bind(py).call1((v,))?.is_truthy()?,
                        };
                        if !holds {
                            return Ok(false);
                        }
                        None
                    }
                    Op::Tensor(want) => {
                        if v.get_type().as_ptr() as usize != want.ptype {
                            return Ok(false);
                        }
                        let Ok(tensor) = v.cast::<PyTensorBase>() else {
                            return Ok(false);
                        };
                        let same = tensor.borrow()._guard_same(
                            py,
                            want.dtype.bind(py),
                            want.device.bind(py),
                            want.requires_grad,
                            want.sizes.bind(py),
                            want.strides.bind(py),
                        )?;
                        if !same {
                            return Ok(false);
                        }
                        None
                    }
                    Op::Unmarked => {
                        if v.hasattr(self.marker.bind(py))? {
                            return Ok(false);
                        }
                        None
                    }
                    Op::Distinct(set) => {
                        let address = v.as_ptr() as usize;
                        let set = &mut seen[*set];
                        if set.contains(&address) {
                            return Ok(false);
                        }
                        set.push(address);
                        None
                    }
                    Op::PyLeaf(check) | Op::PyManager(check) => {
                        if !check.bind(py).call1((v,))?.is_truthy()? {
                            return Ok(false);
                        }
                        None
                    }
                    Op::DictItem(key) => {
                        let Ok(dict) = v.cast::<PyDict>() else {
                            return Ok(false);
                        };
                        match dict.get_item(key.bind(py)) {
                            Ok(Some(item)) => Some(item),
                            Ok(None) => return Ok(false),
                            Err(error) => {
                                swallowed(py, error)?;
                                return Ok(false);
                            }
                        }
                    }
                    Op::OwnDict => {
                        // `object.__getattribute__`, not `getattr`: a class's own
                        // `__getattribute__` is not consulted, as the accessor
                        // does not consult it.
                        // SAFETY: both pointers are live objects held for the
                        // call; the result is a new reference or null with an
                        // error set.
                        let got = unsafe {
                            Bound::from_owned_ptr_or_err(
                                py,
                                pyo3::ffi::PyObject_GenericGetAttr(v.as_ptr(), self.own_dict.as_ptr()),
                            )
                        };
                        match got {
                            Ok(dict) => Some(dict),
                            Err(error) => {
                                swallowed(py, error)?;
                                return Ok(false);
                            }
                        }
                    }
                    Op::Attr(name) => match v.getattr(name.bind(py)) {
                        Ok(got) => Some(got),
                        Err(error) => {
                            swallowed(py, error)?;
                            return Ok(false);
                        }
                    },
                    Op::ListItem(index) => match v.cast::<PyList>().ok().and_then(|list| list.get_item(*index).ok()) {
                        Some(item) => Some(item),
                        None => return Ok(false),
                    },
                    Op::TupleItem(index) => match v.cast::<PyTuple>().ok().and_then(|tuple| tuple.get_item(*index).ok()) {
                        Some(item) => Some(item),
                        None => return Ok(false),
                    },
                    Op::TypeOf => Some(v.get_type().into_any()),
                    Op::Code | Op::OfFunction(_) => {
                        let name = if let Op::OfFunction(name) = op { name } else { &self.code };
                        let got = if v.get_type().as_ptr() as usize == self.method.0 {
                            v.getattr(self.method.1.bind(py)).and_then(|f| f.getattr(name.bind(py)))
                        } else {
                            v.getattr(name.bind(py))
                        };
                        match got {
                            Ok(found) => Some(found),
                            Err(error) => {
                                swallowed(py, error)?;
                                return Ok(false);
                            }
                        }
                    }
                    Op::Len(want) => match v.len() {
                        Ok(have) if have == *want => None,
                        Ok(_) => return Ok(false),
                        Err(error) => {
                            swallowed(py, error)?;
                            return Ok(false);
                        }
                    },
                    Op::DictLen(want) => match v.cast::<PyDict>() {
                        // `PyDict_Size`, as `dict.__len__`: a subclass's own `__len__` is not asked.
                        Ok(dict) if dict.len() == *want => None,
                        _ => return Ok(false),
                    },
                    Op::Item(key) => match v.get_item(key.bind(py)) {
                        Ok(got) => Some(got),
                        Err(error) => {
                            swallowed(py, error)?;
                            return Ok(false);
                        }
                    },
                    Op::TypeDict { get, held } => match held.get() {
                        Some((class, dict)) if v.is(class) => Some(dict.bind(py).clone()),
                        _ => match get.bind(py).call1((v,)) {
                            Ok(dict) => {
                                // Of two threads the first one's pair stays; both are right.
                                let _ = held.set((v.clone().unbind(), dict.clone().unbind()));
                                Some(dict)
                            }
                            Err(error) => {
                                swallowed(py, error)?;
                                return Ok(false);
                            }
                        },
                    },
                    Op::PyAccessor(get) => match get.bind(py).call1((v,)) {
                        Ok(got) => Some(got),
                        Err(error) => {
                            swallowed(py, error)?;
                            return Ok(false);
                        }
                    },
                    Op::DictShape { type_id, size } => {
                        if v.get_type().as_ptr() as usize != *type_id {
                            return Ok(false);
                        }
                        let Ok(dict) = v.cast::<PyDict>() else {
                            return Ok(false);
                        };
                        if dict.len() != *size {
                            return Ok(false);
                        }
                        None
                    }
                    Op::Items => {
                        let Ok(dict) = v.cast::<PyDict>() else {
                            return Ok(false);
                        };
                        lists.push(dict.items());
                        None
                    }
                    Op::KeyAt(index) | Op::ValueAt(index) => {
                        let Some(items) = lists.last() else {
                            return Ok(false);
                        };
                        let Ok(pair) = items.get_item(*index) else {
                            return Ok(false);
                        };
                        let Ok(pair) = pair.cast_into::<PyTuple>() else {
                            return Ok(false);
                        };
                        Some(pair.get_item(if matches!(op, Op::KeyAt(_)) { 0 } else { 1 })?)
                    }
                    Op::EndItems => {
                        lists.pop();
                        None
                    }
                }
            };
            if let Some(child) = pushed {
                stack.push(child);
            }
            stack.truncate(stack.len() - usize::from(back).min(stack.len()));
        }
        if let Some(noted) = noted {
            // Of two threads the first one's list stays; either will do.
            let _ = self.hints.set(noted.lines.into_boxed_slice());
        }
        Ok(true)
    }

    /// How many cache lines `check` asks for before it walks.
    #[getter]
    fn hinted_lines(&self) -> usize {
        self.hints.get().map_or(0, |lines| lines.len())
    }

    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        for op in &self.ops {
            op.visit(&visit)?;
        }
        Ok(())
    }

    /// The plan holds the tree's own leaves and managers, and the root holds
    /// the plan: a cycle only the collector can break.
    fn __clear__(&mut self) {
        self.ops.clear();
        self.pops.clear();
    }
}
