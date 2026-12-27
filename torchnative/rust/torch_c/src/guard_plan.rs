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
//! Most of the tree guards what no one changes between two tokens: the module
//! tree, the globals, the classes. `guard_settle.rs` finds that part and
//! `check` leaves it out for as long as CPython reports no change of it.

use std::sync::{Mutex, OnceLock};

use pyo3::exceptions::{PyException, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use crate::guard_settle::{Settled, Settling};
use crate::tensor::PyTensorBase;

pub(crate) enum Op {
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
pub(crate) struct TensorWant {
    ptype: usize,
    dtype: Py<PyAny>,
    device: Py<PyAny>,
    requires_grad: bool,
    sizes: Py<PyTuple>,
    strides: Py<PyTuple>,
}

/// The items as iteration gives them. `OrderedDict` keeps an order of its own, which
/// `PyDict_Items` does not know.
fn items_in_order<'py>(dict: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyList>> {
    if dict.is_exact_instance_of::<PyDict>() {
        return Ok(dict.items());
    }
    dict.call_method0(pyo3::intern!(dict.py(), "items"))?.try_iter()?.collect::<PyResult<Vec<_>>>().and_then(|v| PyList::new(dict.py(), v))
}

impl Op {
    /// Whether it puts a value of its own on the stack.
    pub(crate) fn is_accessor(&self) -> bool {
        matches!(
            self,
            Op::DictItem(_)
                | Op::OwnDict
                | Op::Attr(_)
                | Op::ListItem(_)
                | Op::TupleItem(_)
                | Op::TypeOf
                | Op::Code
                | Op::PyAccessor(_)
                | Op::KeyAt(_)
                | Op::ValueAt(_)
                | Op::Item(_)
                | Op::OfFunction(_)
                | Op::TypeDict { .. }
        )
    }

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
    /// The values held after operation `i` and its steps back.
    depths: Vec<u32>,
    /// After an accessor `i`: where the operations on its value end.
    ends: Vec<u32>,
    pub(crate) distinct_sets: usize,
    marker: Py<PyString>,
    own_dict: Py<PyString>,
    code: Py<PyString>,
    /// `types.MethodType` and the name of what one holds.
    pub(crate) method: (usize, Py<PyString>),
    settling: Mutex<Settling>,
}

/// An accessor that raised: Python's walk catches `Exception` and fails the
/// manager, and lets anything else (`KeyboardInterrupt`) through.
pub(crate) fn swallowed(py: Python<'_>, error: PyErr) -> PyResult<()> {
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
        let mut ends: Vec<u32> = (1..=parsed.len() as u32).collect();
        let mut depths = Vec::with_capacity(parsed.len());
        let mut open: Vec<usize> = Vec::new();
        for (index, (op, &back)) in parsed.iter().zip(&pops).enumerate() {
            if op.is_accessor() {
                open.push(index);
            }
            for _ in 0..back {
                if let Some(accessor) = open.pop() {
                    ends[accessor] = index as u32 + 1;
                }
            }
            depths.push(open.len() as u32 + 1);
        }
        if !open.is_empty() {
            return Err(PyValueError::new_err("torch._C._GuardPlan: an accessor is never stepped back from"));
        }
        Ok(PyGuardPlan {
            ops: parsed,
            pops,
            depths,
            ends,
            distinct_sets,
            marker: pyo3::intern!(py, "_dynamo_has_dynamic_marking").clone().unbind(),
            own_dict: pyo3::intern!(py, "__dict__").clone().unbind(),
            code: pyo3::intern!(py, "__code__").clone().unbind(),
            method: (
                py.import("types")?.getattr("MethodType")?.as_ptr() as usize,
                pyo3::intern!(py, "__func__").clone().unbind(),
            ),
            settling: Mutex::default(),
        })
    }

    /// The operations it was built from, the steps back included.
    fn __len__(&self) -> usize {
        self.ops.len() + self.pops.iter().map(|&n| usize::from(n)).sum::<usize>()
    }

    /// `True`: every guard of the tree holds for `value`. `False`: not
    /// established; walk the tree.
    fn check<'py>(&self, py: Python<'py>, value: &Bound<'py, PyAny>) -> PyResult<bool> {
        // The lock is never held while Python code can run.
        let lock = || self.settling.lock().unwrap_or_else(|e| e.into_inner());
        let settled = lock().settled();
        if let Some(settled) = settled {
            if settled.check(py, self, value)? {
                lock().passed();
                return Ok(true);
            }
            lock().failed();
        }
        let mut seen: Vec<Vec<usize>> = vec![Vec::new(); self.distinct_sets];
        if !self.walk(py, vec![value.clone()], 0..self.ops.len(), &mut seen, None, &mut Vec::new())? {
            return Ok(false);
        }
        let step = lock().next();
        if let Some(step) = step {
            let found = Settled::find(py, self, value, step)?;
            lock().found(found);
        }
        Ok(true)
    }

    /// `(checks that skipped the settled part and passed, whether there is a
    /// settled part now, how many operations it leaves to do)`, for tests.
    fn _settled(&self) -> (u64, bool, usize) {
        self.settling.lock().unwrap_or_else(|e| e.into_inner()).report()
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

impl PyGuardPlan {
    pub(crate) fn op(&self, index: usize) -> &Op {
        &self.ops[index]
    }

    pub(crate) fn len(&self) -> usize {
        self.ops.len()
    }

    /// Where the operations on accessor `index`'s value end.
    pub(crate) fn end(&self, index: usize) -> usize {
        self.ends[index] as usize
    }

    /// Accessor `index` applied to `v`; `None` where the walk would fail.
    pub(crate) fn access<'py>(&self, py: Python<'py>, index: usize, v: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let mut stack = vec![v.clone()];
        // One accessor with nothing below: its value is what the walk leaves.
        let holds = self.walk_until(py, &mut stack, index)?;
        Ok(if holds { stack.pop() } else { None })
    }

    fn walk_until<'py>(&self, py: Python<'py>, stack: &mut Vec<Bound<'py, PyAny>>, index: usize) -> PyResult<bool> {
        debug_assert!(self.ops[index].is_accessor());
        let mut one = self.walk_steps(py, std::mem::take(stack), index..index + 1, &mut [], None, &mut Vec::new(), false)?;
        let holds = one.is_some();
        if let Some(left) = &mut one {
            std::mem::swap(stack, left);
        }
        Ok(holds)
    }

    /// The operations of `range` on `stack`, whose last value is the one the
    /// first of them reads. With `settled`, what hangs below one of its anchors
    /// is left out, and the anchors are collected in `anchors`.
    pub(crate) fn walk<'py>(
        &self,
        py: Python<'py>,
        stack: Vec<Bound<'py, PyAny>>,
        range: std::ops::Range<usize>,
        seen: &mut [Vec<usize>],
        settled: Option<&Settled>,
        anchors: &mut Vec<Bound<'py, PyAny>>,
    ) -> PyResult<bool> {
        Ok(self.walk_steps(py, stack, range, seen, settled, anchors, true)?.is_some())
    }

    /// `walk`, giving back the values held at the end; without `steps_back`
    /// they include the last accessor's.
    #[allow(clippy::too_many_arguments)]
    fn walk_steps<'py>(
        &self,
        py: Python<'py>,
        mut stack: Vec<Bound<'py, PyAny>>,
        range: std::ops::Range<usize>,
        seen: &mut [Vec<usize>],
        settled: Option<&Settled>,
        anchors: &mut Vec<Bound<'py, PyAny>>,
        steps_back: bool,
    ) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
        let mut lists: Vec<Bound<'py, PyList>> = Vec::new();
        let none = py.None();
        let mut index = range.start;
        while index < range.end {
            let (op, back) = (&self.ops[index], self.pops[index]);
            index += 1;
            let pushed = {
                let Some(v) = stack.last() else {
                    return Ok(None);
                };
                match op {
                    Op::TypeIs(want) => {
                        if v.get_type().as_ptr() as usize != *want {
                            return Ok(None);
                        }
                        None
                    }
                    Op::Is(want) => {
                        if v.as_ptr() as usize != *want {
                            return Ok(None);
                        }
                        None
                    }
                    Op::IsNone => {
                        if !v.is(&none) {
                            return Ok(None);
                        }
                        None
                    }
                    Op::NotNone => {
                        if v.is(&none) {
                            return Ok(None);
                        }
                        None
                    }
                    Op::IsTrue | Op::IsFalse => {
                        let want = matches!(op, Op::IsTrue);
                        if !v.is(pyo3::types::PyBool::new(py, want).as_any()) {
                            return Ok(None);
                        }
                        None
                    }
                    Op::Same { value, leaf } => {
                        if !v.is(value.bind(py)) && !leaf.bind(py).call1((v,))?.is_truthy()? {
                            return Ok(None);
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
                            return Ok(None);
                        }
                        None
                    }
                    Op::Tensor(want) => {
                        if v.get_type().as_ptr() as usize != want.ptype {
                            return Ok(None);
                        }
                        let Ok(tensor) = v.cast::<PyTensorBase>() else {
                            return Ok(None);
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
                            return Ok(None);
                        }
                        None
                    }
                    Op::Unmarked => {
                        if v.hasattr(self.marker.bind(py))? {
                            return Ok(None);
                        }
                        None
                    }
                    Op::Distinct(set) => {
                        let address = v.as_ptr() as usize;
                        if seen[*set].contains(&address) || settled.is_some_and(|s| s.holds(*set, address)) {
                            return Ok(None);
                        }
                        seen[*set].push(address);
                        None
                    }
                    Op::PyLeaf(check) | Op::PyManager(check) => {
                        if !check.bind(py).call1((v,))?.is_truthy()? {
                            return Ok(None);
                        }
                        None
                    }
                    Op::DictItem(key) => {
                        let Ok(dict) = v.cast::<PyDict>() else {
                            return Ok(None);
                        };
                        match dict.get_item(key.bind(py)) {
                            Ok(Some(item)) => Some(item),
                            Ok(None) => return Ok(None),
                            Err(error) => {
                                swallowed(py, error)?;
                                return Ok(None);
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
                                return Ok(None);
                            }
                        }
                    }
                    Op::Attr(name) => match v.getattr(name.bind(py)) {
                        Ok(got) => Some(got),
                        Err(error) => {
                            swallowed(py, error)?;
                            return Ok(None);
                        }
                    },
                    Op::ListItem(index) => match v.cast::<PyList>().ok().and_then(|list| list.get_item(*index).ok()) {
                        Some(item) => Some(item),
                        None => return Ok(None),
                    },
                    Op::TupleItem(index) => match v.cast::<PyTuple>().ok().and_then(|tuple| tuple.get_item(*index).ok()) {
                        Some(item) => Some(item),
                        None => return Ok(None),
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
                                return Ok(None);
                            }
                        }
                    }
                    Op::Len(want) => match v.len() {
                        Ok(have) if have == *want => None,
                        Ok(_) => return Ok(None),
                        Err(error) => {
                            swallowed(py, error)?;
                            return Ok(None);
                        }
                    },
                    Op::DictLen(want) => match v.cast::<PyDict>() {
                        // `PyDict_Size`, as `dict.__len__`: a subclass's own `__len__` is not asked.
                        Ok(dict) if dict.len() == *want => None,
                        _ => return Ok(None),
                    },
                    Op::Item(key) => match v.get_item(key.bind(py)) {
                        Ok(got) => Some(got),
                        Err(error) => {
                            swallowed(py, error)?;
                            return Ok(None);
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
                                return Ok(None);
                            }
                        },
                    },
                    Op::PyAccessor(get) => match get.bind(py).call1((v,)) {
                        Ok(got) => Some(got),
                        Err(error) => {
                            swallowed(py, error)?;
                            return Ok(None);
                        }
                    },
                    Op::DictShape { type_id, size } => {
                        if v.get_type().as_ptr() as usize != *type_id {
                            return Ok(None);
                        }
                        let Ok(dict) = v.cast::<PyDict>() else {
                            return Ok(None);
                        };
                        if dict.len() != *size {
                            return Ok(None);
                        }
                        None
                    }
                    Op::Items => {
                        let Ok(dict) = v.cast::<PyDict>() else {
                            return Ok(None);
                        };
                        lists.push(items_in_order(dict)?);
                        None
                    }
                    Op::KeyAt(index) | Op::ValueAt(index) => {
                        // Without a list the settled part asks for this one item.
                        let items = match (lists.last(), v.cast::<PyDict>()) {
                            (Some(items), _) => items.clone(),
                            (None, Ok(dict)) => items_in_order(dict)?,
                            _ => return Ok(None),
                        };
                        let Ok(pair) = items.get_item(*index) else {
                            return Ok(None);
                        };
                        let Ok(pair) = pair.cast_into::<PyTuple>() else {
                            return Ok(None);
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
                if let Some(anchor) = settled.and_then(|s| s.anchor(index - 1)) {
                    if child.as_ptr() as usize != anchor {
                        return Ok(None);
                    }
                    // What is below was settled for this very object.
                    let end = self.ends[index - 1] as usize;
                    anchors.push(child);
                    stack.truncate(self.depths[end - 1] as usize);
                    index = end;
                    continue;
                }
                stack.push(child);
            }
            if steps_back {
                stack.truncate(stack.len() - usize::from(back).min(stack.len()));
            }
        }
        Ok(Some(stack))
    }
}
