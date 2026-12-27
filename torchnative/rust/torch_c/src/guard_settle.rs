//! The part of a guard tree that stays true until something is changed
//! (issue #505).
//!
//! Before each token about 3,200 guards ask the same model, the same globals
//! and the same classes the same questions; only the arguments are new. After
//! a few passing walks `Settled::find` goes through the tree once more and
//! sorts every operation:
//!
//! - **fixed**: its answer follows from an object's identity and from
//!   dictionaries, classes and functions that `guard_watch` has CPython report
//!   changes of. It is dropped for as long as the change number stays.
//! - **left**: anything else. It is kept, with the way to the object it asks:
//!   the class and the `__dict__` of an instance (one comparison each), the
//!   items of a list, the contents of a cell, a tensor's shape, and every guard
//!   `guard_plan.rs` hands back to Python.
//!
//! The rule for a new case: an operation is fixed only if every way to change
//! its answer raises the number or is among what is left. When in doubt it is
//! left, which costs time and nothing else.
//!
//! **Objects are held weakly.** A plan lives as long as the compiled code, and
//! must not keep a deleted model or cache alive. An object whose weak reference
//! still gives it back is the recorded object, whatever else has been freed and
//! made since, also where another thread runs at the same time.
//!
//! A part hangs on an *anchor*: an accessor on something new in each call (the
//! frame's locals) that gave the same object in two calls running, such as
//! `self`. Another object there means the full walk again.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyModule, PyString, PyTuple, PyType};

use crate::guard_plan::{Op, PyGuardPlan};
use crate::guard_watch::{epoch, watchers, Watchers};

/// A part with fewer operations than this is walked: finding it settled would
/// cost as much.
const SMALL: usize = 8;
/// Passing walks before the first look.
const FIRST: u32 = 2;
/// Passing walks at most between two looks at a tree that keeps changing.
const LAST: u32 = 4096;

/// Where a plan is between walking everything and leaving the settled part out.
pub(crate) struct Settling {
    now: Now,
    /// Passing walks still wanted before the next look.
    wait: u32,
    /// The length of that wait: longer after each part that did not last.
    patience: u32,
    /// Checks the settled part has passed, and all of them so far.
    streak: u32,
    passes: u64,
}

enum Now {
    Walking,
    /// Anchors seen in the last call.
    Looking(Vec<Candidate>),
    Settled(Arc<Settled>),
    /// Nothing can be watched here.
    Never,
}

pub(crate) struct Candidate {
    accessor: usize,
    address: usize,
    /// `None` for a `dict`, which has no weak references: only a function's
    /// globals are considered, and the accessor itself keeps those alive.
    weak: Option<Py<PyAny>>,
}

pub(crate) enum Step {
    Look,
    Settle(Vec<Candidate>),
}

pub(crate) enum Found {
    Candidates(Vec<Candidate>),
    Settled(Settled),
    Nothing,
    Unwatchable,
}

impl Default for Settling {
    fn default() -> Self {
        Settling { now: Now::Walking, wait: FIRST, patience: FIRST, streak: 0, passes: 0 }
    }
}

impl Settling {
    pub(crate) fn settled(&self) -> Option<Arc<Settled>> {
        match &self.now {
            Now::Settled(settled) => Some(Arc::clone(settled)),
            _ => None,
        }
    }

    pub(crate) fn passed(&mut self) {
        self.streak = self.streak.saturating_add(1);
        self.passes += 1;
        if self.streak >= 16 {
            self.patience = FIRST;
        }
    }

    /// The settled part did not hold: a guard fails, or something changed.
    pub(crate) fn failed(&mut self) {
        self.now = Now::Walking;
        self.wait = self.patience;
        self.patience = (self.patience * 4).min(LAST);
        self.streak = 0;
    }

    /// What to do after a passing walk.
    pub(crate) fn next(&mut self) -> Option<Step> {
        match std::mem::replace(&mut self.now, Now::Walking) {
            Now::Looking(candidates) => Some(Step::Settle(candidates)),
            Now::Walking if self.wait <= 1 => Some(Step::Look),
            Now::Walking => {
                self.wait -= 1;
                None
            }
            other => {
                self.now = other;
                None
            }
        }
    }

    pub(crate) fn found(&mut self, found: Found) {
        match found {
            Found::Candidates(candidates) => self.now = Now::Looking(candidates),
            Found::Settled(settled) => self.now = Now::Settled(Arc::new(settled)),
            Found::Nothing => self.failed(),
            Found::Unwatchable => self.now = Now::Never,
        }
    }

    pub(crate) fn report(&self) -> (u64, bool, usize) {
        match &self.now {
            Now::Settled(s) => (self.passes, true, s.left()),
            _ => (self.passes, false, 0),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Base {
    /// Of `Settled::objects`.
    Object(usize),
    /// Of the anchors the walk met, in order.
    Anchor(usize),
}

/// How to come to a value: from an object, by these accessors of the plan.
#[derive(Clone, PartialEq)]
struct Place {
    base: Base,
    path: Vec<usize>,
}

struct Object {
    weak: Py<PyAny>,
    /// `type(v)`, or 0 where it does not matter or cannot change.
    class: usize,
    /// `v.__dict__`, or 0 where it does not matter.
    dict: usize,
}

struct ItemsOf {
    place: Place,
    items: Box<[usize]>,
}

struct Run {
    place: Place,
    range: Range<usize>,
}

pub(crate) struct Settled {
    epoch: u64,
    /// The accessor and the address of what it gave.
    anchors: Vec<(usize, usize)>,
    objects: Vec<Object>,
    lists: Vec<ItemsOf>,
    runs: Vec<Run>,
    /// For each aliasing guard the tensors of the settled part, sorted.
    distinct: Vec<Vec<usize>>,
}

/// The object a weak reference stands for, if it is still there.
fn upgrade<'py>(py: Python<'py>, weak: &Py<PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let mut out = std::ptr::null_mut();
    // SAFETY: `weak` is a weak reference (`weak_to`); a result of 1 comes with
    // a new reference in `out`.
    match unsafe { ffi::PyWeakref_GetRef(weak.as_ptr(), &mut out) } {
        1 => Ok(Some(unsafe { Bound::from_owned_ptr(py, out) })),
        0 => Ok(None),
        _ => Err(PyErr::fetch(py)),
    }
}

/// A weak reference to `v`, or `None` for a class that has none.
fn weak_to(v: &Bound<'_, PyAny>) -> Option<Py<PyAny>> {
    // SAFETY: a new reference, or null with an error set, which is dropped.
    unsafe { Bound::from_owned_ptr_or_err(v.py(), ffi::PyWeakref_NewRef(v.as_ptr(), std::ptr::null_mut())) }
        .ok()
        .map(Bound::unbind)
}

/// `v.__dict__` as `object.__getattribute__` finds it.
fn own_dict<'py>(v: &Bound<'py, PyAny>) -> Option<Bound<'py, PyAny>> {
    let name = pyo3::intern!(v.py(), "__dict__");
    // SAFETY: as in `weak_to`.
    unsafe { Bound::from_owned_ptr_or_err(v.py(), ffi::PyObject_GenericGetAttr(v.as_ptr(), name.as_ptr())) }.ok()
}

impl Settled {
    pub(crate) fn holds(&self, set: usize, address: usize) -> bool {
        self.distinct.get(set).is_some_and(|s| s.binary_search(&address).is_ok())
    }

    pub(crate) fn anchor(&self, accessor: usize) -> Option<usize> {
        self.anchors.iter().find(|a| a.0 == accessor).map(|a| a.1)
    }

    fn left(&self) -> usize {
        self.objects.len() + self.lists.len() + self.runs.iter().map(|r| r.range.len()).sum::<usize>()
    }

    /// `True`: every guard of the tree holds for `value`. `False`: walk it all.
    pub(crate) fn check<'py>(&self, py: Python<'py>, plan: &PyGuardPlan, value: &Bound<'py, PyAny>) -> PyResult<bool> {
        if epoch() != self.epoch {
            return Ok(false);
        }
        let mut seen: Vec<Vec<usize>> = vec![Vec::new(); plan.distinct_sets];
        let mut anchors = Vec::with_capacity(self.anchors.len());
        if !plan.walk(py, vec![value.clone()], 0..plan.len(), &mut seen, Some(self), &mut anchors)?
            || anchors.len() != self.anchors.len()
        {
            return Ok(false);
        }
        let mut objects = Vec::with_capacity(self.objects.len());
        for object in &self.objects {
            let Some(v) = upgrade(py, &object.weak)? else {
                return Ok(false);
            };
            if (object.class != 0 && v.get_type_ptr() as usize != object.class)
                || (object.dict != 0 && own_dict(&v).is_none_or(|d| d.as_ptr() as usize != object.dict))
            {
                return Ok(false);
            }
            objects.push(v);
        }
        let reach = |place: &Place| -> PyResult<Option<Bound<'py, PyAny>>> {
            let mut v = match place.base {
                Base::Object(k) => objects[k].clone(),
                Base::Anchor(k) => anchors[k].clone(),
            };
            for &accessor in &place.path {
                match plan.access(py, accessor, &v)? {
                    Some(next) => v = next,
                    None => return Ok(None),
                }
            }
            Ok(Some(v))
        };
        for list in &self.lists {
            let Some(v) = reach(&list.place)? else {
                return Ok(false);
            };
            if items(&v).is_none_or(|now| now != list.items) {
                return Ok(false);
            }
        }
        for run in &self.runs {
            let Some(v) = reach(&run.place)? else {
                return Ok(false);
            };
            if !plan.walk(py, vec![v], run.range.clone(), &mut seen, Some(self), &mut Vec::new())? {
                return Ok(false);
            }
        }
        // What was left may have run Python, and another thread may have run.
        Ok(epoch() == self.epoch)
    }

    /// The next step for a plan that has just passed on `value`.
    pub(crate) fn find<'py>(py: Python<'py>, plan: &PyGuardPlan, value: &Bound<'py, PyAny>, step: Step) -> PyResult<Found> {
        let Some(watchers) = watchers(py) else {
            return Ok(Found::Unwatchable);
        };
        let function = py.import("types")?.getattr("FunctionType")?.as_ptr() as usize;
        let finder = |step: &Step| -> PyResult<Option<Finder<'_, 'py>>> {
            let mut finder = Finder {
                py,
                plan,
                watchers,
                function,
                known: HashMap::new(),
                candidates: Vec::new(),
                fresh: false,
                out: Settled {
                    epoch: epoch(),
                    anchors: Vec::new(),
                    objects: Vec::new(),
                    lists: Vec::new(),
                    runs: Vec::new(),
                    distinct: vec![Vec::new(); plan.distinct_sets],
                },
            };
            Ok(finder.top(value, 0..plan.len(), step)?.then_some(finder))
        };
        if let Step::Look = step {
            return Ok(match finder(&step)? {
                Some(f) if !f.candidates.is_empty() => Found::Candidates(f.candidates),
                _ => Found::Nothing,
            });
        }
        // Twice: a change between reading a dictionary and watching it would
        // not be seen. In the second pass everything must be watched already.
        if finder(&step)?.is_none() {
            return Ok(Found::Nothing);
        }
        let mut found = match finder(&step)? {
            Some(f) if !f.fresh => f.out,
            _ => return Ok(Found::Nothing),
        };
        for set in &mut found.distinct {
            set.sort_unstable();
            if set.windows(2).any(|w| w[0] == w[1]) {
                return Ok(Found::Nothing);
            }
        }
        // And once as it will be asked from now on.
        if found.anchors.is_empty() || !found.check(py, plan, value)? {
            return Ok(Found::Nothing);
        }
        Ok(Found::Settled(found))
    }
}

/// The addresses in an exact `list`.
fn items(v: &Bound<'_, PyAny>) -> Option<Box<[usize]>> {
    let list = v.cast_exact::<PyList>().ok()?;
    Some(list.iter().map(|item| item.as_ptr() as usize).collect())
}

/// A key whose hash and equality are the interpreter's own.
fn plain_key(key: &Bound<'_, PyAny>) -> bool {
    key.is_exact_instance_of::<PyString>() || key.is_exact_instance_of::<PyInt>()
}

struct Finder<'a, 'py> {
    py: Python<'py>,
    plan: &'a PyGuardPlan,
    watchers: &'static Watchers,
    /// `types.FunctionType`
    function: usize,
    /// An object's place in `out.objects`.
    known: HashMap<usize, usize>,
    candidates: Vec<Candidate>,
    /// Something was watched here for the first time.
    fresh: bool,
    out: Settled,
}

impl<'py> Finder<'_, 'py> {
    /// The part of the tree on values that are new in each call. False: a
    /// guard does not hold any more.
    fn top(&mut self, v: &Bound<'py, PyAny>, range: Range<usize>, step: &Step) -> PyResult<bool> {
        let mut index = range.start;
        while index < range.end {
            let op = self.plan.op(index);
            if let Op::Items = op {
                index = self.past_items(index, range.end);
                continue;
            }
            if !op.is_accessor() {
                index += 1;
                continue;
            }
            let (accessor, end) = (index, self.plan.end(index));
            index = end;
            if end - accessor <= SMALL {
                continue;
            }
            let Some(child) = self.plan.access(self.py, accessor, v)? else {
                return Ok(false);
            };
            let address = child.as_ptr() as usize;
            let globals = matches!(op, Op::PyAccessor(_)) && child.is_exact_instance_of::<PyDict>();
            match step {
                Step::Look => {
                    let weak = if globals { None } else { weak_to(&child) };
                    if globals || weak.is_some() {
                        self.candidates.push(Candidate { accessor, address, weak });
                    }
                }
                Step::Settle(candidates) => {
                    let same = match candidates.iter().find(|c| c.accessor == accessor && c.address == address) {
                        None => false,
                        Some(Candidate { weak: None, .. }) => globals,
                        Some(Candidate { weak: Some(weak), .. }) => upgrade(self.py, weak)?.is_some_and(|w| w.is(&child)),
                    };
                    if same {
                        let base = if globals {
                            self.watch(child.cast::<PyDict>()?, None)?;
                            Base::Anchor(self.out.anchors.len())
                        } else {
                            match self.object(&child) {
                                Some(k) => Base::Object(k),
                                None => return Ok(false),
                            }
                        };
                        self.out.anchors.push((accessor, address));
                        if !self.below(&child, accessor + 1..end, &Place { base, path: Vec::new() })? {
                            return Ok(false);
                        }
                        continue;
                    }
                }
            }
            if !self.top(&child, accessor + 1..end, step)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The operations of `range` on `v`, which is the same object for as long
    /// as the number stays and is found at `place`.
    fn below(&mut self, v: &Bound<'py, PyAny>, range: Range<usize>, place: &Place) -> PyResult<bool> {
        let plan = self.plan;
        let listed = match items(v) {
            Some(items) if !range.is_empty() => {
                self.out.lists.push(ItemsOf { place: place.clone(), items });
                true
            }
            _ => false,
        };
        let mut index = range.start;
        while index < range.end {
            let op = plan.op(index);
            if op.is_accessor() {
                let end = plan.end(index);
                let Some(child) = plan.access(self.py, index, v)? else {
                    return Ok(false);
                };
                if self.fixed_access(op, v, &child, listed)? {
                    let next = match self.object(&child) {
                        Some(k) => Place { base: Base::Object(k), path: Vec::new() },
                        None => {
                            let mut next = place.clone();
                            next.path.push(index);
                            next
                        }
                    };
                    if !self.below(&child, index + 1..end, &next)? {
                        return Ok(false);
                    }
                } else {
                    self.left(place, index..end);
                }
                index = end;
            } else if let Op::Items = op {
                let end = self.past_items(index, range.end);
                if !self.items(v, index + 1..end - 1, place)? {
                    self.left(place, index..end);
                }
                index = end;
            } else {
                if let Op::Distinct(set) = op {
                    self.out.distinct[*set].push(v.as_ptr() as usize);
                } else if !self.fixed_leaf(op, v, listed)? {
                    self.left(place, index..index + 1);
                }
                index += 1;
            }
        }
        Ok(true)
    }

    /// The guards on the keys and values of `v` by position, `range` being what
    /// is between `Items` and `EndItems`. False where all of it must be left.
    ///
    /// An exact `dict` keeps its keys and their order until one is added or
    /// removed, which is always reported. An `OrderedDict` can be reordered
    /// without a report.
    fn items(&mut self, v: &Bound<'py, PyAny>, range: Range<usize>, place: &Place) -> PyResult<bool> {
        let plan = self.plan;
        let Ok(dict) = v.cast_exact::<PyDict>() else {
            return Ok(false);
        };
        let held: Vec<_> = dict.iter().collect();
        let mut at = range.start;
        while at < range.end {
            match plan.op(at) {
                Op::KeyAt(k) | Op::ValueAt(k) if held.get(*k).is_some_and(|(key, _)| plain_key(key)) => at = plan.end(at),
                _ => return Ok(false),
            }
        }
        self.watch(dict, None)?;
        let mut at = range.start;
        while at < range.end {
            let end = plan.end(at);
            let child = match plan.op(at) {
                Op::ValueAt(k) => {
                    self.watch(dict, Some(&held[*k].0))?;
                    &held[*k].1
                }
                Op::KeyAt(k) => &held[*k].0,
                _ => return Ok(false),
            };
            let next = match self.object(child) {
                Some(k) => Place { base: Base::Object(k), path: Vec::new() },
                None => {
                    let mut next = place.clone();
                    next.path.push(at);
                    next
                }
            };
            if !self.below(child, at + 1..end, &next)? {
                return Ok(false);
            }
            at = end;
        }
        Ok(true)
    }

    fn left(&mut self, place: &Place, range: Range<usize>) {
        match self.out.runs.last_mut() {
            Some(last) if last.range.end == range.start && last.place == *place => last.range.end = range.end,
            _ => self.out.runs.push(Run { place: place.clone(), range }),
        }
    }

    /// After the `EndItems` that closes the `Items` at `index`.
    fn past_items(&self, mut index: usize, end: usize) -> usize {
        let mut open = 0;
        while index < end {
            match self.plan.op(index) {
                Op::Items => open += 1,
                Op::EndItems => open -= 1,
                _ => {}
            }
            index += 1;
            if open == 0 {
                break;
            }
        }
        index
    }

    /// `v` among the objects held weakly, if its class allows that.
    fn object(&mut self, v: &Bound<'py, PyAny>) -> Option<usize> {
        let address = v.as_ptr() as usize;
        if let Some(&k) = self.known.get(&address) {
            return Some(k);
        }
        let weak = weak_to(v)?;
        let k = self.out.objects.len();
        self.out.objects.push(Object { weak, class: 0, dict: 0 });
        self.known.insert(address, k);
        Some(k)
    }

    /// Has `type(v)` compared in each check where `v.__class__` can be set.
    fn hold_class(&mut self, v: &Bound<'py, PyAny>) -> bool {
        const IMMUTABLE: std::ffi::c_ulong = 1 << 8;
        const HEAP: std::ffi::c_ulong = 1 << 9;
        let class = v.get_type_ptr();
        // SAFETY: a live object's type.
        let flags = unsafe { ffi::PyType_GetFlags(class) } as std::ffi::c_ulong;
        // A module's class can be set although `module` itself is immutable.
        let can_change = (flags & HEAP != 0 && flags & IMMUTABLE == 0) || v.is_instance_of::<PyModule>();
        if !can_change {
            return true;
        }
        match self.object(v) {
            Some(k) => {
                self.out.objects[k].class = class as usize;
                true
            }
            None => false,
        }
    }

    fn watch(&mut self, dict: &Bound<'py, PyDict>, key: Option<&Bound<'py, PyAny>>) -> PyResult<()> {
        self.fresh |= self.watchers.dict(dict, key)?;
        Ok(())
    }

    /// Has the changes of `v.__dict__` reported and its place compared.
    fn hold_dict(&mut self, v: &Bound<'py, PyAny>, dict: &Bound<'py, PyAny>, key: Option<&Bound<'py, PyAny>>) -> PyResult<bool> {
        let Ok(as_dict) = dict.cast::<PyDict>() else {
            return Ok(false);
        };
        let Some(k) = self.object(v) else {
            return Ok(false);
        };
        self.watch(as_dict, key)?;
        self.out.objects[k].dict = dict.as_ptr() as usize;
        Ok(true)
    }

    fn fixed_leaf(&mut self, op: &Op, v: &Bound<'py, PyAny>, listed: bool) -> PyResult<bool> {
        Ok(match op {
            Op::Is(_) | Op::IsNone | Op::NotNone | Op::IsTrue | Op::IsFalse => true,
            Op::TypeIs(_) => self.hold_class(v),
            Op::Same { value, .. } => {
                v.is(value)
                    || v.is_exact_instance_of::<PyString>()
                    || v.is_exact_instance_of::<PyInt>()
                    || v.is_exact_instance_of::<PyFloat>()
                    || v.is_exact_instance_of::<PyBool>()
                    || v.is_exact_instance_of::<PyBytes>()
            }
            // A key added or removed is always reported.
            Op::Contains { key, .. } => plain_key(key.bind(self.py)) && self.watched(v, None)?,
            Op::DictShape { .. } => self.watched(v, None)?,
            Op::Len(_) => v.is_exact_instance_of::<PyTuple>() || listed || self.watched(v, None)?,
            // The dictionary's own size, whatever its class says.
            Op::DictLen(_) => match v.cast::<PyDict>() {
                Ok(dict) => {
                    self.watch(dict, None)?;
                    true
                }
                Err(_) => false,
            },
            _ => false,
        })
    }

    /// Whether `v` is an exact `dict`, whose changes are then reported: of its
    /// keys, and of the value under `key`.
    fn watched(&mut self, v: &Bound<'py, PyAny>, key: Option<&Bound<'py, PyAny>>) -> PyResult<bool> {
        match v.cast_exact::<PyDict>() {
            Ok(dict) => {
                self.watch(dict, key)?;
                Ok(true)
            }
            Err(_) => Ok(false),
        }
    }

    /// Whether the accessor keeps giving `child` for `v`.
    fn fixed_access(&mut self, op: &Op, v: &Bound<'py, PyAny>, child: &Bound<'py, PyAny>, listed: bool) -> PyResult<bool> {
        Ok(match op {
            // `dict.__getitem__`, also of a subclass.
            Op::DictItem(key) => match v.cast::<PyDict>() {
                Ok(dict) if plain_key(key.bind(self.py)) => {
                    self.watch(dict, Some(key.bind(self.py)))?;
                    true
                }
                _ => false,
            },
            Op::Item(key) => {
                plain_key(key.bind(self.py)) && (v.is_exact_instance_of::<PyTuple>() || self.watched(v, Some(key.bind(self.py)))?)
            }
            Op::OwnDict => self.hold_class(v) && self.hold_dict(v, child, None)?,
            Op::TupleItem(_) => true,
            // Another item at the same address would pass for the recorded one
            // unless a weak reference says that one is alive.
            Op::ListItem(_) => listed && self.object(child).is_some(),
            Op::TypeOf => self.hold_class(v),
            // A class keeps its dictionary for life.
            Op::TypeDict { .. } => v.is_instance_of::<PyType>() && child.is_exact_instance_of::<PyDict>(),
            Op::Code | Op::OfFunction(_) => {
                let at = |v: &Bound<'py, PyAny>| v.get_type_ptr() as usize;
                // A method keeps its function for life.
                at(v) == self.function
                    || (at(v) == self.plan.method.0 && at(&v.getattr(self.plan.method.1.bind(self.py))?) == self.function)
            }
            // Another tuple there is reported, and a closure cannot be set.
            Op::Attr(name) if v.get_type_ptr() as usize == self.function => {
                let name = name.bind(self.py);
                name == "__defaults__" || name == "__kwdefaults__" || name == "__code__" || name == "__closure__"
            }
            Op::Attr(name) => self.fixed_attribute(name.bind(self.py), v, child)?,
            _ => false,
        })
    }

    fn fixed_attribute(&mut self, name: &Bound<'py, PyString>, v: &Bound<'py, PyAny>, child: &Bound<'py, PyAny>) -> PyResult<bool> {
        if let Ok(class) = v.cast::<PyType>() {
            // `__bases__` can be set, which gives a class another `__mro__`.
            return Ok(name == "__mro__" && self.watchers.class(class.as_any())?);
        }
        let class = v.get_type();
        // SAFETY: a live type; the slot is a function pointer or null.
        let getattro = unsafe { ffi::PyType_GetSlot(class.as_type_ptr(), ffi::Py_tp_getattro) } as usize;
        let module = v.is_exact_instance_of::<PyModule>();
        if !module && getattro != ffi::PyObject_GenericGetAttr as *const () as usize {
            return Ok(false);
        }
        // What the class has under the name, by the rules of
        // `object.__getattribute__`. A descriptor there is code to run.
        let mut of_class = None;
        for base in class.mro().iter() {
            let dict = base.getattr("__dict__")?;
            if dict.contains(name)? {
                of_class = Some(dict.get_item(name)?);
                break;
            }
        }
        if let Some(found) = &of_class {
            if module || found.get_type().hasattr("__get__")? {
                return Ok(false);
            }
        }
        if !module && !self.watchers.class(class.as_any())? {
            return Ok(false);
        }
        if !self.hold_class(v) {
            return Ok(false);
        }
        let mut found = of_class;
        if let Some(own) = own_dict(v) {
            // Watched also when the name is not there: it could be added.
            if !self.hold_dict(v, &own, Some(name.as_any()))? {
                return Ok(false);
            }
            if let Some(value) = own.cast::<PyDict>()?.get_item(name)? {
                found = Some(value);
            }
        }
        Ok(found.is_some_and(|f| f.is(child)))
    }
}
