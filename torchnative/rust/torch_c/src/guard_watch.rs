//! A change number CPython itself raises (issue #505).
//!
//! `guard_plan.rs` skips the guards whose answer cannot have changed since they
//! last passed. For that something has to say when a dictionary, a class or a
//! function was changed, by whatever path: `m.x = v`, `m.__dict__["x"] = v`, a
//! global written by `exec`, C code. A counter this crate raised in its own
//! `__setattr__` would miss most of those. CPython has watchers for its own
//! optimiser that see them (`PyDict_Watch`, `PyType_Watch`,
//! `PyFunction_AddWatcher`), and here each raises `EPOCH`.
//!
//! A dictionary is watched together with the keys whose values matter
//! (`READ`): torch sets globals of its own around every call of a compiled
//! module, in modules whose other globals the guards read. A new value under
//! any other key raises nothing; a key added or removed always does.
//!
//! **What they do not see**, and `guard_plan.rs` therefore looks at itself:
//! `o.__class__ = C`; `o.__dict__ = d` on a free-threaded build; the items of a
//! list; the contents of a cell; anything inside a tensor.
//!
//! The functions are outside the limited API, so an `abi3` build cannot link to
//! them. They are looked up when first wanted, through `ctypes.pythonapi`, and
//! where one is missing nothing is watched. Nor is it on an interpreter that
//! has them but fails `probe` (3.13.0 does not report `o.x = v`), nor where
//! other libraries hold all of the interpreter's few watchers (8 of each kind,
//! some its own). The plan then walks every guard, as it did before.

use std::collections::{HashMap, HashSet};
use std::ffi::c_int;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;
use pyo3::types::PyDict;

static EPOCH: AtomicU64 = AtomicU64::new(0);

/// Raised by every change of anything watched, since the process began.
pub(crate) fn epoch() -> u64 {
    EPOCH.load(Ordering::Acquire)
}

fn raise() {
    EPOCH.fetch_add(1, Ordering::AcqRel);
}

/// For each watched dictionary the hashes of the keys whose values were read.
/// Two keys of one hash only make a change of either raise the number.
///
/// Nothing is asked of the interpreter while this is locked: a callback locks
/// it with the dictionary's own lock held.
static READ: OnceLock<Mutex<Read>> = OnceLock::new();

type Read = HashMap<usize, HashSet<isize, Spread>, Spread>;
type Spread = std::hash::BuildHasherDefault<Spreader>;

/// The keys here are addresses and hashes: one multiplication spreads them,
/// and the lookup is paid by every store into a watched dictionary.
#[derive(Default)]
struct Spreader(u64);

impl std::hash::Hasher for Spreader {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_usize(byte.into());
        }
    }

    fn write_usize(&mut self, value: usize) {
        let mixed = (self.0 ^ value as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = mixed ^ (mixed >> 32);
    }

    fn write_isize(&mut self, value: isize) {
        self.write_usize(value as usize);
    }
}

fn read() -> MutexGuard<'static, Read> {
    READ.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// `PyDict_EVENT_MODIFIED`: a key that was there has another value.
const MODIFIED: c_int = 1;
/// `PyDict_EVENT_DEALLOCATED`
const DEALLOCATED: c_int = 5;

// The callbacks run in the middle of the change, some with an error set or
// while the object is being freed: they raise the number, or find that nothing
// that was read has changed.
extern "C" fn dict_changed(event: c_int, dict: *mut PyObject, key: *mut PyObject, _new: *mut PyObject) -> c_int {
    if event == DEALLOCATED {
        read().remove(&(dict as usize));
    }
    // SAFETY: with this event `key` is a live object. The hash of an exact
    // `str` runs no code of anyone's, allocates nothing and cannot fail.
    if event == MODIFIED && unsafe { ffi::PyUnicode_CheckExact(key) } != 0 {
        let hash = unsafe { ffi::PyObject_Hash(key) } as isize;
        if read().get(&(dict as usize)).is_some_and(|keys| !keys.contains(&hash)) {
            return 0;
        }
    }
    raise();
    0
}

extern "C" fn type_changed(_type: *mut PyObject) -> c_int {
    raise();
    0
}

extern "C" fn function_changed(event: c_int, _function: *mut PyObject, _new: *mut PyObject) -> c_int {
    // 0 is a function made and 1 one freed, which happen all the time and
    // change no other; the rest replace a part of one.
    if event > 1 {
        raise();
    }
    0
}

type ClearOne = unsafe extern "C" fn(c_int) -> c_int;
type WatchOne = unsafe extern "C" fn(c_int, *mut PyObject) -> c_int;

/// The interpreter's watchers, with this crate's callbacks in them.
pub(crate) struct Watchers {
    dict: (c_int, WatchOne),
    class: (c_int, WatchOne),
    /// Each id with the function that frees it, for whoever wants it next.
    held: Vec<(c_int, ClearOne)>,
    assign_version: unsafe extern "C" fn(*mut PyObject) -> c_int,
}

fn give_back(py: Python<'_>, held: &[(c_int, ClearOne)]) {
    for &(id, clear) in held {
        // SAFETY: an id this file was given by the matching `_AddWatcher`.
        if unsafe { clear(id) } < 0 {
            drop(PyErr::take(py));
        }
    }
}

impl Watchers {
    fn give_back(&self, py: Python<'_>) {
        give_back(py, &self.held);
    }

    /// Has raise the number: a key added to or removed from the dictionary,
    /// its end, and with `key` another value under it. Whether that is new:
    /// what was read before this call may have changed unseen.
    pub(crate) fn dict(&self, dict: &Bound<'_, PyDict>, key: Option<&Bound<'_, PyAny>>) -> PyResult<bool> {
        let hash = key.map(|key| key.hash()).transpose()?;
        let new = {
            let mut read = read();
            let (keys, new) = match read.entry(dict.as_ptr() as usize) {
                std::collections::hash_map::Entry::Occupied(e) => (e.into_mut(), false),
                std::collections::hash_map::Entry::Vacant(e) => (e.insert(HashSet::default()), true),
            };
            hash.is_some_and(|hash| keys.insert(hash)) || new
        };
        // SAFETY: `dict` is a live `dict` and the id is ours.
        if unsafe { (self.dict.1)(self.dict.0, dict.as_ptr()) } < 0 {
            return Err(PyErr::fetch(dict.py()));
        }
        Ok(new)
    }

    /// Has the next change of the class or of a base raise the number. False
    /// where it would not: a change is reported only of a class that has a
    /// version tag, which each change takes away and which can run out.
    pub(crate) fn class(&self, class: &Bound<'_, PyAny>) -> PyResult<bool> {
        // SAFETY: `class` is a live type object (the caller's `type(v)` or a
        // checked `PyType`) and the id is ours.
        unsafe {
            if (self.class.1)(self.class.0, class.as_ptr()) < 0 {
                return Err(PyErr::fetch(class.py()));
            }
            Ok((self.assign_version)(class.as_ptr()) == 1)
        }
    }
}

/// The watchers, or `None` where the interpreter has none that can be relied
/// on. `TORCHNATIVE_GUARD_WATCH=0` is the switch for an A/B on one binary.
pub(crate) fn watchers(py: Python<'_>) -> Option<&'static Watchers> {
    static FOUND: OnceLock<Option<Watchers>> = OnceLock::new();
    if let Some(found) = FOUND.get() {
        return found.as_ref();
    }
    let found = if matches!(std::env::var("TORCHNATIVE_GUARD_WATCH").as_deref(), Ok("0")) {
        None
    } else {
        // An error is a missing symbol, no `ctypes`, or all watcher ids taken.
        find(py).ok().and_then(|w| {
            if probe(py, &w).unwrap_or(false) {
                return Some(w);
            }
            w.give_back(py);
            None
        })
    };
    // Two threads may both get here: the second one's are not needed.
    if let Err(Some(second)) = FOUND.set(found) {
        second.give_back(py);
    }
    FOUND.get().and_then(Option::as_ref)
}

fn find(py: Python<'_>) -> PyResult<Watchers> {
    let ctypes = py.import("ctypes")?;
    let (api, cast, void) = (ctypes.getattr("pythonapi")?, ctypes.getattr("cast")?, ctypes.getattr("c_void_p")?);
    let address = |name: &str| -> PyResult<*const ()> {
        let at: usize = cast.call1((api.getattr(name)?, &void))?.getattr("value")?.extract()?;
        Ok(at as *const ())
    };
    // Looked up before the first is added, so that a missing one leaves nothing behind.
    let names = [
        "PyDict_AddWatcher",
        "PyDict_Watch",
        "PyType_AddWatcher",
        "PyType_Watch",
        "PyUnstable_Type_AssignVersionTag",
        "PyFunction_AddWatcher",
        "PyDict_ClearWatcher",
        "PyType_ClearWatcher",
        "PyFunction_ClearWatcher",
    ];
    let mut at = [std::ptr::null(); 9];
    for (at, name) in at.iter_mut().zip(names) {
        *at = address(name)?;
    }
    // SAFETY: the signatures are those of `cpython/dictobject.h`, `object.h`
    // and `funcobject.h`, the same from 3.13 to 3.15; the enum arguments are C
    // ints. The thread is attached.
    unsafe {
        type OnDict = extern "C" fn(c_int, *mut PyObject, *mut PyObject, *mut PyObject) -> c_int;
        type OnClass = extern "C" fn(*mut PyObject) -> c_int;
        type OnFunction = extern "C" fn(c_int, *mut PyObject, *mut PyObject) -> c_int;
        let add_dict: unsafe extern "C" fn(OnDict) -> c_int = std::mem::transmute(at[0]);
        let add_class: unsafe extern "C" fn(OnClass) -> c_int = std::mem::transmute(at[2]);
        let add_function: unsafe extern "C" fn(OnFunction) -> c_int = std::mem::transmute(at[5]);
        let clear = |at: *const ()| std::mem::transmute::<*const (), ClearOne>(at);
        let mut held = Vec::with_capacity(3);
        let mut take = |id: c_int, clear: ClearOne| {
            if id < 0 {
                // None of this kind is free: the ones already taken are of no use.
                let error = PyErr::fetch(py);
                give_back(py, &held);
                return Err(error);
            }
            held.push((id, clear));
            Ok(id)
        };
        // One at a time: `?` before the next is added.
        let dict = take(add_dict(dict_changed), clear(at[6]))?;
        let class = take(add_class(type_changed), clear(at[7]))?;
        take(add_function(function_changed), clear(at[8]))?;
        Ok(Watchers {
            dict: (dict, std::mem::transmute::<*const (), WatchOne>(at[1])),
            class: (class, std::mem::transmute::<*const (), WatchOne>(at[3])),
            held,
            assign_version: std::mem::transmute::<*const (), unsafe extern "C" fn(*mut PyObject) -> c_int>(at[4]),
        })
    }
}

/// Whether the watchers report the changes the plan relies on, tried once on
/// objects made for it.
fn probe(py: Python<'_>, watchers: &Watchers) -> PyResult<bool> {
    let ns = PyDict::new(py);
    py.run(
        c"class C:
    k = 1
    def __init__(self):
        self.a = 1
class D(C):
    pass
def f(x=1):
    return x
def g(x):
    return x
def write(o, v):
    o.a = v
def write_global(v):
    global seen
    seen = v
seen = 0
for i in range(100):
    p = C(); write(p, i)
    p = C(); p.__dict__; write(p, i)
    write_global(i)
o = C()
own = o.__dict__
",
        Some(&ns),
        Some(&ns),
    )?;
    let get = |name: &str| -> PyResult<Bound<'_, PyAny>> {
        ns.get_item(name)?.ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(name.to_owned()))
    };
    watchers.dict(&get("own")?.cast_into::<PyDict>()?, Some(&"a".into_pyobject(py)?.into_any()))?;
    watchers.dict(&ns, Some(&"seen".into_pyobject(py)?.into_any()))?;
    for step in [
        c"write(o, 'new')",
        c"o.b = 2",
        c"del o.b",
        c"o.__dict__['a'] = 3",
        c"o.__dict__.update(a=4)",
        c"setattr(o, 'a', 5)",
        c"write_global('new')",
        c"f.__defaults__ = (2,)",
        c"f.__code__ = g.__code__",
    ] {
        let before = epoch();
        py.run(step, Some(&ns), Some(&PyDict::new(py)))?;
        if epoch() == before {
            return Ok(false);
        }
    }
    // A class, and one below it when the base is changed, twice each.
    for (watched, step) in [("C", c"C.k = 2"), ("C", c"C.k = 3"), ("D", c"C.k = 4"), ("D", c"C.k = 5")] {
        if !watchers.class(&get(watched)?)? {
            return Ok(false);
        }
        let before = epoch();
        py.run(step, Some(&ns), Some(&PyDict::new(py)))?;
        if epoch() == before {
            return Ok(false);
        }
    }
    Ok(true)
}
