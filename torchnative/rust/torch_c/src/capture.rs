//! Graph capture at the single door.
//!
//! DESIGN.md §11.1 named the problem this is the first piece of: an NPU is not
//! an eager device. ANE, NNAPI and QNN do not take one op at a time -- they
//! take a whole graph, compile it ahead of execution, and run it. Porting
//! kernels one at a time never reaches them, however many kernels are ported.
//! What reaches them is handing a *region* of the program over at once.
//!
//! The same paragraph named why this shim is in an unusually good position to
//! do that: **every op goes through `_aten_dispatch`.** Upstream has to trace
//! with `__torch_dispatch__` modes, `torch.export`'s fake-tensor machinery and
//! a dynamo frame evaluator because upstream's dispatcher has many doors.
//! Here there is one, so the recorder is one branch at one line, and no kernel
//! can escape it by being written later.
//!
//! What this module is:
//!
//! | | |
//! |---|---|
//! | record | ops in order, with the shape/dtype/device of every operand and result |
//! | guard | the conditions under which the record may be replayed at all |
//! | replay | run the record with new inputs and get eager's answer |
//!
//! What it is deliberately not, and refuses by name rather than approximating
//! (docs/graph/CAPTURE.md §4): control flow, in-place mutation, dynamic shapes, and
//! randomness. §6 of DESIGN.md is the rule being followed -- a refusal that
//! says its own name is worth more than a silent wrong answer, and a capture
//! layer is a place where silent wrong answers are *cheap to produce*, because
//! the replayed graph looks exactly as plausible as a correct one.
//!
//! **Recording is an observation, and an observation must not change what it
//! observes.** So an unsupported op does not raise where it happens: it
//! poisons the recording with a reason and lets the program run to completion
//! on the eager path it was already on. The refusal arrives at
//! `_capture_end`, which is where the *claim* of a capture is made.

use crate::float_run::{Op, Operand, Step};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyModule, PySet, PyTuple};
use pyo3::IntoPyObjectExt;

use crate::dtype::TorchDType;
use crate::tensor::PyTensorBase;

// ---------------------------------------------------------------------------
// The off switch
// ---------------------------------------------------------------------------

/// Whether *any* thread is recording.
///
/// The whole cost of this module on the ordinary path is one relaxed load of
/// this flag and a branch that is never taken. That is not an aesthetic
/// preference: docs/devices/DEVICE_ABS.md §6 measured a `String` allocation per tensor
/// argument at +78 ns on `add.Tensor`, a door that costs 346 ns in total, so
/// anything added here is measured against a small number. docs/graph/CAPTURE.md §7
/// has the A/B for this flag.
///
/// Global rather than thread-local because reading a `thread_local!` costs a
/// TLS lookup, and the recorder itself is thread-local anyway -- a second
/// thread that takes the branch finds no recorder and falls straight back out.
///
/// A **count** of open regions, not a bool. As a bool it was cleared by
/// whichever thread ended its capture first, and every later op of a thread
/// still mid-capture skipped recording and vanished from its trace (#76).
/// `capture_begin` refuses a second region on the same thread, so each thread
/// contributes at most one, and only a thread that took its recorder decrements.
static CAPTURING: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static RECORDER: RefCell<Option<Recorder>> = const { RefCell::new(None) };
    /// **W8** (docs/training/BACKWARD7.md): the eager tape. Same `Recorder`, no region.
    ///
    /// There is no `_eager_begin`. It exists from the first dispatch that
    /// produces a `grad_fn` and lasts until `_eager_backward` frees it, which
    /// is `docs/training/BACKWARD5.md` §4's "`CAPTURING` on outside a capture region"
    /// with the gating moved to where it costs nothing -- see `EAGER_ON`.
    ///
    /// **#78.** Still one tape per thread, but no longer *reachable* only from
    /// that thread: the slot is shared with `TAPES`, so a backward on another
    /// thread can find the graph a tensor was recorded into (`take_tape_for`).
    /// Upstream's graph lives on the tensors and any thread may walk it.
    static EAGER: Tape = {
        let tape: Tape = Arc::new(Mutex::new(None));
        let name = std::thread::current()
            .name()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("{:?}", std::thread::current().id()));
        lock_ignoring_poison(&TAPES).push((name, tape.clone()));
        tape
    };
    /// Set while this thread holds its own tape. The `RefCell` this replaced
    /// skipped a re-entrant record with `try_borrow_mut`; a `Mutex` would
    /// deadlock instead, so re-entrance is detected here and skipped the same way.
    static EAGER_HELD: Cell<bool> = const { Cell::new(false) };
    /// **#251**: objects `record_into`'s bound pruned under the tape's lock,
    /// waiting for `eager_record` to drop them outside it.
    static PENDING_RELEASE: RefCell<Vec<Py<PyAny>>> = const { RefCell::new(Vec::new()) };
}

/// One thread's eager tape, shared with the process-wide index `TAPES`.
type Tape = Arc<Mutex<Option<Recorder>>>;

/// **#78**: every thread's tape, by thread name, so that a backward on one
/// thread can reach a graph recorded on another. Each thread keeps writing
/// only its own tape, so two threads training independently never see each
/// other's nodes: a backward looks in its own tape first and only then here.
/// An entry outlives its thread on purpose -- the graph of a finished worker is
/// exactly what the cross-thread backward wants -- and is pruned once its
/// thread is gone and its tape is empty.
static TAPES: Mutex<Vec<(String, Tape)>> = Mutex::new(Vec::new());

fn lock_ignoring_poison<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Run `f` on this thread's own tape. `None` when the tape is already held
/// further up this thread's stack (a re-entrant record), which the `RefCell`
/// version answered with a failed `try_borrow_mut`.
///
/// Cost, on the recording path only (the door reaches here only after
/// `mark_from_op` marked an output): one TLS flag and an uncontended lock. The
/// lock is contended only by `take_tape_for` on another thread, which holds it
/// for a lookup and a move and never runs Python under it, so the wait is
/// bounded and cannot be a GIL deadlock.
fn with_own_tape<R>(f: impl FnOnce(&mut Option<Recorder>) -> R) -> Option<R> {
    if EAGER_HELD.with(|held| held.replace(true)) {
        return None;
    }
    struct Release;
    impl Drop for Release {
        fn drop(&mut self) {
            EAGER_HELD.with(|held| held.set(false));
        }
    }
    let _release = Release;
    let tape = EAGER.with(Arc::clone);
    let mut slot = lock_ignoring_poison(&tape);
    Some(f(&mut slot))
}

/// **#78**: find the tape `address` was recorded into and take it (or, for
/// `retain_graph=True`, duplicate it).
///
/// The calling thread's own tape is asked first and wins whenever it can
/// answer -- it holds the address, or it is poisoned, which today's message
/// reports whatever the address -- so a thread differentiating its own graph
/// behaves exactly as before and never touches another thread's tape. Only
/// when its own tape cannot answer are the other threads' tapes searched, with
/// `try_lock`: the owner may be holding its tape while waiting for the GIL this
/// thread holds, and blocking there would deadlock.
///
/// What is taken is the whole of that thread's tape, which is what a backward
/// on the owning thread takes too: the lifetime rule does not change with the
/// thread that calls it.
fn take_tape_for(py: Python<'_>, address: usize, retain_graph: bool) -> PyResult<Option<Recorder>> {
    let take = |slot: &mut Option<Recorder>| {
        if retain_graph {
            slot.as_ref().map(|rec| rec.duplicate_for_retained_backward(py))
        } else {
            // **#358.** The backward frees what its root reaches and nothing
            // else. What it does not reach goes back into the slot here,
            // under the lock the take holds, so no op can be recorded between
            // the two (`Recorder::residual_after_backward_from`).
            let rec = slot.take()?;
            if rec.poisoned.is_none()
                && !matches!(rec.known.get(&address), Some(Ref::Node { .. }))
            {
                // A root that no recorded op produced (a leaf, or a tensor
                // this tape does not hold, which is where a second backward
                // on an already freed graph arrives) reaches nothing, so it
                // frees nothing: upstream raises there and every other graph
                // still answers. The caller gets a second set of references
                // to refuse from, by the same messages as before.
                let refused = rec.duplicate_for_retained_backward(py);
                *slot = Some(rec);
                return Some(refused);
            }
            *slot = rec.residual_after_backward_from(py, address);
            Some(rec)
        }
    };
    let answers = |slot: &Option<Recorder>| {
        slot.as_ref()
            .is_some_and(|rec| rec.poisoned.is_some() || rec.known.contains_key(&address))
    };
    let own = with_own_tape(|slot| answers(slot).then(|| take(slot)).flatten());
    let Some(own) = own else {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "torch._C eager: backward() was called while this thread's eager graph is being \
             recorded (re-entrantly, from inside the recorder)",
        ));
    };
    if own.is_some() {
        return Ok(own);
    }
    let mine = EAGER.with(Arc::clone);
    let mut busy: Vec<String> = Vec::new();
    let mut found = None;
    {
        let mut tapes = lock_ignoring_poison(&TAPES);
        for (name, tape) in tapes.iter() {
            if Arc::ptr_eq(tape, &mine) {
                continue;
            }
            match tape.try_lock() {
                Ok(mut slot) => {
                    if slot.as_ref().is_some_and(|rec| rec.known.contains_key(&address)) {
                        found = Some(take(&mut slot));
                        break;
                    }
                }
                Err(std::sync::TryLockError::Poisoned(e)) => {
                    let mut slot = e.into_inner();
                    if slot.as_ref().is_some_and(|rec| rec.known.contains_key(&address)) {
                        found = Some(take(&mut slot));
                        break;
                    }
                }
                Err(std::sync::TryLockError::WouldBlock) => busy.push(name.clone()),
            }
        }
        // A finished thread's entry is held only here; drop it once empty.
        tapes.retain(|(_, tape)| {
            Arc::strong_count(tape) > 1
                || tape.try_lock().map(|slot| slot.is_some()).unwrap_or(true)
        });
    }
    if let Some(rec) = found {
        return Ok(rec);
    }
    if !busy.is_empty() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
            "torch._C eager: this tensor is not in this thread's eager graph, and the graphs \
             of thread(s) {} could not be searched because they were being recorded at this \
             moment. Cross-thread backward (#78) waits for nothing; call backward() after \
             the recording thread's forward has finished",
            busy.join(", ")
        )));
    }
    // Not found anywhere: the caller reports it as before (`eager_missing`).
    Ok(with_own_tape(|slot| take(slot)).flatten())
}

#[inline(always)]
pub fn is_active() -> bool {
    CAPTURING.load(Ordering::Relaxed) != 0 && recording_here()
}

/// Whether the open region is this thread's. A model answers on one thread while
/// another compiles it (#582): its operations are nobody's to record, and it may
/// replay. The thread-local is read only while some region is open.
#[cold]
fn recording_here() -> bool {
    RECORDER.with(|slot| slot.try_borrow().map_or(true, |slot| slot.is_some()))
}

/// Whether the eager tape records at all.
///
/// On by default, because a `.backward()` that only works after the caller
/// asked for it is not `.backward()`. It costs nothing when nothing
/// differentiates: the door consults it **only after `mark_from_op` has said
/// it marked an output**, which is upstream's exact condition for a node
/// existing at all, and which is already computed. An inference forward pays
/// one `bool` returned in a register.
static EAGER_ON: AtomicBool = AtomicBool::new(true);

#[inline(always)]
pub fn eager_enabled() -> bool {
    EAGER_ON.load(Ordering::Relaxed)
}

/// Off switch, so that the recorder's own cost can be measured against a
/// control in the same binary rather than against a second build, and so that
/// a caller who knows they will never differentiate can decline the retention
/// W9 is about.
#[pyfunction]
#[pyo3(name = "_eager_set_enabled")]
pub fn eager_set_enabled(value: bool) {
    EAGER_ON.store(value, Ordering::Relaxed);
    if !value {
        eager_free();
    }
}

#[pyfunction]
#[pyo3(name = "_eager_enabled")]
pub fn eager_enabled_py() -> bool {
    eager_enabled()
}

/// **W11** (docs/training/BACKWARD8.md): the largest number of nodes the eager tape
/// will hold before it refuses.
///
/// `docs/training/BACKWARD7.md` §10 row 2 recorded that the tape *"cannot grow without
/// bound"* was not established, and it was not, because it could not: the tape
/// is freed by `backward()` and by nothing else, so a program that runs
/// forwards under grad mode and never differentiates retains every
/// intermediate for the life of the interpreter. Upstream is bounded here for
/// free -- its graph hangs off the output tensors and refcounting collects it
/// when the caller drops them -- and this is not, because the tape is a
/// thread-local the outputs do not own.
///
/// **Measured, docs/training/BACKWARD8.md §4**, a hand-written greedy decode loop on
/// real SmolLM2-135M with `use_cache=True`, parameters left exactly as
/// `from_pretrained` hands them over (every one `requires_grad=True`, which is
/// why the tape records at all), sizes read with `_eager_tape_bytes`:
///
/// | | nodes | tape |
/// |---|---:|---:|
/// | prefill, `S=6` | 1 721 | 13.19 MiB |
/// | + 8 decode steps | 15 489 | 33.93 MiB |
///
/// 1 721 nodes and about 2.6 MiB per decode step, growing without limit, and
/// the same loop under `torch.no_grad()` records **0 nodes and 0 bytes**. RSS
/// is not the instrument here for the reason `_eager_tape_bytes` documents;
/// what RSS could be got to say -- about 3.7 MiB a step before the machine
/// corrupted the reading -- agrees in order with the tape's own count.
///
/// Upstream in this same program is *not* flat, and that correction matters
/// more than the number: `DynamicCache` holds every step's key and value, each
/// with a `grad_fn`, so upstream's graph is retained too. The difference is
/// **ownership, not bookkeeping.** Upstream's graph hangs off tensors, so
/// dropping the cache frees it and `no_grad` never builds it; this tape is a
/// thread-local that outlives every output, and `_eager_reset()` was the only
/// thing that could free it. **A silent unbounded leak is the wrong default in
/// a library that exists for on-device inference**, so the choice here is a
/// bound with a named refusal rather than a documented requirement: a program
/// that trips it is told what it did and what to do about it, at a point where
/// the process is still alive to be told.
///
/// The default is `100_000` nodes, chosen against the measurement above rather
/// than picked. The largest single forward this project runs -- a full
/// SmolLM2-135M prefill -- is 1 721 nodes, so the bound is **58x** the biggest
/// graph a `backward()` here has ever had to hold, and no
/// forward-and-backward can reach it by accident. What it does reach is the
/// runaway: about 58 decode steps and 170 MiB, which is where a leak stops
/// being a rounding error on a phone. Reaching it at all means the caller
/// meant `torch.no_grad()`, because a loop that intended to differentiate
/// would have called `backward()` and freed the tape.
///
/// Tripping it is a **refusal, and a release.** A tape over the bound can
/// never answer again, so it drops every value it holds rather than keeping
/// them alive until `_eager_reset()`: the memory the bound exists to protect
/// is given back at the moment the bound is hit, not at the moment the caller
/// notices. That is safe because `eager_backward` tests `poisoned` before it
/// reads `known`, and `record_into` returns at `poisoned` before it reads
/// anything -- so no path can observe the emptied tables.
static EAGER_MAX_NODES: AtomicUsize = AtomicUsize::new(100_000);

pub fn eager_max_nodes() -> usize {
    EAGER_MAX_NODES.load(Ordering::Relaxed)
}

/// Read the bound. Exists so that a test can assert the default rather than
/// restate it, and so that the refusal can be provoked without recording
/// 100 000 nodes to do it.
#[pyfunction]
#[pyo3(name = "_eager_max_nodes")]
pub fn eager_max_nodes_py() -> usize {
    eager_max_nodes()
}

/// Set the bound. `0` means unbounded, which restores exactly the behaviour
/// `docs/training/BACKWARD7.md` §10 row 2 described -- kept so that the bound can be
/// **nullified** and the tests that assert it seen to go red (`AGENTS.md`
/// §17.5), not because unbounded is an option anyone should choose.
#[pyfunction]
#[pyo3(name = "_eager_set_max_nodes")]
pub fn eager_set_max_nodes(value: usize) {
    EAGER_MAX_NODES.store(value, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// The record
// ---------------------------------------------------------------------------

/// Where a value in the trace came from.
///
/// The three cases are FX's three: a `placeholder`, a lifted `get_attr`
/// constant, and the result of an earlier `call_function`. Nothing else can
/// appear as a tensor operand in a straight-line segment, which is what makes
/// the segment straight.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Ref {
    Input(usize),
    Const(usize),
    Node { node: usize, output: usize },
}

/// One argument of one recorded op.
///
/// `Literal` holds the Python object itself rather than a re-encoded copy.
/// Re-encoding would mean writing a second converter for dtypes, devices,
/// memory formats and `None`, which is a second place for the two to disagree;
/// holding the object means replay hands the kernel the identical value it saw.
/// These are scalars, dtype singletons and small integer lists -- immutable in
/// practice, and the ones that are not are exactly the ones a trace must not
/// be a function of.
pub(crate) enum Arg {
    Value(Ref),
    Literal(Py<PyAny>),
    List(Vec<Arg>),
    Tuple(Vec<Arg>),
}

/// Shape, dtype and device -- everything a trace knows about a tensor, and
/// everything a guard is allowed to check.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct TensorMeta {
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: TorchDType,
    pub(crate) device: String,
}

impl TensorMeta {
    fn of(tensor: &Bound<'_, PyTensorBase>) -> Self {
        let borrowed = tensor.borrow();
        Self {
            shape: borrowed.dims().to_vec(),
            dtype: borrowed.tag(),
            device: borrowed.device_label().__str__(),
        }
    }

    /// Whether this is what `of` would answer, for a tensor on the CPU, found
    /// without allocating. False says nothing: compare `of`'s answer.
    fn describes(&self, tensor: &Bound<'_, PyTensorBase>) -> bool {
        let borrowed = tensor.borrow();
        self.dtype == borrowed.tag() && self.device == "cpu" && borrowed.is_on_cpu() && self.shape == borrowed.dims()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("shape", self.shape.clone())?;
        d.set_item("dtype", format!("torch.{}", self.dtype.name()))?;
        d.set_item("device", &self.device)?;
        Ok(d)
    }

    fn to_slot_dict<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("index", index)?;
        d.set_item("shape", self.shape.clone())?;
        d.set_item("dtype", format!("torch.{}", self.dtype.name()))?;
        d.set_item("device", &self.device)?;
        Ok(d)
    }
}

/// One result slot of one recorded op.
///
/// `Other` is a result that is not a tensor. It is recorded -- the op was
/// called and the record has to say so -- but no `Ref` points at it, so it can
/// never become an operand. See `refusal_for`: the only such ops that survive
/// recording are the ones whose answer is a function of *metadata*, and
/// metadata is what the guards pin.
#[derive(Clone)]
pub(crate) enum Slot {
    Tensor(TensorMeta),
    Other,
}

pub(crate) struct Node {
    pub(crate) op: String,
    pub(crate) args: Vec<Arg>,
    pub(crate) kwargs: Vec<(String, Arg)>,
    pub(crate) outputs: Vec<Slot>,
    /// Whether the op returned a sequence. Replay has to index the result the
    /// same way the recorded program did, and "one tensor" and "a list of one
    /// tensor" are different returns.
    pub(crate) sequence: bool,
}

impl Arg {
    /// A second reference to the same argument, for `retain_graph=True`.
    ///
    /// Hand-written rather than derived: `Py<PyAny>` is deliberately not
    /// `Clone` in this pyo3 build (the `py-clone` feature is off, because an
    /// implicit refcount bump without a `Python` token is what that feature
    /// removes). `clone_ref` takes the token, so the duplication is explicit
    /// about being a refcount and not a copy of the value.
    fn duplicate(&self, py: Python<'_>) -> Arg {
        match self {
            Arg::Value(reference) => Arg::Value(*reference),
            Arg::Literal(object) => Arg::Literal(object.clone_ref(py)),
            Arg::List(items) => Arg::List(items.iter().map(|a| a.duplicate(py)).collect()),
            Arg::Tuple(items) => Arg::Tuple(items.iter().map(|a| a.duplicate(py)).collect()),
        }
    }
}

impl Node {
    fn duplicate(&self, py: Python<'_>) -> Node {
        Node {
            op: self.op.clone(),
            args: self.args.iter().map(|a| a.duplicate(py)).collect(),
            kwargs: self
                .kwargs
                .iter()
                .map(|(name, arg)| (name.clone(), arg.duplicate(py)))
                .collect(),
            outputs: self.outputs.clone(),
            sequence: self.sequence,
        }
    }
}

struct Recorder {
    nodes: Vec<Node>,
    inputs: Vec<TensorMeta>,
    consts: Vec<TensorMeta>,
    /// Object address -> where that value came from. Every address in here
    /// belongs to an object `input_objects`, `node_objects` or `const_objects`
    /// holds a strong reference to, so an address can never be reused under us
    /// while the recording is open (docs/graph/CAPTURE.md §6). A region's results
    /// are in `region_objects` instead, and leave `known` when they are let go.
    known: HashMap<usize, Ref>,
    /// A region's results by address, each held once, for as long as somebody
    /// else holds it too (`let_go`).
    region_objects: HashMap<usize, Py<PyAny>>,
    /// The declared inputs, held for the identity reason above. A region has
    /// them; an eager tape has none, because everything it reads from outside
    /// itself is a constant.
    input_objects: Vec<Py<PyAny>>,
    /// **W9** (docs/training/BACKWARD7.md). Every tensor result the recording produced,
    /// indexed the way `Ref::Node` indexes it -- `node_objects[n][o]` is the
    /// object of output `o` of node `n`, with `None` in the slots the record
    /// calls `Slot::Other`.
    ///
    /// This was a flat `keepalive: Vec<Py<PyAny>>` before this round, kept
    /// only so that an address could not be reused mid-recording, and dropped
    /// at `_capture_end`. Reshaped, **it is an `Env`**: `docs/training/BACKWARD5.md` §4
    /// found that the thing `docs/training/BACKWARD2.md` §1.5 asked W8 to invent -- what
    /// keeps the intermediates alive -- already existed and was being thrown
    /// away. A capture region still throws it away (`_capture_end` drops the
    /// whole `Recorder`, and `CaptureTrace.backward()` replays); an eager tape
    /// keeps it until `backward()`, which is the lifetime W9 is about.
    node_objects: Vec<Vec<Option<Py<PyAny>>>>,
    /// **#251.** The storage keys of each node's tensor results, parallel to
    /// `node_objects`, so that `prune_dead` can rebuild `storages` from what
    /// it keeps without reading a tensor again (a read can find it `Busy`).
    node_storages: Vec<Vec<usize>>,
    /// **#358, the write guard once a backward keeps part of the tape.** One
    /// flag per node, parallel to `nodes`: an in-place write landed on a value
    /// this node holds (a result of its own, or a constant it read) after it
    /// was recorded. A backward that reaches a tainted node is refused by
    /// name (`eager_backward`); one that does not reach it answers, and
    /// recording goes on. See `taint_holders_of` for why this is a flag per
    /// node and not `poisoned`.
    node_tainted: Vec<bool>,
    const_objects: Vec<Py<PyAny>>,
    /// The stamp each constant carried when it was **first seen**, in
    /// `const_objects` order. For a region this is re-taken at `_capture_end`;
    /// for an eager tape there is no `_capture_end`, so first sight is the
    /// point the tape differentiates at and this is the snapshot W10a compares.
    const_stamps: Vec<Stamp>,
    /// `UNATTRIBUTED_WRITES` when this recording began (#114, R5).
    unattributed_at: u64,
    /// The storage addresses of every value this recording holds -- constants
    /// and node results alike.
    ///
    /// Exists so that `note_mutation` can ask *"is this write landing on a
    /// value my tape depends on?"* in one lookup, and mark the nodes that
    /// hold it (`taint_holders_of`) rather than answer through them. That
    /// question is why the eager tape does not need W10b: see
    /// `poison_on_write_to_recorded_storage`.
    storages: HashMap<usize, ()>,
    /// Whether this is the always-on eager tape rather than a `_capture_begin`
    /// region. The two differ in what they refuse (`refusal_for` is a *replay*
    /// guard and an eager tape never replays) and in what they do with
    /// `node_objects`.
    eager: bool,
    /// `_capture_begin(inputs, in_place=True)`: in-place ops are recorded, not
    /// refused. See `PyCaptureTrace::in_place`.
    in_place: bool,
    poisoned: Option<String>,
}

impl Recorder {
    fn poison(&mut self, reason: String) {
        if self.poisoned.is_none() {
            self.poisoned = Some(reason);
        }
    }

    /// Takes out a region's results that only this recording still holds: the
    /// program cannot name them again, so their identity is not needed, and a
    /// prompt recorded with all of them took gigabytes. The caller drops
    /// them once `RECORDER` is no longer borrowed: that can run Python.
    fn let_go(&mut self, py: Python<'_>) -> Vec<Py<PyAny>> {
        // SAFETY: `py` proves the thread is attached, and `object` is a strong
        // reference. A count that reads too high only keeps the object.
        let gone: Vec<usize> = self
            .region_objects
            .iter()
            .filter(|(_, object)| unsafe { pyo3::ffi::Py_REFCNT(object.bind(py).as_ptr()) } == 1)
            .map(|(&address, _)| address)
            .collect();
        gone.into_iter()
            .filter_map(|address| {
                self.known.remove(&address);
                self.region_objects.remove(&address)
            })
            .collect()
    }

    /// Drop every value this recording holds, keeping only the reason it can
    /// never answer again.
    ///
    /// **W11.** A poisoned tape is unusable by construction -- `record_into`
    /// returns at `poisoned` before it reads any table, and `eager_backward`
    /// tests `poisoned` before it reads `known` -- so the objects it is still
    /// holding are pure retention. For the bound in `EAGER_MAX_NODES` that
    /// retention *is* the thing being bounded, so the refusal releases rather
    /// than waiting for `_eager_reset()`.
    ///
    /// Only called after `poison`. Calling it on a live recording would
    /// destroy the graph without saying so, which is why it is not public and
    /// why `poisoned` is asserted rather than assumed.
    fn release_values(&mut self) {
        debug_assert!(self.poisoned.is_some(), "released a tape that can still answer");
        self.nodes = Vec::new();
        self.inputs = Vec::new();
        self.consts = Vec::new();
        self.known = HashMap::new();
        self.input_objects = Vec::new();
        self.node_objects = Vec::new();
        self.node_storages = Vec::new();
        self.node_tainted = Vec::new();
        self.const_objects = Vec::new();
        self.const_stamps = Vec::new();
        self.storages = HashMap::new();
    }

    /// **#358.** An in-place write landed on storage `key`, which this tape
    /// holds: mark every node that holds it, and move the stamp of every
    /// constant over it to the storage's current version.
    ///
    /// Until #358 a backward took the whole tape, so after it nothing was
    /// left for a write to land on, and `poison_on_write_to_recorded_storage`
    /// could refuse the whole tape. Now the nodes a backward does not reach
    /// stay (`residual_after_backward_from`), and a program upstream answers
    /// every step of (the WGAN gradient penalty of `test_backward10.py`:
    /// `autograd.grad(D(interp), interp, create_graph=True)`, a loss built
    /// from that gradient, `loss.backward()`, `optimizer.step()`) leaves the
    /// node that made `D(interp)` on the tape, alive and unreached by the
    /// loss, reading the last layer's weight, and the step writes that weight.
    /// Upstream's node keeps a stale saved tensor there and complains only
    /// when a backward unpacks it. Poisoning the tape refused the *next*
    /// step's `autograd.grad` instead, over a graph the write never touched.
    ///
    /// So the refusal is per node, which is upstream's granularity:
    ///
    /// * a node whose own result is over `key` (`node_storages`, so a view
    ///   over the written base counts, BACKWARD5 section 1) is tainted;
    /// * a node that reads a constant over `key` is tainted, because the
    ///   backward reads that constant's value back and it is not the value
    ///   the op saw;
    /// * nothing downstream needs marking: a backward that reaches a consumer
    ///   reaches the producer through its arguments, and the refusal is
    ///   tested over everything the root reaches.
    ///
    /// The stamps move **together with** the taint and never without it: a
    /// later op that reads the same constant records against the value it
    /// actually sees, which is at the new version, so the freshness check
    /// (W10a) must expect that version; and the nodes that saw the old value
    /// are exactly the ones marked here. Moving the stamp alone would hide
    /// the write from W10a; marking alone would refuse every later reader of
    /// the weight by W10a. A write that `note_mutation` does not see (`.data
    /// =`, an unattributed write) moves no stamp and is still W10a's.
    ///
    /// The flag is over the refusal `eager_backward` makes; what makes it
    /// visible before that is `_eager_reason()`, which reports a held tainted
    /// node the way it reports a poison.
    fn taint_holders_of(&mut self, key: usize) {
        let version = version_of(key);
        let mut over_key = vec![false; self.consts.len()];
        let mut any_const = false;
        for (index, stamp) in self.const_stamps.iter_mut().enumerate() {
            if let Stamp::At(at, seen) = stamp {
                if *at == key {
                    over_key[index] = true;
                    any_const = true;
                    *seen = version;
                }
            }
        }
        for (index, node) in self.nodes.iter().enumerate() {
            let mut holds = self.node_storages.get(index).is_some_and(|keys| keys.contains(&key));
            if !holds && any_const {
                let mut visit = |reference: Ref| {
                    if let Ref::Const(c) = reference {
                        if over_key.get(c).copied().unwrap_or(false) {
                            holds = true;
                        }
                    }
                };
                for arg in node.args.iter().chain(node.kwargs.iter().map(|(_, a)| a)) {
                    for_each_ref(arg, &mut visit);
                }
            }
            if holds {
                if let Some(flag) = self.node_tainted.get_mut(index) {
                    *flag = true;
                }
            }
        }
    }

    /// Whether any node still held is tainted (`taint_holders_of`).
    fn holds_a_tainted_node(&self) -> bool {
        self.node_tainted.iter().any(|&tainted| tainted)
    }

    /// Advance the recorded stamp of `running_mean`/`running_var` by one, to
    /// account for the write the op being recorded has already made and that
    /// `note_mutation` is about to count.
    ///
    /// **W11**, and see the call site for why this is not a loosening. Two
    /// details matter here:
    ///
    /// * It looks the arguments up in `known` rather than re-stamping from the
    ///   tensor, so it works on the second and later calls too -- by then
    ///   `arg_of` has returned the existing `Ref::Const` without touching
    ///   `const_stamps`, and re-stamping would have swallowed every past write
    ///   rather than this one.
    /// * It adds one rather than reading the storage's current version, for
    ///   the same reason: reading would forgive whatever else had happened.
    fn forgive_own_write(&mut self, args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) {
        for (index, name) in [(3usize, "running_mean"), (4, "running_var")] {
            let value = match args.get_item(index) {
                Ok(value) => Some(value),
                Err(_) => kwargs.and_then(|kw| kw.get_item(name).ok().flatten()),
            };
            let Some(value) = value else { continue };
            if value.is_none() {
                continue;
            }
            let Some(Ref::Const(slot)) = self.known.get(&(value.as_ptr() as usize)).copied() else {
                continue;
            };
            if let Some(Stamp::At(_, version)) = self.const_stamps.get_mut(slot) {
                *version += 1;
            }
        }
    }

    /// A second `Recorder` over the same values, for `retain_graph=True`.
    ///
    /// **W12** (`docs/training/BACKWARD9.md` §3). `eager_backward` *takes* the tape,
    /// which is upstream's `retain_graph=False` default and the whole of W9's
    /// lifetime rule. `retain_graph=True` is the caller saying they will
    /// differentiate the same forward again, so the tape has to survive its
    /// own backward -- and the backward moves every field into a
    /// `PyCaptureTrace` and an `Env`.
    ///
    /// Duplicating rather than borrowing, for a reason the shorter version
    /// would have got wrong: the backward runs Python, Python runs kernels,
    /// and a kernel that reaches `record_into` would try to borrow the same
    /// `RefCell` this call is holding. Duplicating releases the borrow before
    /// any of that. It is not a copy of the tensors -- every `Py` here is a
    /// reference count -- so what it costs is the node list, which is the
    /// honest price of asking for the graph twice.
    ///
    /// `const_stamps` is duplicated **as it stands**, not re-read: a retained
    /// backward is the same freshness question asked twice, so a write between
    /// the two must still be refused by the second.
    fn duplicate_for_retained_backward(&self, py: Python<'_>) -> Self {
        Self {
            nodes: self.nodes.iter().map(|n| n.duplicate(py)).collect(),
            inputs: self.inputs.clone(),
            consts: self.consts.clone(),
            known: self.known.clone(),
            // An eager tape has none.
            region_objects: HashMap::new(),
            input_objects: self.input_objects.iter().map(|o| o.clone_ref(py)).collect(),
            node_objects: self
                .node_objects
                .iter()
                .map(|slots| {
                    slots
                        .iter()
                        .map(|slot| slot.as_ref().map(|o| o.clone_ref(py)))
                        .collect()
                })
                .collect(),
            node_storages: self.node_storages.clone(),
            node_tainted: self.node_tainted.clone(),
            const_objects: self.const_objects.iter().map(|o| o.clone_ref(py)).collect(),
            const_stamps: self.const_stamps.clone(),
            unattributed_at: self.unattributed_at,
            storages: self.storages.clone(),
            eager: self.eager,
            in_place: self.in_place,
            poisoned: self.poisoned.clone(),
        }
    }

    /// **#358**: what is left of an eager tape after a backward from the
    /// tensor at `address`, or `None` when nothing is left.
    ///
    /// Upstream's graph hangs off its outputs, and a backward without
    /// `retain_graph` releases the saved values of the nodes it walks, which
    /// are the nodes its root reaches. A second graph that shares only a leaf
    /// with the first keeps everything: measured on 2.13.0,
    /// `loss = (w*w).sum(); loss2 = (w*3).sum(); loss.backward();
    /// torch.autograd.grad(loss2, w)` is `[3, 3, 3]`. This tape is one list
    /// per thread, and `eager_backward` took all of it, so `loss2` lost its
    /// recording to `loss`'s backward.
    ///
    /// The answer is a second `Recorder` (reference counts, as for
    /// `retain_graph=True`) holding the nodes the root does **not** reach,
    /// renumbered, with the constants they read. The caller keeps the whole
    /// tape for the backward it is about to run and drops it afterwards, so
    /// the reached nodes' values live exactly as long as before.
    ///
    /// **A kept node may read a reached node** (`a = w*w; loss = a.sum();
    /// other = (a*2).sum()`, then `loss.backward()`). The producer is gone
    /// from what is kept, so the value becomes a constant there: held by
    /// reference and stamped now, which is the stamp it has had since it was
    /// produced, because a write into it would have tainted its producer and
    /// every node reading it is refused through that producer
    /// (`taint_holders_of`; `storages` holds every node result). A later
    /// write into it is a write into a constant of what is kept, and taints
    /// the kept readers. A later backward that walks to
    /// it meets a tensor that requires grad, came from an op, and has no
    /// recording: `eager_backward` refuses that by name with the
    /// `retain_graph` message (#144), which is upstream's answer whenever the
    /// freed producer saved a value. Where upstream's producer saved nothing
    /// (`a = w + 1`), upstream still answers and this refuses: a refusal by
    /// name, never a different gradient.
    ///
    /// `None` also for a tape this cannot split: a capture region, a poisoned
    /// tape, a root that is not a node (the caller refuses those), or a
    /// reference it cannot follow. The whole tape is freed then, as before
    /// this existed.
    fn residual_after_backward_from(&self, py: Python<'_>, address: usize) -> Option<Self> {
        if !self.eager || self.poisoned.is_some() || !self.inputs.is_empty() {
            return None;
        }
        let Some(Ref::Node { node: root, .. }) = self.known.get(&address).copied() else {
            return None;
        };
        let count = self.nodes.len();
        if root >= count {
            return None;
        }
        let mut reached = vec![false; count];
        let mut stack = vec![root];
        while let Some(index) = stack.pop() {
            if std::mem::replace(&mut reached[index], true) {
                continue;
            }
            let node = &self.nodes[index];
            let mut valid = true;
            let mut visit = |reference: Ref| {
                if let Ref::Node { node: earlier, .. } = reference {
                    if earlier < index {
                        stack.push(earlier);
                    } else {
                        valid = false;
                    }
                }
            };
            for arg in node.args.iter().chain(node.kwargs.iter().map(|(_, a)| a)) {
                for_each_ref(arg, &mut visit);
            }
            if !valid {
                return None;
            }
        }
        if reached.iter().all(|&r| r) {
            return None;
        }

        // What the kept nodes read: constants, and results of reached nodes
        // (which become constants of what is kept).
        let mut live_consts = vec![false; self.consts.len()];
        let mut boundary: HashMap<(usize, usize), usize> = HashMap::new();
        let mut added: Vec<(TensorMeta, Py<PyAny>, Stamp)> = Vec::new();
        for (index, node) in self.nodes.iter().enumerate() {
            if reached[index] {
                continue;
            }
            let mut valid = true;
            let mut visit = |reference: Ref| match reference {
                Ref::Const(c) => match live_consts.get_mut(c) {
                    Some(live) => *live = true,
                    None => valid = false,
                },
                Ref::Node { node: earlier, output } => {
                    if earlier >= index {
                        valid = false;
                    } else if reached[earlier] && !boundary.contains_key(&(earlier, output)) {
                        let entry = self
                            .node_objects
                            .get(earlier)
                            .and_then(|slots| slots.get(output))
                            .and_then(|slot| slot.as_ref())
                            .and_then(|object| {
                                let tensor = object.bind(py).cast::<PyTensorBase>().ok()?;
                                Some((TensorMeta::of(tensor), object.clone_ref(py), stamp_of(tensor)))
                            });
                        match entry {
                            Some(entry) => {
                                boundary.insert((earlier, output), added.len());
                                added.push(entry);
                            }
                            None => valid = false,
                        }
                    }
                }
                Ref::Input(_) => {}
            };
            for arg in node.args.iter().chain(node.kwargs.iter().map(|(_, a)| a)) {
                for_each_ref(arg, &mut visit);
            }
            if !valid {
                return None;
            }
        }

        // Every object dropped below is a second reference: `self` holds the
        // first until the backward that took it ends, so nothing is
        // deallocated here, under the tape's lock.
        let mut rest = self.duplicate_for_retained_backward(py);
        let mut const_map = vec![usize::MAX; live_consts.len()];
        let consts = std::mem::take(&mut rest.consts);
        let const_objects = std::mem::take(&mut rest.const_objects);
        let const_stamps = std::mem::take(&mut rest.const_stamps);
        for (index, ((meta, object), stamp)) in
            consts.into_iter().zip(const_objects).zip(const_stamps).enumerate()
        {
            if live_consts[index] {
                const_map[index] = rest.consts.len();
                rest.consts.push(meta);
                rest.const_objects.push(object);
                rest.const_stamps.push(stamp);
            }
        }
        let first_added = rest.consts.len();
        for (meta, object, stamp) in added {
            rest.consts.push(meta);
            rest.const_objects.push(object);
            rest.const_stamps.push(stamp);
        }
        for slot in boundary.values_mut() {
            *slot += first_added;
        }

        let mut node_map = vec![usize::MAX; count];
        let nodes = std::mem::take(&mut rest.nodes);
        let node_objects = std::mem::take(&mut rest.node_objects);
        let node_storages = std::mem::take(&mut rest.node_storages);
        let node_tainted = std::mem::take(&mut rest.node_tainted);
        for (index, (((node, held), keys), tainted)) in nodes
            .into_iter()
            .zip(node_objects)
            .zip(node_storages)
            .zip(node_tainted)
            .enumerate()
        {
            if reached[index] {
                continue;
            }
            node_map[index] = rest.nodes.len();
            rest.nodes.push(Node {
                op: node.op,
                args: node
                    .args
                    .into_iter()
                    .map(|arg| remap_kept_arg(arg, &node_map, &const_map, &boundary))
                    .collect(),
                kwargs: node
                    .kwargs
                    .into_iter()
                    .map(|(name, arg)| (name, remap_kept_arg(arg, &node_map, &const_map, &boundary)))
                    .collect(),
                outputs: node.outputs,
                sequence: node.sequence,
            });
            rest.node_objects.push(held);
            rest.node_storages.push(keys);
            rest.node_tainted.push(tainted);
        }

        rest.known.retain(|_, reference| match *reference {
            Ref::Node { node, output } => match node_map.get(node) {
                Some(&kept) if kept != usize::MAX => {
                    *reference = Ref::Node { node: kept, output };
                    true
                }
                _ => match boundary.get(&(node, output)) {
                    Some(&constant) => {
                        *reference = Ref::Const(constant);
                        true
                    }
                    None => false,
                },
            },
            Ref::Const(c) => match const_map.get(c) {
                Some(&kept) if kept != usize::MAX => {
                    *reference = Ref::Const(kept);
                    true
                }
                _ => false,
            },
            Ref::Input(_) => true,
        });
        rest.storages.clear();
        for stamp in &rest.const_stamps {
            if let Stamp::At(key, _) = stamp {
                rest.storages.insert(*key, ());
            }
        }
        for keys in &rest.node_storages {
            for key in keys {
                rest.storages.insert(*key, ());
            }
        }
        Some(rest)
    }

    /// **#251**: drop the part of an eager tape no live tensor can reach.
    ///
    /// Upstream's graph hangs off its output tensors, so a forward whose
    /// outputs are all gone leaves nothing behind. This tape holds a strong
    /// reference to every result it recorded (`node_objects`), so "gone" is
    /// read from the reference count instead: a result whose only owner is
    /// this tape is one no Python code can name any more. Nothing else in this
    /// tree holds a recorded result on the tape's behalf (`grad_fn` is built
    /// from a string on read, docs/training/BACKWARD4.md), so a count above
    /// one is a real outside owner, and anything that miscounts upward only
    /// keeps a node it could have dropped.
    ///
    /// Live is that set plus everything it reaches backwards through its
    /// arguments; a constant is live when a live node reads it. The rest is
    /// removed and the graph renumbered, `known` and `storages` rebuilt from
    /// what is kept, so a freed object's address cannot be mistaken for a
    /// recorded one and a write into a dead constant's bytes no longer counts
    /// as a write into the graph.
    ///
    /// Returns the objects it let go of, for the caller to drop **after**
    /// releasing the tape's lock: a deallocation can run Python, and Python
    /// can dispatch.
    fn prune_dead(&mut self, py: Python<'_>) -> Vec<Py<PyAny>> {
        if !self.eager || self.poisoned.is_some() || !self.inputs.is_empty() {
            return Vec::new();
        }
        let count = self.nodes.len();
        let mut live: Vec<bool> = self
            .node_objects
            .iter()
            .zip(self.nodes.iter())
            .map(|(held, node)| {
                let own = function_self_saved_refs(py, node, held);
                held.iter().zip(own).any(|(object, own)| {
                    object.as_ref().is_some_and(|object| {
                        // SAFETY: `py` proves the GIL is held, and each
                        // `object` is a strong reference this tape owns, so
                        // the pointer is valid for the read. pyo3 deprecates
                        // `get_refcnt` in favour of this.
                        let count = unsafe { pyo3::ffi::Py_REFCNT(object.bind(py).as_ptr()) };
                        count > 1 + own
                    })
                })
            })
            .collect();
        let mut live_consts = vec![false; self.consts.len()];
        // Arguments name only earlier nodes, so one reverse pass closes the set.
        for index in (0..count).rev() {
            if !live[index] {
                continue;
            }
            let node = &self.nodes[index];
            // Checked, not indexed: an argument may only name an *earlier*
            // node and an existing constant. A violation would be a recorder
            // defect; it poisons by name rather than panicking with the tape
            // half rebuilt behind a lock that ignores poisoning.
            let mut valid = true;
            let mut mark = |reference: Ref| match reference {
                Ref::Node { node, .. } if node < index => live[node] = true,
                Ref::Const(c) if c < live_consts.len() => live_consts[c] = true,
                Ref::Input(_) => {}
                _ => valid = false,
            };
            for arg in node.args.iter().chain(node.kwargs.iter().map(|(_, a)| a)) {
                for_each_ref(arg, &mut mark);
            }
            if !valid {
                self.poison(format!(
                    "torch._C eager: internal: node {index} ({}) names a value that is not                      an earlier node or a recorded constant, so the tape cannot be pruned                      safely (#251). Please report this",
                    node.op
                ));
                return Vec::new();
            }
        }
        if live.iter().all(|&l| l) && live_consts.iter().all(|&l| l) {
            return Vec::new();
        }

        let mut node_map = vec![usize::MAX; count];
        let mut const_map = vec![usize::MAX; self.consts.len()];
        let mut released: Vec<Py<PyAny>> = Vec::new();

        let consts = std::mem::take(&mut self.consts);
        let const_objects = std::mem::take(&mut self.const_objects);
        let const_stamps = std::mem::take(&mut self.const_stamps);
        for (index, ((meta, object), stamp)) in consts
            .into_iter()
            .zip(const_objects)
            .zip(const_stamps)
            .enumerate()
        {
            if live_consts[index] {
                const_map[index] = self.consts.len();
                self.consts.push(meta);
                self.const_objects.push(object);
                self.const_stamps.push(stamp);
            } else {
                released.push(object);
            }
        }

        let nodes = std::mem::take(&mut self.nodes);
        let node_objects = std::mem::take(&mut self.node_objects);
        let node_storages = std::mem::take(&mut self.node_storages);
        let node_tainted = std::mem::take(&mut self.node_tainted);
        for (index, (((node, held), keys), tainted)) in nodes
            .into_iter()
            .zip(node_objects)
            .zip(node_storages)
            .zip(node_tainted)
            .enumerate()
        {
            if !live[index] {
                released.extend(held.into_iter().flatten());
                for arg in node.args.into_iter().chain(node.kwargs.into_iter().map(|(_, a)| a)) {
                    release_literals(arg, &mut released);
                }
                continue;
            }
            node_map[index] = self.nodes.len();
            let remap = |arg: Arg| remap_arg(arg, &node_map, &const_map);
            self.nodes.push(Node {
                op: node.op,
                args: node.args.into_iter().map(remap).collect(),
                kwargs: node
                    .kwargs
                    .into_iter()
                    .map(|(name, arg)| (name, remap_arg(arg, &node_map, &const_map)))
                    .collect(),
                outputs: node.outputs,
                sequence: node.sequence,
            });
            self.node_objects.push(held);
            self.node_storages.push(keys);
            self.node_tainted.push(tainted);
        }

        self.known.retain(|_, reference| match *reference {
            Ref::Node { node, output } => match node_map.get(node) {
                Some(&kept) if kept != usize::MAX => {
                    *reference = Ref::Node { node: kept, output };
                    true
                }
                _ => false,
            },
            Ref::Const(c) => match const_map.get(c) {
                Some(&kept) if kept != usize::MAX => {
                    *reference = Ref::Const(kept);
                    true
                }
                _ => false,
            },
            Ref::Input(_) => true,
        });
        self.storages.clear();
        for stamp in &self.const_stamps {
            if let Stamp::At(key, _) = stamp {
                self.storages.insert(*key, ());
            }
        }
        for keys in &self.node_storages {
            for key in keys {
                self.storages.insert(*key, ());
            }
        }
        released
    }

    fn empty(eager: bool) -> Self {
        Self {
            nodes: Vec::new(),
            inputs: Vec::new(),
            consts: Vec::new(),
            known: HashMap::new(),
            region_objects: HashMap::new(),
            input_objects: Vec::new(),
            node_objects: Vec::new(),
            node_storages: Vec::new(),
            node_tainted: Vec::new(),
            const_objects: Vec::new(),
            const_stamps: Vec::new(),
            unattributed_at: unattributed_writes(),
            storages: HashMap::new(),
            eager,
            in_place: false,
            poisoned: None,
        }
    }
}

/// Every `Ref` an argument names, nested lists and tuples included.
fn for_each_ref(arg: &Arg, f: &mut impl FnMut(Ref)) {
    match arg {
        Arg::Value(reference) => f(*reference),
        Arg::Literal(_) => {}
        Arg::List(items) | Arg::Tuple(items) => {
            for item in items {
                for_each_ref(item, f);
            }
        }
    }
}

/// `arg` with every reference renumbered by `prune_dead`'s maps. A reference
/// to something removed cannot occur: a live node's arguments are live.
fn remap_arg(arg: Arg, nodes: &[usize], consts: &[usize]) -> Arg {
    match arg {
        Arg::Value(Ref::Node { node, output }) => {
            debug_assert!(nodes[node] != usize::MAX, "a live node read a removed one");
            Arg::Value(Ref::Node { node: nodes[node], output })
        }
        Arg::Value(Ref::Const(c)) => {
            debug_assert!(consts[c] != usize::MAX, "a live node read a removed constant");
            Arg::Value(Ref::Const(consts[c]))
        }
        Arg::Value(reference) => Arg::Value(reference),
        Arg::Literal(object) => Arg::Literal(object),
        Arg::List(items) => Arg::List(items.into_iter().map(|a| remap_arg(a, nodes, consts)).collect()),
        Arg::Tuple(items) => Arg::Tuple(items.into_iter().map(|a| remap_arg(a, nodes, consts)).collect()),
    }
}

/// `arg` of a node `residual_after_backward_from` keeps (#358): a kept node
/// and a kept constant are renumbered, and a result of a node the backward
/// freed is the constant `boundary` made of it.
fn remap_kept_arg(
    arg: Arg,
    nodes: &[usize],
    consts: &[usize],
    boundary: &HashMap<(usize, usize), usize>,
) -> Arg {
    match arg {
        Arg::Value(Ref::Node { node, output }) => match nodes[node] {
            usize::MAX => Arg::Value(Ref::Const(boundary[&(node, output)])),
            kept => Arg::Value(Ref::Node { node: kept, output }),
        },
        Arg::Value(Ref::Const(c)) => Arg::Value(Ref::Const(consts[c])),
        Arg::Value(reference) => Arg::Value(reference),
        Arg::Literal(object) => Arg::Literal(object),
        Arg::List(items) => Arg::List(
            items.into_iter().map(|a| remap_kept_arg(a, nodes, consts, boundary)).collect(),
        ),
        Arg::Tuple(items) => Arg::Tuple(
            items.into_iter().map(|a| remap_kept_arg(a, nodes, consts, boundary)).collect(),
        ),
    }
}

/// **#259 part 2.** Per output slot of `node`, how many references to that
/// output the node's own `autograd.Function` ctx holds through `to_save`,
/// when nothing but this tape can reach that ctx.
///
/// `ctx.save_for_backward(output)` makes a cycle the reference count reads as
/// an outside owner: the tape holds the ctx (the node's literal first
/// argument, `eager_record_function`), the ctx holds the output (`to_save`),
/// and the tape holds the output (`node_objects`). So the output's count
/// stayed at 2 after the caller dropped it, `prune_dead` kept the node, and
/// with it everything the node reaches, for good. Upstream's saved output does
/// not own its node, so the graph goes with the output.
///
/// Discounted only when both links are the tape's alone: the ctx's count is
/// the tape's one reference, and the `to_save` tuple's is the ctx's dict plus
/// the one `get_item` hands back here. A ctx or tuple anyone else holds keeps
/// the node, which is today's conservative answer (a leak, never a wrong
/// gradient). Only the node's **own** outputs are discounted: a saved
/// intermediate of another node is already released by the repeated passes
/// in `poison_on_write_to_recorded_storage`, once this node is dropped.
///
/// The tuple's items are read borrowed, so the comparison does not move the
/// counts `prune_dead` reads afterwards.
///
/// On the free-threaded build `Py_REFCNT` is the local plus the shared count
/// and is exact only while no other thread holds a transient reference. The
/// `== 1` and `== 2` checks fail closed (no discount), so a race leaves a
/// leak, never a wrong gradient; the existing `> 1` test lives with the same.
fn function_self_saved_refs(py: Python<'_>, node: &Node, held: &[Option<Py<PyAny>>]) -> Vec<isize> {
    let mut own = vec![0isize; held.len()];
    if node.op != crate::tape::FUNCTION_OP {
        return own;
    }
    let Some(Arg::Literal(ctx)) = node.args.first() else {
        return own;
    };
    let ctx = ctx.bind(py);
    // SAFETY: the GIL is held (`py`) and `ctx` is a strong reference the tape owns.
    if unsafe { pyo3::ffi::Py_REFCNT(ctx.as_ptr()) } != 1 {
        return own;
    }
    let Ok(dict) = ctx.getattr(pyo3::intern!(py, "__dict__")) else {
        return own;
    };
    let Ok(dict) = dict.cast_into::<PyDict>() else {
        return own;
    };
    let Ok(Some(saved)) = dict.get_item(pyo3::intern!(py, "to_save")) else {
        return own;
    };
    let Ok(saved) = saved.cast_into::<PyTuple>() else {
        return own;
    };
    // SAFETY: as above; `saved` is a strong reference held for this read.
    if unsafe { pyo3::ffi::Py_REFCNT(saved.as_ptr()) } != 2 {
        return own;
    }
    for index in 0..saved.len() {
        let Ok(item) = saved.get_borrowed_item(index) else {
            continue;
        };
        let pointer = item.as_ptr();
        for (slot, object) in held.iter().enumerate() {
            if object.as_ref().is_some_and(|object| object.as_ptr() == pointer) {
                own[slot] += 1;
            }
        }
    }
    own
}

/// The Python objects a removed node's arguments held, for dropping later.
fn release_literals(arg: Arg, released: &mut Vec<Py<PyAny>>) {
    match arg {
        Arg::Literal(object) => released.push(object),
        Arg::List(items) | Arg::Tuple(items) => {
            for item in items {
                release_literals(item, released);
            }
        }
        Arg::Value(_) => {}
    }
}

// ---------------------------------------------------------------------------
// What cannot be captured, and the name it is refused under
// ---------------------------------------------------------------------------

/// `aten.<name>_.<overload>` -- torch's own spelling for "this writes into its
/// receiver".
///
/// Refusing all of them is what buys the aliasing exemption. In-place aliasing
/// is out of scope, and rather than model storage sharing, capture removes the
/// only way sharing is observable: with no mutation in the segment, whether
/// two recorded values share bytes cannot change any answer. The trace is
/// single-assignment by construction rather than by assumption.
fn is_mutating(op: &str) -> bool {
    op.rsplit_once('.').is_some_and(|(head, _)| head.ends_with('_'))
}

/// Ops that mutate an argument and whose **name does not say so**.
///
/// `is_mutating` above is torch's own convention, and it is right for every op
/// that follows it -- which is why nothing here needed a list until now.
/// `aten::native_batch_norm` breaks it: its schema declares no alias on any
/// argument (measured on 2.13.0, every `alias_info` is `None`) and it writes
/// `running_mean`/`running_var` in place anyway when `training=True`. Upstream
/// knows -- `_native_batch_norm_legit` exists beside it carrying the
/// `Tensor(a!)` annotations the functionaliser needs, which is the only reason
/// the discrepancy is survivable there.
///
/// It would not have been survivable here. Without this, a training-mode
/// BatchNorm would have been recorded as a pure node and replaying the trace
/// would advance the running statistics a second time: the trace would not be
/// single-assignment, which is the one property this module exists to keep.
///
/// **The judgement is per call, not per name**, and that is why it lives here
/// rather than in a widened `is_mutating`. Measured (docs/architectures/DEMAND1.md §1.3):
/// with `training=False` this op touches nothing -- the running statistics come
/// back byte-identical and `save_mean`/`save_invstd` are empty. Eval is the
/// mode a captured inference graph is in and the mode every BatchNorm CNN
/// backbone runs in here, so refusing the name outright would have made all of
/// them uncapturable to buy nothing. A call with no running statistics at all
/// (`nn.BatchNorm2d(track_running_stats=False)`) has nothing to mutate in
/// either mode and is likewise recordable.
const MUTATES_WITHOUT_UNDERSCORE: &[&str] = &["aten.native_batch_norm.default"];

/// Whether this *particular* call of a `MUTATES_WITHOUT_UNDERSCORE` op writes.
///
/// Reads the same argument positions the kernel does, positionally or by
/// keyword, because `bootstrap.py`'s `batch_norm` composite passes them
/// positionally and a direct `torch.ops.aten` call need not.
fn mutates_this_call(
    op: &str,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> bool {
    if op != "aten.native_batch_norm.default" {
        // The list has one member; a second one arriving without its own arm
        // here should be refused outright rather than waved through.
        return true;
    }
    let arg = |index: usize, name: &str| -> Option<Bound<'_, PyAny>> {
        if let Ok(value) = args.get_item(index) {
            return Some(value);
        }
        kwargs.and_then(|kw| kw.get_item(name).ok().flatten())
    };
    let training = arg(5, "training").is_some_and(|v| v.is_truthy().unwrap_or(true));
    let has_stats = arg(3, "running_mean").is_some_and(|v| !v.is_none());
    training && has_stats
}

// ---------------------------------------------------------------------------
// W10a: constant freshness (docs/training/BACKWARD6.md)
// ---------------------------------------------------------------------------

/// One monotonic `u64` per **storage**, bumped when an op writes into it.
///
/// The defect this closes is `docs/training/BACKWARD5.md` §1.3: `PyCaptureTrace` holds
/// strong references to the caller's live tensors (`const_objects`) and
/// `run()` copies those references into the replay `Env`, so a trace
/// differentiates whatever its constants hold **at `backward()` time** -- which
/// in a training loop is whatever `optimizer.step()` last wrote. There is no
/// in-place op in the record; the mutation happens after `_capture_end`, and
/// before this the tape said nothing about it.
///
/// This is the *snapshot* half of upstream's `c10::VariableVersion` applied to
/// the 333 values a trace holds rather than to every saved variable
/// (`docs/training/BACKWARD5.md` §2). It is deliberately **not** the general version
/// counter: there is no `ADInplaceOrView` key, no alias set, no view metadata
/// and no rebasing.
///
/// **Keyed on the storage address, not on the Python object**, and that is
/// what makes it see a write through a view: in-place ops here go through
/// `tensor::write_into`, which writes into the buffer the wrapper already
/// points at (`docs/kernels/VIEWS.md` §6), so a base and its views share one candle
/// `Storage` and therefore one entry. `replace_with` -- `set_` and
/// `tensor.data = ...` -- rebinds instead, and that shows up as a *different*
/// key, which the stamp comparison catches as well because a stamp is the pair
/// `(key, version)` and not the version alone.
///
/// A `BTreeMap` rather than a `HashMap` only because `BTreeMap::new` is `const`
/// and this needs no lazy initialisation. Entries are created **only** by a
/// mutating op, so an inference forward -- which issues none -- never touches
/// the lock and never allocates. A storage address can be reused after its
/// tensor is dropped, which would leave a stale count attached to an unrelated
/// buffer; that cannot produce a false refusal for a *trace constant*, because
/// a trace holds a strong reference to every constant and its storage
/// therefore cannot be freed while the stamp it is compared against exists.
static STORAGE_VERSIONS: std::sync::Mutex<std::collections::BTreeMap<usize, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The identity of a tensor's bytes, as far as freshness is concerned: which
/// storage, and how many writes had gone into it when this was taken.
///
/// `NoStorage` for a tensor with no storage to stamp -- `Repr::Meta` has no
/// buffer at all and `Repr::Quantized` lives in candle's separate type system.
/// Both compare equal to themselves by being absent, which is the right
/// answer: nothing here can write into either of them in place.
///
/// `Unread` is the case that used to share `None` with them (#114, R5): the
/// tensor could not be borrowed, because a `&mut self` method held it past
/// `KEY_WAIT`. Folded into "no storage" it refused nothing, so a constant
/// stamped while busy was never checked again, and a check that met a busy
/// constant skipped it. It is its own answer now, and every reader refuses it
/// by name.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Stamp {
    At(usize, u64),
    NoStorage,
    Unread,
}

/// What reading a tensor's storage identity found. See `Stamp::Unread`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Key {
    Storage(usize),
    NoStorage,
    Busy,
}

/// How long `storage_key` waits for another `&mut self` borrow of the same
/// tensor to end. Another thread's setter (`requires_grad`, `_backward_hooks`,
/// `replace_with`) ends in microseconds; an outer frame on *this* thread never
/// ends while we wait, so the wait is bounded and the answer is then `Busy`.
const KEY_WAIT: std::time::Duration = std::time::Duration::from_millis(50);

/// In-place writes whose receiver could not be read (`Key::Busy` at the bump
/// site), so no storage's version moved for them. Every recorder and trace
/// snapshots this, and a freshness check refuses if it has moved since: the
/// write might have landed on any constant, and there is no stamp to say
/// which. Expected to stay at zero; it exists so the case refuses rather than
/// passing (#114, R5).
static UNATTRIBUTED_WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn unattributed_writes() -> u64 {
    UNATTRIBUTED_WRITES.load(std::sync::atomic::Ordering::SeqCst)
}

/// The address of the candle `Storage` behind a tensor, or `None` if it has
/// none. Two tensors that share a buffer answer the same value; the
/// `storage_offset` is deliberately *not* added, unlike `TensorBase.data_ptr`,
/// because a view at a non-zero offset must share its base's version.
fn storage_key_read(tensor: &Bound<'_, PyTensorBase>) -> Key {
    let mut deadline = None;
    loop {
        match tensor.try_borrow() {
            Ok(borrowed) => {
                return match borrowed.repr() {
                    crate::tensor::Repr::Dense(inner) => {
                        Key::Storage(inner.storage_identity())
                    }
                    _ => Key::NoStorage,
                }
            }
            Err(_) => {
                let until = *deadline.get_or_insert_with(|| std::time::Instant::now() + KEY_WAIT);
                if std::time::Instant::now() >= until {
                    return Key::Busy;
                }
                std::thread::yield_now();
            }
        }
    }
}

/// The storage address, for the callers that only need it when there is one.
/// `Busy` is `None` here, so each such caller is listed in `storage_key_read`'s
/// users and decides what a busy tensor means for it; this one is for the
/// diagnostic in `eager_tape_bytes`, where it only lowers an upper bound.
fn storage_key(tensor: &Bound<'_, PyTensorBase>) -> Option<usize> {
    match storage_key_read(tensor) {
        Key::Storage(key) => Some(key),
        Key::NoStorage | Key::Busy => None,
    }
}

/// Read a tensor's stamp. Never raises; a tensor that stayed borrowed is
/// `Stamp::Unread`, which every reader refuses.
pub(crate) fn stamp_of(tensor: &Bound<'_, PyTensorBase>) -> Stamp {
    match storage_key_read(tensor) {
        Key::Storage(key) => {
            let version = match STORAGE_VERSIONS.lock() {
                Ok(table) => table.get(&key).copied().unwrap_or(0),
                Err(poisoned) => poisoned.into_inner().get(&key).copied().unwrap_or(0),
            };
            Stamp::At(key, version)
        }
        Key::NoStorage => Stamp::NoStorage,
        Key::Busy => Stamp::Unread,
    }
}

/// `bump` for a receiver: its storage's version, or the unattributed count
/// when the receiver could not be read.
fn bump_receiver(tensor: &Bound<'_, PyTensorBase>) -> Option<usize> {
    match storage_key_read(tensor) {
        Key::Storage(key) => {
            bump(key);
            Some(key)
        }
        Key::NoStorage => None,
        Key::Busy => {
            UNATTRIBUTED_WRITES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            None
        }
    }
}

/// The receiver of an in-place op, found the way `aten.rs`'s `tensor_receiver`
/// finds it -- positional 0, or the keyword `self`, because `bootstrap.py`
/// binds every argument by keyword and a direct `torch.ops.aten` call need not.
///
/// Only the receiver is bumped. Bumping every tensor argument would have been
/// one line shorter and would fire on `w.add_(x)` for `x` as well, which is a
/// check that refuses a trace whose constant was merely *read* -- the exact
/// shape of failure this round is not allowed to introduce.
fn inplace_receiver<'py>(
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> Option<Bound<'py, PyTensorBase>> {
    let value = match args.get_item(0) {
        Ok(value) => value,
        Err(_) => kwargs?.get_item("self").ok().flatten()?,
    };
    value.cast_into::<PyTensorBase>().ok()
}

/// **The bump site**, called from the door for every dispatch.
///
/// It is at the door and not inside `tensor::write_into` for the reason the
/// capture hook is at the door: there is exactly one place where "an op
/// happened" is known, and a kernel cannot forget to call it by being written
/// later. It is beside `mark_from_op` rather than inside it because
/// `mark_from_op` returns early when grad mode is off, and **`optimizer.step()`
/// runs under `no_grad`** -- putting the bump behind that branch would have
/// missed the one call this whole round exists for. `docs/training/BACKWARD5.md` §6
/// sized it as "the door's existing grad-mode branch"; that sizing is wrong by
/// one branch, and `docs/training/BACKWARD6.md` §3 records why.
///
/// The cost on the ordinary path is `is_mutating` -- one `rsplit_once` on a
/// `&str` already in a register and an `ends_with` on one byte -- and a branch
/// that is not taken. No lock is taken and nothing is allocated unless the op
/// writes.
pub fn note_mutation(op: &str, args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) {
    if !is_mutating(op) {
        // The ops that mutate without saying so in their name. The list has
        // one member and the judgement is per call, which is why this reuses
        // `mutates_this_call` rather than the name alone.
        if !MUTATES_WITHOUT_UNDERSCORE.contains(&op) || !mutates_this_call(op, args, kwargs) {
            return;
        }
        // `native_batch_norm` writes its running statistics, which are
        // arguments 3 and 4, and not its receiver.
        for (index, name) in [(3usize, "running_mean"), (4, "running_var")] {
            let value = match args.get_item(index) {
                Ok(value) => Some(value),
                Err(_) => kwargs.and_then(|kw| kw.get_item(name).ok().flatten()),
            };
            if let Some(tensor) = value.and_then(|v| v.cast_into::<PyTensorBase>().ok()) {
                bump_receiver(&tensor);
            }
        }
        return;
    }
    if let Some(receiver) = inplace_receiver(args, kwargs) {
        note_write(&receiver);
    }
}

/// A write to `receiver`'s storage, for the version count and the eager tape.
fn note_write(receiver: &Bound<'_, PyTensorBase>) {
    if let Some(key) = bump_receiver(receiver) {
        poison_on_write_to_recorded_storage(receiver.py(), key);
    }
}

/// **W8's answer to `docs/training/BACKWARD5.md` §1's 100×-wrong gradient, and the
/// reason this round does not need W10b.**
///
/// `docs/training/BACKWARD5.md` §1.1 measured what a naive eager recorder does with
/// `a = x*1; v = a.view(3); a.mul_(10); (v*v).sum()`: the recorder keys values
/// on object identity, the view is a *second object over one storage*, the
/// write goes to the base and the tape differentiates a program the machine
/// never ran -- `[0.6, 1.4, 2.2]` where upstream says `[60.0, 140.0, 220.0]`,
/// **silently**. §6 called the fix "upstream's whole aliasing layer" and
/// deferred it on the grounds that it had no consumer until a recorder
/// existed.
///
/// A recorder now exists, and the fix it needs is not that layer. **A tape
/// that refuses does not have to know what aliases what** -- it has to know
/// that a write landed on bytes it depends on, and `docs/training/BACKWARD6.md` §4
/// already made that one lookup by keying versions on the candle `Storage`
/// rather than on the Python object. A base and its views answer the same key,
/// so the write above is seen without any view metadata, any alias set or any
/// `ADInplaceOrView` key existing.
///
/// What is bought is a **refusal**, not a gradient: upstream *differentiates*
/// A5/A6 and this refuses them, which is strictly less. That is the trade
/// `docs/training/AUTOGRAD.md` §6 chose, and the difference between it and W10b is the
/// difference between "no wrong answer" and "the right answer".
///
/// **The refusal is per node since #358** (`Recorder::taint_holders_of`): the
/// nodes that hold the written storage are marked, and a backward that
/// reaches one of them refuses with `WRITE_INTO_HELD`. Before #358 the whole
/// tape was poisoned here, which was the same refusal while a backward took
/// the whole tape; once a backward leaves the nodes it does not reach, a
/// poison here refused the next graph over a write into the last one.
///
/// Cost: on the ordinary path, nothing -- `note_mutation` has already returned
/// for any op that is not in-place. On an in-place op it is one hash lookup,
/// and only if an eager tape exists at all; the scan over the nodes runs only
/// for a write that lands on a held storage, as `prune_dead` already did.
fn poison_on_write_to_recorded_storage(py: Python<'_>, key: usize) {
    if !eager_enabled() {
        return;
    }
    // **#251.** Before refusing, drop what no live tensor can reach: a write
    // into the weights of a forward whose outputs are all gone constrains no
    // backward, upstream's or this one's. Only a write that still lands on a
    // storage the *live* graph holds poisons, which keeps
    // `docs/training/BACKWARD5.md` section 1's view case refused. Dead objects
    // are dropped after the tape's lock is released (see `prune_dead`).
    // Repeated until a pass releases nothing: what a dead node's own literals
    // held (an autograd.Function's `ctx` and the tensors it saved) is let go
    // only when those objects are dropped, and that is what makes the nodes
    // they pinned dead in turn.
    loop {
        let (released, settled) = with_own_tape(|slot| {
            let Some(rec) = slot.as_mut() else {
                return (Vec::new(), true);
            };
            if !rec.storages.contains_key(&key) {
                return (Vec::new(), true);
            }
            let released = rec.prune_dead(py);
            if rec.nodes.is_empty() && rec.consts.is_empty() && rec.poisoned.is_none() {
                // Nothing live is left: the tape is gone, as upstream's would be.
                *slot = None;
                return (released, true);
            }
            if !rec.storages.contains_key(&key) {
                return (released, true);
            }
            if !released.is_empty() {
                return (released, false);
            }
            rec.taint_holders_of(key);
            (released, true)
        })
        .unwrap_or((Vec::new(), true));
        // Outside the lock: a deallocation may run Python, and Python may dispatch.
        drop(released);
        if settled {
            break;
        }
    }
}

/// **#251**: prune this thread's tape until a pass releases nothing, dropping
/// what each pass lets go outside the lock. Called before a backward takes
/// the tape, so that its freshness check (W10a) is asked only about constants
/// a live tensor still reaches: a write that never reached
/// `poison_on_write_to_recorded_storage` (`.data =`, an unattributed write)
/// into a dead recording's weights must not refuse an unrelated backward.
fn prune_own_tape(py: Python<'_>) {
    loop {
        let released = with_own_tape(|slot| {
            let Some(rec) = slot.as_mut() else {
                return Vec::new();
            };
            let released = rec.prune_dead(py);
            if rec.nodes.is_empty() && rec.consts.is_empty() && rec.poisoned.is_none() {
                *slot = None;
            }
            released
        })
        .unwrap_or_default();
        if released.is_empty() {
            break;
        }
        drop(released);
    }
}

fn bump(key: usize) {
    if let Ok(mut table) = STORAGE_VERSIONS.lock() {
        *table.entry(key).or_insert(0) += 1;
    }
}

/// How many writes have gone into storage `key` so far.
fn version_of(key: usize) -> u64 {
    match STORAGE_VERSIONS.lock() {
        Ok(table) => table.get(&key).copied().unwrap_or(0),
        Err(poisoned) => poisoned.into_inner().get(&key).copied().unwrap_or(0),
    }
}

/// The reason a backward through a node an in-place write landed on refuses
/// (`Recorder::taint_holders_of`), and what `_eager_reason()` reports while
/// such a node is held. One text, so a reader of either finds the other.
const WRITE_INTO_HELD: &str =
    "an in-place operation wrote into a tensor the eager graph holds. The graph \
     records the *mathematics* of each op and reads the values back at backward() \
     time, so a write that landed after the op ran -- including one made through a \
     view of the same storage -- would make it differentiate a program that never \
     ran. Upstream refuses the same shape with its version counter; this refuses it \
     by storage. Compute the value again after the write, or do the write under \
     torch.no_grad() on a tensor no graph depends on (docs/training/BACKWARD7.md)";

/// Ops that consume the generator. Recorded traces are checked by replaying
/// them and comparing against eager, and an op that legitimately differs on
/// every call makes that check unable to fail -- which is worse than not
/// having it. There is also no story yet for handing a seed to a delegate.
const RANDOM: &[&str] = &[
    "aten.multinomial.default",
    "aten.randint.default",
    "aten.randint.low",
    "aten.randperm.default",
];

/// Ops that leave the tensor world entirely, taking a value the guards say
/// nothing about with them.
///
/// This is the runtime half of the rule DESIGN.md §6's static scan states:
/// branching on a tensor value is untraceable. `t.item()`, `bool(t)`,
/// `float(t)` and `int(t)` are all spelled `aten._local_scalar_dense.default`
/// in `bootstrap.py`, so one name covers all four -- and a Python `if` taken
/// on the result is a decision that is *not in the record*. The recorded
/// straight line would be one arm of a branch, replayed unconditionally.
const HOST_READS: &[&str] = &["aten._local_scalar_dense.default"];

/// Ops whose non-tensor result is a function of metadata alone.
///
/// The line this module draws is metadata versus data. `is_floating_point`
/// reads the dtype, and the dtype is pinned by a guard, so its answer is the
/// same for every input the trace admits and burning it in is sound.
/// `_local_scalar_dense` reads the bytes, which no guard constrains. Keeping
/// the allowlist explicit is what stops it from growing by accident.
const METADATA_ONLY: &[&str] = &["aten.is_floating_point.default"];

/// Ops whose output *shape* is a function of tensor **values** rather than of
/// its inputs' shapes and dtypes.
///
/// A recorded node's shape has to be implied by the guards, or a replay on a
/// different input silently produces a differently shaped answer through a
/// graph built for the first one. `nonzero` and `where.default` count their
/// true elements; `repeat_interleave.Tensor` sums its `repeats` (docs/kernels/REPEAT.md
/// §3) -- the same property, arrived at from the other side, and it joined this
/// list in the same change that gave it a kernel rather than after somebody
/// noticed a wrong replay.
const DATA_DEPENDENT_SHAPE: &[&str] = &[
    "aten.nonzero.default",
    "aten.repeat_interleave.Tensor",
    "aten.where.default",
];

fn refusal_for(op: &str, in_place: bool) -> Option<String> {
    if DATA_DEPENDENT_SHAPE.contains(&op) {
        return Some(format!(
            "{op} produces an output shape that depends on tensor values; a trace whose node output shape is not a function of its inputs cannot be recorded, because a replay with different inputs might produce a different shape."
        ));
    }

    if HOST_READS.contains(&op) {
        return Some(format!(
            "{op} reads a tensor value onto the host; a Python branch taken on \
             that value is not in the record, so the trace would be one arm of \
             a branch replayed unconditionally"
        ));
    }
    if is_mutating(op) && !in_place {
        return Some(format!(
            "{op} writes in place; capture refuses mutation so that aliasing \
             cannot be observed, which is what keeps a trace single-assignment"
        ));
    }
    if RANDOM.contains(&op) {
        return Some(format!(
            "{op} draws random numbers; a replay that legitimately differs from \
             eager would make the eager comparison unable to fail, and there is \
             no way yet to hand a delegate a seed"
        ));
    }
    None
}

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------

/// The recorder's view of one dispatch. Called from `aten_dispatch` **after**
/// `promote`, so the identity registered is the object Python will actually
/// hold and pass to the next op.
///
/// Errors are not returned: a failure to record is a failure of the capture,
/// not of the program. Everything that goes wrong lands in `poisoned` and
/// surfaces at `_capture_end`.
pub fn record(
    py: Python<'_>,
    op: &str,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
    out: &Py<PyAny>,
) {
    let released = RECORDER.with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else {
            return Vec::new();
        };
        let Some(rec) = slot.as_mut() else {
            return Vec::new();
        };
        record_into(py, rec, op, args, kwargs, out);
        rec.let_go(py)
    });
    drop(released);
}

/// **W8**: the eager tape's half of the door.
///
/// Called only when `tensor::mark_from_op` has just given an output a
/// `grad_fn`, which is why this function does not repeat any of that test.
/// The consequences of that gating are the whole design and are worth stating:
///
/// * An op recorded here is exactly an op upstream would have built a node
///   for -- grad mode on, a differentiable op, an operand that requires a
///   gradient, a floating result, and a result that is a *new* tensor.
/// * Therefore **no in-place op is ever recorded**, because an in-place op
///   returns its receiver and fails that last clause. That is not a silent
///   omission: `poison_on_write_to_recorded_storage` refuses the tape by name
///   when a write lands on a value it holds.
/// * A region wins. While `_capture_begin` is open the ops belong to that
///   trace and this does not run, so nesting never has to be decided.
pub fn eager_record(
    py: Python<'_>,
    op: &str,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
    out: &Py<PyAny>,
) {
    if is_active() {
        return;
    }
    with_own_tape(|slot| {
        let rec = slot.get_or_insert_with(|| Recorder::empty(true));
        record_into(py, rec, op, args, kwargs, out);
    });
    // What the bound's prune let go, dropped now that the lock is released.
    let released = PENDING_RELEASE.with(|pending| std::mem::take(&mut *pending.borrow_mut()));
    drop(released);
}

fn record_into(
    py: Python<'_>,
    rec: &mut Recorder,
    op: &str,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
    out: &Py<PyAny>,
) {
    {
        if rec.poisoned.is_some() {
            return;
        }
        // **W11** (docs/training/BACKWARD8.md §4): the bound. Tested before the node is
        // built rather than after, so the tape never exceeds the number it
        // reports, and only for the eager tape -- a capture region is bounded
        // by its own `_capture_end` and by the caller who wrote it.
        //
        // One relaxed load and a comparison, on a path that has already
        // decided to allocate a `Node`. `0` disables it, which is what
        // nullifying the bound means.
        let limit = eager_max_nodes();
        if rec.eager && limit != 0 && rec.nodes.len() >= limit {
            // **#251**: the bound is on what a live tensor can still reach.
            // Dead nodes go first; what they held is dropped by `eager_record`
            // once the tape's lock is released.
            let released = rec.prune_dead(py);
            PENDING_RELEASE.with(|pending| pending.borrow_mut().extend(released));
        }
        if rec.eager && limit != 0 && rec.nodes.len() >= limit {
            rec.poison(format!(
                "the eager graph grew past {limit} nodes without ever being differentiated. \
                 The tape is freed by backward() and by nothing else, so a loop that runs \
                 forwards under grad mode and never calls it retains every intermediate -- \
                 measured at 1721 nodes and ~2.6 MiB per decode step of SmolLM2-135M, with \
                 no limit, where upstream's graph hangs off the output tensors and this \
                 one does not. The values held so far have been released. Run the loop \
                 under torch.no_grad(), which records nothing at all, or call \
                 torch._C._eager_reset() each iteration, or raise the bound with \
                 torch._C._eager_set_max_nodes(n) (docs/training/BACKWARD8.md §4)"
            ));
            rec.release_values();
            return;
        }
        // `refusal_for` and the `native_batch_norm` test below are **replay**
        // guards, and an eager tape never replays: it differentiates the
        // values the program actually computed, in `node_objects`. So the
        // three things they refuse mean different things on the two paths.
        // Randomness is the clearest: docs/graph/CAPTURE.md §9-1 records a gradient
        // taken at a *different dropout draw* than the one reported, which is
        // a replay defect, and an eager tape cannot have it because it holds
        // the draw. Mutation is not exempted -- it is refused somewhere else,
        // and more precisely, by `poison_on_write_to_recorded_storage`.
        if !rec.eager {
            if let Some(reason) = refusal_for(op, rec.in_place) {
            rec.poison(reason);
            return;
            }
        }
        // The arg-aware half of the same question, for the one op whose name
        // does not carry torch's mutation convention. See
        // `MUTATES_WITHOUT_UNDERSCORE`.
        if !rec.eager && MUTATES_WITHOUT_UNDERSCORE.contains(&op) && mutates_this_call(op, args, kwargs) {
            rec.poison(format!(
                "{op} writes running_mean/running_var in place on this call \
                 (training=True with running statistics supplied), even though its \
                 schema declares no alias on any argument; capture refuses mutation so \
                 that aliasing cannot be observed, which is what keeps a trace \
                 single-assignment. The same op in eval mode touches nothing and IS \
                 capturable"
            ));
            return;
        }

        let mut positional = Vec::with_capacity(args.len());
        for value in args.iter() {
            match rec.arg_of(&value) {
                Ok(arg) => positional.push(arg),
                Err(reason) => return rec.poison(format!("{op}: {reason}")),
            }
        }
        let mut named = Vec::new();
        if let Some(kwargs) = kwargs {
            for (key, value) in kwargs.iter() {
                let Ok(name) = key.extract::<String>() else {
                    return rec.poison(format!("{op}: keyword argument name is not a string"));
                };
                match rec.arg_of(&value) {
                    Ok(arg) => named.push((name, arg)),
                    Err(reason) => return rec.poison(format!("{op}: {reason}")),
                }
            }
        }

        // **W11** (docs/training/BACKWARD8.md §2): forgive this op its *own* write.
        //
        // Measured on a real `nn.Sequential(Conv2d, BatchNorm2d, ReLU)` in
        // `train()` mode: before this, the tape refused its own forward. The
        // mechanism is an ordering, not a policy. `aten.rs` calls
        // `eager_record` -- which stamps a constant the first time it sees it
        // -- and then calls `note_mutation`, which bumps
        // `running_mean`/`running_var` for the write the kernel had *already*
        // made before either ran. So the stamp is taken at version N over a
        // buffer that is at version N, and one line later the same, single,
        // already-completed write moves it to N+1. `backward()` then finds a
        // constant one version stale and refuses, on a program upstream
        // answers, with nothing in between having written anything.
        //
        // Anticipating the bump here is exactly as narrow as the defect: it
        // moves the stamp by one, for the two arguments `note_mutation` is
        // about to bump, only when `mutates_this_call` says this call writes
        // them. A *second* write -- a real `optimizer.step()`, a
        // `running_mean.zero_()`, a second BatchNorm call reading the same
        // buffer -- lands at N+2 against an expected N+1 and is still refused
        // by name. The guard is not loosened; it stops counting the op's own
        // write twice.
        //
        // Safe because the value is not read back. The training-mode
        // derivative of `native_batch_norm` is a function of the input, the
        // weight and `save_mean`/`save_invstd`, which the op *returns*; the
        // running statistics are an output of the forward and an input to
        // nothing. Eval mode does read them and writes nothing, so
        // `mutates_this_call` is `false` there and this does not run.
        if rec.eager
            && MUTATES_WITHOUT_UNDERSCORE.contains(&op)
            && mutates_this_call(op, args, kwargs)
        {
            rec.forgive_own_write(args, kwargs);
        }

        let node_index = rec.nodes.len();
        let bound = out.bind(py);
        let (slots, sequence) = match sequence_items(bound) {
            Some(items) => (items, true),
            None => (vec![bound.clone()], false),
        };

        let mut outputs = Vec::with_capacity(slots.len());
        let mut held: Vec<Option<Py<PyAny>>> = Vec::with_capacity(slots.len());
        let mut keys: Vec<usize> = Vec::new();
        for (position, item) in slots.iter().enumerate() {
            match item.cast::<PyTensorBase>() {
                Ok(tensor) => {
                    outputs.push(Slot::Tensor(TensorMeta::of(tensor)));
                    let address = item.as_ptr() as usize;
                    rec.known
                        .insert(address, Ref::Node { node: node_index, output: position });
                    match storage_key_read(tensor) {
                        Key::Storage(key) => {
                            rec.storages.insert(key, ());
                            keys.push(key);
                        }
                        Key::NoStorage => {}
                        Key::Busy => {
                            return rec.poison(format!(
                                "{op} returned a tensor that was being modified by a `&mut` \
                                 method on another frame or thread, so its storage could not \
                                 be read; a later in-place write to it would go unnoticed \
                                 (#114)"
                            ));
                        }
                    }
                    if rec.eager {
                        held.push(Some(item.clone().unbind()));
                    } else {
                        // Once, also when an in-place op returns it again.
                        rec.region_objects.entry(address).or_insert_with(|| item.clone().unbind());
                    }
                }
                Err(_) => {
                    if !rec.eager && !METADATA_ONLY.contains(&op) {
                        return rec.poison(format!(
                            "{op} returned a value that is not a tensor, and it is not on \
                             the metadata-only allowlist; capture cannot tell whether that \
                             value depends on tensor *data*, which no guard constrains"
                        ));
                    }
                    outputs.push(Slot::Other);
                    held.push(None);
                }
            }
        }
        rec.node_objects.push(held);
        rec.node_storages.push(keys);
        rec.node_tainted.push(false);

        rec.nodes.push(Node {
            op: op.to_string(),
            args: positional,
            kwargs: named,
            outputs,
            sequence,
        });
    }
}

fn sequence_items<'py>(value: &Bound<'py, PyAny>) -> Option<Vec<Bound<'py, PyAny>>> {
    if let Ok(list) = value.cast::<PyList>() {
        return Some(list.iter().collect());
    }
    if let Ok(tuple) = value.cast::<PyTuple>() {
        return Some(tuple.iter().collect());
    }
    None
}

impl Recorder {
    /// One dispatched argument, turned into something the record can hold.
    ///
    /// A tensor that has not been seen before is a **constant**: a weight, a
    /// buffer, a mask built before the region began. It is held by reference
    /// and burned into the graph, which is the same split
    /// `ExportedProgram.graph_signature` makes between user inputs and lifted
    /// parameters.
    fn arg_of(&mut self, value: &Bound<'_, PyAny>) -> Result<Arg, String> {
        if let Ok(tensor) = value.cast::<PyTensorBase>() {
            let address = value.as_ptr() as usize;
            if let Some(known) = self.known.get(&address) {
                return Ok(Arg::Value(*known));
            }
            let index = self.consts.len();
            self.consts.push(TensorMeta::of(tensor));
            self.const_objects.push(value.clone().unbind());
            // W10a, at first sight rather than at `_capture_end`. A region
            // re-takes these when it ends (`capture_end`), because that is the
            // line where "it was captured" is asserted; an eager tape has no
            // such line, so the point it differentiates at is the point it
            // first read the value, and that is what has to be stamped.
            let stamp = stamp_of(tensor);
            self.const_stamps.push(stamp);
            match stamp {
                Stamp::At(key, _) => {
                    self.storages.insert(key, ());
                }
                Stamp::NoStorage => {}
                // The trace's freshness check refuses an `Unread` stamp by
                // name, so the recording can go on; only `storages` misses it,
                // and that is the same constant the check will refuse.
                Stamp::Unread => {}
            }
            self.known.insert(address, Ref::Const(index));
            return Ok(Arg::Value(Ref::Const(index)));
        }
        if let Ok(list) = value.cast::<PyList>() {
            let mut items = Vec::with_capacity(list.len());
            for item in list.iter() {
                items.push(self.arg_of(&item)?);
            }
            return Ok(Arg::List(items));
        }
        if let Ok(tuple) = value.cast::<PyTuple>() {
            let mut items = Vec::with_capacity(tuple.len());
            for item in tuple.iter() {
                items.push(self.arg_of(&item)?);
            }
            return Ok(Arg::Tuple(items));
        }
        // A container capture cannot walk is a container that may be hiding a
        // tensor. No aten schema takes one today, so refusing costs nothing and
        // keeps the "every tensor operand is a `Ref`" invariant true rather
        // than probably true.
        if value.cast::<PyDict>().is_ok() || value.cast::<PySet>().is_ok() {
            return Err(format!(
                "argument is a {}, which capture does not walk; a tensor inside it \
                 would be missed from the graph",
                value
                    .get_type()
                    .name()
                    .map(|n| n.to_string())
                    .unwrap_or_default()
            ));
        }
        Ok(Arg::Literal(value.clone().unbind()))
    }
}

// ---------------------------------------------------------------------------
// The value reference, as Python sees it
// ---------------------------------------------------------------------------

/// A reference to a value in a trace: `%in0`, `%c1`, `%3`, `%3#1`.
///
/// Spelled as a type rather than a tuple so that a reference can never be
/// mistaken for a literal argument -- a graph in which `("node", 0)` might be
/// either a reference or a genuine tuple argument is one no reader can lower.
// `from_py_object` is opted into explicitly rather than inherited from `Clone`:
// pyo3 0.29 deprecates the implicit version, and the same opt-in is what
// `PyTensorBase` carries.
#[pyclass(name = "CaptureValue", module = "torch._C", frozen, eq, hash, from_py_object)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PyCaptureValue {
    kind: String,
    index: usize,
    output: usize,
}

#[pymethods]
impl PyCaptureValue {
    #[getter]
    fn kind(&self) -> &str {
        &self.kind
    }

    #[getter]
    fn index(&self) -> usize {
        self.index
    }

    #[getter]
    fn output(&self) -> usize {
        self.output
    }

    fn __repr__(&self) -> String {
        match self.kind.as_str() {
            "input" => format!("%in{}", self.index),
            "const" => format!("%c{}", self.index),
            _ if self.output == 0 => format!("%{}", self.index),
            _ => format!("%{}#{}", self.index, self.output),
        }
    }
}

impl PyCaptureValue {
    fn of(reference: Ref) -> Self {
        match reference {
            Ref::Input(index) => Self { kind: "input".into(), index, output: 0 },
            Ref::Const(index) => Self { kind: "const".into(), index, output: 0 },
            Ref::Node { node, output } => Self { kind: "node".into(), index: node, output },
        }
    }
}

/// Build one by hand. Exists so tests can state the graph they expect instead
/// of reading it back out of the object under test.
#[pyfunction]
#[pyo3(name = "_capture_value", signature = (kind, index, output = 0))]
pub fn capture_value(kind: &str, index: usize, output: usize) -> PyResult<PyCaptureValue> {
    if !matches!(kind, "input" | "const" | "node") {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "capture value kind must be 'input', 'const' or 'node', got {kind:?}"
        )));
    }
    Ok(PyCaptureValue { kind: kind.to_string(), index, output })
}

// ---------------------------------------------------------------------------
// The trace
// ---------------------------------------------------------------------------

/// A recorded straight-line segment, and the conditions it is valid under.
#[pyclass(name = "CaptureTrace", module = "torch._C", frozen)]
pub struct PyCaptureTrace {
    pub(crate) nodes: Vec<Node>,
    pub(crate) inputs: Vec<TensorMeta>,
    pub(crate) consts: Vec<TensorMeta>,
    pub(crate) const_objects: Vec<Py<PyAny>>,
    /// The stamp each constant carried at `_capture_end`, in `const_objects`
    /// order. Compared in `run()`; see `STORAGE_VERSIONS`.
    pub(crate) const_stamps: Vec<Stamp>,
    /// `UNATTRIBUTED_WRITES` when `const_stamps` was taken (#114, R5).
    pub(crate) unattributed_at: u64,
    pub(crate) outputs: Vec<Ref>,
    /// A trace recorded with `_capture_begin(inputs, in_place=True)` (issue
    /// #505): it holds in-place ops (`index_copy_`, `add_`, ...) as ordinary
    /// nodes, and it is **an ordered script, not a single-assignment graph**.
    ///
    /// What makes that sound is what `run` already does: it issues the nodes
    /// one after another in the recorded order, through the same door, on the
    /// very objects the references name. An in-place node therefore writes
    /// where the program wrote (into the caller's input, a constant, or an
    /// earlier node's result), and a view taken before the write and read
    /// after it shares the storage it shared when recorded. Nothing here
    /// reorders, prunes or duplicates nodes.
    ///
    /// What it gives up, by name: `backward` (a derivative needs the value a
    /// node had when it was read, and a later write has replaced it) and the
    /// constant-freshness check (a forward replay reads its constants live,
    /// which is what eager does; the check exists for `backward`).
    pub(crate) in_place: bool,
    /// `release_after()[i]`: the nodes whose results no node after `i` reads
    /// and the trace does not return. Filled on the first replay.
    pub(crate) release_after: std::sync::OnceLock<Vec<Vec<usize>>>,
    /// How a replay issues each node: plainly, as a view without the
    /// dispatcher, or as part of a fused kernel (issue #536). Built on the
    /// first replay; see `Plan`.
    pub(crate) plan: std::sync::OnceLock<Plan>,
}

impl Arg {
    /// Every node index this argument refers to, into `seen`.
    fn node_refs(&self, seen: &mut Vec<usize>) {
        match self {
            Arg::Value(Ref::Node { node, .. }) => seen.push(*node),
            Arg::Value(_) | Arg::Literal(_) => {}
            Arg::List(items) | Arg::Tuple(items) => items.iter().for_each(|a| a.node_refs(seen)),
        }
    }

    pub(crate) fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(match self {
            Arg::Value(reference) => PyCaptureValue::of(*reference).into_bound_py_any(py)?,
            Arg::Literal(object) => object.bind(py).clone(),
            Arg::List(items) => {
                let built: PyResult<Vec<_>> = items.iter().map(|a| a.to_python(py)).collect();
                PyList::new(py, built?)?.into_any()
            }
            Arg::Tuple(items) => {
                let built: PyResult<Vec<_>> = items.iter().map(|a| a.to_python(py)).collect();
                PyTuple::new(py, built?)?.into_any()
            }
        })
    }

    /// The same argument with every `Ref` replaced by the live value replay has
    /// computed for it.
    pub(crate) fn materialise<'py>(&self, py: Python<'py>, env: &Env) -> PyResult<Bound<'py, PyAny>> {
        Ok(match self {
            Arg::Value(reference) => env.get(py, *reference)?,
            Arg::Literal(object) => object.bind(py).clone(),
            Arg::List(items) => {
                let built: PyResult<Vec<_>> = items.iter().map(|a| a.materialise(py, env)).collect();
                PyList::new(py, built?)?.into_any()
            }
            Arg::Tuple(items) => {
                let built: PyResult<Vec<_>> = items.iter().map(|a| a.materialise(py, env)).collect();
                PyTuple::new(py, built?)?.into_any()
            }
        })
    }
}

// ---------------------------------------------------------------------------
// The replay plan (issue #536)
// ---------------------------------------------------------------------------

/// How a replay issues one recorded node.
pub(crate) enum Kind {
    /// Through `aten_dispatch`, as recorded.
    Plain,
    /// A `t`, `view`, `reshape` or `_unsafe_view` that nothing writes through:
    /// the kernel without the dispatcher (`aten::view_only_fast`).
    ViewOnly,
    /// Folded into the fused kernel that runs at node `.0`; nothing runs here
    /// and nothing reads this node's result but the nodes folded with it.
    Inner(usize),
    /// The last node of a fused kernel, which runs in its place.
    RmsNorm(RmsNorm),
    /// The `mul` of `silu(gate) * up`, which runs the pair as one kernel.
    SiluMul(SiluMul),
    /// The `add` of `x * cos + rotate_half(x) * sin`, which runs the rotary
    /// embedding as one kernel.
    Rope(Rope),
    /// The last of a run of views read only by the next one: the run is made
    /// at once, and only its last tensor is handed to Python.
    ViewChain(ViewChain),
    /// The value write of a static cache's append, which runs the four nodes
    /// of it as one kernel.
    KvAppend(KvAppend),
    /// A residual `add` of two `float32` host tensors: the sum is taken
    /// straight from the operands, without an argument tuple or the dispatcher.
    ResidualAdd(Ref, Ref),
    /// A scaled dot-product attention whose key and value were each the
    /// grouped-query repeat of a cache (`c[:, :, None].expand(..).reshape(..)`):
    /// run with the caches themselves, which the kernel indexes by group.
    GqaSdpa(GqaSdpa),
    /// `where(keep, 0.0, -inf)` read only as attention's mask: made up to the
    /// last column any row keeps (`sdpa_decode::mask_from_bool`), from `.0`;
    /// on `mps`, for one row, `.0` itself, which the kernel reads as it is.
    MaskFromBool(Ref),
    /// The same pure call as node `.0` (`CSE_OPS`, same operands, no write
    /// reaching either): its results are node `.0`'s, and nothing runs.
    Same(usize),
    /// A `cat` of one tensor and empty ones (the `DynamicCache` prefill:
    /// `cat([empty, k])`), where no write reaches the result or the tensor:
    /// its value is the tensor's, which is handed on without the copy.
    Alias(Ref),
    /// The last node of a whole decoder layer (`decoder_layer`), which runs in
    /// the place of all the layer's nodes.
    Layer(Box<Layer>),
    /// The last node of a run of `float32` steps (`float_run`), which runs in the
    /// place of all of them.
    Run(Box<Run>),
}

pub(crate) struct Run {
    /// Every node of the run with the kind it has without it, in order: what
    /// runs when the kernel declines.
    pub(crate) members: Vec<(usize, Kind)>,
    pub(crate) steps: Vec<Step>,
}

/// `transpose`, `view`, `reshape`, `_unsafe_view` and `contiguous` nodes, each
/// read only by the next: the split and the merge of the attention heads.
pub(crate) struct ViewChain {
    /// Every node of the chain but its last, in order.
    pub(crate) inner: Vec<usize>,
    pub(crate) source: Ref,
    pub(crate) steps: Vec<ViewStep>,
}

#[derive(Clone)]
pub(crate) enum ViewStep {
    Transpose(usize, usize),
    /// To the shape the record has there.
    View(Vec<usize>),
    Reshape(Vec<usize>),
    Contiguous,
}

/// What transformers' `StaticCache.update` records, four nodes in a row:
/// `p = arange(count) + length`, `length.add_(step)`,
/// `key.index_copy_(2, p, k)` and `value.index_copy_(2, p, v)`.
pub(crate) struct KvAppend {
    pub(crate) length: Ref,
    pub(crate) step: i64,
    pub(crate) count: usize,
    /// The key cache and what is written to it.
    pub(crate) key: (Ref, Ref),
    pub(crate) value: (Ref, Ref),
    /// Whether anything reads the result of the `add_` and of the key write,
    /// each of which is its receiver.
    pub(crate) length_read: bool,
    pub(crate) key_read: bool,
    /// For a `float16` cache: the clamps and conversions of what is written, in recorded order.
    pub(crate) narrowed: Vec<usize>,
}

/// One decoder layer matched over the plan's other kinds: `RmsNorm`, the q/k/v
/// projections with their biases, head splits and head norms, two `Rope`s, the `KvAppend`, the
/// attention, the output projection, a residual, `RmsNorm`, the gated MLP and
/// the last residual.
pub(crate) struct Layer {
    /// Every node of the layer with the kind it has without it, in order: what
    /// runs when the kernel declines.
    pub(crate) members: Vec<(usize, Kind)>,
    pub(crate) x: Ref,
    /// Each norm's weight, epsilon and `RmsNorm::power`.
    pub(crate) norms: [(Ref, f64, bool); 2],
    /// The norms of the query's and the key's heads (Qwen3).
    pub(crate) head_norms: [Option<(Ref, f64, bool)>; 2],
    /// q, k, v, o, gate, up, down.
    pub(crate) weights: [Ref; 7],
    /// What the q, k and v projections add (Qwen2).
    pub(crate) biases: [Option<Ref>; 3],
    pub(crate) cos: Ref,
    pub(crate) sin: Ref,
    pub(crate) length: Ref,
    pub(crate) step: i64,
    pub(crate) key: Ref,
    pub(crate) value: Ref,
    pub(crate) mask: Option<Ref>,
    pub(crate) scale: Option<f64>,
    pub(crate) is_causal: bool,
    pub(crate) head_dim: usize,
    /// Nodes of the layer the counters call `view_only`, and whether its
    /// attention is a `GqaSdpa`.
    pub(crate) views: u64,
    pub(crate) grouped: bool,
    /// The append's in-place nodes whose result something after the layer
    /// reads, each with its receiver, which is that result.
    pub(crate) receivers: Vec<(usize, Ref)>,
}

impl Layer {
    /// The layer's parts are counted where they are counted when they run
    /// apart, so the counters say what was computed whichever way it ran.
    fn count_parts(&self) {
        let add = |counter: &std::sync::atomic::AtomicU64, by: u64| {
            counter.fetch_add(by, std::sync::atomic::Ordering::Relaxed);
        };
        add(&REPLAY_LAYERS, 1);
        add(&REPLAY_FUSED_RMS_NORM, 2 + self.head_norms.iter().flatten().count() as u64);
        add(&REPLAY_FUSED_ROPE, 2);
        add(&REPLAY_FUSED_SILU_MUL, 1);
        add(&REPLAY_FUSED_KV_APPEND, 1);
        add(&REPLAY_QUANTIZED_LINEAR, 7);
        add(&REPLAY_VIEW_ONLY, self.views);
        add(&REPLAY_GQA_SDPA, self.grouped as u64);
    }
}

/// The caches an attention node reads in place of its repeated key and value.
pub(crate) struct GqaSdpa {
    /// The repeat chains folded away, in recorded order.
    pub(crate) inner: Vec<usize>,
    pub(crate) key: Ref,
    pub(crate) value: Ref,
    /// The caches are `float16`, and the graph widens them whole: `inner` holds that too.
    pub(crate) half: bool,
}

/// `x * cos + cat([-x[..., h:], x[..., :h]], -1) * sin` (the rotary position
/// embedding of Llama-style attention), matched in the recorded graph.
pub(crate) struct Rope {
    /// The six nodes folded in, in recorded order: the two slices, neg, cat
    /// and the two products.
    pub(crate) inner: Vec<usize>,
    pub(crate) x: Ref,
    pub(crate) cos: Ref,
    pub(crate) sin: Ref,
}

/// `silu(g)` read only by `mul(silu, u)` (either operand order): the MLP gate's
/// elementwise part, matched in the recorded graph.
pub(crate) struct SiluMul {
    /// The `silu` node folded into the `mul`.
    pub(crate) silu: usize,
    pub(crate) gate: Ref,
    pub(crate) up: Ref,
    /// Whether the product was recorded `silu * up` (else `up * silu`).
    pub(crate) silu_first: bool,
}

/// `pow(x, 2)`, `mean(-1, keepdim)`, `add(eps)`, `rsqrt`, `mul(x, r)`,
/// `mul(weight, y)` over one `float32` tensor, matched in the recorded graph.
/// Gemma spells the `rsqrt` as `pow(m, -0.5)`.
pub(crate) struct RmsNorm {
    /// The five nodes folded in: pow, mean, add, rsqrt, and the product with x.
    pub(crate) inner: [usize; 5],
    pub(crate) x: Ref,
    pub(crate) weight: Ref,
    pub(crate) eps: f64,
    /// Whether the inverse root was recorded `pow(m, -0.5)` (else `rsqrt`).
    pub(crate) power: bool,
    /// Whether the last product was recorded `weight * y` (else `y * weight`).
    pub(crate) weight_first: bool,
}

pub(crate) struct Plan {
    pub(crate) kinds: Vec<Kind>,
    /// Every pattern the fuser looked at and did not take, in words.
    pub(crate) refusals: Vec<String>,
    pub(crate) fused: usize,
    pub(crate) fused_silu_mul: usize,
    pub(crate) fused_rope: usize,
    pub(crate) fused_kv_append: usize,
    /// Of `view_only`: nodes folded into the last of their chain.
    pub(crate) folded_views: usize,
    pub(crate) gqa_sdpa: usize,
    /// Attention masks made only as wide as they keep anything.
    pub(crate) narrow_masks: usize,
    pub(crate) view_only: usize,
    /// Nodes that are another node's pure call repeated (`Kind::Same`).
    pub(crate) same: usize,
    /// Attention nodes read only as `transpose(1, 2).contiguous()`: issued
    /// with `sdpa_metal::OUT_BLHD` set, so the copy finds nothing to do.
    pub(crate) blhd: Vec<bool>,
    /// Of `view_only`: residual adds (`add` read by an RMSNorm) run without the dispatcher.
    pub(crate) fast_adds: usize,
    /// Of `view_only`: `_to_copy` nodes that may be a no-op at run time.
    pub(crate) maybe_noop_to: usize,
    /// Nodes folded into another kernel, not counting `layers`.
    pub(crate) folded: usize,
    /// Whole decoder layers, each one `Kind::Layer`.
    pub(crate) layers: usize,
    /// Runs of `float32` steps, each one `Kind::Run`.
    pub(crate) runs: usize,
    /// Why a node run that starts like a layer is not one, in words.
    pub(crate) layer_refusals: Vec<String>,
}

/// Pure ops a plan may merge when repeated (`Kind::Same`): their result is a
/// function of their operands and literals alone (no randomness, no state).
const CSE_OPS: &[&str] = &[
    "aten.scalar_tensor.default",
    "aten.where.ScalarSelf",
    "aten.where.ScalarOther",
    "aten.where.Scalar",
    "aten.where.self",
    "aten.full.default",
    "aten.arange.default",
    "aten.arange.start",
    "aten.arange.start_step",
    "aten.eq.Tensor",
    "aten.eq.Scalar",
    "aten.ne.Scalar",
    "aten.le.Tensor",
    "aten.lt.Tensor",
    "aten.ge.Tensor",
    "aten.gt.Tensor",
    "aten.bitwise_and.Tensor",
    "aten.bitwise_or.Tensor",
    "aten.logical_not.default",
    "aten._to_copy.default",
    // A view rather than a value: two of one tensor read the same memory, and
    // nothing writes to it. Every layer unsqueezes the one cos and sin.
    "aten.unsqueeze.default",
];

/// Appends `arg` to a merge key: a literal by its type and `repr`, an operand
/// by its (merged) producer. False when an operand is one a write reaches or
/// a literal has no stable `repr`.
fn cse_key(
    py: Python<'_>,
    arg: &Arg,
    rep_of: &[usize],
    key: &mut String,
    root_written: &mut dyn FnMut(Ref) -> bool,
) -> bool {
    use std::fmt::Write as _;
    match arg {
        Arg::Value(reference) => {
            if root_written(*reference) {
                return false;
            }
            let _ = match *reference {
                Ref::Input(k) => write!(key, "|i{k}"),
                Ref::Const(k) => write!(key, "|c{k}"),
                Ref::Node { node, output } => write!(key, "|n{}.{output}", rep_of.get(node).copied().unwrap_or(node)),
            };
            true
        }
        Arg::Literal(object) => {
            let bound = object.bind(py);
            let Ok(text) = bound.repr() else { return false };
            let _ = write!(key, "|{}:{}", bound.get_type().name().map(|n| n.to_string()).unwrap_or_default(), text);
            true
        }
        Arg::List(items) | Arg::Tuple(items) => {
            key.push_str("|[");
            for item in items {
                if !cse_key(py, item, rep_of, key, root_written) {
                    return false;
                }
            }
            key.push(']');
            true
        }
    }
}

const VIEW_ONLY_OPS: &[&str] = &[
    "aten.t.default",
    "aten.view.default",
    "aten.reshape.default",
    "aten._unsafe_view.default",
    "aten.transpose.int",
    "aten.unsqueeze.default",
    "aten.slice.Tensor",
    "aten.select.int",
];

/// Operators whose result may share memory with an operand in ways
/// `ALIASING_OPS` does not list; a no-op `to` is not elided over one of these.
fn may_alias_operand(op: &str) -> bool {
    const HINTS: &[&str] = &[
        "detach", "split", "chunk", "unbind", "view", "expand", "diagonal", "real", "imag", "alias",
        "strided", "narrow", "flatten", "movedim", "swap", "lift_fresh", "reshape", "squeeze",
        "permute", "transpose", "unfold", "select", "slice", "contiguous", "_to_copy", "aten.to.",
        "getitem", "index",
    ];
    ALIASING_OPS.contains(&op) || HINTS.iter().any(|h| op.contains(h))
}

/// Operators that give back a view of (or a copy that may alias) their first
/// operand; a write through one of their results can reach that operand.
const ALIASING_OPS: &[&str] = &[
    "aten.t.default",
    "aten.view.default",
    "aten.reshape.default",
    "aten._unsafe_view.default",
    "aten.transpose.int",
    "aten.permute.default",
    "aten.unsqueeze.default",
    "aten.squeeze.default",
    "aten.squeeze.dim",
    "aten.squeeze.dims",
    "aten.expand.default",
    "aten.slice.Tensor",
    "aten.select.int",
    "aten.narrow.default",
    "aten.alias.default",
    "aten.as_strided.default",
    "aten.unfold.default",
    "aten.contiguous.default",
    "aten.view_as.default",
    "aten.reshape_as.default",
];

fn arg_at<'a>(node: &'a Node, index: usize, name: &str) -> Option<&'a Arg> {
    node.args
        .get(index)
        .or_else(|| node.kwargs.iter().find(|(n, _)| n == name).map(|(_, a)| a))
}

fn node_of(arg: Option<&Arg>) -> Option<usize> {
    match arg {
        Some(Arg::Value(Ref::Node { node, output: 0 })) => Some(*node),
        _ => None,
    }
}

fn value_of(arg: Option<&Arg>) -> Option<Ref> {
    match arg {
        Some(Arg::Value(reference)) => Some(*reference),
        _ => None,
    }
}

fn arity(node: &Node) -> usize {
    node.args.len() + node.kwargs.len()
}

impl PyCaptureTrace {
    fn meta_of(&self, reference: Ref) -> Option<&TensorMeta> {
        match reference {
            Ref::Input(i) => self.inputs.get(i),
            Ref::Const(i) => self.consts.get(i),
            Ref::Node { node, output } => match self.nodes.get(node)?.outputs.get(output)? {
                Slot::Tensor(meta) => Some(meta),
                Slot::Other => None,
            },
        }
    }

    /// Is this `scalar_tensor(-inf)`?
    fn is_negative_infinity(&self, py: Python<'_>, reference: Ref) -> bool {
        let Ref::Node { node, output: 0 } = reference else { return false };
        let node = &self.nodes[node];
        node.op == "aten.scalar_tensor.default"
            && matches!(arg_at(node, 0, "s"), Some(Arg::Literal(v)) if v.bind(py).extract::<f64>().is_ok_and(|v| v == f64::NEG_INFINITY))
    }
}

/// The walk behind `blend` and `agrees`: two traces of one program, recorded
/// at sizes `n_a` and `n_b`, merged into the trace at size `n`. `strict`
/// (`agrees`) refuses any integer the two disagree on.
struct Blend<'py> {
    py: Python<'py>,
    n_a: i64,
    n_b: i64,
    n: i64,
    strict: bool,
}

impl<'py> Blend<'py> {
    fn int(&self, a: i64, b: i64, what: &dyn Fn() -> String) -> Result<i64, String> {
        if a == b {
            return Ok(a);
        }
        if self.strict {
            return Err(format!("{} is {a} in one record and {b} in the other", what()));
        }
        let d = self.n_b - self.n_a;
        if d == 0 || (b - a) % d != 0 {
            return Err(format!("{} is {a} at {} and {b} at {}: not a * n + b with integers", what(), self.n_a, self.n_b));
        }
        let slope = (b - a) / d;
        Ok(a + slope * (self.n - self.n_a))
    }

    fn usize(&self, a: usize, b: usize, what: &dyn Fn() -> String) -> Result<usize, String> {
        let v = self.int(a as i64, b as i64, what)?;
        usize::try_from(v).map_err(|_| format!("{} is negative at {}", what(), self.n))
    }

    fn meta(&self, a: &TensorMeta, b: &TensorMeta, what: &dyn Fn() -> String) -> Result<TensorMeta, String> {
        if a.dtype != b.dtype || a.device != b.device || a.shape.len() != b.shape.len() {
            return Err(format!("{} differs in dtype, device or rank", what()));
        }
        let shape = a
            .shape
            .iter()
            .zip(&b.shape)
            .enumerate()
            .map(|(k, (&x, &y))| self.usize(x, y, &|| format!("{} dim {k}", what())))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(TensorMeta { shape, dtype: a.dtype, device: a.device.clone() })
    }

    fn arg(&self, a: &Arg, b: &Arg, what: &dyn Fn() -> String) -> Result<Arg, String> {
        match (a, b) {
            (Arg::Value(x), Arg::Value(y)) if x == y => Ok(Arg::Value(*x)),
            (Arg::List(x), Arg::List(y)) | (Arg::Tuple(x), Arg::Tuple(y)) if x.len() == y.len() => {
                let items = x
                    .iter()
                    .zip(y)
                    .enumerate()
                    .map(|(k, (p, q))| self.arg(p, q, &|| format!("{}[{k}]", what())))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(if matches!(a, Arg::List(_)) { Arg::List(items) } else { Arg::Tuple(items) })
            }
            (Arg::Literal(x), Arg::Literal(y)) => {
                let (x, y) = (x.bind(self.py), y.bind(self.py));
                let exact_int = |o: &Bound<'_, PyAny>| o.is_exact_instance_of::<pyo3::types::PyInt>();
                if exact_int(x) && exact_int(y) {
                    let (p, q) = match (x.extract::<i64>(), y.extract::<i64>()) {
                        (Ok(p), Ok(q)) => (p, q),
                        _ => return Err(format!("{} is an integer past 64 bits", what())),
                    };
                    if p == q {
                        return Ok(Arg::Literal(x.clone().unbind()));
                    }
                    let v = self.int(p, q, what)?;
                    return Ok(Arg::Literal(v.into_pyobject(self.py).map_err(|e| e.to_string())?.into_any().unbind()));
                }
                // A float by what it is: nan, which some checkpoints of Gemma 4 fill a tensor
                // with, does not equal itself, and 0.0 equals -0.0 (issue #623).
                let float = |o: &Bound<'_, PyAny>| o.cast::<pyo3::types::PyFloat>().ok().map(|v| v.value());
                let same = x.get_type().is(&y.get_type())
                    && match (float(x), float(y)) {
                        (Some(p), Some(q)) => p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan()),
                        _ => x.eq(y).unwrap_or(false),
                    };
                if same {
                    Ok(Arg::Literal(x.clone().unbind()))
                } else {
                    Err(format!("{} differs ({} vs {})", what(), x.repr().map(|r| r.to_string()).unwrap_or_default(), y.repr().map(|r| r.to_string()).unwrap_or_default()))
                }
            }
            _ => Err(format!("{} differs in kind", what())),
        }
    }

    fn trace(&mut self, a: &PyCaptureTrace, b: &PyCaptureTrace) -> Result<PyCaptureTrace, String> {
        let py = self.py;
        if a.nodes.len() != b.nodes.len() || a.inputs.len() != b.inputs.len() || a.consts.len() != b.consts.len() {
            return Err(format!(
                "the records differ in size ({} / {} nodes, {} / {} inputs, {} / {} constants)",
                a.nodes.len(), b.nodes.len(), a.inputs.len(), b.inputs.len(), a.consts.len(), b.consts.len()
            ));
        }
        if a.outputs != b.outputs || a.in_place != b.in_place {
            return Err("the records return different values".to_owned());
        }
        for (k, (x, y)) in a.const_objects.iter().zip(&b.const_objects).enumerate() {
            // An empty tensor has no values to read: the empty key/value a
            // `DynamicCache` makes afresh for every forward (60 of them in
            // SmolLM2-135M) is the same constant at any length.
            let empty = a.consts[k].shape.iter().product::<usize>() == 0;
            if a.consts[k] != b.consts[k] || !(empty || x.bind(py).is(y.bind(py))) {
                return Err(format!("constant {k} is a different object"));
            }
        }
        let inputs = a
            .inputs
            .iter()
            .zip(&b.inputs)
            .enumerate()
            .map(|(k, (x, y))| self.meta(x, y, &|| format!("input {k}")))
            .collect::<Result<Vec<_>, _>>()?;
        let mut nodes = Vec::with_capacity(a.nodes.len());
        for (i, (x, y)) in a.nodes.iter().zip(&b.nodes).enumerate() {
            if x.op != y.op || x.sequence != y.sequence || x.args.len() != y.args.len() || x.kwargs.len() != y.kwargs.len() || x.outputs.len() != y.outputs.len() {
                return Err(format!("node {i} is {} in one record and {} in the other", x.op, y.op));
            }
            let args = x
                .args
                .iter()
                .zip(&y.args)
                .enumerate()
                .map(|(k, (p, q))| self.arg(p, q, &|| format!("node {i} ({}) argument {k}", x.op)))
                .collect::<Result<Vec<_>, _>>()?;
            let mut kwargs = Vec::with_capacity(x.kwargs.len());
            for ((name, p), (other, q)) in x.kwargs.iter().zip(&y.kwargs) {
                if name != other {
                    return Err(format!("node {i} ({}) has keyword {name} in one record and {other} in the other", x.op));
                }
                kwargs.push((name.clone(), self.arg(p, q, &|| format!("node {i} ({}) keyword {name}", x.op))?));
            }
            let outputs = x
                .outputs
                .iter()
                .zip(&y.outputs)
                .enumerate()
                .map(|(k, (p, q))| match (p, q) {
                    (Slot::Tensor(p), Slot::Tensor(q)) => self.meta(p, q, &|| format!("node {i} ({}) result {k}", x.op)).map(Slot::Tensor),
                    (Slot::Other, Slot::Other) => Ok(Slot::Other),
                    _ => Err(format!("node {i} ({}) result {k} differs in kind", x.op)),
                })
                .collect::<Result<Vec<_>, _>>()?;
            nodes.push(Node { op: x.op.clone(), args, kwargs, outputs, sequence: x.sequence });
        }
        Ok(PyCaptureTrace {
            nodes,
            inputs,
            consts: a.consts.clone(),
            const_objects: a.const_objects.iter().map(|o| o.clone_ref(py)).collect(),
            const_stamps: a.const_stamps.clone(),
            unattributed_at: a.unattributed_at,
            outputs: a.outputs.clone(),
            in_place: a.in_place,
            release_after: std::sync::OnceLock::new(),
            plan: std::sync::OnceLock::new(),
        })
    }
}

fn blend_traces(py: Python<'_>, a: &PyCaptureTrace, b: &PyCaptureTrace, n_a: i64, n_b: i64, n: i64) -> Result<PyCaptureTrace, String> {
    if n_a == n_b {
        return Err("the two records were made at the same size".to_owned());
    }
    Blend { py, n_a, n_b, n, strict: false }.trace(a, b)
}

/// Read the recorded graph once and decide how each node is issued: RMSNorm
/// chains become one kernel where the whole chain is recognised and nothing
/// outside it reads an intermediate, `t`/`view`/`reshape`/`_unsafe_view` nodes
/// that nothing writes through skip the dispatcher, everything else is issued
/// as recorded. A chain that starts like RMSNorm and is not one is named in
/// `refusals` with the node where it stopped being one.
fn build_plan(py: Python<'_>, trace: &PyCaptureTrace) -> Plan {
    let nodes = &trace.nodes;
    let n = nodes.len();
    let mut kinds: Vec<Kind> = (0..n).map(|_| Kind::Plain).collect();
    let mut refusals: Vec<String> = Vec::new();

    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut seen: Vec<usize> = Vec::new();
    for (index, node) in nodes.iter().enumerate() {
        seen.clear();
        node.args.iter().for_each(|a| a.node_refs(&mut seen));
        node.kwargs.iter().for_each(|(_, a)| a.node_refs(&mut seen));
        seen.sort_unstable();
        seen.dedup();
        for &read in &seen {
            if read < n {
                consumers[read].push(index);
            }
        }
    }
    let mut returned = vec![false; n];
    for reference in &trace.outputs {
        if let Ref::Node { node, .. } = reference {
            if let Some(flag) = returned.get_mut(*node) {
                *flag = true;
            }
        }
    }

    // Results a write can reach: the receiver of every mutating node and, up
    // through the operators that alias their first operand, what it is a view
    // of, as far as an input or a constant.
    let mut written = vec![false; n];
    let mut written_input = vec![false; trace.inputs.len()];
    let mut written_const = vec![false; trace.consts.len()];
    for node in nodes {
        if !is_mutating(&node.op) && !MUTATES_WITHOUT_UNDERSCORE.contains(&node.op.as_str()) {
            continue;
        }
        let mut at = value_of(arg_at(node, 0, "self"));
        while let Some(reference) = at {
            match reference {
                Ref::Input(k) => {
                    if let Some(flag) = written_input.get_mut(k) {
                        *flag = true;
                    }
                    break;
                }
                Ref::Const(k) => {
                    if let Some(flag) = written_const.get_mut(k) {
                        *flag = true;
                    }
                    break;
                }
                Ref::Node { node: i, .. } => {
                    if written[i] {
                        break;
                    }
                    written[i] = true;
                    at = if ALIASING_OPS.contains(&nodes[i].op.as_str()) {
                        value_of(arg_at(&nodes[i], 0, "self"))
                    } else {
                        None
                    };
                }
            }
        }
    }
    // Whether a write reaches what `reference` is, or the memory it is a view
    // (or a possible elided copy) of. Unknown aliasing is read as written.
    let root_written = |start: Ref| -> bool {
        let mut at = start;
        loop {
            match at {
                Ref::Input(k) => return written_input.get(k).copied().unwrap_or(true),
                Ref::Const(k) => return written_const.get(k).copied().unwrap_or(true),
                Ref::Node { node: i, output } => {
                    if written[i] {
                        return true;
                    }
                    let node = &nodes[i];
                    if node.sequence || output != 0 {
                        return true;
                    }
                    if !may_alias_operand(&node.op) {
                        return false;
                    }
                    if !(ALIASING_OPS.contains(&node.op.as_str()) || node.op == "aten._to_copy.default") {
                        return true;
                    }
                    match value_of(arg_at(node, 0, "self")) {
                        Some(next) => at = next,
                        None => return true,
                    }
                }
            }
        }
    };

    // RMSNorm.
    let mut fused = 0usize;
    for p in 0..n {
        if nodes[p].op != "aten.pow.Tensor_Scalar" {
            continue;
        }
        let two = match arg_at(&nodes[p], 1, "exponent") {
            Some(Arg::Literal(e)) => e.bind(py).extract::<f64>().map(|v| v == 2.0).unwrap_or(false),
            _ => false,
        };
        if !two {
            continue;
        }
        match match_rms_norm(py, trace, &consumers, &returned, p) {
            Ok(found) => {
                let last = found.last;
                for &inner in &found.plan.inner {
                    kinds[inner] = Kind::Inner(last);
                }
                kinds[last] = Kind::RmsNorm(found.plan);
                fused += 1;
            }
            Err(reason) => refusals.push(format!("RMSNorm candidate at node {p}: {reason}")),
        }
    }

    // SiLU times up projection.
    let mut fused_silu_mul = 0usize;
    for sl in 0..n {
        if nodes[sl].op != "aten.silu.default" || !matches!(kinds[sl], Kind::Plain) {
            continue;
        }
        match match_silu_mul(trace, &consumers, &returned, &kinds, sl) {
            Ok(found) => {
                kinds[sl] = Kind::Inner(found.last);
                kinds[found.last] = Kind::SiluMul(found.plan);
                fused_silu_mul += 1;
            }
            Err(reason) => refusals.push(format!("SiLU candidate at node {sl}: {reason}")),
        }
    }

    // Rotary position embedding, found from its `neg`.
    let mut fused_rope = 0usize;
    for ng in 0..n {
        if nodes[ng].op != "aten.neg.default" || !matches!(kinds[ng], Kind::Plain) {
            continue;
        }
        match match_rope(py, trace, &consumers, &returned, &kinds, ng) {
            Ok(found) => {
                for &inner in &found.plan.inner {
                    kinds[inner] = Kind::Inner(found.last);
                }
                kinds[found.last] = Kind::Rope(found.plan);
                fused_rope += 1;
            }
            Err(reason) => refusals.push(format!("rotary candidate at node {ng}: {reason}")),
        }
    }

    // Appends to a static cache, found from the add that makes the positions.
    let mut fused_kv_append = 0usize;
    for p in 0..n {
        match match_kv_append(py, trace, &consumers, &returned, &kinds, p) {
            Ok(Some(found)) => {
                found.narrowed.iter().copied().chain(p..p + 3).for_each(|inner| kinds[inner] = Kind::Inner(p + 3));
                kinds[p + 3] = Kind::KvAppend(found);
                fused_kv_append += 1;
            }
            Ok(None) => {}
            Err(reason) => refusals.push(format!("cache append at node {p}: {reason}")),
        }
    }

    // Attention over grouped-query caches, without the repeat copies.
    let mut gqa_sdpa = 0usize;
    for at in 0..n {
        if !nodes[at].op.contains("scaled_dot_product") || !matches!(kinds[at], Kind::Plain) {
            continue;
        }
        match match_gqa_sdpa(py, trace, &consumers, &returned, &kinds, at) {
            Ok(Some(plan)) => {
                for &inner in &plan.inner {
                    kinds[inner] = Kind::Inner(at);
                }
                kinds[at] = Kind::GqaSdpa(plan);
                gqa_sdpa += 1;
            }
            Ok(None) => {}
            Err(reason) => refusals.push(format!("grouped-query attention at node {at}: {reason}")),
        }
    }

    // Repeated pure calls (#536). The graph Dynamo traces of a Llama converts
    // its one causal mask to an additive one in every layer (`scalar_tensor`
    // then `where`, 30 times in SmolLM2-135M, about 0.45 ms a layer on `mps`).
    // A node of `CSE_OPS` whose op, literals and operands (operands compared
    // after this mapping, so chains collapse) equal an earlier node's is that
    // node, provided no write reaches either result or any operand: then both
    // calls compute the same values whenever they run.
    let mut same = 0usize;
    {
        let mut rep_of: Vec<usize> = (0..n).collect();
        let mut seen: HashMap<String, usize> = HashMap::new();
        for (index, node) in nodes.iter().enumerate() {
            if !matches!(kinds[index], Kind::Plain) || !CSE_OPS.contains(&node.op.as_str()) || written[index] {
                continue;
            }
            let mut key = node.op.clone();
            let mut clean = true;
            for arg in node.args.iter().chain(node.kwargs.iter().map(|(_, a)| a)) {
                if !cse_key(py, arg, &rep_of, &mut key, &mut |r| root_written(r)) {
                    clean = false;
                    break;
                }
            }
            for (name, _) in &node.kwargs {
                key.push('|');
                key.push_str(name);
            }
            if !clean {
                continue;
            }
            match seen.get(&key) {
                Some(&first) if !written[first] => {
                    rep_of[index] = first;
                    kinds[index] = Kind::Same(first);
                    same += 1;
                }
                _ => {
                    seen.insert(key, index);
                }
            }
        }
    }

    // A cat of one tensor with empty ones (#536: 60 copies of the keys and
    // values a 512-token SmolLM2-135M prefill puts in its cache).
    for (index, node) in nodes.iter().enumerate() {
        if node.op != "aten.cat.default" || !matches!(kinds[index], Kind::Plain) || written[index] {
            continue;
        }
        let Some(Arg::List(items)) = arg_at(node, 0, "tensors") else { continue };
        let mut full: Option<Ref> = None;
        let mut ok = true;
        for item in items {
            let Some(r) = value_of(Some(item)) else { ok = false; break };
            match trace.meta_of(r) {
                Some(m) if m.shape.iter().product::<usize>() == 0 => {}
                Some(_) if full.is_none() => full = Some(r),
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        let Some(src) = full.filter(|_| ok) else { continue };
        let out = match node.outputs.first() {
            Some(Slot::Tensor(m)) => m,
            _ => continue,
        };
        // A node's own result, the same shape, nothing writing to it: then the
        // copy is not observable by anything this trace or its caller does
        // (the source is not returned, so the caller holds only the result).
        let fresh = matches!(src, Ref::Node { node: s, .. } if !returned[s] && !root_written(src));
        if fresh && trace.meta_of(src) == Some(out) {
            kinds[index] = Kind::Alias(src);
            same += 1;
        }
    }

    // Attention read only as `transpose(1, 2).contiguous()` (#536: the
    // `[b, h, l, d] -> [b, l, h, d]` copy after every layer's attention).
    let mut blhd = vec![false; n];
    for at in 0..n {
        if !nodes[at].op.contains("scaled_dot_product") || returned[at] || written[at] {
            continue;
        }
        let [t] = consumers[at].as_slice() else { continue };
        let t = *t;
        let reads_out0 = matches!(arg_at(&nodes[t], 0, "self"), Some(Arg::Value(Ref::Node { node, output: 0 })) if *node == at);
        let swaps = nodes[t].op == "aten.transpose.int"
            && matches!((int_arg(py, arg_at(&nodes[t], 1, "dim0")), int_arg(py, arg_at(&nodes[t], 2, "dim1"))), (Some(1), Some(2)) | (Some(2), Some(1)));
        if !reads_out0 || !swaps || returned[t] || written[t] {
            continue;
        }
        if let [c] = consumers[t].as_slice() {
            if nodes[*c].op == "aten.contiguous.default" {
                blhd[at] = true;
            }
        }
    }

    // Views, and the nodes that are views for the replay's purposes.
    let mut view_only = 0usize;
    let mut maybe_noop_to = 0usize;
    for (index, node) in nodes.iter().enumerate() {
        if !matches!(kinds[index], Kind::Plain) {
            continue;
        }
        if VIEW_ONLY_OPS.contains(&node.op.as_str()) {
            if !written[index] && !returned[index] {
                kinds[index] = Kind::ViewOnly;
                view_only += 1;
            } else {
                let why = if written[index] { "a write reaches it" } else { "the trace returns it" };
                refusals.push(format!("view node {index} ({}): {why}, so it is issued through the dispatcher", node.op));
            }
        } else if node.op == "aten._to_copy.default" {
            // A `to` that changes nothing is the source itself, which is only
            // the same thing as its copy while nobody writes to either.
            let source = value_of(arg_at(node, 0, "self"));
            let why = if written[index] {
                Some("a write reaches it".to_owned())
            } else if returned[index] {
                Some("the trace returns it".to_owned())
            } else {
                match source {
                    Some(r) if root_written(r) => Some("a write reaches its source or may alias it".to_owned()),
                    None => Some("its source is not a tensor".to_owned()),
                    _ => None,
                }
            };
            match why {
                None => {
                    kinds[index] = Kind::ViewOnly;
                    view_only += 1;
                    maybe_noop_to += 1;
                }
                Some(why) => refusals.push(format!(
                    "to node {index}: {why}, so a no-op copy is issued through the dispatcher"
                )),
            }
        }
    }

    // Residual adds: the `add` an RMSNorm reads (`h = a + b`, then `norm(h)`),
    // which the replay sums itself, or through the dispatcher where the operands
    // are not two contiguous tensors of one shape.
    // Not folded into the norm's kernel: `h` is also the next residual's operand,
    // so it has to exist, and the sum is then the same rounding either way.
    let mut fast_adds = 0usize;
    let norm_inputs: Vec<Ref> = kinds
        .iter()
        .filter_map(|k| if let Kind::RmsNorm(found) = k { Some(found.x) } else { None })
        .collect();
    for x in norm_inputs {
        let Ref::Node { node: h, output: 0 } = x else { continue };
        if nodes[h].op != "aten.add.Tensor" || !matches!(kinds[h], Kind::Plain) {
            continue;
        }
        let operands = (value_of(arg_at(&nodes[h], 0, "self")), value_of(arg_at(&nodes[h], 1, "other")));
        let (2, (Some(a), Some(b))) = (arity(&nodes[h]), operands) else {
            refusals.push(format!("residual add node {h}: not add(tensor, tensor) without alpha"));
            continue;
        };
        let both_f32_host = [a, b]
            .into_iter()
            .all(|r| matches!(trace.meta_of(r),
                Some(m) if m.dtype == TorchDType::Float32 && m.device.starts_with("cpu")));
        if !both_f32_host {
            refusals.push(format!("residual add node {h}: an operand is not float32 on the host"));
            continue;
        }
        kinds[h] = Kind::ResidualAdd(a, b);
        view_only += 1;
        fast_adds += 1;
    }

    // Chains of the views above, on the host. A `contiguous` that copies may
    // move to the end of its chain only while nothing writes in between.
    let mut folded_views = 0usize;
    let chains: Vec<(usize, ViewChain)> = {
        let writes: Vec<usize> = (0..n)
            .filter(|&i| is_mutating(&nodes[i].op) || MUTATES_WITHOUT_UNDERSCORE.contains(&nodes[i].op.as_str()))
            .collect();
        let step_of = |i: usize| -> Option<(Ref, ViewStep)> {
            let contiguous = nodes[i].op == "aten.contiguous.default";
            if written[i] || returned[i] || !matches!((&kinds[i], contiguous), (Kind::ViewOnly, false) | (Kind::Plain, true)) {
                return None;
            }
            view_of(py, trace, i)
        };
        let mut taken = vec![false; n];
        let mut chains = Vec::new();
        for first in 0..n {
            if taken[first] {
                continue;
            }
            let Some((source, step)) = step_of(first) else { continue };
            let (mut run, mut steps) = (vec![first], vec![step]);
            while let [next] = consumers[run[run.len() - 1]].as_slice() {
                let last = run[run.len() - 1];
                match step_of(*next) {
                    Some((from, step)) if from == (Ref::Node { node: last, output: 0 }) && !writes.iter().any(|w| (first..*next).contains(w)) => {
                        run.push(*next);
                        steps.push(step);
                    }
                    _ => break,
                }
            }
            if let Some(last) = run.pop().filter(|_| !run.is_empty()) {
                run.iter().for_each(|&i| taken[i] = true);
                taken[last] = true;
                chains.push((last, ViewChain { inner: run, source, steps }));
            }
        }
        chains
    };
    for (last, chain) in chains {
        view_only += chain.steps.iter().filter(|s| matches!(s, ViewStep::Contiguous)).count();
        folded_views += chain.inner.len();
        for &inner in &chain.inner {
            kinds[inner] = Kind::Inner(last);
        }
        kinds[last] = Kind::ViewChain(chain);
    }
    let folded = kinds.iter().filter(|k| matches!(k, Kind::Inner(_))).count();
    let (mut layers, mut layer_refusals) = (0usize, Vec::new());
    let off = matches!(std::env::var("TORCHNATIVE_REPLAY_LAYERS").as_deref(), Ok("0"));
    for start in 0..if off { 0 } else { n } {
        match match_layer(py, trace, &consumers, &returned, &kinds, start, &mut |r| root_written(r)) {
            Ok(Some((members, mut layer))) => {
                let last = members[members.len() - 1];
                for &member in &members {
                    layer.members.push((member, std::mem::replace(&mut kinds[member], Kind::Inner(last))));
                }
                kinds[last] = Kind::Layer(Box::new(layer));
                layers += 1;
            }
            Ok(None) => {}
            Err(reason) => layer_refusals.push(format!("decoder layer at node {start}: {reason}")),
        }
    }
    let runs = if off { 0 } else { join_runs(py, trace, &consumers, &returned, &mut kinds, &|r| root_written(r)) };
    // The mask of a static cache: as wide as its room, `-inf` past what it holds.
    let mut narrow_masks = 0usize;
    for at in 0..n {
        let node = &nodes[at];
        if node.op != "aten.where.ScalarSelf" || !matches!(kinds[at], Kind::Plain) || returned[at] || written[at] {
            continue;
        }
        let zero = matches!(arg_at(node, 1, "self"), Some(Arg::Literal(v)) if v.bind(py).extract::<f64>().is_ok_and(|v| v == 0.0));
        // On `mps` a step's mask goes to attention as the boolean it is (`aten::attention_mask`).
        let host = |r: Ref, dtype: TorchDType, rank: usize| {
            trace.meta_of(r).is_some_and(|m| {
                let like = m.dtype == dtype || (dtype == TorchDType::Float32 && matches!(m.dtype, TorchDType::Float16 | TorchDType::BFloat16));
                let fits = (m.device.starts_with("cpu") && m.dtype == dtype) || (m.device.starts_with("mps") && like && m.shape.get(2) == Some(&1));
                fits && m.shape.len() == rank
            })
        };
        let (Some(keep), Some(other)) = (value_of(arg_at(node, 0, "condition")), value_of(arg_at(node, 2, "other"))) else { continue };
        if !zero || !host(keep, TorchDType::Bool, 4) || !host(Ref::Node { node: at, output: 0 }, TorchDType::Float32, 4)
            || !trace.is_negative_infinity(py, other)
        {
            continue;
        }
        // Read by nothing but attention, as its mask; the repeats of this call too.
        let twins = (0..n).filter(|&i| i == at || matches!(kinds[i], Kind::Same(first) if first == at));
        let only_masks = twins.into_iter().all(|t| {
            !returned[t] && !written[t] && consumers[t].iter().all(|&c| {
                let reader = &nodes[c];
                let mut reads = 0;
                for a in reader.args.iter().chain(reader.kwargs.iter().map(|(_, a)| a)) {
                    for_each_ref(a, &mut |r| reads += usize::from(r == (Ref::Node { node: t, output: 0 })));
                }
                reader.op == "aten._scaled_dot_product_flash_attention_for_cpu.default"
                    && reads == 1
                    && value_of(arg_at(reader, 5, "attn_mask")) == Some(Ref::Node { node: t, output: 0 })
            })
        });
        if only_masks {
            kinds[at] = Kind::MaskFromBool(keep);
            narrow_masks += 1;
        }
    }

    Plan { folded, layers, runs, layer_refusals, kinds, refusals, fused, fused_silu_mul, fused_rope, fused_kv_append, folded_views, gqa_sdpa, narrow_masks, view_only, same, blhd, fast_adds, maybe_noop_to }
}

/// The view node `i` makes of a `float32` host tensor, and of which.
fn view_of(py: Python<'_>, trace: &PyCaptureTrace, i: usize) -> Option<(Ref, ViewStep)> {
    let node = &trace.nodes[i];
    let source = value_of(arg_at(node, 0, "self"))?;
    let (from, to) = (trace.meta_of(source)?, trace.meta_of(Ref::Node { node: i, output: 0 })?);
    if from.dtype != TorchDType::Float32 || !from.device.starts_with("cpu") {
        return None;
    }
    let dim = |index: usize, name: &str| -> Option<usize> {
        let (d, rank) = (int_arg(py, arg_at(node, index, name))?, from.shape.len() as i64);
        usize::try_from(if d < 0 { d + rank } else { d }).ok().filter(|&d| d < rank as usize)
    };
    let step = match node.op.as_str() {
        "aten.transpose.int" => ViewStep::Transpose(dim(1, "dim0")?, dim(2, "dim1")?),
        "aten.view.default" | "aten._unsafe_view.default" => ViewStep::View(to.shape.clone()),
        "aten.reshape.default" => ViewStep::Reshape(to.shape.clone()),
        "aten.contiguous.default" if arity(node) == 1 => ViewStep::Contiguous,
        _ => return None,
    };
    Some((source, step))
}

/// The step node `at` is in a run, with where it reads from, or `None` for a node no
/// run takes. `made` gives the step of a node of the run so far.
fn run_step(py: Python<'_>, trace: &PyCaptureTrace, consumers: &[Vec<usize>], returned: &[bool], kind: &Kind, at: usize, made: &dyn Fn(Ref) -> Option<usize>) -> Option<Op> {
    let node = &trace.nodes[at];
    // The shape of a `float32` tensor on the CPU.
    let shape = |r: Ref| trace.meta_of(r).filter(|m| m.dtype == TorchDType::Float32 && m.device.starts_with("cpu")).map(|m| m.shape.as_slice());
    let own = shape(Ref::Node { node: at, output: 0 })?;
    let from = |r: Ref| shape(r).map(|_| made(r).map_or(Operand::Outside(r), Operand::Step));
    let pair = || Some((value_of(arg_at(node, 0, "self"))?, value_of(arg_at(node, 1, "other"))?));
    match kind {
        Kind::RmsNorm(norm) => return Some(Op::RmsNorm(from(norm.x)?, from(norm.weight)?, norm.eps, norm.power)),
        Kind::ResidualAdd(a, b) => return Some(Op::Add(from(*a)?, from(*b)?)),
        Kind::Rope(rope) => return Some(Op::Rope(from(rope.x)?, from(rope.cos)?, from(rope.sin)?)),
        Kind::ViewChain(chain) => return Some(Op::Views(from(chain.source)?, chain.steps.clone())),
        Kind::ViewOnly if !returned[at] => return view_of(py, trace, at).and_then(|(source, step)| Some(Op::Views(from(source)?, vec![step]))),
        // In the run itself, its first is not there yet for `env`.
        Kind::Same(first) => return Some(Ref::Node { node: *first, output: 0 }).filter(|r| made(*r).is_none() && shape(*r).is_some()).map(Op::Same),
        Kind::Plain => {}
        _ => return None,
    }
    match node.op.as_str() {
        crate::quant::QUANTIZED_LINEAR_SRQ_OP if node.args.len() == 6 && node.kwargs.is_empty() => {
            // What the weight and the scales are read from is there before the run.
            let outside = node.args[1..].iter().all(|arg| {
                let mut all = true;
                for_each_ref(arg, &mut |r| all &= made(r).is_none());
                all
            });
            outside.then_some(Op::Srq(from(value_of(node.args.first())?)?, at))
        }
        crate::quant::QUANTIZED_LINEAR_OP if node.args.len() == 3 && node.kwargs.is_empty() => {
            let plain = matches!(&node.args[2], Arg::Literal(bias) if bias.is_none(py));
            let weight = value_of(node.args.get(1)).filter(|w| made(*w).is_none())?;
            Some(Op::Linear(from(value_of(node.args.first())?).filter(|_| plain)?, Operand::Outside(weight)))
        }
        "aten.gelu.default" => {
            let tanh = matches!(node.kwargs.as_slice(), [(name, Arg::Literal(how))] if name == "approximate" && how.bind(py).extract::<String>().is_ok_and(|how| how == "tanh"));
            Some(Op::Gelu(from(value_of(arg_at(node, 0, "self"))?).filter(|_| tanh)?))
        }
        "aten.add.Tensor" if arity(node) == 2 => {
            let (a, b) = pair()?;
            (shape(a)? == own && shape(b)? == own).then_some(Op::Add(from(a)?, from(b)?))
        }
        "aten.mul.Tensor" | "aten.mul_.Tensor" if arity(node) == 2 => {
            let (a, b) = pair()?;
            let (left, right) = (shape(a)?, shape(b)?);
            let one = |s: &[usize]| s.iter().product::<usize>() == 1;
            let known = (left == own && (right == own || one(right))) || (right == own && one(left));
            // Written in place: a value of the run which only this node reads, so that
            // it makes no difference to write a new one.
            let alone = node.op == "aten.mul.Tensor"
                || matches!(a, Ref::Node { node, .. } if made(a).is_some() && left == own && a != b && consumers[node].as_slice() == [at] && !returned[node]);
            (known && alone).then_some(Op::Mul(from(a)?, from(b)?))
        }
        _ => None,
    }
}

/// Makes one [`Kind::Run`] of every three or more neighbouring nodes that
/// [`run_step`] knows, and returns how many there are.
fn join_runs(py: Python<'_>, trace: &PyCaptureTrace, consumers: &[Vec<usize>], returned: &[bool], kinds: &mut [Kind], root_written: &dyn Fn(Ref) -> bool) -> usize {
    let mut runs = 0;
    // Nodes whose result another node hands on in place of its own.
    let handed: Vec<usize> = kinds
        .iter()
        .filter_map(|kind| match kind {
            Kind::Same(node) | Kind::Alias(Ref::Node { node, .. }) => Some(*node),
            _ => None,
        })
        .collect();
    // The first node folded into each fused kernel: a run has all of a kernel or none.
    let mut first: Vec<usize> = (0..kinds.len()).collect();
    for (inner, kind) in kinds.iter().enumerate() {
        if let Kind::Inner(to) = kind {
            first[*to] = first[*to].min(inner);
        }
    }
    let mut at = 0;
    while at < kinds.len() {
        let start = at;
        let mut steps: Vec<(usize, Op)> = Vec::new();
        while at < kinds.len() {
            // A norm's nodes lie before the one that runs it.
            let runs_at = match kinds[at] {
                Kind::Inner(to) => to,
                _ => at,
            };
            if first[runs_at] < at || (at..runs_at).any(|inner| !matches!(kinds[inner], Kind::Inner(to) if to == runs_at)) {
                break;
            }
            let step = {
                let made = |r: Ref| match r {
                    Ref::Node { node, output: 0 } => steps.iter().position(|(n, _)| *n == node),
                    _ => None,
                };
                run_step(py, trace, consumers, returned, &kinds[runs_at], runs_at, &made)
            };
            // A view is handed on as the values it shows: none of something written to.
            let shown = match &step {
                Some(Op::Views(Operand::Outside(r), _)) => root_written(*r) || root_written(Ref::Node { node: runs_at, output: 0 }),
                Some(Op::Same(r)) => root_written(*r),
                _ => false,
            };
            let Some(step) = step.filter(|_| !shown) else { break };
            steps.push((runs_at, step));
            at = runs_at + 1;
        }
        if steps.len() < 3 {
            // Not a run: on from the node after its first.
            at = steps.first().map_or(start, |(node, _)| *node) + 1;
            continue;
        }
        let last = at - 1;
        let reads = |op: &Op| -> Vec<usize> {
            let read = match op {
                Op::RmsNorm(a, b, ..) | Op::Linear(a, b) | Op::Add(a, b) | Op::Mul(a, b) => [Some(a), Some(b), None],
                Op::Srq(a, _) | Op::Gelu(a) | Op::Views(a, _) => [Some(a), None, None],
                Op::Rope(a, b, c) => [Some(a), Some(b), Some(c)],
                Op::Same(_) => [None, None, None],
            };
            read.into_iter().flatten().filter_map(|from| if let Operand::Step(k) = from { Some(*k) } else { None }).collect()
        };
        let mut done: Vec<Vec<usize>> = vec![Vec::new(); steps.len()];
        for k in 0..steps.len() {
            let reader = (k..steps.len()).rev().find(|&later| reads(&steps[later].1).contains(&k)).unwrap_or(k);
            done[reader].push(k);
        }
        let steps = steps
            .into_iter()
            .zip(done)
            .map(|((node, op), done)| {
                let kept = returned[node] || handed.contains(&node) || consumers[node].iter().any(|&c| c > last);
                Step { node, op, kept, done }
            })
            .collect();
        let members = (start..=last).map(|member| (member, std::mem::replace(&mut kinds[member], Kind::Inner(last)))).collect();
        kinds[last] = Kind::Run(Box::new(Run { members, steps }));
        runs += 1;
    }
    runs
}

/// The decoder layer whose first norm is the `RmsNorm` at `start`, as its nodes
/// in order and the kernel's operands (`members` left empty). `Ok(None)` when
/// the norm is not read by three or four quantised projections, `Err` with the
/// reason when it is and the rest is not a layer the kernel runs.
///
/// The layer runs at its last node, so nothing outside it may read one of its
/// other results, and what lies between its nodes without belonging to it (the
/// mask, the positions) must be a pure call on values no write reaches: then
/// moving the layer's reads and its cache append behind them changes nothing.
#[allow(clippy::too_many_arguments)]
fn match_layer(
    py: Python<'_>,
    trace: &PyCaptureTrace,
    consumers: &[Vec<usize>],
    returned: &[bool],
    kinds: &[Kind],
    start: usize,
    root_written: &mut dyn FnMut(Ref) -> bool,
) -> Result<Option<(Vec<usize>, Layer)>, String> {
    let nodes = &trace.nodes;
    let Kind::RmsNorm(first) = &kinds[start] else { return Ok(None) };
    let out = |node: usize| Ref::Node { node, output: 0 };
    // The weight and the bias of the projection `node` of `input`.
    let projection = |node: usize, input: Ref| -> Option<(Ref, Option<Ref>)> {
        let it = &nodes[node];
        let plain = matches!(kinds[node], Kind::Plain) && it.op == crate::quant::QUANTIZED_LINEAR_OP && it.args.len() == 3 && it.kwargs.is_empty();
        let bias = match it.args.get(2) {
            Some(Arg::Literal(bias)) if bias.is_none(py) => None,
            bias => Some(value_of(bias)?),
        };
        let weight = value_of(it.args.get(1))?;
        (plain && value_of(it.args.first()) == Some(input)).then_some((weight, bias))
    };
    let linear = |node: usize, input: Ref| projection(node, input).filter(|(_, bias)| bias.is_none()).map(|(weight, _)| weight);
    let reads: Vec<usize> = consumers[start].clone();
    if reads.len() != 3 || reads.iter().any(|&r| nodes[r].op != crate::quant::QUANTIZED_LINEAR_OP) {
        return Ok(None);
    }
    let shape = |r: Ref| trace.meta_of(r).map(|m| m.shape.as_slice());
    let only = |node: usize| match consumers[node].as_slice() {
        [next] => Ok(*next),
        more => Err(format!("node {node} ({}) is read {} times", nodes[node].op, more.len())),
    };
    let Some(&[b, l, _]) = shape(first.x) else { return Err("its input is not 3-D".to_owned()) };

    // The head splits: `view(b, l, heads, d).transpose(1, 2)`, with a norm over
    // the head size between the two for the query and the key of Qwen3.
    let mut members = vec![start];
    members.extend(first.inner);
    let mut split: Vec<(Ref, usize)> = Vec::with_capacity(3);
    let mut extras: Vec<(Option<Ref>, Option<(Ref, f64, bool)>)> = Vec::with_capacity(3);
    for &p in &reads {
        let (weight, bias) = projection(p, out(start)).ok_or_else(|| format!("projection node {p} has another input"))?;
        let v = consumers[p].first().copied().ok_or_else(|| format!("projection node {p} is not read"))?;
        // `norm(view(b, l, heads, d)).transpose(1, 2)`: three nodes of their own.
        let normed = consumers[v].first().and_then(|&c| match kinds[c] {
            Kind::Inner(to) if matches!(kinds[v], Kind::ViewOnly) => match &kinds[to] {
                Kind::RmsNorm(norm) if norm.x == out(v) => Some((to, norm)),
                _ => None,
            },
            _ => None,
        });
        only(p)?;
        if let Some((norm_at, norm)) = normed {
            let last = only(norm_at)?;
            let turn = &nodes[last];
            let (Some(&[vb, vl, heads, d]), Some(to)) = (shape(out(v)), shape(out(last))) else {
                return Err(format!("projection node {p} is split into heads another way"));
            };
            let known = matches!(nodes[v].op.as_str(), "aten.view.default" | "aten._unsafe_view.default")
                && value_of(arg_at(&nodes[v], 0, "self")) == Some(out(p))
                && (vb, vl) == (b, l)
                && matches!(kinds[last], Kind::ViewOnly)
                && turn.op == "aten.transpose.int"
                && value_of(arg_at(turn, 0, "self")) == Some(out(norm_at))
                && (int_arg(py, arg_at(turn, 1, "dim0")), int_arg(py, arg_at(turn, 2, "dim1"))) == (Some(1), Some(2))
                && *to == [b, heads, l, d]
                && consumers[v].iter().all(|&c| c == norm_at || matches!(kinds[c], Kind::Inner(to) if to == norm_at));
            if !known {
                return Err(format!("projection node {p} is normed or split into heads another way"));
            }
            members.extend([p, v, norm_at, last]);
            members.extend(norm.inner);
            split.push((weight, last));
            extras.push((bias, Some((norm.weight, norm.eps, norm.power))));
            if d != shape(out(split[0].1)).map_or(0, |s| s[3]) {
                return Err("the projections' head sizes differ".to_owned());
            }
            continue;
        }
        // The chain's last node carries it.
        let last = match kinds[v] {
            Kind::Inner(last) => last,
            _ => v,
        };
        let Kind::ViewChain(chain) = &kinds[last] else { return Err(format!("projection node {p} is not split into heads")) };
        let heads = match (shape(out(last)), chain.steps.as_slice()) {
            (Some(&[sb, _, sl, d]), [ViewStep::View(to), ViewStep::Transpose(1, 2)])
                if chain.source == out(p) && to.len() == 4 && [to[0], to[1], to[3]] == [b, l, d] && (sb, sl) == (b, l) =>
            {
                d
            }
            _ => return Err(format!("projection node {p} is split into heads another way")),
        };
        members.push(p);
        members.extend(&chain.inner);
        members.push(last);
        split.push((weight, last));
        extras.push((bias, None));
        if heads != shape(out(split[0].1)).map_or(0, |s| s[3]) {
            return Err("the projections' head sizes differ".to_owned());
        }
    }
    let head_dim = shape(out(split[0].1)).map_or(0, |s| s[3]);

    // The append names the key and the value; the third split is the query.
    let mut append_at = None;
    let mut ropes: Vec<(usize, usize)> = Vec::new();
    for (which, &(_, at)) in split.iter().enumerate() {
        // A rotary embedding reads its input in several of its nodes.
        let readers: Vec<usize> = consumers[at].iter().map(|&c| if let Kind::Inner(to) = kinds[c] { to } else { c }).collect();
        let Some(&to) = readers.first().filter(|to| readers.iter().all(|r| r == *to)) else {
            return Err(format!("the heads at node {at} are read by several kernels"));
        };
        match &kinds[to] {
            Kind::Rope(rope) if rope.x == out(at) => ropes.push((which, to)),
            Kind::KvAppend(append) if append.value.1 == out(at) => append_at = Some((which, to)),
            _ => return Err(format!("the heads at node {at} go to node {to} ({})", nodes[to].op)),
        }
    }
    let (Some((value_at, append_node)), [r0, r1]) = (append_at, ropes.as_slice()) else {
        return Err("it has no cache append, or not two rotary embeddings".to_owned());
    };
    let Kind::KvAppend(append) = &kinds[append_node] else { return Err("it has no cache append".to_owned()) };
    let (key_rope, query_rope) = if append.key.1 == out(r0.1) { (r0, r1) } else { (r1, r0) };
    if append.key.1 != out(key_rope.1) || append.count != l {
        return Err("the append does not take the rotated key".to_owned());
    }
    if extras[value_at].1.is_some() {
        return Err("the value is normed".to_owned());
    }
    let (Kind::Rope(kr), Kind::Rope(qr)) = (&kinds[key_rope.1], &kinds[query_rope.1]) else {
        return Err("a rotary embedding is missing".to_owned());
    };
    // `unsqueeze`s merged into one another are the same operand.
    let rep = |r: Ref| match r {
        Ref::Node { node, output } => match kinds[node] {
            Kind::Same(first) => Ref::Node { node: first, output },
            _ => r,
        },
        _ => r,
    };
    if rep(kr.cos) != rep(qr.cos) || rep(kr.sin) != rep(qr.sin) {
        return Err("the key and the query are rotated by different angles".to_owned());
    }
    for rope in [kr, qr] {
        members.extend(&rope.inner);
    }
    members.extend([key_rope.1, query_rope.1]);
    members.extend(append_node - 3..=append_node);
    members.extend(&append.narrowed);

    // The attention over what the append returns.
    let at = only(query_rope.1)?;
    let node = &nodes[at];
    if node.op != "aten._scaled_dot_product_flash_attention_for_cpu.default" || node.args.len() < 3 {
        return Err(format!("the query goes to node {at} ({})", node.op));
    }
    let (key, value, grouped) = match &kinds[at] {
        Kind::GqaSdpa(g) => {
            members.extend(&g.inner);
            (Some(g.key), Some(g.value), true)
        }
        Kind::Plain => (value_of(node.args.get(1)), value_of(node.args.get(2)), false),
        _ => return Err("the attention is folded already".to_owned()),
    };
    // An in-place node's result is its receiver.
    if value_of(node.args.first()) != Some(out(query_rope.1)) || key != Some(out(append_node - 1)) || value != Some(out(append_node)) {
        return Err("the attention does not read the query and the appended caches".to_owned());
    }
    if node.kwargs.iter().any(|(name, _)| !matches!(name.as_str(), "dropout_p" | "is_causal" | "attn_mask" | "scale")) || node.args.len() > 5 {
        return Err("the attention has an argument the kernel does not know".to_owned());
    }
    fn literal<'a, 'py>(py: Python<'py>, a: Option<&'a Arg>) -> Result<Option<&'a Bound<'py, PyAny>>, String> {
        match a {
            None => Ok(None),
            Some(Arg::Literal(v)) if v.is_none(py) => Ok(None),
            Some(Arg::Literal(v)) => Ok(Some(v.bind(py))),
            Some(_) => Err("the attention has a computed option".to_owned()),
        }
    }
    let unread = |_: PyErr| "the attention has an option that is not a number".to_owned();
    let dropout = literal(py, arg_at(node, 3, "dropout_p"))?.map(|v| v.extract::<f64>()).transpose().map_err(unread)?;
    let is_causal = literal(py, arg_at(node, 4, "is_causal"))?.map(|v| v.extract::<bool>()).transpose().map_err(unread)?;
    let named = |name: &str| node.kwargs.iter().find(|(n, _)| n == name).map(|(_, a)| a);
    let scale = literal(py, named("scale"))?.map(|v| v.extract::<f64>()).transpose().map_err(unread)?;
    let mask = match named("attn_mask") {
        Some(Arg::Value(r)) => Some(*r),
        other => literal(py, other)?.map_or(Ok(None), |_| Err("the attention's mask is not a tensor".to_owned()))?,
    };
    if dropout.is_some_and(|p| p != 0.0) {
        return Err("the attention has dropout".to_owned());
    }
    members.push(at);

    // The heads merged again, the output projection and the first residual.
    let merge = only(at)?;
    let merged = match kinds[merge] {
        Kind::Inner(last) => last,
        _ => merge,
    };
    let Kind::ViewChain(chain) = &kinds[merged] else { return Err("the attention's heads are not merged by views".to_owned()) };
    let wide = shape(out(query_rope.1)).map_or(0, |s| s[1] * s[3]);
    let flat = [b, l, wide];
    let mut to_flat = false;
    let known = matches!(chain.steps.first(), Some(ViewStep::Transpose(1, 2)))
        && chain.steps[1..].iter().all(|step| match step {
            ViewStep::Contiguous => true,
            ViewStep::View(to) | ViewStep::Reshape(to) => {
                to_flat = true;
                *to == flat
            }
            ViewStep::Transpose(..) => false,
        });
    if !known || !to_flat || chain.source != out(at) {
        return Err("the attention's heads are merged another way".to_owned());
    }
    members.extend(&chain.inner);
    members.push(merged);
    let o = only(merged)?;
    let weight_o = linear(o, out(merged)).ok_or("the merged heads do not go to a plain projection")?;
    members.push(o);
    let residual = |node: usize, a: Ref, b: Ref| match kinds[node] {
        Kind::ResidualAdd(x, y) if (x, y) == (a, b) || (y, x) == (a, b) => Ok(()),
        _ => Err(format!("node {node} ({}) is not the residual sum", nodes[node].op)),
    };
    let mid = only(o)?;
    residual(mid, first.x, out(o))?;
    members.push(mid);

    // The second norm and the gated MLP.
    let norm2 = consumers[mid]
        .iter()
        .find_map(|&c| match kinds[c] {
            Kind::Inner(to) if matches!(kinds[to], Kind::RmsNorm(_)) => Some(to),
            _ => None,
        })
        .ok_or("the first residual is not normed")?;
    let Kind::RmsNorm(second) = &kinds[norm2] else { return Err("the first residual is not normed".to_owned()) };
    if second.x != out(mid) {
        return Err("the second norm reads something else".to_owned());
    }
    members.extend(second.inner);
    members.push(norm2);
    let [m0, m1] = consumers[norm2].as_slice() else { return Err("the second norm is not read by two projections".to_owned()) };
    let act = match kinds[only(*m0)?] {
        Kind::Inner(to) => to,
        _ => only(*m0)?,
    };
    let Kind::SiluMul(silu) = &kinds[act] else { return Err("the MLP is not silu(gate) * up".to_owned()) };
    let (gate, up) = if silu.gate == out(*m0) { (*m0, *m1) } else { (*m1, *m0) };
    if silu.gate != out(gate) || silu.up != out(up) || only(gate)? != silu.silu || only(up)? != act {
        return Err("the MLP is not silu(gate) * up".to_owned());
    }
    let weight_gate = linear(gate, out(norm2)).ok_or("the gate projection has a bias or another input")?;
    let weight_up = linear(up, out(norm2)).ok_or("the up projection has a bias or another input")?;
    let down = only(act)?;
    let weight_down = linear(down, out(act)).ok_or("the down projection has a bias or another input")?;
    let last = only(down)?;
    residual(last, out(mid), out(down))?;
    members.extend([gate, silu.silu, up, act, down, last]);

    members.sort_unstable();
    members.dedup();
    if members.last() != Some(&last) {
        return Err("its last sum is not its last node".to_owned());
    }
    let inside = |node: usize| members.binary_search(&node).is_ok();
    // The length and the caches as the append's in-place nodes hand them on: a
    // prompt that starts a cache returns them. A reader between the layer's
    // nodes is refused below, since a write reaches what it reads.
    let mut receivers = Vec::new();
    let in_place = [(append_node - 2, append.length), (append_node - 1, append.key.0), (append_node, append.value.0)];
    for &member in &members[..members.len() - 1] {
        if returned[member] || consumers[member].iter().any(|&c| !inside(c)) {
            if let Some(&receiver) = in_place.iter().find(|(node, _)| *node == member) {
                receivers.push(receiver);
                continue;
            }
            return Err(format!("node {member} ({}) is read outside the layer", nodes[member].op));
        }
    }
    let mut operands = Vec::new();
    for between in (members[0]..last).filter(|&i| !inside(i)) {
        // A cache made on the spot: it reads nothing, and whatever reads or
        // writes it is the layer, comes after it, or is refused here in turn.
        if nodes[between].op == "aten.zeros.default" && nodes[between].args.iter().chain(nodes[between].kwargs.iter().map(|(_, a)| a)).all(|a| value_of(Some(a)).is_none()) {
            continue;
        }
        if !CSE_OPS.contains(&nodes[between].op.as_str()) {
            return Err(format!("node {between} ({}) lies between its nodes", nodes[between].op));
        }
        operands.clear();
        operands.extend(nodes[between].args.iter().chain(nodes[between].kwargs.iter().map(|(_, a)| a)).filter_map(|a| value_of(Some(a))));
        if root_written(out(between)) || operands.iter().any(|&r| root_written(r)) {
            return Err(format!("a write may reach node {between} ({}), which lies between its nodes", nodes[between].op));
        }
    }
    let views = members
        .iter()
        .map(|&m| match &kinds[m] {
            Kind::ViewChain(chain) => chain.steps.len() as u64,
            Kind::ResidualAdd(..) | Kind::ViewOnly => 1,
            _ => 0,
        })
        .sum();
    let weight = |which: usize| split[which].0;
    let layer = Layer {
        members: Vec::with_capacity(members.len()),
        x: first.x,
        norms: [(first.weight, first.eps, first.power), (second.weight, second.eps, second.power)],
        head_norms: [extras[query_rope.0].1, extras[key_rope.0].1],
        biases: [extras[query_rope.0].0, extras[key_rope.0].0, extras[value_at].0],
        weights: [weight(query_rope.0), weight(key_rope.0), weight(value_at), weight_o, weight_gate, weight_up, weight_down],
        cos: qr.cos,
        sin: qr.sin,
        length: append.length,
        step: append.step,
        key: append.key.0,
        value: append.value.0,
        mask,
        scale,
        is_causal: is_causal.unwrap_or(false),
        head_dim,
        views,
        grouped,
        receivers,
    };
    Ok(Some((members, layer)))
}

/// The caches behind the attention at `at`, `Ok(None)` when neither operand is
/// a grouped-query repeat (nothing to do, nothing to report), or why not.
///
/// A repeat is `u = unsqueeze(c, 2)` (through full-range slices or aliases),
/// `e = expand(u, [b, hk, r, s, d])`, `k = reshape(e, [b, hk * r, s, d])`: head
/// `h` of `k` is head `h / r` of `c`, the rule the attention kernel applies
/// itself when handed `c`. Each chain node must be read only by the next, and
/// no node may write between the chain's first node and the attention, since
/// the copy would have frozen the cache at the chain and `c` is read later.
fn match_gqa_sdpa(
    py: Python<'_>,
    trace: &PyCaptureTrace,
    consumers: &[Vec<usize>],
    returned: &[bool],
    kinds: &[Kind],
    at: usize,
) -> Result<Option<GqaSdpa>, String> {
    let nodes = &trace.nodes;
    let shape = |r: Ref| trace.meta_of(r).map(|m| m.shape.clone());
    // `Ok(None)`: this operand is not a repeat at all.
    let chain = |operand: Ref, reader: usize| -> Result<Option<(Ref, Vec<usize>)>, String> {
        let Ref::Node { node: k, output: 0 } = operand else { return Ok(None) };
        if !matches!(nodes[k].op.as_str(), "aten.reshape.default" | "aten._unsafe_view.default" | "aten.view.default") {
            return Ok(None);
        }
        let Some(Ref::Node { node: e, output: 0 }) = value_of(arg_at(&nodes[k], 0, "self")) else { return Ok(None) };
        if nodes[e].op != "aten.expand.default" {
            return Ok(None);
        }
        let mut folded = vec![k, e];
        let mut at_node = value_of(arg_at(&nodes[e], 0, "self")).ok_or("the expand has no tensor operand")?;
        let mut saw_unsqueeze = false;
        let source = loop {
            let Ref::Node { node: u, output: 0 } = at_node else { break at_node };
            let op = nodes[u].op.as_str();
            let full_slice = op == "aten.slice.Tensor"
                && shape(at_node).is_some()
                && value_of(arg_at(&nodes[u], 0, "self")).and_then(shape) == shape(at_node);
            if op == "aten.unsqueeze.default" && !saw_unsqueeze {
                if int_arg(py, arg_at(&nodes[u], 1, "dim")) != Some(2) {
                    return Err(format!("unsqueeze node {u} is not at dim 2"));
                }
                saw_unsqueeze = true;
            } else if !(full_slice || op == "aten.alias.default") {
                break at_node;
            }
            folded.push(u);
            at_node = value_of(arg_at(&nodes[u], 0, "self")).ok_or("a repeat link has no tensor operand")?;
        };
        if !saw_unsqueeze {
            return Err(format!("the expand at node {e} does not repeat an unsqueezed cache"));
        }
        folded.sort_unstable();
        // Each link read only by the next one, the last by the attention.
        for &f in &folded {
            if returned[f] || !matches!(kinds[f], Kind::Plain) {
                return Err(format!("repeat node {f} is returned or already folded"));
            }
            let next = consumers[f].as_slice();
            if next.len() != 1 || !(folded.contains(&next[0]) || next[0] == reader) {
                return Err(format!("repeat node {f} is read outside its chain"));
            }
        }
        let (Some(c), Some(es), Some(ks)) = (shape(source), shape(Ref::Node { node: e, output: 0 }), shape(operand)) else {
            return Err("a repeat link is not a recorded tensor".to_owned());
        };
        let ok = c.len() == 4
            && es.len() == 5
            && ks.len() == 4
            && es == vec![c[0], c[1], es[2], c[2], c[3]]
            && ks == vec![c[0], c[1] * es[2], c[2], c[3]];
        if !ok {
            return Err(format!("the repeat {c:?} -> {es:?} -> {ks:?} is not a head repeat"));
        }
        if let Some(w) = (folded[0]..reader).find(|&i| {
            is_mutating(&nodes[i].op) || MUTATES_WITHOUT_UNDERSCORE.contains(&nodes[i].op.as_str())
        }) {
            return Err(format!("node {w} ({}) writes between the repeat and the attention", nodes[w].op));
        }
        Ok(Some((source, folded)))
    };
    // Positional only: the replay swaps arguments 1 and 2.
    if nodes[at].args.len() < 3 {
        return Ok(None);
    }
    let (Some(key), Some(value)) = (value_of(arg_at(&nodes[at], 1, "key")), value_of(arg_at(&nodes[at], 2, "value"))) else {
        return Ok(None);
    };
    // A `float16` cache under a repeat or read as it is: `_to_copy(cache, float32)`, for this attention only.
    let widened = |operand: Ref, found: Option<(Ref, Vec<usize>)>| -> (Option<(Ref, Vec<usize>)>, bool) {
        let (source, inner) = found.clone().unwrap_or((operand, Vec::new()));
        let Ref::Node { node: to, output: 0 } = source else { return (found, false) };
        let half = |r: &Ref| trace.meta_of(*r).is_some_and(|m| m.dtype == TorchDType::Float16 && m.device.starts_with("cpu"));
        let Some(cache) = converted(py, &nodes[to], TorchDType::Float32).filter(half) else { return (found, false) };
        let next = inner.first().copied().unwrap_or(at);
        if returned[to] || consumers[to] != [next] || !matches!(kinds[to], Kind::Plain) || (to..at).any(|i| writes_somewhere(&nodes[i].op)) {
            return (found, false);
        }
        (Some((cache, [vec![to], inner].concat())), true)
    };
    let ((key_chain, key_half), (value_chain, value_half)) = (widened(key, chain(key, at)?), widened(value, chain(value, at)?));
    let (Some((key, mut inner)), Some((value, more))) = (key_chain, value_chain) else {
        return Ok(None);
    };
    if key_half != value_half {
        return Err("only one of the two caches is float16".to_owned());
    }
    for (name, r) in [("key", key), ("value", value)] {
        match trace.meta_of(r) {
            Some(m) if (m.dtype == TorchDType::Float32 || key_half) && m.device.starts_with("cpu") => {}
            // On `mps` the attention op takes the grouped caches as they are
            // too: the fused Metal kernel indexes key/value heads by group
            // (`sdpa_metal`), and the unfused branch repeats them itself
            // (#536: the prefill's 60 repeat copies a forward).
            Some(m) if m.device.starts_with("mps") => {}
            Some(m) => return Err(format!("the {name} cache is torch.{} on {}", m.dtype.name(), m.device)),
            None => return Err(format!("the {name} cache is not a recorded tensor")),
        }
    }
    inner.extend(more);
    inner.sort_unstable();
    Ok(Some(GqaSdpa { inner, key, value, half: key_half }))
}

/// Devices the fused kernels run on: the host's, and `mps` (`fused_metal`).
fn fused_device(label: &str) -> bool {
    label.starts_with("cpu") || (cfg!(target_vendor = "apple") && label.starts_with("mps"))
}

fn int_arg(py: Python<'_>, a: Option<&Arg>) -> Option<i64> {
    match a {
        Some(Arg::Literal(v)) => v.bind(py).extract::<i64>().ok(),
        _ => None,
    }
}

/// The cache append whose positions node `p` makes: `Ok(None)` when `p` and the
/// three nodes after it are not one, or why a likely one is not taken.
///
/// The four have to be next to each other. Then nothing can read a cache or the
/// length between two of the writes, and running all of them at the last is the
/// recorded order.
fn match_kv_append(
    py: Python<'_>,
    trace: &PyCaptureTrace,
    consumers: &[Vec<usize>],
    returned: &[bool],
    kinds: &[Kind],
    p: usize,
) -> Result<Option<KvAppend>, String> {
    let Some(run) = trace.nodes.get(p..p + 4) else { return Ok(None) };
    let ops = ["aten.add.Tensor", "aten.add_.Scalar", "aten.index_copy_.default", "aten.index_copy_.default"];
    if !run.iter().zip(ops).all(|(node, op)| node.op == op) || !kinds[p..p + 4].iter().all(|k| matches!(k, Kind::Plain)) {
        return Ok(None);
    }
    let tensor = |node: usize, index: usize, name: &str| value_of(arg_at(&run[node], index, name));
    let (Some(range), Some(length)) = (node_of(arg_at(&run[0], 0, "self")), tensor(0, 1, "other")) else {
        return Ok(None);
    };
    let range = &trace.nodes[range];
    if range.op != "aten.arange.default" || tensor(1, 0, "self") != Some(length) || arity(&run[0]) != 2 {
        return Ok(None);
    }
    let (Some(count), Some(step)) = (int_arg(py, arg_at(range, 0, "end")), int_arg(py, arg_at(&run[1], 1, "other"))) else {
        return Err("its length or its step is not a recorded integer".to_owned());
    };
    let count = usize::try_from(count).map_err(|_| "its length is negative".to_owned())?;
    if count == 0 || arity(&run[1]) != 2 {
        return Err("it writes nothing, or the step has an alpha".to_owned());
    }
    if returned[p] || consumers[p] != [p + 2, p + 3] {
        return Err("its positions are read by something else".to_owned());
    }
    let here = Ref::Node { node: p, output: 0 };
    let mut writes = Vec::with_capacity(2);
    let mut narrowed = Vec::new();
    for node in [2, 3] {
        if arity(&run[node]) != 4 || int_arg(py, arg_at(&run[node], 1, "dim")) != Some(2) || tensor(node, 2, "index") != Some(here) {
            return Err(format!("node {} does not write those positions of dim 2", p + node));
        }
        let (Some(cache), Some(source)) = (tensor(node, 0, "self"), tensor(node, 3, "source")) else {
            return Err(format!("node {} does not write a tensor to a tensor", p + node));
        };
        let half = |r: Ref| trace.meta_of(r).is_some_and(|m| m.dtype == TorchDType::Float16);
        let source = if half(cache) {
            let (from, nodes) = match_narrowing(py, trace, consumers, returned, kinds, source, p + node)?;
            narrowed.extend(nodes);
            from
        } else {
            source
        };
        for r in [cache, source] {
            match trace.meta_of(r) {
                Some(m) if (m.dtype == TorchDType::Float32 || r == cache && half(cache)) && m.device.starts_with("cpu") && m.shape.len() == 4 => {}
                Some(m) => return Err(format!("an operand is torch.{}{:?} on {}", m.dtype.name(), m.shape, m.device)),
                None => return Err("an operand is not a recorded tensor".to_owned()),
            }
        }
        writes.push((cache, source));
    }
    // A write that reads the length, or what the first write returns, would see
    // it before the others have run.
    let inside = |r: Ref| r == length || matches!(r, Ref::Node { node, .. } if node >= p);
    if writes.iter().any(|&(cache, source)| inside(cache) || inside(source)) {
        return Err("a write reads what another node of the append makes".to_owned());
    }
    narrowed.sort_unstable();
    if narrowed.len() % 4 != 0 {
        return Err("one cache is float16, the other is not".to_owned());
    }
    // What is narrowed is read at the append now, and no longer where it was.
    if let Some(w) = narrowed.first().and_then(|&first| (first..p).find(|&i| writes_somewhere(&trace.nodes[i].op))) {
        return Err(format!("node {w} writes between the narrowing and the append"));
    }
    Ok(Some(KvAppend {
        length,
        step,
        count,
        key: writes[0],
        value: writes[1],
        length_read: returned[p + 1] || !consumers[p + 1].is_empty(),
        key_read: returned[p + 2] || !consumers[p + 2].is_empty(),
        narrowed,
    }))
}

fn writes_somewhere(op: &str) -> bool {
    is_mutating(op) || MUTATES_WITHOUT_UNDERSCORE.contains(&op)
}

/// `node`'s operand, if `node` is `_to_copy(operand, dtype)` and changes nothing else.
fn converted(py: Python<'_>, node: &Node, dtype: TorchDType) -> Option<Ref> {
    let nothing = |a: &Arg| matches!(a, Arg::Literal(v) if v.is_none(py));
    let known = node.op == "aten._to_copy.default"
        && node.args.len() == 1
        && node.kwargs.iter().all(|(name, a)| name == "dtype" || nothing(a))
        && matches!(node.outputs.first(), Some(Slot::Tensor(m)) if m.dtype == dtype);
    known.then(|| value_of(node.args.first())).flatten()
}

/// What goes into a `float16` cache is `_to_copy(clamp(x, -65504, 65504), float16)`, which is what
/// `aten::kv_append_f32` makes of `x` itself: `x`, the clamp and the conversion, or why not.
fn match_narrowing(
    py: Python<'_>,
    trace: &PyCaptureTrace,
    consumers: &[Vec<usize>],
    returned: &[bool],
    kinds: &[Kind],
    source: Ref,
    reader: usize,
) -> Result<(Ref, [usize; 2]), String> {
    let not = || "a float16 cache is written in another way than clamped and converted".to_owned();
    let nodes = &trace.nodes;
    let Ref::Node { node: to, output: 0 } = source else { return Err(not()) };
    let Some(Ref::Node { node: clamp, output: 0 }) = converted(py, &nodes[to], TorchDType::Float16) else { return Err(not()) };
    let limit = |index: usize, name: &str| match arg_at(&nodes[clamp], index, name) {
        Some(Arg::Literal(v)) => v.bind(py).extract::<f64>().ok(),
        _ => None,
    };
    let most = f64::from(crate::reduced::MOST_F16);
    if nodes[clamp].op != "aten.clamp.default" || limit(1, "min") != Some(-most) || limit(2, "max") != Some(most) {
        return Err(not());
    }
    for (node, next) in [(clamp, to), (to, reader)] {
        if returned[node] || consumers[node] != [next] || !matches!(kinds[node], Kind::Plain) {
            return Err(format!("node {node} of what a float16 cache is given is read elsewhere"));
        }
    }
    let x = value_of(arg_at(&nodes[clamp], 0, "self")).ok_or_else(not)?;
    Ok((x, [clamp, to]))
}

struct FoundRope {
    plan: Rope,
    last: usize,
}

/// The rotary embedding around the `neg` at `ng`, or why not.
fn match_rope(
    py: Python<'_>,
    trace: &PyCaptureTrace,
    consumers: &[Vec<usize>],
    returned: &[bool],
    kinds: &[Kind],
    ng: usize,
) -> Result<FoundRope, String> {
    let nodes = &trace.nodes;
    let sole = |from: usize, want: &str| -> Result<usize, String> {
        if returned[from] {
            return Err(format!("the trace returns the result of node {from}"));
        }
        match consumers[from].as_slice() {
            [one] if nodes[*one].op == want && matches!(kinds[*one], Kind::Plain) => Ok(*one),
            [one] if nodes[*one].op == want => Err(format!("node {one} is already folded")),
            [one] => Err(format!("node {from} is read by {} ({one}), not {want}", nodes[*one].op)),
            many => Err(format!("node {from} is read by {} nodes, not one {want}", many.len())),
        }
    };
    let int = |a: Option<&Arg>| -> Option<i64> {
        match a {
            Some(Arg::Literal(v)) => v.bind(py).extract::<i64>().ok(),
            _ => None,
        }
    };
    // `slice(x, -1, start, end, 1)` over the last dim, as `(x, start, end)` resolved against it.
    let last_dim_slice = |i: usize| -> Result<(Ref, usize, usize), String> {
        let node = &nodes[i];
        if node.op != "aten.slice.Tensor" || !matches!(kinds[i], Kind::Plain) {
            return Err(format!("node {i} is {}, not a plain aten.slice.Tensor", node.op));
        }
        let x = value_of(arg_at(node, 0, "self")).ok_or("a slice has no tensor operand")?;
        let shape = &trace.meta_of(x).ok_or("a slice reads no recorded tensor")?.shape;
        let rank = shape.len() as i64;
        let dim = int(arg_at(node, 1, "dim")).unwrap_or(0);
        if rank == 0 || (dim != -1 && dim != rank - 1) {
            return Err(format!("slice node {i} is not over the last dim"));
        }
        let extent = shape[shape.len() - 1] as i64;
        let clamp = |v: i64| -> i64 { if v < 0 { (v + extent).max(0) } else { v.min(extent) } };
        let start = clamp(int(arg_at(node, 2, "start")).unwrap_or(0));
        let end = clamp(int(arg_at(node, 3, "end")).unwrap_or(extent));
        if int(arg_at(node, 4, "step")).unwrap_or(1) != 1 {
            return Err(format!("slice node {i} has a step"));
        }
        Ok((x, start as usize, end as usize))
    };
    let x2 = node_of(arg_at(&nodes[ng], 0, "self")).ok_or("the neg does not read a node")?;
    let (x, lo2, hi2) = last_dim_slice(x2)?;
    if sole(x2, "aten.neg.default")? != ng {
        return Err(format!("slice node {x2} is not read by the neg"));
    }
    let cat = sole(ng, "aten.cat.default")?;
    let x1 = match arg_at(&nodes[cat], 0, "tensors") {
        Some(Arg::List(items)) | Some(Arg::Tuple(items)) => match items.as_slice() {
            [first, second] if node_of(Some(first)) == Some(ng) => {
                node_of(Some(second)).ok_or("the cat's second operand is not a node")?
            }
            _ => return Err(format!("cat node {cat} is not cat([neg, x1])")),
        },
        _ => return Err(format!("cat node {cat} has no tensor list")),
    };
    let (x_again, lo1, hi1) = last_dim_slice(x1)?;
    if x_again != x {
        return Err("the two halves are slices of different tensors".to_owned());
    }
    if sole(x1, "aten.cat.default")? != cat {
        return Err(format!("slice node {x1} is not read by the cat"));
    }
    let extent = *trace.meta_of(x).and_then(|m| m.shape.last()).ok_or("x has no last dim")?;
    let rank = trace.meta_of(x).map(|m| m.shape.len()).unwrap_or(0) as i64;
    let cat_dim = int(arg_at(&nodes[cat], 1, "dim")).unwrap_or(0);
    if cat_dim != -1 && cat_dim != rank - 1 {
        return Err(format!("cat node {cat} is not over the last dim"));
    }
    let half = extent / 2;
    if extent % 2 != 0 || (lo1, hi1, lo2, hi2) != (0, half, half, extent) {
        return Err(format!(
            "the halves are [{lo1}:{hi1}] and [{lo2}:{hi2}] of {extent}, not [0:{half}] and [{half}:{extent}]"
        ));
    }
    let other_of = |m: usize, mine: Ref| -> Option<Ref> {
        let (a, b) = (value_of(arg_at(&nodes[m], 0, "self")), value_of(arg_at(&nodes[m], 1, "other")));
        if arity(&nodes[m]) != 2 {
            None
        } else if a == Some(mine) {
            b
        } else if b == Some(mine) {
            a
        } else {
            None
        }
    };
    let m2 = sole(cat, "aten.mul.Tensor")?;
    let sin = other_of(m2, Ref::Node { node: cat, output: 0 })
        .ok_or_else(|| format!("product node {m2} does not multiply the cat by a tensor"))?;
    let add = sole(m2, "aten.add.Tensor")?;
    if arity(&nodes[add]) != 2 {
        return Err(format!("add node {add} has an alpha"));
    }
    let m1_ref = other_of(add, Ref::Node { node: m2, output: 0 })
        .ok_or_else(|| format!("add node {add} does not add the rotated product to a tensor"))?;
    let Ref::Node { node: m1, output: 0 } = m1_ref else {
        return Err(format!("add node {add} adds the rotated product to something that is not a product"));
    };
    if nodes[m1].op != "aten.mul.Tensor" || !matches!(kinds[m1], Kind::Plain) {
        return Err(format!("node {m1} is {}, not a plain aten.mul.Tensor", nodes[m1].op));
    }
    if sole(m1, "aten.add.Tensor")? != add {
        return Err(format!("product node {m1} is not read by the add"));
    }
    let cos = other_of(m1, x).ok_or_else(|| format!("product node {m1} does not multiply x by a tensor"))?;
    for (name, reference) in [("x", x), ("cos", cos), ("sin", sin)] {
        match trace.meta_of(reference) {
            Some(meta) if meta.dtype == TorchDType::Float32 && fused_device(&meta.device) => {
                if meta.shape.len() != 4 {
                    return Err(format!("the {name} is {}-D, and the fused kernel takes 4-D", meta.shape.len()));
                }
            }
            Some(meta) => {
                return Err(format!(
                    "the {name} is torch.{} on {}, and the fused kernel takes float32 on the host",
                    meta.dtype.name(),
                    meta.device
                ))
            }
            None => return Err(format!("the {name} is not a recorded tensor")),
        }
    }
    let mut inner = vec![x1, x2, ng, cat, m1, m2];
    inner.sort_unstable();
    Ok(FoundRope { plan: Rope { inner, x, cos, sin }, last: add })
}

struct FoundSilu {
    plan: SiluMul,
    last: usize,
}

fn match_silu_mul(
    trace: &PyCaptureTrace,
    consumers: &[Vec<usize>],
    returned: &[bool],
    kinds: &[Kind],
    sl: usize,
) -> Result<FoundSilu, String> {
    let nodes = &trace.nodes;
    if returned[sl] {
        return Err(format!("the trace returns the result of node {sl}"));
    }
    let m = match consumers[sl].as_slice() {
        [one] if nodes[*one].op == "aten.mul.Tensor" => *one,
        [one] => return Err(format!("node {sl} is read by {} ({one}), not aten.mul.Tensor", nodes[*one].op)),
        many => return Err(format!("node {sl} is read by {} nodes, not one aten.mul.Tensor", many.len())),
    };
    if !matches!(kinds[m], Kind::Plain) || arity(&nodes[m]) != 2 {
        return Err(format!("product node {m} is already folded or has more than two operands"));
    }
    let gate = value_of(arg_at(&nodes[sl], 0, "self")).ok_or("silu has no tensor operand")?;
    let (a, b) = (arg_at(&nodes[m], 0, "self"), arg_at(&nodes[m], 1, "other"));
    let (up, silu_first) = if node_of(a) == Some(sl) {
        (value_of(b), true)
    } else if node_of(b) == Some(sl) {
        (value_of(a), false)
    } else {
        (None, true)
    };
    let up = up.ok_or_else(|| format!("product node {m} does not multiply the silu by a tensor"))?;
    if up == (Ref::Node { node: sl, output: 0 }) {
        return Err(format!("product node {m} multiplies the silu by itself"));
    }
    for (name, reference) in [("gate", gate), ("up", up)] {
        match trace.meta_of(reference) {
            Some(meta) if meta.dtype == TorchDType::Float32 && fused_device(&meta.device) => {}
            Some(meta) => {
                return Err(format!(
                    "the {name} is torch.{} on {}, and the fused kernel takes float32 on the host",
                    meta.dtype.name(),
                    meta.device
                ))
            }
            None => return Err(format!("the {name} is not a recorded tensor")),
        }
    }
    match (trace.meta_of(gate), trace.meta_of(up)) {
        (Some(g), Some(u)) if g.shape != u.shape => {
            return Err(format!("the gate {:?} and the up {:?} differ in shape", g.shape, u.shape))
        }
        _ => {}
    }
    Ok(FoundSilu { plan: SiluMul { silu: sl, gate, up, silu_first }, last: m })
}

struct Found {
    plan: RmsNorm,
    last: usize,
}

fn match_rms_norm(
    py: Python<'_>,
    trace: &PyCaptureTrace,
    consumers: &[Vec<usize>],
    returned: &[bool],
    p: usize,
) -> Result<Found, String> {
    let nodes = &trace.nodes;
    let sole = |from: usize, want: &str| -> Result<usize, String> {
        if returned[from] {
            return Err(format!("the trace returns the result of node {from}"));
        }
        match consumers[from].as_slice() {
            [one] if nodes[*one].op == want => Ok(*one),
            [one] => Err(format!("node {from} is read by {} ({one}), not {want}", nodes[*one].op)),
            many => Err(format!("node {from} is read by {} nodes, not one {want}", many.len())),
        }
    };
    let x = value_of(arg_at(&nodes[p], 0, "self")).ok_or("pow has no tensor operand")?;

    let m = sole(p, "aten.mean.dim")?;
    if node_of(arg_at(&nodes[m], 0, "self")) != Some(p) {
        return Err(format!("mean node {m} does not read the pow"));
    }
    let dim_is_last = match arg_at(&nodes[m], 1, "dim") {
        Some(Arg::Tuple(items)) | Some(Arg::List(items)) => match items.as_slice() {
            [Arg::Literal(d)] => d.bind(py).extract::<i64>().map(|d| d == -1).unwrap_or(false),
            _ => false,
        },
        _ => false,
    };
    let keepdim = match arg_at(&nodes[m], 2, "keepdim") {
        Some(Arg::Literal(k)) => k.bind(py).extract::<bool>().unwrap_or(false),
        _ => false,
    };
    if !dim_is_last || !keepdim || arity(&nodes[m]) != 3 {
        return Err(format!("mean node {m} is not mean(-1, keepdim=True)"));
    }

    let a = sole(m, "aten.add.Scalar")?;
    if node_of(arg_at(&nodes[a], 0, "self")) != Some(m) || arity(&nodes[a]) != 2 {
        return Err(format!("add node {a} is not add(mean, scalar) without alpha"));
    }
    let eps = match arg_at(&nodes[a], 1, "other") {
        Some(Arg::Literal(e)) => {
            let bound = e.bind(py);
            if bound.is_instance_of::<pyo3::types::PyFloat>() {
                bound.extract::<f64>().ok()
            } else {
                None
            }
        }
        _ => None,
    }
    .ok_or_else(|| format!("add node {a} adds something other than a Python float"))?;

    let power = matches!(consumers[a].as_slice(), [one] if nodes[*one].op == "aten.pow.Tensor_Scalar");
    let rs = sole(a, if power { "aten.pow.Tensor_Scalar" } else { "aten.rsqrt.default" })?;
    if power {
        match arg_at(&nodes[rs], 1, "exponent") {
            Some(Arg::Literal(e)) if e.bind(py).extract::<f64>().is_ok_and(|e| e == -0.5) => {}
            _ => return Err(format!("pow node {rs} is not pow(mean, -0.5)")),
        }
    }
    if node_of(arg_at(&nodes[rs], 0, "self")) != Some(a) {
        return Err(format!("rsqrt node {rs} does not read the add"));
    }

    let m1 = sole(rs, "aten.mul.Tensor")?;
    let (s1, o1) = (arg_at(&nodes[m1], 0, "self"), arg_at(&nodes[m1], 1, "other"));
    let reads_x = (node_of(o1) == Some(rs) && value_of(s1) == Some(x))
        || (node_of(s1) == Some(rs) && value_of(o1) == Some(x));
    if !reads_x || arity(&nodes[m1]) != 2 {
        return Err(format!("product node {m1} is not x * rsqrt(...) over the pow's own input"));
    }

    let m2 = sole(m1, "aten.mul.Tensor")?;
    let (s2, o2) = (arg_at(&nodes[m2], 0, "self"), arg_at(&nodes[m2], 1, "other"));
    if arity(&nodes[m2]) != 2 {
        return Err(format!("product node {m2} has more than two operands"));
    }
    let (weight, weight_first) = if node_of(o2) == Some(m1) {
        (value_of(s2), true)
    } else if node_of(s2) == Some(m1) {
        (value_of(o2), false)
    } else {
        (None, false)
    };
    let weight = weight.ok_or_else(|| format!("product node {m2} does not scale the normalised value by a tensor"))?;

    for (name, reference) in [("input", x), ("weight", weight)] {
        match trace.meta_of(reference) {
            Some(meta) if meta.dtype == TorchDType::Float32 && fused_device(&meta.device) => {}
            Some(meta) => {
                return Err(format!(
                    "the {name} is torch.{} on {}, and the fused kernel takes float32 on the host",
                    meta.dtype.name(),
                    meta.device
                ))
            }
            None => return Err(format!("the {name} is not a recorded tensor")),
        }
    }
    Ok(Found {
        plan: RmsNorm { inner: [p, m, a, rs, m1], x, weight, eps, power, weight_first },
        last: m2,
    })
}

/// Counters a replay keeps (`torch._C._capture_replay_counters()`): the number
/// of operators issued through the dispatcher, without it as a view, and as a
/// fused kernel, since the last reset. A decode step's node count after
/// fusion is these three added.
static REPLAY_DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPLAY_VIEW_ONLY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPLAY_FUSED_RMS_NORM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPLAY_FUSED_SILU_MUL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPLAY_FUSED_ROPE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPLAY_FUSED_KV_APPEND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPLAY_GQA_SDPA: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPLAY_SAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Runs of `float32` steps (`Kind::Run`) that ran as one kernel.
static REPLAY_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPLAY_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPLAY_QUANTIZED_LINEAR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPLAY_FUSED_FALLBACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPLAY_NARROW_MASKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPLAY_VIEW_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPLAY_FALLBACK_REASONS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// A recorded `view` that had to copy (`aten::Unviewable::CopyInReplay`).
pub(crate) fn note_view_copy() {
    REPLAY_VIEW_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

fn note_fallback(reason: &str) {
    REPLAY_FUSED_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut reasons = REPLAY_FALLBACK_REASONS.lock().unwrap_or_else(|e| e.into_inner());
    if reasons.len() < 16 && !reasons.iter().any(|r| r == reason) {
        reasons.push(reason.to_owned());
    }
}

/// A run's steps are counted where they are counted when they run apart.
fn count_step(step: &Step) {
    let (counter, by) = match &step.op {
        Op::RmsNorm(..) => (&REPLAY_FUSED_RMS_NORM, 1),
        Op::Linear(..) => (&REPLAY_QUANTIZED_LINEAR, 1),
        Op::Rope(..) => (&REPLAY_FUSED_ROPE, 1),
        Op::Views(_, views) => (&REPLAY_VIEW_ONLY, views.len() as u64),
        Op::Same(_) => (&REPLAY_SAME, 1),
        _ => return,
    };
    counter.fetch_add(by, std::sync::atomic::Ordering::Relaxed);
}

/// The steps inside one kernel in the replay's profile
/// (`_C._capture_replay_profile`): each `lap` adds the time since the one
/// before under its own name. Reads no clock while the profile is off.
pub(crate) struct Laps(Option<std::time::Instant>);

impl Laps {
    pub(crate) fn begin() -> Self {
        Laps(REPLAY_PROFILE.load(std::sync::atomic::Ordering::Relaxed).then(std::time::Instant::now))
    }

    pub(crate) fn lap(&mut self, step: &str) {
        if let Some(started) = self.0 {
            profile_add(step, started);
            self.0 = Some(std::time::Instant::now());
        }
    }
}

fn profile_add(op: &str, started: std::time::Instant) {
    // `TORCHNATIVE_REPLAY_PROFILE_SYNC=1`: drain the Metal queue after every
    // node, so a row is the node's device time and not only its enqueue
    // (#536, the `mps` prefill). Slows the replay; for diagnosis only.
    #[cfg(target_vendor = "apple")]
    {
        static SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SYNC.get_or_init(|| matches!(std::env::var("TORCHNATIVE_REPLAY_PROFILE_SYNC").as_deref(), Ok("1"))) {
            let _ = crate::device::shim_metal_synchronize();
        }
    }
    let spent = started.elapsed().as_nanos() as u64;
    let mut table = REPLAY_PROFILE_TABLE.lock().unwrap_or_else(|e| e.into_inner());
    let row = table.entry(op.to_owned()).or_insert((0, 0));
    row.0 += 1;
    row.1 += spent;
}

#[pyfunction]
#[pyo3(name = "_capture_replay_counters")]
#[pyo3(signature = (reset = false))]
fn capture_replay_counters<'py>(py: Python<'py>, reset: bool) -> PyResult<Bound<'py, PyDict>> {
    use std::sync::atomic::Ordering::Relaxed;
    let take = |counter: &std::sync::atomic::AtomicU64| {
        if reset { counter.swap(0, Relaxed) } else { counter.load(Relaxed) }
    };
    let out = PyDict::new(py);
    out.set_item("dispatched", take(&REPLAY_DISPATCHES))?;
    out.set_item("view_only", take(&REPLAY_VIEW_ONLY))?;
    out.set_item("fused_rms_norm", take(&REPLAY_FUSED_RMS_NORM))?;
    out.set_item("fused_silu_mul", take(&REPLAY_FUSED_SILU_MUL))?;
    out.set_item("fused_rope", take(&REPLAY_FUSED_ROPE))?;
    out.set_item("fused_kv_append", take(&REPLAY_FUSED_KV_APPEND))?;
    out.set_item("gqa_sdpa", take(&REPLAY_GQA_SDPA))?;
    out.set_item("same", take(&REPLAY_SAME))?;
    out.set_item("view_copies", take(&REPLAY_VIEW_COPIES))?;
    out.set_item("narrow_masks", take(&REPLAY_NARROW_MASKS))?;
    out.set_item("quantized_linear", take(&REPLAY_QUANTIZED_LINEAR))?;
    // Whole layers; their parts are in the counts above too.
    out.set_item("decoder_layers", take(&REPLAY_LAYERS))?;
    out.set_item("float_runs", take(&REPLAY_RUNS))?;
    // Of those, the ones that took one token through kept memory (issue #609).
    out.set_item("one_token_layers", take(&crate::decoder_layer::ONE_TOKEN))?;
    out.set_item("fused_fallbacks", take(&REPLAY_FUSED_FALLBACKS))?;
    let mut reasons = REPLAY_FALLBACK_REASONS.lock().unwrap_or_else(|e| e.into_inner());
    out.set_item("fallback_reasons", PyList::new(py, reasons.iter())?)?;
    if reset {
        reasons.clear();
    }
    Ok(out)
}

/// Live values during a replay, indexed the way `Ref` indexes them.
pub(crate) struct Env {
    pub(crate) inputs: Vec<Py<PyAny>>,
    pub(crate) consts: Vec<Py<PyAny>>,
    pub(crate) nodes: Vec<Vec<Py<PyAny>>>,
}

impl Env {
    pub(crate) fn get<'py>(&self, py: Python<'py>, reference: Ref) -> PyResult<Bound<'py, PyAny>> {
        let missing = || {
            pyo3::exceptions::PyRuntimeError::new_err(
                "torch._C capture: replay reached a value that had not been produced yet",
            )
        };
        Ok(match reference {
            Ref::Input(index) => self.inputs.get(index).ok_or_else(missing)?.bind(py).clone(),
            Ref::Const(index) => self.consts.get(index).ok_or_else(missing)?.bind(py).clone(),
            Ref::Node { node, output } => self
                .nodes
                .get(node)
                .and_then(|slots| slots.get(output))
                .ok_or_else(missing)?
                .bind(py)
                .clone(),
        })
    }
}

#[pymethods]
impl PyCaptureTrace {
    fn __len__(&self) -> usize {
        self.nodes.len()
    }

    /// This trace at the size `n`, from it (recorded at `n_self`) and `other`,
    /// the same graph recorded at `n_other` (issue #536: a prompt length
    /// should not cost a new record). The two must be the same program: the
    /// same ops on the same references, equal literals but for integers, the
    /// same constants. Every integer the two disagree on (a literal, a list
    /// entry, a recorded shape) is `a * n + b` with `a`, `b` integers fitted
    /// from the pair; one that does not fit, or anything else that differs,
    /// is a `ValueError` naming it. Whether the fit is the program's rule is
    /// not proven by two points: `agrees` against a third record is.
    fn blend(&self, py: Python<'_>, other: PyRef<'_, PyCaptureTrace>, n_self: i64, n_other: i64, n: i64) -> PyResult<PyCaptureTrace> {
        blend_traces(py, self, &other, n_self, n_other, n).map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// `None` when `other` is this program exactly (ops, references, literals,
    /// recorded metadata, constants), else the first difference in words.
    fn agrees(&self, py: Python<'_>, other: PyRef<'_, PyCaptureTrace>) -> Option<String> {
        Blend { py, n_a: 0, n_b: 1, n: 0, strict: true }.trace(self, &other).err()
    }

    /// What a replay does with this trace's nodes (issue #536): how many are
    /// issued as recorded, as views without the dispatcher, and folded into a
    /// fused kernel, and every pattern the fuser looked at and did not take.
    fn fusion<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let plan = self.plan(py);
        let folded = plan.folded;
        let out = PyDict::new(py);
        out.set_item("nodes", self.nodes.len())?;
        out.set_item("fused_rms_norm", plan.fused)?;
        out.set_item("fused_silu_mul", plan.fused_silu_mul)?;
        out.set_item("fused_rope", plan.fused_rope)?;
        out.set_item("fused_kv_append", plan.fused_kv_append)?;
        out.set_item("gqa_sdpa", plan.gqa_sdpa)?;
        out.set_item("narrow_masks", plan.narrow_masks)?;
        out.set_item("same", plan.same)?;
        out.set_item("folded_into_fused", folded - plan.folded_views)?;
        out.set_item("folded_views", plan.folded_views)?;
        out.set_item("view_only", plan.view_only)?;
        out.set_item("fast_residual_adds", plan.fast_adds)?;
        out.set_item("maybe_noop_to", plan.maybe_noop_to)?;
        // Kernels a replay issues: every node, less the ones folded away. Of
        // those, `view_only` skip the dispatcher.
        out.set_item("issued", self.nodes.len() - folded)?;
        out.set_item("through_dispatcher", self.nodes.len() - (folded - plan.folded_views) - plan.same - plan.view_only - plan.fused - plan.fused_silu_mul - plan.fused_rope - plan.fused_kv_append - plan.narrow_masks)?;
        out.set_item("refusals", PyList::new(py, plan.refusals.iter())?)?;
        // Layers whose kernels above run as one call.
        out.set_item("decoder_layers", plan.layers)?;
        out.set_item("float_runs", plan.runs)?;
        out.set_item("layer_refusals", PyList::new(py, plan.layer_refusals.iter())?)?;
        Ok(out)
    }

    /// Whether the trace holds in-place ops and replays them in order.
    #[getter]
    fn in_place(&self) -> bool {
        self.in_place
    }

    fn __repr__(&self) -> String {
        format!(
            "<CaptureTrace {} nodes, {} inputs, {} constants, {} outputs>",
            self.nodes.len(),
            self.inputs.len(),
            self.consts.len(),
            self.outputs.len()
        )
    }

    /// What every input must look like for this trace to mean anything.
    ///
    /// Exact shape, exact dtype, exact device -- no ranges and no symbols.
    /// Every intermediate shape in the record was *computed from* these, so a
    /// guard that admitted a different one would make each recorded output
    /// shape a false statement. Dynamic shapes are the named gap
    /// (docs/graph/CAPTURE.md §4), and this is what naming it has to mean.
    #[getter]
    fn guards<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let mut out = Vec::with_capacity(self.inputs.len());
        for (index, meta) in self.inputs.iter().enumerate() {
            out.push(meta.to_slot_dict(py, index)?);
        }
        PyList::new(py, out)
    }

    /// Tensors the region read but did not receive: weights, buffers, masks.
    /// Held by reference and burned in -- `ExportedProgram`'s lifted
    /// parameters, and the same limitation, that swapping them means capturing
    /// again.
    #[getter]
    fn constants<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let mut out = Vec::with_capacity(self.consts.len());
        for (index, meta) in self.consts.iter().enumerate() {
            out.push(meta.to_slot_dict(py, index)?);
        }
        PyList::new(py, out)
    }

    /// The constant tensors themselves, in the order `constants` describes
    /// them.
    ///
    /// `constants` is metadata, which is all a *reader* of the trace needs.
    /// Anything that rewrites the trace needs the objects: a pass that lowers
    /// this record to another dialect has to carry the burned-in weights
    /// across, and a Python-side pass cannot get at them through the metadata.
    /// So this getter exists for exactly one caller shape -- a rewrite that
    /// produces a new trace -- and hands out the same references replay uses,
    /// not copies, because a copy would silently decouple the two records from
    /// the weights and from each other.
    #[getter]
    fn constant_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.const_objects.iter().map(|c| c.clone_ref(py)))
    }

    /// The version each constant's storage was at when the trace was captured
    /// (`None` for a constant with no storage to stamp). Exists so that a test
    /// can say *which* stamp moved rather than inferring it from a refusal,
    /// and so that "the counter is not moving at all" is distinguishable from
    /// "the counter moved and the check let it through".
    #[getter]
    fn constant_versions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(
            py,
            self.const_stamps
                .iter()
                .map(|stamp| match stamp {
                    Stamp::At(_, version) => Some(*version),
                    Stamp::NoStorage | Stamp::Unread => None,
                }),
        )
    }

    #[getter]
    fn nodes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let mut out = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let dict = PyDict::new(py);
            dict.set_item("op", &node.op)?;
            let args: PyResult<Vec<_>> = node.args.iter().map(|a| a.to_python(py)).collect();
            dict.set_item("args", PyList::new(py, args?)?)?;
            let kwargs = PyDict::new(py);
            for (name, arg) in &node.kwargs {
                kwargs.set_item(name, arg.to_python(py)?)?;
            }
            dict.set_item("kwargs", kwargs)?;
            let mut outputs: Vec<Bound<'py, PyAny>> = Vec::with_capacity(node.outputs.len());
            for slot in &node.outputs {
                outputs.push(match slot {
                    Slot::Tensor(meta) => meta.to_dict(py)?.into_any(),
                    Slot::Other => py.None().into_bound(py),
                });
            }
            dict.set_item("outputs", PyList::new(py, outputs)?)?;
            dict.set_item("sequence", node.sequence)?;
            out.push(dict);
        }
        PyList::new(py, out)
    }

    #[getter]
    fn outputs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.outputs.iter().map(|r| PyCaptureValue::of(*r)))
    }

    /// The whole record in one dict, in the shape docs/graph/CAPTURE.md §5 argues is
    /// the one an `ExportedProgram` is built from.
    fn graph<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("placeholders", self.guards(py)?)?;
        out.set_item("constants", self.constants(py)?)?;
        out.set_item("nodes", self.nodes(py)?)?;
        out.set_item("outputs", self.outputs(py)?)?;
        Ok(out)
    }

    /// Run the record with new inputs.
    ///
    /// **Replay goes back through `_aten_dispatch`.** It is not a second
    /// interpreter: the same op names, the same non-tensor arguments and the
    /// same door, which is precisely why agreement with eager is evidence
    /// about the *record* rather than about two implementations happening to
    /// match. When a delegate arrives it replaces this loop, and the eager
    /// comparison is then a comparison of backends -- the same test, one layer
    /// down. docs/graph/CAPTURE.md §3.
    fn replay<'py>(
        &self,
        py: Python<'py>,
        inputs: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        // Issue #505: intermediate results stay `TensorBase` while the nodes
        // run (see `tensor::DeferPromotion`); what is handed back is promoted
        // here. An input, a constant or an in-place node's receiver is already
        // the caller's own object and `promote_now` leaves it as it is.
        let env = {
            let _deferred = crate::tensor::DeferPromotion::begin();
            self.run_releasing(py, inputs, true)?
        };
        let mut out = Vec::with_capacity(self.outputs.len());
        for reference in &self.outputs {
            let value = env.get(py, *reference)?.unbind();
            out.push(crate::tensor::promote_now(py, value)?.into_bound(py));
        }
        PyTuple::new(py, out)
    }

    /// Reverse-mode over this trace. docs/training/BACKWARD.md.
    ///
    /// The forward is replayed first, because a `CaptureTrace` keeps only the
    /// *shape* of every intermediate and not the intermediate itself -- capture
    /// drops its keepalives at `_capture_end` (docs/graph/CAPTURE.md §6), and holding
    /// every activation for the life of every trace would be the wrong default
    /// for the traces that are never differentiated. The cost is one extra
    /// forward per backward, and it is named here rather than hidden.
    #[pyo3(signature = (inputs, grad_outputs = None, wrt_constants = None))]
    fn backward<'py>(
        &self,
        py: Python<'py>,
        inputs: &Bound<'py, PyAny>,
        grad_outputs: Option<&Bound<'py, PyAny>>,
        wrt_constants: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if self.in_place {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "torch._C capture: backward() over a trace recorded with in_place=True -- it \
                 replays in-place writes in order, so the value a node read is no longer \
                 there when its derivative would need it. Record the region without \
                 in_place=True to differentiate it",
            ));
        }
        // Under `no_grad`, and for upstream's own reason rather than a
        // convenience. A backward runs *outside* the graph: upstream's engine
        // executes with grad mode off unless `create_graph=True`, so the
        // gradients it produces are leaves. Since docs/training/BACKWARD4.md the door
        // marks non-leaves, and the tape's backward is a composition of
        // ordinary `aten_dispatch` calls on tensors that require gradients --
        // so without this the returned gradients would come back with a
        // `grad_fn`, and `torch/optim/optimizer.py:1064` would then call
        // `p.grad.detach_()`, which this shim refuses by name. A gradient is a
        // value, not a node.
        let _guard = crate::tensor::NoGradGuard::enter();
        crate::tape::backward(py, self, inputs, grad_outputs, wrt_constants)
    }

    /// Which ops a gradient would have to flow through in this trace, and
    /// whether the tape has a rule for each.
    ///
    /// Exists so that "what stops this model" is answerable **without** running
    /// a backward and reading the exception -- docs/training/BACKWARD.md's wall table is
    /// generated from this, not hand-kept, because hand-kept op lists in this
    /// repository have gone stale five times.
    #[pyo3(signature = (wrt_constants = None))]
    fn differentiable<'py>(
        &self,
        py: Python<'py>,
        wrt_constants: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::tape::differentiable(py, self, wrt_constants)
    }
}

impl PyCaptureTrace {
    /// Replay the record and keep **every** value it produced.
    ///
    /// `replay` is this plus a projection onto the declared outputs; the tape
    /// is this plus a reverse walk. Extracting it means the two cannot drift
    /// apart -- a backward that materialised its activations its own way would
    /// be differentiating a different forward from the one `replay` proves
    /// equal to eager.
    /// **W10a**: refuse a replay whose burned-in constants have moved since
    /// the trace was captured (`docs/training/BACKWARD5.md` §1.3, `docs/training/BACKWARD6.md`).
    ///
    /// A `CaptureTrace` holds its constants *by reference*, so without this a
    /// `backward()` called after `optimizer.step()` differentiates at the new
    /// weights and returns a plausible number with no message -- which is the
    /// failure `docs/graph/CAPTURE.md` §9-1 already records one other instance of,
    /// and the reason a refusal by name is worth more here than a recomputed
    /// answer would be. Recomputing is not on the table anyway: the trace has
    /// no record of how its constants were produced, because they were made
    /// before the region began.
    ///
    /// The wording keeps upstream's `is at version N; expected version M`
    /// clause, because upstream refuses this same program by that phrase and
    /// anything matching on it should keep matching.
    fn check_constants_are_fresh(&self, py: Python<'_>) -> PyResult<()> {
        // #114, R5: a write whose receiver could not be read moved no
        // storage's version. It may have landed on any constant here, so a
        // trace stamped before it cannot be called fresh.
        let unattributed = unattributed_writes();
        if unattributed != self.unattributed_at {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "torch._C capture: {} in-place write(s) since this trace's constants were \
                 stamped could not be attributed to a storage (the receiver was held by a \
                 `&mut` method on another frame or thread), so whether a constant of this \
                 trace was modified is unknown -- is at version unknown; expected version \
                 known. Refused rather than replayed (#114)",
                unattributed - self.unattributed_at
            )));
        }
        for (index, object) in self.const_objects.iter().enumerate() {
            let busy = |when: &str| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "torch._C capture: constant {index} of this trace could not be read {when} \
                     -- it was held by a `&mut` method (`requires_grad`, `_backward_hooks`, \
                     `.data =`) on another frame or thread past {} ms -- so whether it has been \
                     modified by an in-place operation since the trace was captured is \
                     unknown. Refused rather than replayed (#114)",
                    KEY_WAIT.as_millis()
                ))
            };
            let (expected_key, expected_version) = match self.const_stamps.get(index) {
                Some(Stamp::At(key, version)) => (*key, *version),
                // Meta or quantised: nothing writes into either in place.
                Some(Stamp::NoStorage) | None => continue,
                Some(Stamp::Unread) => return Err(busy("when the trace was captured")),
            };
            let tensor = match object.bind(py).cast::<PyTensorBase>() {
                Ok(tensor) => tensor,
                Err(_) => continue,
            };
            let seen = match stamp_of(tensor) {
                Stamp::At(key, version) => (key, version),
                // `.data = ` swapped a dense constant for a meta one.
                Stamp::NoStorage => (usize::MAX, 0),
                Stamp::Unread => return Err(busy("now")),
            };
            let expected = (expected_key, expected_version);
            if seen == expected {
                continue;
            }
            let meta = self.consts.get(index);
            let described = meta
                .map(|m| {
                    format!(
                        "torch.{}{:?} on {}",
                        m.dtype.name(),
                        m.shape.as_slice(),
                        m.device
                    )
                })
                .unwrap_or_else(|| "a tensor".to_string());
            let versions = if seen.0 == expected.0 {
                format!("it is at version {}; expected version {}", seen.1, expected.1)
            } else {
                // `set_` or `tensor.data = ...`: the wrapper stopped pointing
                // at the storage that was stamped, so there is no version to
                // compare and the identity of the buffer is the difference.
                "it points at a different storage than the one the trace was captured over"
                    .to_string()
            };
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "torch._C capture: constant {index} of this trace ({described}) has been \
                 modified by an in-place operation since the trace was captured -- \
                 {versions}. This trace was captured *before* that tensor moved and holds \
                 it by reference, so replaying or differentiating it now would silently \
                 answer at the new value instead of the one the region ran on. Capture the \
                 region again after the update -- e.g. call trace.backward() before \
                 optimizer.step(), not after (docs/training/BACKWARD6.md)"
            )));
        }
        Ok(())
    }

    /// Every node's results, kept: what `backward` reads.
    pub(crate) fn run<'py>(&self, py: Python<'py>, inputs: &Bound<'py, PyAny>) -> PyResult<Env> {
        self.run_releasing(py, inputs, false)
    }

    /// For each node, the nodes whose results can be let go once it has run:
    /// those no later node names and the trace does not return.
    fn release_after(&self, py: Python<'_>) -> &Vec<Vec<usize>> {
        let plan = self.plan(py);
        self.release_after.get_or_init(|| {
            // The last node that reads each node's results; itself if none does.
            let mut last: Vec<usize> = (0..self.nodes.len()).collect();
            let mut seen: Vec<usize> = Vec::new();
            for (index, node) in self.nodes.iter().enumerate() {
                seen.clear();
                node.args.iter().for_each(|a| a.node_refs(&mut seen));
                node.kwargs.iter().for_each(|(_, a)| a.node_refs(&mut seen));
                // A node folded into a fused kernel reads its operands when the
                // kernel runs, at the fused kernel's own position.
                let at = match plan.kinds[index] {
                    Kind::Inner(runs_at) => runs_at,
                    _ => index,
                };
                // A merged node hands on its first's results at its own place.
                if let Kind::Same(first) = plan.kinds[index] {
                    last[first] = last[first].max(index);
                }
                if let Kind::Run(run) = &plan.kinds[index] {
                    for step in &run.steps {
                        if let Op::Same(Ref::Node { node: first, .. }) = step.op {
                            last[first] = last[first].max(index);
                        }
                    }
                }
                if let Kind::Alias(Ref::Node { node: src, .. }) = plan.kinds[index] {
                    last[src] = last[src].max(index);
                }
                for &read in &seen {
                    if read < last.len() {
                        last[read] = last[read].max(at);
                    }
                }
            }
            let mut returned = vec![false; self.nodes.len()];
            for reference in &self.outputs {
                if let Ref::Node { node, .. } = reference {
                    if let Some(flag) = returned.get_mut(*node) {
                        *flag = true;
                    }
                }
            }
            let mut after: Vec<Vec<usize>> = vec![Vec::new(); self.nodes.len()];
            for (node, &at) in last.iter().enumerate() {
                if !returned[node] {
                    after[at].push(node);
                }
            }
            after
        })
    }

    /// Issue node `index` as `kind` says and keep its results in `env`.
    fn issue(&self, py: Python<'_>, env: &mut Env, index: usize, kind: Option<&Kind>) -> PyResult<()> {
        match kind {
            Some(Kind::Inner(_)) => {}
            Some(Kind::Alias(src)) => {
                REPLAY_SAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let v = env.get(py, *src)?.unbind();
                env.nodes[index] = vec![v];
            }
            Some(Kind::Same(first)) => {
                REPLAY_SAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let outs: Vec<Py<PyAny>> = env.nodes[*first].iter().map(|o| o.clone_ref(py)).collect();
                env.nodes[index] = outs;
            }
            Some(Kind::RmsNorm(fused)) => {
                let started = REPLAY_PROFILE
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .then(std::time::Instant::now);
                let slots = match self.rms_norm_fused(py, env, fused)? {
                    Some(out) => {
                        REPLAY_FUSED_RMS_NORM.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if let Some(started) = started {
                            profile_add("fused.rms_norm_f32", started);
                        }
                        vec![out]
                    }
                    None => {
                        // The six operators, as recorded.
                        for &inner in &fused.inner {
                            let slots = self.exec_node(py, env, inner, false)?;
                            env.nodes[inner] = slots;
                        }
                        self.exec_node(py, env, index, false)?
                    }
                };
                env.nodes[index] = slots;
            }
            Some(Kind::MaskFromBool(keep)) => {
                let started = REPLAY_PROFILE
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .then(std::time::Instant::now);
                let made = match env.get(py, *keep)?.cast::<PyTensorBase>() {
                    Ok(keep) => crate::aten::attention_mask(py, &keep.borrow())?,
                    Err(_) => None,
                };
                env.nodes[index] = match made {
                    Some(mask) => {
                        REPLAY_NARROW_MASKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if let Some(started) = started {
                            profile_add("fused.attention_mask", started);
                        }
                        vec![mask]
                    }
                    None => self.exec_node(py, env, index, false)?,
                };
            }
            Some(Kind::GqaSdpa(fused)) => {
                // The attention operator itself, as recorded, handed the
                // caches: no fallback is needed, since every path of the
                // operator takes fewer key/value heads than query heads.
                REPLAY_GQA_SDPA.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let _half = fused.half.then(crate::sdpa_decode::HalfCaches::allow);
                let slots = self.exec_node_with(py, env, index, false, &[(1, fused.key), (2, fused.value)])?;
                env.nodes[index] = slots;
            }
            Some(Kind::Rope(fused)) => {
                let started = REPLAY_PROFILE
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .then(std::time::Instant::now);
                let slots = match self.rope_fused(py, env, fused)? {
                    Some(out) => {
                        REPLAY_FUSED_ROPE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if let Some(started) = started {
                            profile_add("fused.rope_f32", started);
                        }
                        vec![out]
                    }
                    None => {
                        // The six operators, as recorded, then the add.
                        for &inner in &fused.inner {
                            let slots = self.exec_node(py, env, inner, false)?;
                            env.nodes[inner] = slots;
                        }
                        self.exec_node(py, env, index, false)?
                    }
                };
                env.nodes[index] = slots;
            }
            Some(Kind::SiluMul(fused)) => {
                let started = REPLAY_PROFILE
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .then(std::time::Instant::now);
                let slots = match self.silu_mul_fused(py, env, fused)? {
                    Some(out) => {
                        REPLAY_FUSED_SILU_MUL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if let Some(started) = started {
                            profile_add("fused.silu_mul_f32", started);
                        }
                        vec![out]
                    }
                    None => {
                        // The two operators, as recorded.
                        let slots = self.exec_node(py, env, fused.silu, false)?;
                        env.nodes[fused.silu] = slots;
                        self.exec_node(py, env, index, false)?
                    }
                };
                env.nodes[index] = slots;
            }
            Some(Kind::ViewChain(chain)) => {
                let started = REPLAY_PROFILE
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .then(std::time::Instant::now);
                let source = env.get(py, chain.source)?;
                let made = match source.cast::<PyTensorBase>() {
                    Ok(source) => crate::aten::view_chain(py, &source.borrow(), &chain.steps)?,
                    Err(_) => None,
                };
                let slots = match made {
                    Some(out) => {
                        REPLAY_VIEW_ONLY.fetch_add(chain.steps.len() as u64, std::sync::atomic::Ordering::Relaxed);
                        if let Some(started) = started {
                            profile_add("fused.view_chain", started);
                        }
                        vec![out]
                    }
                    None => {
                        for &inner in &chain.inner {
                            let slots = self.exec_node(py, env, inner, true)?;
                            env.nodes[inner] = slots;
                        }
                        self.exec_node(py, env, index, true)?
                    }
                };
                env.nodes[index] = slots;
            }
            Some(Kind::KvAppend(append)) => {
                let started = REPLAY_PROFILE
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .then(std::time::Instant::now);
                if self.kv_append(py, env, append)? {
                    REPLAY_FUSED_KV_APPEND.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if let Some(started) = started {
                        profile_add("fused.kv_append_f32", started);
                    }
                    // An in-place node's result is its receiver.
                    if append.length_read {
                        env.nodes[index - 2] = vec![env.get(py, append.length)?.unbind()];
                    }
                    if append.key_read {
                        env.nodes[index - 1] = vec![env.get(py, append.key.0)?.unbind()];
                    }
                    let value = env.get(py, append.value.0)?.unbind();
                    env.nodes[index] = vec![value];
                } else {
                    // The four nodes, as recorded, and before them those that narrow what they write.
                    for inner in append.narrowed.iter().copied().chain(index - 3..index) {
                        let slots = self.exec_node(py, env, inner, false)?;
                        env.nodes[inner] = slots;
                    }
                    let slots = self.exec_node(py, env, index, false)?;
                    env.nodes[index] = slots;
                }
            }
            Some(Kind::ResidualAdd(a, b)) => {
                let started = REPLAY_PROFILE
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .then(std::time::Instant::now);
                let slots = match self.residual_add(py, env, *a, *b)? {
                    Some(out) => {
                        REPLAY_VIEW_ONLY.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if let Some(started) = started {
                            profile_add("aten.add.Tensor", started);
                        }
                        vec![out]
                    }
                    // The dispatcher, not the add kernel alone: a strided operand's sum keeps its
                    // strides there, and a later `mean` adds up in the order they give (#536).
                    None => self.exec_node(py, env, index, false)?,
                };
                env.nodes[index] = slots;
            }
            Some(Kind::Layer(layer)) => {
                let started = REPLAY_PROFILE
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .then(std::time::Instant::now);
                match self.decoder_layer(py, env, layer)? {
                    Some(out) => {
                        layer.count_parts();
                        if let Some(started) = started {
                            profile_add("fused.decoder_layer", started);
                        }
                        env.nodes[index] = vec![out];
                        for &(node, receiver) in &layer.receivers {
                            env.nodes[node] = vec![env.get(py, receiver)?.unbind()];
                        }
                    }
                    // Its nodes one by one, each as it is issued without the layer.
                    None => {
                        for (member, kind) in &layer.members {
                            self.issue(py, env, *member, Some(kind))?;
                        }
                    }
                }
            }
            Some(Kind::Run(run)) => {
                let rest = |node: usize| self.nodes[node].args[1..].iter().map(|arg| arg.materialise(py, env)).collect();
                match crate::float_run::run(py, env, &run.steps, rest)? {
                    Ok(kept) => {
                        REPLAY_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        run.steps.iter().for_each(count_step);
                        for (node, out) in kept {
                            env.nodes[node] = vec![out];
                        }
                    }
                    // Its nodes one by one, each as it is issued without the run.
                    Err(reason) => {
                        note_fallback(&reason);
                        for (member, kind) in &run.members {
                            self.issue(py, env, *member, Some(kind))?;
                        }
                    }
                }
            }
            other => {
                let slots = self.exec_node(py, env, index, matches!(other, Some(Kind::ViewOnly)))?;
                env.nodes[index] = slots;
            }
        }
        Ok(())
    }

    /// The nodes in recorded order. With `release`, a node's results are
    /// dropped after the last node that reads them, as the eager program drops
    /// its temporaries: held to the end, a 512-token prefill of SmolLM2-135M
    /// kept every one of 2109 results alive, so each op wrote into memory the
    /// process had not touched yet (#505). The returned `Env` then holds only
    /// what the trace returns; reading anything else from it is the
    /// "not produced" error.
    fn run_releasing<'py>(
        &self,
        py: Python<'py>,
        inputs: &Bound<'py, PyAny>,
        release: bool,
    ) -> PyResult<Env> {
        if is_active() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "torch._C capture: cannot replay a trace while recording -- the replay's \
                 ops would be recorded as if the program had issued them",
            ));
        }
        let given = sequence_items(inputs).ok_or_else(|| {
            pyo3::exceptions::PyTypeError::new_err(
                "torch._C capture: replay() takes a list or tuple of tensors",
            )
        })?;
        if given.len() != self.inputs.len() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "torch._C capture: this trace was recorded with {} input{}, and replay was \
                 given {}",
                self.inputs.len(),
                if self.inputs.len() == 1 { "" } else { "s" },
                given.len()
            )));
        }

        if !self.in_place {
            self.check_constants_are_fresh(py)?;
        }

        let mut env = Env {
            inputs: Vec::with_capacity(given.len()),
            consts: self.const_objects.iter().map(|c| c.clone_ref(py)).collect(),
            nodes: (0..self.nodes.len()).map(|_| Vec::new()).collect(),
        };
        for (index, value) in given.iter().enumerate() {
            let tensor = value.cast::<PyTensorBase>().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(format!(
                    "torch._C capture: input {index} of replay is a {}, and the trace \
                     recorded a tensor there",
                    value.get_type().name().map(|n| n.to_string()).unwrap_or_default()
                ))
            })?;
            if !self.inputs[index].describes(tensor) {
                self.check_guard(index, &TensorMeta::of(tensor))?;
            }
            env.inputs.push(value.clone().unbind());
        }

        let release_after = release.then(|| self.release_after(py));
        // The plan is a replay's: a trace read back for `backward` keeps every
        // node's own result and is issued node by node.
        let plan = release.then(|| self.plan(py));
        let _narrow = plan.is_some_and(|p| p.narrow_masks > 0).then(crate::sdpa_decode::NarrowMasks::allow);
        let (mut held, mut held_peak) = (0usize, 0usize);
        for index in 0..self.nodes.len() {
            let kind = plan.map(|p| &p.kinds[index]);
            #[cfg(target_vendor = "apple")]
            let blhd = plan.is_some_and(|p| p.blhd[index]);
            #[cfg(target_vendor = "apple")]
            if blhd {
                crate::sdpa_metal::OUT_BLHD.with(|c| c.set(true));
            }
            self.issue(py, &mut env, index, kind).inspect_err(|err| self.note_where(py, &env, index, err))?;
            // Not taken (an ineligible call): nothing may inherit the request.
            // A stale flag would still give the right values, transposed strides.
            #[cfg(target_vendor = "apple")]
            if blhd {
                crate::sdpa_metal::OUT_BLHD.with(|c| c.set(false));
            }
            held += 1;
            held_peak = held_peak.max(held);
            if let Some(after) = release_after {
                for &done in &after[index] {
                    drop(std::mem::take(&mut env.nodes[done]));
                }
                held -= after[index].len();
            }
        }
        if release {
            REPLAY_HELD_PEAK.store(held_peak, std::sync::atomic::Ordering::Relaxed);
        }

        Ok(env)
    }

    /// Adds to `err`, as a note, the node it came from and its operands' layouts:
    /// an operator's own message says neither, and a replay has no Python frame.
    fn note_where(&self, py: Python<'_>, env: &Env, index: usize, err: &PyErr) {
        let node = &self.nodes[index];
        let mut operands = Vec::new();
        for arg in &node.args {
            for_each_ref(arg, &mut |r| {
                let Ok(value) = env.get(py, r) else { return };
                let of = |name: &str| value.call_method0(name).map(|v| v.to_string()).unwrap_or_default();
                let shape = value.getattr("shape").map(|v| v.to_string()).unwrap_or_default();
                operands.push(format!("{shape} with strides {}", of("stride")));
            });
        }
        let note = format!(
            "torch._C capture: in the replay, at node {index} of {} ({}), whose operands are [{}]",
            self.nodes.len(), node.op, operands.join("; ")
        );
        let _ = err.value(py).call_method1("add_note", (note,));
    }

    /// One recorded node, issued: its operands read out of `env`, the kernel
    /// run, the result checked against what was recorded. `view_only` asks for
    /// the dispatcher-free path of `aten::view_only_fast`; whatever it declines
    /// goes through `aten_dispatch` as before.
    fn exec_node(
        &self,
        py: Python<'_>,
        env: &Env,
        index: usize,
        view_only: bool,
    ) -> PyResult<Vec<Py<PyAny>>> {
        self.exec_node_with(py, env, index, view_only, &[])
    }

    /// `exec_node` with the positional arguments in `swap` read from other values.
    fn exec_node_with(
        &self,
        py: Python<'_>,
        env: &Env,
        index: usize,
        view_only: bool,
        swap: &[(usize, Ref)],
    ) -> PyResult<Vec<Py<PyAny>>> {
        let node = &self.nodes[index];
        let args: PyResult<Vec<_>> = node
            .args
            .iter()
            .enumerate()
            .map(|(k, a)| match swap.iter().find(|(at, _)| *at == k) {
                Some((_, r)) => env.get(py, *r),
                None => a.materialise(py, env),
            })
            .collect();
        let args = PyTuple::new(py, args?)?;
        // No dictionary for a node recorded without keywords (most of them).
        let kwargs = if node.kwargs.is_empty() {
            None
        } else {
            let kwargs = PyDict::new(py);
            for (name, arg) in &node.kwargs {
                kwargs.set_item(name, arg.materialise(py, env)?)?;
            }
            Some(kwargs)
        };
        let started = REPLAY_PROFILE
            .load(std::sync::atomic::Ordering::Relaxed)
            .then(std::time::Instant::now);
        let fast = if view_only {
            crate::aten::view_only_fast(py, &node.op, &args, kwargs.as_ref())?
        } else {
            None
        };
        let produced = match fast {
            Some(out) => {
                REPLAY_VIEW_ONLY.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                out.into_bound(py)
            }
            None if node.op == crate::quant::QUANTIZED_LINEAR_OP => {
                REPLAY_QUANTIZED_LINEAR.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::quant::quantized_linear_call(py, &args)?.into_bound(py)
            }
            None if node.op == crate::quant::QUANTIZED_LINEAR_SRQ_OP => {
                crate::quant::quantized_linear_srq_call(py, &args)?.into_bound(py)
            }
            None if node.op == crate::quant::QUANTIZED_EMBEDDING_OP => {
                crate::quant::quantized_embedding_call(py, &args)?.into_bound(py)
            }
            None => {
                REPLAY_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::aten::aten_dispatch(py, &node.op, &args, kwargs.as_ref())?.into_bound(py)
            }
        };
        if let Some(started) = started {
            profile_add(&node.op, started);
        }
        let slots = match sequence_items(&produced) {
            Some(items) if node.sequence => items,
            None if !node.sequence => vec![produced],
            // A trace that recorded three results and got two back has met
            // a shape it was not recorded under. Guarding the arity is the
            // cheapest place dynamic shape shows itself -- `split` is the
            // op where it will.
            _ => {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "torch._C capture: replaying {} returned a differently shaped result \
                     than the recording did",
                    node.op
                )))
            }
        };
        if slots.len() != node.outputs.len() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "torch._C capture: replaying {} returned {} results and the recording \
                 had {}",
                node.op,
                slots.len(),
                node.outputs.len()
            )));
        }
        // The arguments first: they hold the last references to what the
        // caller releases next.
        drop(args);
        drop(kwargs);
        Ok(slots.into_iter().map(|s| s.unbind()).collect())
    }

    /// The fused RMSNorm of `fused`, or `None` when this call is not one the
    /// kernel takes (the reason is kept for `fusion()`), in which case the
    /// caller issues the six recorded operators.
    fn rms_norm_fused(
        &self,
        py: Python<'_>,
        env: &Env,
        fused: &RmsNorm,
    ) -> PyResult<Option<Py<PyAny>>> {
        let x = env.get(py, fused.x)?;
        let weight = env.get(py, fused.weight)?;
        let (Ok(x), Ok(weight)) = (x.extract::<PyTensorBase>(), weight.extract::<PyTensorBase>())
        else {
            note_fallback("an operand is not a tensor");
            return Ok(None);
        };
        match crate::aten::rms_norm_f32_fused(py, &x, &weight, fused.eps, fused.weight_first, fused.power)? {
            Ok(out) => Ok(Some(out)),
            Err(reason) => {
                note_fallback(&reason);
                Ok(None)
            }
        }
    }

    /// The fused rotary embedding of `fused`, or `None` (reason kept) when this
    /// call is not one the kernel takes.
    fn rope_fused(&self, py: Python<'_>, env: &Env, fused: &Rope) -> PyResult<Option<Py<PyAny>>> {
        let x = env.get(py, fused.x)?;
        let cos = env.get(py, fused.cos)?;
        let sin = env.get(py, fused.sin)?;
        let (Ok(x), Ok(cos), Ok(sin)) =
            (x.extract::<PyTensorBase>(), cos.extract::<PyTensorBase>(), sin.extract::<PyTensorBase>())
        else {
            note_fallback("an operand is not a tensor");
            return Ok(None);
        };
        match crate::aten::rope_f32_fused(py, &x, &cos, &sin)? {
            Ok(out) => Ok(Some(out)),
            Err(reason) => {
                note_fallback(&reason);
                Ok(None)
            }
        }
    }

    /// The fused SiLU times up of `fused`, or `None` (reason kept) when this
    /// call is not one the kernel takes.
    fn silu_mul_fused(
        &self,
        py: Python<'_>,
        env: &Env,
        fused: &SiluMul,
    ) -> PyResult<Option<Py<PyAny>>> {
        let gate = env.get(py, fused.gate)?;
        let up = env.get(py, fused.up)?;
        let (Ok(gate), Ok(up)) = (gate.extract::<PyTensorBase>(), up.extract::<PyTensorBase>()) else {
            note_fallback("an operand is not a tensor");
            return Ok(None);
        };
        match crate::aten::silu_mul_f32_fused(py, &gate, &up, fused.silu_first)? {
            Ok(out) => Ok(Some(out)),
            Err(reason) => {
                note_fallback(&reason);
                Ok(None)
            }
        }
    }

    /// The whole layer, or `None` (reason kept, nothing written) when the
    /// kernel does not take these operands.
    fn decoder_layer(&self, py: Python<'_>, env: &Env, layer: &Layer) -> PyResult<Option<Py<PyAny>>> {
        let refs = [layer.x, layer.norms[0].0, layer.norms[1].0, layer.cos, layer.sin, layer.length, layer.key, layer.value];
        let head_norms = layer.head_norms.iter().flatten().map(|norm| norm.0);
        let mut held = Vec::with_capacity(21);
        for r in refs.into_iter().chain(layer.weights).chain(layer.mask).chain(layer.biases.into_iter().flatten()).chain(head_norms) {
            match env.get(py, r)?.cast_into::<PyTensorBase>() {
                Ok(t) => held.push(t),
                Err(_) => {
                    note_fallback("an operand is not a tensor");
                    return Ok(None);
                }
            }
        }
        let done = {
            let t: Vec<_> = held.iter().map(|t| t.borrow()).collect();
            let weights: [&PyTensorBase; 7] = std::array::from_fn(|k| &*t[8 + k]);
            // Those a layer may not have, in the order they were taken in.
            let mut more = t[15..].iter().map(|t| &**t);
            let mask = layer.mask.and_then(|_| more.next());
            let biases = layer.biases.map(|bias| bias.and_then(|_| more.next()));
            let head_norms = layer.head_norms.map(|norm| norm.and_then(|(_, eps, power)| more.next().map(|w| (w, eps, power))));
            crate::decoder_layer::decoder_layer_f32(
                py,
                &crate::decoder_layer::Operands {
                    x: &t[0],
                    norms: [(&t[1], layer.norms[0].1, layer.norms[0].2), (&t[2], layer.norms[1].1, layer.norms[1].2)],
                    head_norms,
                    weights,
                    biases,
                    cos: &t[3],
                    sin: &t[4],
                    length: &t[5],
                    step: layer.step,
                    key: &t[6],
                    value: &t[7],
                    mask,
                    scale: layer.scale,
                    is_causal: layer.is_causal,
                    head_dim: layer.head_dim,
                },
            )?
        };
        match done {
            Ok(out) => {
                // What the dispatcher does for the receiver of an in-place operator.
                for written in &held[5..8] {
                    note_write(written);
                }
                Ok(Some(out))
            }
            Err(reason) => {
                note_fallback(&reason);
                Ok(None)
            }
        }
    }

    /// The cache append, all of it, or false with nothing written when
    /// `aten::kv_append_f32` does not take these operands.
    fn kv_append(&self, py: Python<'_>, env: &Env, append: &KvAppend) -> PyResult<bool> {
        let (length, key, value) =
            (env.get(py, append.length)?, env.get(py, append.key.0)?, env.get(py, append.value.0)?);
        let (key_new, value_new) = (env.get(py, append.key.1)?, env.get(py, append.value.1)?);
        let (Ok(length), Ok(key), Ok(value), Ok(key_new), Ok(value_new)) = (
            length.cast::<PyTensorBase>(),
            key.cast::<PyTensorBase>(),
            value.cast::<PyTensorBase>(),
            key_new.cast::<PyTensorBase>(),
            value_new.cast::<PyTensorBase>(),
        ) else {
            note_fallback("an operand is not a tensor");
            return Ok(false);
        };
        let done = crate::aten::kv_append_f32(
            &length.borrow(),
            append.step,
            append.count,
            [
                (&key.borrow(), crate::aten::Rows::Of(&key_new.borrow())),
                (&value.borrow(), crate::aten::Rows::Of(&value_new.borrow())),
            ],
        )?;
        if let Err(reason) = done {
            note_fallback(&reason);
            return Ok(false);
        }
        // What the dispatcher does for the receiver of an in-place operator.
        for written in [length, key, value] {
            note_write(written);
        }
        Ok(true)
    }

    /// The sum of a residual, or `None` when `aten::residual_add_f32` does not
    /// take these operands and the add kernel has to.
    fn residual_add(&self, py: Python<'_>, env: &Env, a: Ref, b: Ref) -> PyResult<Option<Py<PyAny>>> {
        let (a, b) = (env.get(py, a)?, env.get(py, b)?);
        match (a.cast::<PyTensorBase>(), b.cast::<PyTensorBase>()) {
            (Ok(a), Ok(b)) => crate::aten::residual_add_f32(py, &a.borrow(), &b.borrow()),
            _ => Ok(None),
        }
    }

    fn plan(&self, py: Python<'_>) -> &Plan {
        self.plan.get_or_init(|| build_plan(py, self))
    }

    fn check_guard(&self, index: usize, seen: &TensorMeta) -> PyResult<()> {
        let want = &self.inputs[index];
        if want.shape != seen.shape {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "torch._C capture: input {index} has shape {:?} and this trace is only valid \
                 for shape {:?}; capture records concrete shapes and does not generalise over \
                 them",
                seen.shape, want.shape
            )));
        }
        if want.dtype != seen.dtype {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "torch._C capture: input {index} has dtype torch.{} and this trace is only \
                 valid for dtype torch.{}",
                seen.dtype.name(),
                want.dtype.name()
            )));
        }
        if want.device != seen.device {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "torch._C capture: input {index} is on device {} and this trace is only valid \
                 for device {}",
                seen.device, want.device
            )));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The module-level switches
// ---------------------------------------------------------------------------

fn not_recording() -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err("torch._C capture: not recording")
}

#[pyfunction]
#[pyo3(name = "_capture_replay_profile")]
#[pyo3(signature = (enable = None))]
fn capture_replay_profile<'py>(
    py: Python<'py>,
    enable: Option<bool>,
) -> PyResult<Bound<'py, PyDict>> {
    if let Some(enable) = enable {
        REPLAY_PROFILE.store(enable, std::sync::atomic::Ordering::Relaxed);
    }
    let mut table = REPLAY_PROFILE_TABLE.lock().unwrap_or_else(|e| e.into_inner());
    let out = PyDict::new(py);
    for (op, (calls, nanoseconds)) in std::mem::take(&mut *table) {
        out.set_item(op, (calls, nanoseconds))?;
    }
    Ok(out)
}

/// The most node results the last `replay` on any thread held at once
/// (`torch._C._capture_replay_held_peak()`, issue #505): what shows that a
/// result is let go after its last reader instead of at the end of the call.
static REPLAY_HELD_PEAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[pyfunction]
#[pyo3(name = "_capture_replay_held_peak")]
fn capture_replay_held_peak() -> usize {
    REPLAY_HELD_PEAK.load(std::sync::atomic::Ordering::Relaxed)
}

/// Where a replay's time goes, by operator (issue #505): while on, `run` times
/// each node's dispatch. `_capture_replay_profile(True)` turns it on,
/// `_capture_replay_profile()` returns `{op: (calls, nanoseconds)}` since the
/// last reading and empties the table. Off, a replay pays one relaxed load a
/// node. The clock read costs about as much as the smallest operators do, so
/// the table is for proportions between kinds, not for a sum.
static REPLAY_PROFILE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static REPLAY_PROFILE_TABLE: std::sync::Mutex<
    std::collections::BTreeMap<String, (u64, u64)>,
> = std::sync::Mutex::new(std::collections::BTreeMap::new());

#[pyfunction]
#[pyo3(name = "_capture_active")]
pub fn capture_active() -> bool {
    RECORDER.with(|cell| cell.borrow().is_some())
}

/// Why the recording in progress has given up, if it has.
///
/// Readable without ending the recording so that a caller who wants to *fall
/// back* rather than fail has a way to ask. That is the shape a delegate needs:
/// try to capture a region, and run it eagerly when capture says it cannot.
#[pyfunction]
#[pyo3(name = "_capture_reason")]
pub fn capture_reason() -> Option<String> {
    RECORDER.with(|cell| cell.borrow().as_ref().and_then(|r| r.poisoned.clone()))
}

/// Begin recording. `inputs` are the tensors the trace is a function *of*;
/// every other tensor it touches becomes a burned-in constant.
#[pyfunction]
#[pyo3(name = "_capture_begin", signature = (inputs, in_place = false))]
pub fn capture_begin(py: Python<'_>, inputs: &Bound<'_, PyAny>, in_place: bool) -> PyResult<()> {
    if capture_active() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "torch._C capture: already recording -- nested capture would have to decide \
             which trace an op belongs to, and there is no answer to that yet",
        ));
    }
    let items = sequence_items(inputs).ok_or_else(|| {
        pyo3::exceptions::PyTypeError::new_err(
            "torch._C capture: _capture_begin() takes a list or tuple of tensors",
        )
    })?;

    let mut rec = Recorder::empty(false);
    rec.in_place = in_place;
    for (index, value) in items.iter().enumerate() {
        let tensor = value.cast::<PyTensorBase>().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(format!(
                "torch._C capture: input {index} is a {}, and only tensors can be trace inputs",
                value.get_type().name().map(|n| n.to_string()).unwrap_or_default()
            ))
        })?;
        let address = value.as_ptr() as usize;
        if rec.known.contains_key(&address) {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "torch._C capture: input {index} is the same object as an earlier input; \
                 a trace cannot tell two names for one tensor apart"
            )));
        }
        rec.inputs.push(TensorMeta::of(tensor));
        rec.known.insert(address, Ref::Input(index));
        rec.input_objects.push(value.clone().unbind());
    }
    let _ = py;

    RECORDER.with(|cell| *cell.borrow_mut() = Some(rec));
    CAPTURING.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// Throw the recording away. The program's answers are unaffected -- nothing
/// was ever routed through the record.
#[pyfunction]
#[pyo3(name = "_capture_abandon")]
pub fn capture_abandon() -> PyResult<()> {
    take_recorder()?;
    Ok(())
}

fn take_recorder() -> PyResult<Recorder> {
    let taken = RECORDER.with(|cell| cell.borrow_mut().take());
    if taken.is_some() {
        CAPTURING.fetch_sub(1, Ordering::Relaxed);
    }
    taken.ok_or_else(not_recording)
}

/// Stop recording and make the claim.
///
/// `outputs` is a tensor, a sequence of tensors, or `None` for a trace with no
/// declared results. Everything that went wrong during the recording surfaces
/// here, because this is the line where "it was captured" is asserted.
#[pyfunction]
#[pyo3(name = "_capture_end")]
pub fn capture_end(py: Python<'_>, outputs: &Bound<'_, PyAny>) -> PyResult<PyCaptureTrace> {
    let rec = take_recorder()?;
    if let Some(reason) = rec.poisoned {
        return Err(crate::err::not_implemented(format!(
            "torch._C capture: cannot capture this region -- {reason}"
        )));
    }

    let declared = if outputs.is_none() {
        Vec::new()
    } else {
        sequence_items(outputs).unwrap_or_else(|| vec![outputs.clone()])
    };
    let mut refs = Vec::with_capacity(declared.len());
    for (index, value) in declared.iter().enumerate() {
        let address = value.as_ptr() as usize;
        let found = rec.known.get(&address).copied().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "torch._C capture: output {index} was not produced inside the recorded \
                 region, so the trace has no way to compute it"
            ))
        })?;
        refs.push(found);
    }
    // W10a: the freshness snapshot, taken here because this is the line where
    // "it was captured" is asserted, and the point the tape differentiates at
    // is the point its constants were at when that claim was made.
    let unattributed_at = unattributed_writes();
    let const_stamps: Vec<Stamp> = rec
        .const_objects
        .iter()
        .map(|object| match object.bind(py).cast::<PyTensorBase>() {
            Ok(tensor) => stamp_of(tensor),
            Err(_) => Stamp::NoStorage,
        })
        .collect();

    Ok(PyCaptureTrace {
        nodes: rec.nodes,
        inputs: rec.inputs,
        consts: rec.consts,
        const_objects: rec.const_objects,
        const_stamps,
        unattributed_at,
        outputs: refs,
        in_place: rec.in_place,
        release_after: std::sync::OnceLock::new(),
        plan: std::sync::OnceLock::new(),
    })
}

// ---------------------------------------------------------------------------
// A trace from data (issue #639)
// ---------------------------------------------------------------------------

/// Reads what `CaptureTrace.graph()` gives back into a trace. The data comes from a file, so
/// nothing in it is believed: every reference must name a value that exists by then, every
/// operator must be one this build answers, and every constant must look as it did. What does
/// not hold is a sentence, never a panic.
struct Restore {
    inputs: Vec<TensorMeta>,
    consts: Vec<TensorMeta>,
    nodes: Vec<Node>,
}

impl Restore {
    fn item<'py>(dict: &Bound<'py, PyDict>, key: &str) -> Result<Bound<'py, PyAny>, String> {
        dict.get_item(key).ok().flatten().ok_or_else(|| format!("no {key:?}"))
    }

    fn list<'py>(dict: &Bound<'py, PyDict>, key: &str) -> Result<Vec<Bound<'py, PyAny>>, String> {
        let value = Self::item(dict, key)?;
        let list = value.cast::<PyList>().map_err(|_| format!("{key:?} is not a list"))?;
        Ok(list.iter().collect())
    }

    fn meta(value: &Bound<'_, PyAny>) -> Result<TensorMeta, String> {
        let dict = value.cast::<PyDict>().map_err(|_| "a tensor's description is not a dict".to_owned())?;
        let shape: Vec<usize> = Self::item(dict, "shape")?.extract().map_err(|_| "a shape is not a list of sizes".to_owned())?;
        // No tensor of any type can be larger than this many bytes.
        if shape.iter().try_fold(16usize, |n, d| n.checked_mul((*d).max(1))).is_none_or(|n| n > isize::MAX as usize) {
            return Err(format!("no tensor has the shape {shape:?}"));
        }
        let name: String = Self::item(dict, "dtype")?.extract().map_err(|_| "a dtype is not a string".to_owned())?;
        let dtype = name.strip_prefix("torch.").and_then(crate::dtype::by_name).ok_or_else(|| format!("no dtype {name:?}"))?;
        let device = Self::item(dict, "device")?.extract().map_err(|_| "a device is not a string".to_owned())?;
        Ok(TensorMeta { shape, dtype, device })
    }

    fn reference(&self, value: &PyCaptureValue) -> Result<Ref, String> {
        let PyCaptureValue { kind, index, output } = value;
        match kind.as_str() {
            "input" if *index < self.inputs.len() && *output == 0 => Ok(Ref::Input(*index)),
            "const" if *index < self.consts.len() && *output == 0 => Ok(Ref::Const(*index)),
            // Only results that are there already: a node reads what ran before it.
            "node" if matches!(self.nodes.get(*index).and_then(|n| n.outputs.get(*output)), Some(Slot::Tensor(_))) => {
                Ok(Ref::Node { node: *index, output: *output })
            }
            _ => Err(format!("{} names no value", value.__repr__())),
        }
    }

    fn arg(&self, value: &Bound<'_, PyAny>, depth: usize) -> Result<Arg, String> {
        if depth > 8 {
            return Err("an argument is nested too deeply".to_owned());
        }
        if let Ok(reference) = value.cast::<PyCaptureValue>() {
            return Ok(Arg::Value(self.reference(reference.get())?));
        }
        if let Ok(list) = value.cast::<PyList>() {
            return Ok(Arg::List(list.iter().map(|v| self.arg(&v, depth + 1)).collect::<Result<_, _>>()?));
        }
        if let Ok(tuple) = value.cast::<PyTuple>() {
            return Ok(Arg::Tuple(tuple.iter().map(|v| self.arg(&v, depth + 1)).collect::<Result<_, _>>()?));
        }
        if value.cast::<PyTensorBase>().is_ok() || value.cast::<PyDict>().is_ok() || value.cast::<PySet>().is_ok() {
            return Err("an argument is a tensor, a dict or a set, which a record has no literal for".to_owned());
        }
        Ok(Arg::Literal(value.clone().unbind()))
    }

    fn node(&self, value: &Bound<'_, PyAny>, known: &std::collections::HashSet<&'static str>) -> Result<Node, String> {
        let dict = value.cast::<PyDict>().map_err(|_| "not a dict".to_owned())?;
        let op: String = Self::item(dict, "op")?.extract().map_err(|_| "the operator is not a string".to_owned())?;
        if !known.contains(op.as_str()) {
            return Err(format!("this build has no operator {op:?}"));
        }
        let args = Self::list(dict, "args")?.iter().map(|v| self.arg(v, 0)).collect::<Result<_, _>>()?;
        let named = Self::item(dict, "kwargs")?;
        let mut kwargs = Vec::new();
        for (name, v) in named.cast::<PyDict>().map_err(|_| "\"kwargs\" is not a dict".to_owned())?.iter() {
            kwargs.push((name.extract().map_err(|_| "a keyword is not a string".to_owned())?, self.arg(&v, 0)?));
        }
        let outputs: Vec<Slot> = Self::list(dict, "outputs")?
            .iter()
            .map(|v| if v.is_none() { Ok(Slot::Other) } else { Self::meta(v).map(Slot::Tensor) })
            .collect::<Result<_, _>>()?;
        let sequence: bool = Self::item(dict, "sequence")?.extract().map_err(|_| "\"sequence\" is not a bool".to_owned())?;
        if !sequence && outputs.len() != 1 {
            return Err(format!("{op} returns one value and {} are recorded", outputs.len()));
        }
        Ok(Node { op, args, kwargs, outputs, sequence })
    }

    fn trace(graph: &Bound<'_, PyDict>, constants: Vec<Bound<'_, PyAny>>, in_place: bool) -> Result<PyCaptureTrace, String> {
        let metas = |key: &str| -> Result<Vec<TensorMeta>, String> {
            Self::list(graph, key)?.iter().enumerate().map(|(i, v)| Self::meta(v).map_err(|e| format!("{key} {i}: {e}"))).collect()
        };
        let mut found = Restore { inputs: metas("placeholders")?, consts: metas("constants")?, nodes: Vec::new() };
        if constants.len() != found.consts.len() {
            return Err(format!("{} constants for a record of {}", constants.len(), found.consts.len()));
        }
        let mut const_stamps = Vec::with_capacity(constants.len());
        for (i, (object, meta)) in constants.iter().zip(&found.consts).enumerate() {
            let tensor = object.cast::<PyTensorBase>().map_err(|_| format!("constant {i} is not a tensor"))?;
            if TensorMeta::of(tensor) != *meta {
                return Err(format!("constant {i} has another shape, dtype or device than the recorded one"));
            }
            const_stamps.push(stamp_of(tensor));
        }
        let known = crate::aten::all_implemented()
            .into_iter()
            .chain([crate::quant::QUANTIZED_LINEAR_OP, crate::quant::QUANTIZED_LINEAR_SRQ_OP, crate::quant::QUANTIZED_EMBEDDING_OP])
            .collect();
        for (i, value) in Self::list(graph, "nodes")?.iter().enumerate() {
            let node = found.node(value, &known).map_err(|e| format!("node {i}: {e}"))?;
            found.nodes.push(node);
        }
        let outputs = Self::list(graph, "outputs")?
            .iter()
            .map(|v| v.cast::<PyCaptureValue>().map_err(|_| "an output is no value".to_owned()).and_then(|r| found.reference(r.get())))
            .collect::<Result<_, _>>()?;
        Ok(PyCaptureTrace {
            nodes: found.nodes,
            inputs: found.inputs,
            consts: found.consts,
            const_objects: constants.into_iter().map(Bound::unbind).collect(),
            const_stamps,
            unattributed_at: unattributed_writes(),
            outputs,
            in_place,
            release_after: std::sync::OnceLock::new(),
            plan: std::sync::OnceLock::new(),
        })
    }
}

/// The trace `graph` describes, in the form of `CaptureTrace.graph()`, on the tensors
/// `constants`. `ValueError` with the first thing that does not hold.
#[pyfunction]
#[pyo3(name = "_capture_restore", signature = (graph, constants, in_place = false))]
pub fn capture_restore(graph: &Bound<'_, PyDict>, constants: Vec<Bound<'_, PyAny>>, in_place: bool) -> PyResult<PyCaptureTrace> {
    Restore::trace(graph, constants, in_place)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("torch._C capture: not a record of this build: {e}")))
}

// ---------------------------------------------------------------------------
// W8 / W9: the eager tape, its lifetime, and its backward
// ---------------------------------------------------------------------------

/// Throw the eager tape away, releasing every intermediate it held.
///
/// **This is W9.** `docs/training/BACKWARD5.md` §3 measured what is being released:
/// 18.9 MiB at `S=8`, 75.7 at 32, 302.6 at 128 for SmolLM2-135M, distinct
/// storages, held for one iteration -- which §3 also established is what
/// upstream already pays for the same program. The lifetime rule is upstream's
/// `retain_graph=False` **default** and not a lesser refusal: a graph is freed
/// by the backward that consumes it, and a second backward over the same graph
/// raises.
fn eager_free() {
    // Taken under the lock, dropped after it: dropping a tape decrefs tensors,
    // which can run Python.
    let taken = with_own_tape(|slot| slot.take());
    drop(taken);
}

#[pyfunction]
#[pyo3(name = "_eager_reset")]
pub fn eager_reset() {
    eager_free();
}

/// How many nodes the eager tape is currently holding.
///
/// Exists so that a test can assert the *retention* W9 is about -- that the
/// tape grows during a forward and is empty after a backward -- without
/// inferring it from a gradient.
#[pyfunction]
#[pyo3(name = "_eager_tape_size")]
pub fn eager_tape_size() -> usize {
    with_own_tape(|slot| slot.as_ref().map(|rec| rec.nodes.len()))
        .flatten()
        .unwrap_or(0)
}

/// **W11** (docs/training/BACKWARD8.md §4): how many bytes of tensor the eager tape is
/// keeping alive that nothing else would.
///
/// Exists because RSS is not an instrument on this machine. The decode-loop
/// measurement in §4 was first taken with `ru_maxrss`, which is a *peak* and
/// therefore reported `+0.0 MiB` for a tape that had grown by fourteen
/// thousand nodes; retaken with `ps -o rss=` it reported a growth that then
/// went **negative by 599 MiB** between two consecutive steps, because eight
/// other agents were on the machine and pages were reclaimed underneath it.
/// `docs/training/BACKWARD7.md` §8 already recorded this machine corrupting a
/// measurement. A number the tape computes about itself cannot be corrupted
/// that way, and it is the number the bound in `EAGER_MAX_NODES` is about.
///
/// **Two corrections make it a size and not a fiction**, and both were found
/// by measuring without them. Summing `shape.product() * itemsize` over every
/// recorded result reported **529 MiB for a single SmolLM2-135M prefill** and
/// 516 MiB per decode step, against an RSS that moved by about 4 MiB a step.
/// The excess is entirely aliasing and ownership:
///
/// * **Deduplicated by storage.** Every `Linear` records a `t()` of its
///   weight, and that result is a *view*: a distinct tensor over storage the
///   tape is already counting. The `lm_head` transpose alone is a `[49152,
///   576]` view, 108 MiB counted for a buffer that costs nothing. Each
///   storage is therefore counted once, at the largest view of it the tape
///   holds.
/// * **Constant storages excluded.** That transpose does not merely duplicate
///   a count, it counts *the model's parameters* as tape. The tape holds them
///   by reference and `from_pretrained` owns them; freeing the tape returns
///   none of it. So a storage that any constant also points at contributes
///   nothing.
///
/// What is left is an **upper bound on what dropping the tape would return**:
/// a result the caller is still holding anyway is counted here too, which
/// errs high, which is the direction a bound wants. It is not free -- it binds
/// and borrows every held tensor -- so it is a diagnostic to be called between
/// steps, not on the dispatch path.
#[pyfunction]
#[pyo3(name = "_eager_tape_bytes")]
pub fn eager_tape_bytes(py: Python<'_>) -> usize {
    with_own_tape(|slot| {
        let Some(rec) = slot.as_ref() else {
            return 0;
        };
        let mut owned_by_the_model: std::collections::HashSet<usize> = Default::default();
        for object in &rec.const_objects {
            if let Ok(tensor) = object.bind(py).cast::<PyTensorBase>() {
                if let Some(key) = storage_key(tensor) {
                    owned_by_the_model.insert(key);
                }
            }
        }
        let mut largest: HashMap<usize, usize> = HashMap::new();
        for held in &rec.node_objects {
            for item in held.iter().flatten() {
                let Ok(tensor) = item.bind(py).cast::<PyTensorBase>() else {
                    continue;
                };
                let Some(key) = storage_key(tensor) else {
                    continue;
                };
                if owned_by_the_model.contains(&key) {
                    continue;
                }
                let Ok(borrowed) = tensor.try_borrow() else {
                    continue;
                };
                let bytes = borrowed
                    .dims()
                    .iter()
                    .product::<usize>()
                    .saturating_mul(borrowed.tag().itemsize());
                let entry = largest.entry(key).or_insert(0);
                if bytes > *entry {
                    *entry = bytes;
                }
            }
        }
        largest.values().sum()
    })
    .unwrap_or(0)
}

/// Why the eager tape has given up, if it has. The same shape as
/// `_capture_reason`, and readable without consuming the tape.
///
/// Since #358 a write into a held storage refuses the nodes that hold it
/// rather than the tape (`Recorder::taint_holders_of`); while such a node is
/// held this reports `WRITE_INTO_HELD`, so "was the write noticed?" is still
/// answered here, and once nothing tainted is held it is `None` again.
#[pyfunction]
#[pyo3(name = "_eager_reason")]
pub fn eager_reason() -> Option<String> {
    with_own_tape(|slot| {
        slot.as_ref().and_then(|rec| {
            rec.poisoned
                .clone()
                .or_else(|| rec.holds_a_tainted_node().then(|| WRITE_INTO_HELD.to_string()))
        })
    })
    .flatten()
}

/// Reverse-mode over the eager tape, from `output`.
///
/// **The reuse is the point.** This function builds no derivative rules. It
/// projects the `Recorder` onto a `PyCaptureTrace` -- which is legal because
/// `docs/training/BACKWARD5.md` §4 found `Recorder` already holds four of the five
/// things `tape::backward` reads -- pairs it with the fifth, an `Env` made out
/// of `node_objects` **without replaying anything**, and calls
/// `tape::backward_in`. All 60 rules, `derivative()`, `wrt_set()`,
/// `reachable()` and `wanted()` run unchanged and cannot tell which producer
/// called them.
///
/// `reachable()` in particular was expected to need replacing
/// (`docs/training/BACKWARD5.md` §4, last paragraph). It did not. With no trace inputs
/// -- an eager tape has none, everything it reads from outside is a constant --
/// its rule "a node is needed if it reads a wanted constant or a needed node"
/// **is** the propagated `requires_grad` flag `docs/training/BACKWARD4.md` installed,
/// computed from the same information one step earlier.
///
/// **Wired into `Tensor.backward()` since `docs/training/BACKWARD9.md`.** It kept its
/// name: `_ImperativeEngine.run_backward` in `bootstrap.py` is a translation
/// onto this function and holds no derivative rule, no traversal and no
/// lifetime rule of its own. What it adds is upstream's shape -- `.grad`
/// accumulation, `allow_unused`, `inputs=`, and the two flags that tell
/// `Tensor.backward()` from `torch.autograd.grad()`. `docs/training/BACKWARD7.md` §6
/// was the list of what stood between the two.
#[pyfunction]
#[pyo3(name = "_eager_backward")]
#[pyo3(signature = (output, grad_output = None, wrt = None, retain_graph = false, create_graph = false))]
pub fn eager_backward<'py>(
    py: Python<'py>,
    output: &Bound<'py, PyAny>,
    grad_output: Option<&Bound<'py, PyAny>>,
    wrt: Option<&Bound<'py, PyAny>>,
    retain_graph: bool,
    create_graph: bool,
) -> PyResult<Bound<'py, PyDict>> {
    // `create_graph=True` (issue #10, docs/training/BACKWARD10.md §4) needs the
    // tape to outlive this backward -- the second backward walks the forward
    // half as well as the ops this one is about to record -- so it implies
    // `retain_graph`, which is also upstream's default for it.
    let retain_graph = retain_graph || create_graph;
    if is_active() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "torch._C eager: cannot differentiate the eager graph while a capture region is \
             recording -- the backward's own ops would be recorded into that region",
        ));
    }
    let address = output.as_ptr() as usize;
    // `retain_graph=True` duplicates instead of taking, so the tape is still
    // there for the second backward (`Recorder::duplicate_for_retained_backward`).
    //
    // **#78**: from whichever thread's tape holds `output`, this one's first.
    prune_own_tape(py);
    let rec = take_tape_for(py, address, retain_graph)?;
    let Some(mut rec) = rec else {
        return Err(eager_missing(py, output, "there is no eager graph"));
    };
    // Taken, not borrowed: W9's free happens whether this succeeds or raises,
    // which is `retain_graph=False`. Putting it back on the error paths would
    // make a failed backward keep 302 MiB alive for the length of a traceback.
    let restore = |rec: Recorder| drop(rec);
    if let Some(reason) = &rec.poisoned {
        let message = format!("torch._C eager: cannot differentiate this graph -- {reason}");
        restore(rec);
        return Err(crate::err::not_implemented(message));
    }
    let Some(reference) = rec.known.get(&address).copied() else {
        restore(rec);
        return Err(eager_missing(py, output, "this tensor is not in the eager graph"));
    };
    if !matches!(reference, Ref::Node { .. }) {
        restore(rec);
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "torch._C eager: this tensor is a leaf of the eager graph -- nothing recorded \
             here produced it, so there is nothing to differentiate through. Upstream says \
             \"element 0 of tensors does not require grad and does not have a grad_fn\"",
        ));
    }

    // **#358.** Which nodes an in-place write landed on, read off before the
    // projection; the walk below refuses the backward if its root reaches one.
    let node_tainted = std::mem::take(&mut rec.node_tainted);
    // The projection. Every field is moved, not copied: the trace lives only
    // for this call and the `Recorder` is already gone.
    let trace = PyCaptureTrace {
        nodes: rec.nodes,
        inputs: Vec::new(),
        consts: rec.consts,
        const_objects: rec.const_objects,
        const_stamps: rec.const_stamps,
        unattributed_at: rec.unattributed_at,
        outputs: vec![reference],
        in_place: false,
        release_after: std::sync::OnceLock::new(),
        plan: std::sync::OnceLock::new(),
    };
    // **A freed graph behind an operand (issue #144).** Walk from `output`
    // over the nodes it depends on and look at the constants they read. A
    // constant that requires grad and carries a `grad_fn` (`has_from_op`) yet
    // is not a node of this tape is the output of an op whose graph an earlier
    // backward consumed: its history is gone, so a gradient flowing into it
    // can never reach the leaves behind it. Treated as an ordinary constant it
    // would make this backward return None for them silently; upstream raises
    // the retain_graph error, and so do we. The question is put to the tensor
    // (as `eager_missing` explains), never to a table of addresses, because
    // addresses are reused after a free. Ownership: the tape owns the nodes
    // that produced a value only until a backward without retain_graph takes
    // it, while the Python tensor keeps its `grad_fn` for as long as the
    // tensor lives; the two lifetimes differ, which is what this detects.
    // Detached tensors and no-grad results have `requires_grad` false and
    // leaves have no `grad_fn`, so neither matches.
    //
    // **A written value behind an operand (#358).** The same walk refuses a
    // root that reaches a node an in-place write landed on
    // (`Recorder::taint_holders_of`): the value that node holds is not the
    // one its op saw, so its rule would differentiate a program that never
    // ran. A root that reaches no such node answers, which is upstream's
    // granularity: its version check runs when a node unpacks what it saved.
    if let Ref::Node { node: root, .. } = reference {
        let mut seen = vec![false; trace.nodes.len()];
        let mut stack = vec![root];
        let mut freed: Option<usize> = None;
        while let Some(index) = stack.pop() {
            if std::mem::replace(&mut seen[index], true) {
                continue;
            }
            if node_tainted.get(index).copied().unwrap_or(false) {
                return Err(crate::err::not_implemented(format!(
                    "torch._C eager: cannot differentiate this graph -- {WRITE_INTO_HELD}"
                )));
            }
            let node = &trace.nodes[index];
            let mut visit = |r: Ref| match r {
                Ref::Node { node: n, .. } => stack.push(n),
                Ref::Const(c) => {
                    if freed.is_none() {
                        if let Ok(tensor) = trace.const_objects[c].bind(py).cast::<PyTensorBase>() {
                            let requires = tensor
                                .getattr("requires_grad")
                                .and_then(|v| v.extract::<bool>())
                                .unwrap_or(false);
                            let had = tensor.try_borrow().map(|t| t.has_from_op()).unwrap_or(false);
                            if requires && had {
                                freed = Some(c);
                            }
                        }
                    }
                }
                Ref::Input(_) => {}
            };
            for arg in &node.args {
                crate::tape::walk_refs(arg, &mut visit);
            }
            for (_, arg) in &node.kwargs {
                crate::tape::walk_refs(arg, &mut visit);
            }
        }
        if let Some(c) = freed {
            if eager_enabled() {
                return Err(eager_missing(
                    py,
                    trace.const_objects[c].bind(py),
                    "a tensor this graph reads has no graph left",
                ));
            }
        }
    }
    // W10a, unchanged and now load-bearing for a second caller: a leaf that
    // moved between the op that read it and this backward is refused by name
    // rather than differentiated at its new value.
    //
    // **W10a's freshness check, and what a real model did to it**
    // (docs/training/BACKWARD8.md §2). `docs/training/BACKWARD7.md` §10 row 3 predicted that a
    // mid-forward buffer write would be refused here where upstream answers,
    // and named two: a KV cache and a batch-norm running statistic. Measured,
    // both, on real models:
    //
    // * **The KV cache does not reach this at all.** transformers'
    //   `DynamicCache` grows by `torch.cat`, which allocates; there is no
    //   in-place write for a storage guard to see. SmolLM2-135M with
    //   `use_cache=True`, prefilled and decoded and differentiated, answers,
    //   and the gradient agrees with 2.13.0.
    // * **The batch-norm statistic did reach it, and it was this guard's own
    //   fault.** `aten.rs` calls `eager_record` -- which stamps the constant
    //   -- before `note_mutation`, which then bumped the same storage for the
    //   write the kernel had already made, so the tape refused *its own
    //   forward*. `Recorder::forgive_own_write` counts that write once, and a
    //   training-mode BatchNorm now differentiates.
    //
    // What is left refusing here is a genuinely second write: an
    // `optimizer.step()` before the `backward()`, a `zero_()` on a recorded
    // buffer. The wording is widened rather than replaced, because the message
    // is `PyCaptureTrace`'s and a capture region still raises it verbatim. On
    // the eager path its advice -- *"capture the region again"* -- names a call
    // the caller never made, and a refusal that tells you to do something
    // impossible is a worse refusal than one that admits it.
    if let Err(stale) = trace.check_constants_are_fresh(py) {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
            "{}\n\nThere is no region to capture again: this is the eager tape, and the \
             write happened between the op that read this tensor and backward() \
             (docs/training/BACKWARD8.md §2). Take the gradient before the write -- backward() \
             before optimizer.step(), not after -- or run the write under torch.no_grad() \
             on a tensor no graph depends on",
            stale.value(py).str().map(|s| s.to_string()).unwrap_or_default()
        )));
    }

    // Which constants a gradient is wanted for: upstream's rule, read off the
    // flag `docs/training/BACKWARD4.md` landed. `wrt_set` does the dtype half.
    let selected: Vec<usize> = match wrt.filter(|value| !value.is_none()) {
        Some(value) => {
            let wanted: Vec<Bound<'py, PyAny>> = value.extract()?;
            let mut out = Vec::new();
            for tensor in wanted {
                let at = tensor.as_ptr() as usize;
                match trace
                    .const_objects
                    .iter()
                    .position(|c| c.bind(py).as_ptr() as usize == at)
                {
                    Some(index) => out.push(index),
                    None => {
                        return Err(pyo3::exceptions::PyRuntimeError::new_err(
                            "torch._C eager: a tensor named in wrt is not a leaf of this \
                             graph -- nothing recorded here read it, so no gradient flows \
                             to it. Upstream returns None for the same case under \
                             allow_unused=True",
                        ))
                    }
                }
            }
            out
        }
        None => {
            let mut out = Vec::new();
            for (index, object) in trace.const_objects.iter().enumerate() {
                if let Ok(tensor) = object.bind(py).cast::<PyTensorBase>() {
                    let wants = tensor
                        .getattr("requires_grad")
                        .and_then(|v| v.extract::<bool>())
                        .unwrap_or(false);
                    if wants {
                        out.push(index);
                    }
                }
            }
            out
        }
    };

    // The `Env`, and this is W9's payoff: no replay. `run()` re-executes the
    // whole forward because a `CaptureTrace` kept only shapes; here the values
    // are the ones the program computed, so the gradient is taken at the point
    // the forward actually ran -- which is also why a random draw is safe on
    // this path and refused on the other (docs/graph/CAPTURE.md §9-1).
    let env = Env {
        inputs: Vec::new(),
        consts: trace.const_objects.iter().map(|c| c.clone_ref(py)).collect(),
        nodes: rec
            .node_objects
            .into_iter()
            .map(|slots| {
                slots
                    .into_iter()
                    .map(|slot| slot.unwrap_or_else(|| py.None()))
                    .collect()
            })
            .collect(),
    };

    let seeds = grad_output.filter(|value| !value.is_none());
    let grads = {
        // `create_graph`: the walk runs **on** the tape. With grad mode on,
        // every op a derivative rule issues goes through the door, is marked,
        // and is appended to the live eager tape -- whose `known` map still
        // names the forward's values, because the retained path above
        // duplicated rather than took it. So a rule that reads a forward
        // result (`tanh`'s `1 - y*y`) records a node *of* that result, and
        // the second backward differentiates through it. Without the
        // duplicate the forward's values would be strangers to the new tape
        // and read as constants: a second derivative silently missing every
        // term that goes through them. That is why this is not
        // `NoGradGuard` simply removed.
        let _guard = if create_graph {
            crate::tensor::GradModeGuard::enter(true)
        } else {
            crate::tensor::GradModeGuard::enter(false)
        };
        let indices = PyList::new(py, &selected)?;
        crate::tape::backward_in(py, &trace, &env, seeds, Some(indices.as_any()))?
    };

    // Handed back beside the tensors they belong to, because the caller has no
    // other way to name a constant: the tape assigned those indices, not them.
    let constants = grads.get_item("constants")?.ok_or_else(|| {
        pyo3::exceptions::PyRuntimeError::new_err("torch._C eager: tape returned no constants")
    })?;
    let out = PyDict::new(py);
    out.set_item("tensors", PyList::new(py, trace.const_objects.iter().map(|c| c.clone_ref(py)))?)?;
    out.set_item("grads", constants)?;
    out.set_item("wrt", PyList::new(py, &selected)?)?;
    out.set_item("nodes", trace.nodes.len())?;
    Ok(out)
}

/// Record one `torch.autograd.Function` call on the eager tape (issue #10,
/// docs/training/BACKWARD10.md §2).
///
/// The node's op is `tape::FUNCTION_OP`, its first argument is the `ctx` --
/// held as a literal, which is how the tape comes to hold a *callback* rather
/// than an op -- and its second is one entry per forward argument: the tensor,
/// or `None`. Its outputs are the forward's outputs with `None` in the slots
/// that are not differentiable, so the record calls them `Slot::Other` and no
/// gradient is accumulated there.
///
/// Called by `_FunctionBase.apply` in `bootstrap.py` only when upstream would
/// build a node (grad mode on, a tensor argument requiring grad). Returns
/// whether the tape took it; a capture region refuses rather than records,
/// because a trace replays through `aten_dispatch` and a callback is not an
/// op it can replay.
#[pyfunction]
#[pyo3(name = "_eager_record_function")]
pub fn eager_record_function<'py>(
    py: Python<'py>,
    ctx: &Bound<'py, PyAny>,
    inputs: &Bound<'py, PyTuple>,
    outputs: &Bound<'py, PyTuple>,
) -> PyResult<bool> {
    if is_active() {
        return Err(crate::err::not_implemented(
            "torch._C eager: an autograd.Function on a gradient path inside a capture \
             region -- a trace replays aten ops through the door and cannot replay a \
             Python callback"
                .to_string(),
        ));
    }
    if !eager_enabled() {
        return Ok(false);
    }
    let args = PyTuple::new(py, [ctx.clone().into_any(), inputs.clone().into_any()])?;
    let out = outputs.clone().into_any().unbind();
    eager_record(py, crate::tape::FUNCTION_OP, &args, None, &out);
    Ok(true)
}

/// The two ways a tensor can fail to be differentiable here, told apart.
///
/// "The graph was freed" and "this never had a graph" are the same absence in
/// `known`, and upstream distinguishes them by message -- `retain_graph` for
/// the first, *"does not have a grad_fn"* for the second. Getting it wrong
/// sends a reader to the wrong half of the problem.
///
/// The question is asked of the **tensor** and not of a table of remembered
/// addresses. An earlier version of this kept the freed tape's addresses in a
/// side set, and the first program that exercised both branches got the wrong
/// message: a freed address had been reused by an unrelated tensor. The
/// tensor's own `grad_fn` cannot be wrong that way -- it is set by the door at
/// the moment the op ran, it is exactly upstream's condition, and a tensor
/// carrying one whose graph is gone is precisely the `retain_graph` case.
fn eager_missing(py: Python<'_>, output: &Bound<'_, PyAny>, generic: &str) -> PyErr {
    let had_a_node = output
        .cast::<PyTensorBase>()
        .ok()
        .and_then(|cell| cell.try_borrow().ok().map(|t| t.has_from_op()))
        .unwrap_or(false);
    let _ = py;
    // `eager_enabled()` as well as the `grad_fn`: with the recorder switched
    // off a tensor still gets a `grad_fn` (that is `mark_from_op`, which is
    // W5 and not W8), and calling its graph "freed" would send the reader
    // looking for a `retain_graph` that was never the problem.
    if had_a_node && eager_enabled() {
        return pyo3::exceptions::PyRuntimeError::new_err(
            "torch._C eager: Trying to backward through the graph a second time -- the \
             saved intermediate values have already been freed. This is upstream's \
             retain_graph=False default, and it is the whole of the lifetime rule: a \
             backward consumes the graph it walks (docs/training/BACKWARD5.md §3 measured what is \
             being released -- 302.6 MiB for SmolLM2-135M at S=128). Run the forward again, \
             or keep a reference to what you need, or pass retain_graph=True",
        );
    }
    pyo3::exceptions::PyRuntimeError::new_err(format!(
        "torch._C eager: {generic}. A tensor is in the eager graph only if an op produced \
         it under grad mode from an operand that requires one -- which is upstream's \
         condition for grad_fn being non-None, and `.grad_fn` reports it. Upstream says \
         \"element 0 of tensors does not require grad and does not have a grad_fn\""
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCaptureValue>()?;
    m.add_class::<PyCaptureTrace>()?;
    m.add_class::<crate::guard_plan::PyGuardPlan>()?;
    m.add_function(wrap_pyfunction!(capture_active, m)?)?;
    m.add_function(wrap_pyfunction!(capture_replay_profile, m)?)?;
    m.add_function(wrap_pyfunction!(capture_replay_held_peak, m)?)?;
    m.add_function(wrap_pyfunction!(capture_replay_counters, m)?)?;
    m.add_function(wrap_pyfunction!(capture_reason, m)?)?;
    m.add_function(wrap_pyfunction!(capture_begin, m)?)?;
    m.add_function(wrap_pyfunction!(capture_abandon, m)?)?;
    m.add_function(wrap_pyfunction!(capture_end, m)?)?;
    m.add_function(wrap_pyfunction!(capture_value, m)?)?;
    m.add_function(wrap_pyfunction!(capture_restore, m)?)?;
    m.add_function(wrap_pyfunction!(eager_backward, m)?)?;
    m.add_function(wrap_pyfunction!(eager_record_function, m)?)?;
    m.add_function(wrap_pyfunction!(eager_reset, m)?)?;
    m.add_function(wrap_pyfunction!(eager_tape_size, m)?)?;
    m.add_function(wrap_pyfunction!(eager_reason, m)?)?;
    m.add_function(wrap_pyfunction!(eager_set_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(eager_enabled_py, m)?)?;
    m.add_function(wrap_pyfunction!(eager_tape_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(eager_max_nodes_py, m)?)?;
    m.add_function(wrap_pyfunction!(eager_set_max_nodes, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mutating_ops_are_recognised_by_torchs_own_spelling() {
        for op in [
            "aten.add_.Tensor",
            "aten.relu_.default",
            "aten.fill_.Scalar",
            "aten.zero_.default",
            "aten.copy_.default",
            "aten.uniform_.default",
            "aten.normal_.default",
        ] {
            assert!(is_mutating(op), "{op}");
        }
        // The trailing underscore is on the *op name*, not anywhere in it.
        for op in [
            "aten.add.Tensor",
            "aten._to_copy.default",
            "aten._softmax.default",
            "aten.lift_fresh.default",
            "aten._local_scalar_dense.default",
            "aten.split_with_sizes.default",
            "aten._unsafe_view.default",
        ] {
            assert!(!is_mutating(op), "{op}");
        }
    }

    #[test]
    fn every_refusal_names_the_op_it_refuses() {
        for op in ["aten.add_.Tensor", "aten._local_scalar_dense.default", "aten.multinomial.default"]
        {
            let reason = refusal_for(op, false).expect(op);
            assert!(reason.contains(op), "{reason}");
        }
        assert!(refusal_for("aten.add.Tensor", false).is_none());
    }

    #[test]
    fn an_in_place_recording_takes_writes_and_still_refuses_the_rest() {
        assert!(refusal_for("aten.add_.Tensor", true).is_none());
        assert!(refusal_for("aten.index_copy_.default", true).is_none());
        for op in ["aten._local_scalar_dense.default", "aten.multinomial.default", "aten.nonzero.default"] {
            let reason = refusal_for(op, true).expect(op);
            assert!(reason.contains(op), "{reason}");
        }
    }
}
