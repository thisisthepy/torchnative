//! Row-wise host loops split over candle's persistent `BarrierPool` (issue
//! #572): the operators around a prompt's matrix products (`silu(gate) * up`,
//! RMSNorm, the rotary embedding, the attention's row tiles), which ran on one
//! thread or in one equal share per thread.
//!
//! The units are handed out as threads ask for them, `SHARES` per thread, not
//! one equal part each: a phone's cores differ in speed by a factor of two or
//! more, and with equal parts every call lasts as long as its slowest core.
//! Which thread runs a unit changes no value: a unit's arithmetic reads only
//! the inputs and writes only its own part of the output.
//!
//! `TORCHNATIVE_ROW_THREADS=0` keeps the loops that used to run on one thread
//! there, for an A/B on the same binary.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Parts per thread.
const SHARES: usize = 4;

/// `split_out` calls that went to the pool.
static SPLIT_CALLS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Set while `decoder_layer` runs its steps back to back.
    static HOT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Floats from which a loop is split between the steps of a decoder layer,
/// where the workers are still spinning from the step before: a hand-off then
/// costs about a microsecond, not the tens of a sleeping worker's.
const HOT_MIN: usize = 1024;

/// Marks this thread as inside a decoder layer until dropped.
pub(crate) struct Hot(bool);

impl Hot {
    pub(crate) fn begin() -> Self {
        Hot(HOT.with(|h| h.replace(true)))
    }
}

impl Drop for Hot {
    fn drop(&mut self) {
        HOT.with(|h| h.set(self.0));
    }
}

/// Whether the pool's workers are expected to be awake (`Hot`).
pub(crate) fn hot() -> bool {
    HOT.with(|h| h.get())
}

/// The size a loop is split from: its own threshold, or `HOT_MIN` if lower
/// while the workers are awake.
pub(crate) fn split_from(min: usize) -> usize {
    if hot() { min.min(HOT_MIN) } else { min }
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("TORCHNATIVE_ROW_THREADS").as_deref(), Ok("0")))
}

/// `f(start, end)` over `0..units` in disjoint ranges that cover it, on every
/// thread of the pool. Returns when all of them have run.
pub(crate) fn for_units<F: Fn(usize, usize) + Sync>(units: usize, f: F) {
    let pool = candle_core::utils::barrier_pool();
    let step = units.div_ceil((pool.n_workers() + 1) * SHARES).max(1);
    let next = AtomicUsize::new(0);
    pool.execute(|_| loop {
        let start = next.fetch_add(step, Ordering::Relaxed);
        if start >= units {
            return;
        }
        f(start, units.min(start + step));
    });
}

/// `f(first, part)` over `out` cut in units of `unit` floats (the last one may
/// be short), `part` starting at unit `first`. Split over the pool when `out`
/// holds `min` floats or more, else one call on this thread.
pub(crate) fn split_out<F: Fn(usize, &mut [f32]) + Sync>(out: &mut [f32], unit: usize, min: usize, f: F) {
    let len = out.len();
    let units = len.div_ceil(unit);
    if units < 2 || len < min || !enabled() || candle_core::utils::barrier_pool().n_workers() == 0 {
        return f(0, out);
    }
    SPLIT_CALLS.fetch_add(1, Ordering::Relaxed);
    let base = out.as_mut_ptr() as usize;
    for_units(units, |start, end| {
        let (from, to) = (start * unit, len.min(end * unit));
        // SAFETY: `for_units` hands out disjoint ranges, so no two parts
        // overlap; all lie inside `out`, which is borrowed until every thread
        // is done.
        f(start, unsafe { std::slice::from_raw_parts_mut((base as *mut f32).add(from), to - from) });
    });
}

/// `f(unit, part)` for each unit of `size` values of `out`, over the pool.
pub(crate) fn split_out_of<T: Send, F: Fn(usize, &mut [T]) + Sync>(out: &mut [T], size: usize, f: F) {
    let (units, base) = (out.len() / size, out.as_mut_ptr() as usize);
    for_units(units, |start, end| {
        for unit in start..end {
            // SAFETY: as in `split_out`: `unit * size + size <= out.len()`, and each unit is handed out once.
            f(unit, unsafe { std::slice::from_raw_parts_mut((base as *mut T).add(unit * size), size) });
        }
    });
}

#[cfg(not(tn_native))]
pub use python::register;

/// What Python asks this file; a program without Python is compiled without it (issue #710).
#[cfg(not(tn_native))]
mod python {
    use super::*;
    use pyo3::prelude::*;
    use pyo3::types::PyDict;

    /// `_C._row_threads_counters()`: how many of the calls above were split, for a
    /// test to bracket. Process-wide, never reset.
    #[pyfunction]
    #[pyo3(name = "_row_threads_counters")]
    fn row_threads_counters(py: Python<'_>) -> PyResult<Py<PyAny>> {
        let d = PyDict::new(py);
        d.set_item("enabled", enabled())?;
        d.set_item("threads", candle_core::utils::barrier_pool().n_workers() + 1)?;
        d.set_item("split_calls", SPLIT_CALLS.load(Ordering::Relaxed))?;
        Ok(d.into_any().unbind())
    }

    /// `_C._started_threads()`: the size of each thread pool the kernels use, starting those that have not
    /// started. A pool takes its size from the environment then and keeps it, so this is how
    /// `torch.set_num_threads` finds out whether its number arrived everywhere (SPEC S1.18).
    #[pyfunction]
    #[pyo3(name = "_started_threads")]
    fn started_threads(py: Python<'_>) -> [usize; 4] {
        py.detach(|| {
            [
                rayon::current_num_threads(),
                candle_core::utils::with_threadpool(rayon::current_num_threads),
                candle_core::utils::barrier_pool().n_workers() + 1,
                crate::skinny_gemm::configured_threads().0,
            ]
        })
    }

    pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(started_threads, m)?)?;
        m.add_function(wrap_pyfunction!(row_threads_counters, m)?)
    }
}
