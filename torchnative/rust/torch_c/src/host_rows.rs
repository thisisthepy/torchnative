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

use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Parts per thread.
const SHARES: usize = 4;

/// `split_out` calls that went to the pool.
static SPLIT_CALLS: AtomicU64 = AtomicU64::new(0);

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

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(row_threads_counters, m)?)
}
