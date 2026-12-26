//! Integers of 2, 4 or 8 bits, packed row by row in a file (issue #596): how
//! Gemma's QAT checkpoints store their tables. The rows are read where they lie.

use pyo3::prelude::*;

/// `_C._PackedIntegers(path, offset, (rows, columns), bits)`: a private, read-only
/// mapping of a part of a file. A value of 2 or 4 bits is stored with half of
/// its range added, the first of a byte in its lowest bits; one of 8 bits is an
/// `i8`. `_C._quantized_embedding` takes it as a table: a token of Gemma 4 E4B
/// reads 3 kB of 832 MB.
#[pyclass(name = "_PackedIntegers", module = "torch._C", frozen)]
pub(crate) struct PackedIntegers {
    map: memmap2::Mmap,
    rows: usize,
    cols: usize,
    bits: usize,
}

#[pymethods]
impl PackedIntegers {
    #[new]
    fn new(path: std::path::PathBuf, offset: u64, shape: (usize, usize), bits: usize) -> PyResult<Self> {
        const OP: &str = "torch._C._PackedIntegers";
        let bad = |text: String| pyo3::exceptions::PyValueError::new_err(format!("{OP}: {text}"));
        let (rows, cols) = shape;
        if !matches!(bits, 2 | 4 | 8) || !(cols * bits).is_multiple_of(8) || rows * cols == 0 {
            return Err(bad(format!("{rows} rows of {cols} values of {bits} bits")));
        }
        let len = rows * cols * bits / 8;
        let file = std::fs::File::open(&path)?;
        if offset + len as u64 > file.metadata()?.len() {
            return Err(bad(format!("{len} bytes from {offset} reach past the end of {}", path.display())));
        }
        // SAFETY: as for a mapped checkpoint (`storage.rs`): the file must not be
        // truncated while the table lives.
        let map = unsafe { memmap2::MmapOptions::new().offset(offset).len(len).map(&file) }?;
        // Neighbouring rows have nothing to do with each other.
        #[cfg(unix)]
        let _ = map.advise(memmap2::Advice::Random);
        Ok(Self { map, rows, cols, bits })
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Itself: nothing in it changes.
    fn __deepcopy__(slf: Py<Self>, _memo: Bound<'_, PyAny>) -> Py<Self> {
        slf
    }

    #[getter]
    fn bits(&self) -> usize {
        self.bits
    }
}

impl PackedIntegers {
    pub(crate) fn nbytes(&self) -> usize {
        self.map.len()
    }

    pub(crate) fn dims(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// The values of row `at` as floats, which hold them exactly.
    pub(crate) fn unpack_row(&self, at: usize, out: &mut [f32]) {
        let width = self.cols * self.bits / 8;
        let row = &self.map[at * width..(at + 1) * width];
        match self.bits {
            8 => out.iter_mut().zip(row).for_each(|(out, &v)| *out = v as i8 as f32),
            4 => {
                for (out, &v) in out.chunks_exact_mut(2).zip(row) {
                    out[0] = (v & 15) as f32 - 8.0;
                    out[1] = (v >> 4) as f32 - 8.0;
                }
            }
            _ => {
                for (out, &v) in out.chunks_exact_mut(4).zip(row) {
                    for (i, out) in out.iter_mut().enumerate() {
                        *out = (v >> (2 * i) & 3) as f32 - 2.0;
                    }
                }
            }
        }
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PackedIntegers>()
}
