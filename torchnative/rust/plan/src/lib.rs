//! The plan file of issue #710, step 1: a reader that needs no Python.
//!
//! `parse` turns the bytes of a file into a `Plan`, or says in words why it cannot. It checks the header
//! and the hash, every op number and version against the closed table (`ops.txt`), every argument against the
//! type of its parameter, that every reference points to an earlier node or to an input or constant that exists,
//! that no length is beyond what is left of the file, and that the inputs written in place are those that the
//! operations write. No input, however damaged, makes it panic or allocate more than the file holds.

#![forbid(unsafe_code)]

pub mod ops;
pub mod plan;
pub mod sha256;
pub mod weights;

pub use plan::{parse, Affine, Graph, Plan, PlanError, Value};

/// The newest format number this reader understands; a file whose minimum reader is above it is refused.
pub const READER: u32 = 1;
