//! The weights file of issue #710, step 2: a reader that works on the bytes of a file and nothing else.
//!
//! `parse` turns `&[u8]` (the caller maps the file read-only, or reads it) into `Weights`: the table, and for
//! each tensor the slice of the bytes that it is. Nothing is copied. The format is written out in
//! `torchnative/python/torchnative/compile/weights.py`, which writes it; in short: a header of 72 bytes (magic,
//! format number, minimum reader, length and SHA-256 of the table, offset and length of the data), the table,
//! zeros up to a multiple of 16,384, and the data with every tensor at a multiple of 64.
//!
//! What `parse` checks: the header and the hash of the table, every encoding, dtype, layout and pack class
//! against the closed lists, that what is stored can be seen as what the table says, that a tensor's length is
//! that of its shape, that it is aligned and inside the data, that no two tensors overlap unless they are the
//! same bytes under two names, and that no name is empty, twice, or not UTF-8. No input, however damaged, makes
//! it panic or allocate more than its table holds. The hashes of the data are not read here (hashing a
//! gigabyte at every start is too slow): `verify_data` does that, and the caller says when.

use crate::plan::{Dtype, Encoding, Plan};
use crate::sha256::sha256;
use std::collections::HashMap;
use std::fmt;

const MAGIC: &[u8; 8] = b"TNWGHT\r\n";
const HEADER: usize = 72;
const ALIGN: u64 = 64;
const PAGE: u64 = 16384;
const BLOCK: u64 = 32;
const MOST_RANK: u8 = 16;
/// The smallest entry in the table: a name of one byte, five bytes of kinds, no dimension, offset, length, hash.
const LEAST_ENTRY: usize = 4 + 1 + 5 + 16 + 32;
/// What this reader is: a file whose minimum reader is above it is refused.
pub const READER: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightsError {
    pub msg: String,
}

impl fmt::Display for WeightsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for WeightsError {}

type Res<T> = Result<T, WeightsError>;

fn err<T>(msg: impl Into<String>) -> Res<T> {
    Err(WeightsError { msg: msg.into() })
}

/// How the bytes of a tensor are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stored {
    F32,
    F16,
    Bf16,
    I64,
    Bool,
    /// Blocks of 32 values in 34 bytes (GGML's own).
    Q8_0,
    /// Blocks of 32 values in 18 bytes.
    Q4_0,
}

impl Stored {
    fn from_code(code: u8) -> Option<Stored> {
        Some(match code {
            1 => Stored::F32,
            2 => Stored::F16,
            3 => Stored::Bf16,
            4 => Stored::I64,
            5 => Stored::Bool,
            6 => Stored::Q8_0,
            7 => Stored::Q4_0,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Stored::F32 => "float32",
            Stored::F16 => "float16",
            Stored::Bf16 => "bfloat16",
            Stored::I64 => "int64",
            Stored::Bool => "bool",
            Stored::Q8_0 => "q8_0",
            Stored::Q4_0 => "q4_0",
        }
    }

    /// Bytes of an element, or of a block of 32 for the quantised ones.
    pub fn unit(self) -> u64 {
        match self {
            Stored::F32 => 4,
            Stored::F16 | Stored::Bf16 => 2,
            Stored::I64 => 8,
            Stored::Bool => 1,
            Stored::Q8_0 => 34,
            Stored::Q4_0 => 18,
        }
    }

    pub fn is_blocks(self) -> bool {
        matches!(self, Stored::Q8_0 | Stored::Q4_0)
    }
}

/// For which class of processor a packed order holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pack {
    /// Four rows interleaved in blocks of 8 bytes (the `smmla` kernel).
    ArmSmmla,
    /// Four rows interleaved in blocks of 4 bytes (the `sdot` kernel).
    ArmSdot,
}

impl Pack {
    fn from_code(code: u8) -> Option<Pack> {
        match code {
            1 => Some(Pack::ArmSmmla),
            2 => Some(Pack::ArmSdot),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Pack::ArmSmmla => "arm-smmla",
            Pack::ArmSdot => "arm-sdot",
        }
    }
}

/// The order of the blocks: the plain one every kernel reads, or one for a class of processor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Plain,
    Packed(Pack),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub stored: Stored,
    /// What the graph sees: `Float32` of a tensor stored as `Bf16` means widening gives the same bits.
    pub seen: Dtype,
    pub layout: Layout,
    pub shape: Vec<u64>,
    /// From the start of the data, a multiple of 64.
    pub offset: u64,
    pub length: u64,
    pub sha256: [u8; 32],
}

/// The tensors of a file and the bytes they are in.
#[derive(Debug)]
pub struct Weights<'a> {
    pub format: u32,
    pub min_reader: u32,
    /// Where the data begin in the file, a multiple of 16,384.
    pub data_offset: u64,
    tensors: Vec<Tensor>,
    index: HashMap<String, usize>,
    data: &'a [u8],
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        if n > self.bytes.len() - self.at {
            return err("the table ends inside a tensor");
        }
        self.at += n;
        Ok(&self.bytes[self.at - n..self.at])
    }

    fn u8(&mut self) -> Res<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Res<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap_or([0; 4])))
    }

    fn u64(&mut self) -> Res<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap_or([0; 8])))
    }
}

fn header_u32(b: &[u8], at: usize) -> u32 {
    b.get(at..at + 4).and_then(|s| s.try_into().ok()).map_or(0, u32::from_le_bytes)
}

fn header_u64(b: &[u8], at: usize) -> u64 {
    b.get(at..at + 8).and_then(|s| s.try_into().ok()).map_or(0, u64::from_le_bytes)
}

fn align_up(n: u64, to: u64) -> Option<u64> {
    n.checked_add(to - 1).map(|v| v / to * to)
}

/// The length that `shape` has in `stored`, or why it has none.
fn length_of(stored: Stored, shape: &[u64]) -> Res<u64> {
    let mut elements: u64 = 1;
    for &d in shape {
        elements = match elements.checked_mul(d) {
            Some(v) => v,
            None => return err("the shape has more elements than a number of 64 bits holds"),
        };
    }
    if stored.is_blocks() {
        if shape.len() != 2 {
            return err(format!("{} holds a matrix, not rank {}", stored.name(), shape.len()));
        }
        if shape[1] % BLOCK != 0 {
            return err(format!("{} holds blocks of {BLOCK} values, a row has {}", stored.name(), shape[1]));
        }
        elements /= BLOCK;
    }
    match elements.checked_mul(stored.unit()) {
        Some(v) => Ok(v),
        None => err("the tensor is more bytes than a number of 64 bits holds"),
    }
}

pub fn parse(file: &[u8]) -> Res<Weights<'_>> {
    if file.len() < 8 || &file[..8] != MAGIC {
        return err(if file.len() < 8 { "not a weights file: too short" } else { "not a weights file: the magic is not there" });
    }
    if file.len() < HEADER {
        return err("not a weights file: the header is cut");
    }
    let (format, min_reader) = (header_u32(file, 8), header_u32(file, 12));
    if min_reader > READER {
        return err(format!("the file needs a reader of number {min_reader}; this one is {READER}"));
    }
    let table_len = header_u64(file, 16);
    if table_len > (file.len() - HEADER) as u64 {
        return err("the table reaches past the end of the file");
    }
    let table = &file[HEADER..HEADER + table_len as usize];
    if sha256(table)[..] != file[24..56] {
        return err("the table does not match its hash");
    }
    let (data_offset, data_len) = (header_u64(file, 56), header_u64(file, 64));
    let want = align_up(HEADER as u64 + table_len, PAGE);
    if Some(data_offset) != want || data_offset.checked_add(data_len) != Some(file.len() as u64) {
        return err("the data are not where the header says: the offset is not the next page after the table, or the file is cut or longer");
    }
    let data = &file[data_offset as usize..];

    let mut cur = Cursor { bytes: table, at: 0 };
    let count = cur.u32()? as usize;
    if count > (table.len() - cur.at) / LEAST_ENTRY {
        return err(format!("the count of tensors ({count}) is more than a table of {} bytes holds", table.len()));
    }
    let mut tensors = Vec::with_capacity(count);
    let mut index = HashMap::with_capacity(count);
    for _ in 0..count {
        let name_len = cur.u32()? as usize;
        let name = match std::str::from_utf8(cur.take(name_len)?) {
            Ok(s) if !s.is_empty() => s.to_string(),
            Ok(_) => return err("a tensor has no name"),
            Err(_) => return err("a name is not UTF-8"),
        };
        let (code, seen, layout, pack, rank) = (cur.u8()?, cur.u8()?, cur.u8()?, cur.u8()?, cur.u8()?);
        let Some(stored) = Stored::from_code(code) else {
            return err(format!("{name:?}: an encoding ({code}) that this reader does not know"));
        };
        let Some(seen) = Dtype::from_code(seen) else {
            return err(format!("{name:?}: a dtype that this reader does not know"));
        };
        if rank > MOST_RANK {
            return err(format!("{name:?}: rank {rank} is more than {MOST_RANK}"));
        }
        let layout = match (layout, Pack::from_code(pack), pack) {
            (0, _, 0) => Layout::Plain,
            (0, _, _) => return err(format!("{name:?}: a plain order has no pack class")),
            (1, Some(p), _) => Layout::Packed(p),
            (1, None, _) => return err(format!("{name:?}: a packed order names its pack class")),
            _ => return err(format!("{name:?}: a layout that this reader does not know")),
        };
        let mut shape = Vec::with_capacity(usize::from(rank));
        for _ in 0..rank {
            shape.push(cur.u64()?);
        }
        let (offset, length) = (cur.u64()?, cur.u64()?);
        let sha: [u8; 32] = cur.take(32)?.try_into().unwrap_or([0; 32]);

        let ok_seen = if stored.is_blocks() {
            seen == Dtype::Float32
        } else {
            match (stored, seen) {
                (Stored::F32, Dtype::Float32) | (Stored::F16, Dtype::Float16) | (Stored::Bf16, Dtype::BFloat16) => true,
                (Stored::Bf16, Dtype::Float32) | (Stored::I64, Dtype::Int64) | (Stored::Bool, Dtype::Bool) => true,
                _ => false,
            }
        };
        if !ok_seen {
            return err(format!("{name:?}: stored as {}, seen as {}, which is no reading of it", stored.name(), seen.name()));
        }
        if let Layout::Packed(_) = layout {
            if !stored.is_blocks() {
                return err(format!("{name:?}: only blocks are packed, not {}", stored.name()));
            }
            if shape.first().is_none_or(|rows| rows % 4 != 0) {
                return err(format!("{name:?}: four rows are packed together"));
            }
        }
        let want = length_of(stored, &shape).map_err(|e| WeightsError { msg: format!("{name:?}: {}", e.msg) })?;
        if length != want {
            return err(format!("{name:?}: the length is {length} and its shape makes it {want}"));
        }
        if offset % ALIGN != 0 {
            return err(format!("{name:?}: its data at {offset} are not aligned to {ALIGN} bytes"));
        }
        if offset.checked_add(length).is_none_or(|end| end > data_len) {
            return err(format!("{name:?}: its data reach past the end of the data"));
        }
        if index.insert(name.clone(), tensors.len()).is_some() {
            return err(format!("{name:?}: twice in the table"));
        }
        tensors.push(Tensor { name, stored, seen, layout, shape, offset, length, sha256: sha });
    }
    if cur.at != table.len() {
        return err("there are bytes after the last tensor in the table");
    }
    // Two tensors share a place only when they are the same bytes under two names.
    let mut order: Vec<&Tensor> = tensors.iter().filter(|x| x.length > 0).collect();
    order.sort_by_key(|x| (x.offset, x.length));
    let mut last: Option<&Tensor> = None;
    for x in order {
        if let Some(p) = last {
            if x.offset < p.offset + p.length {
                let same = (x.offset, x.length) == (p.offset, p.length)
                    && (x.stored, x.layout, x.sha256) == (p.stored, p.layout, p.sha256);
                if !same {
                    return err(format!("{:?} and {:?} overlap", p.name, x.name));
                }
            }
        }
        if last.is_none_or(|p| x.offset + x.length > p.offset + p.length) {
            last = Some(x);
        }
    }
    Ok(Weights { format, min_reader, data_offset, tensors, index, data })
}

impl<'a> Weights<'a> {
    pub fn tensors(&self) -> &[Tensor] {
        &self.tensors
    }

    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.index.get(name).map(|&at| &self.tensors[at])
    }

    /// The bytes of a tensor of this file: a slice of the bytes that were given, aligned to 64 bytes from the
    /// start of the file's data (and so in the file itself, whose data start on a page).
    pub fn data(&self, tensor: &Tensor) -> &'a [u8] {
        let start = usize::try_from(tensor.offset).unwrap_or(usize::MAX);
        let end = start.saturating_add(usize::try_from(tensor.length).unwrap_or(usize::MAX));
        self.data.get(start..end).unwrap_or(&[])
    }

    /// Hashes the data of every tensor once (tensors that share a place are hashed once) and compares
    /// with the table; says which tensor differs.
    pub fn verify_data(&self) -> Res<()> {
        let mut done: HashMap<(u64, u64), ()> = HashMap::new();
        for x in &self.tensors {
            if done.insert((x.offset, x.length), ()).is_some() {
                continue;
            }
            if sha256(self.data(x)) != x.sha256 {
                return err(format!("{:?}: the data do not match their hash", x.name));
            }
        }
        Ok(())
    }

    /// That every weight and buffer the plan names is in this file, with the shape, the dtype and the
    /// encoding (dense, or blocks) that the plan says. Says every one that is not, not the first only. The
    /// hashes of the data are not looked at (`verify_data`).
    pub fn check(&self, plan: &Plan) -> Res<()> {
        let mut problems: Vec<String> = Vec::new();
        for (at, g) in plan.graphs.iter().enumerate() {
            let named = g
                .inputs
                .iter()
                .filter(|i| matches!(i.kind, crate::plan::InputKind::Weight | crate::plan::InputKind::Buffer))
                .map(|i| (i.name.as_str(), false, i.dtype, &i.shape))
                .chain(g.consts.iter().map(|c| (c.name.as_str(), c.encoding == Encoding::Quantised, c.dtype, &c.shape)));
            for (name, blocks, dtype, shape) in named {
                if let Err(e) = self.check_one(name, blocks, dtype, shape) {
                    let line = format!("graph {at}: {e}");
                    if !problems.contains(&line) {
                        problems.push(line);
                    }
                }
            }
        }
        if problems.is_empty() {
            return Ok(());
        }
        let more = problems.len().saturating_sub(10);
        problems.truncate(10);
        let tail = if more > 0 { format!("; and {more} more") } else { String::new() };
        err(format!("{}{tail}", problems.join("; ")))
    }

    fn check_one(&self, name: &str, blocks: bool, dtype: Dtype, shape: &[crate::plan::Affine]) -> Result<(), String> {
        let Some(t) = self.get(name) else {
            return Err(format!("{name:?} is not in the weights file"));
        };
        let mut want = Vec::with_capacity(shape.len());
        for d in shape {
            if d.a != 0 || d.b != 0 || d.c < 0 {
                return Err(format!("{name:?}: the plan's shape depends on the length or the room, and a file's does not"));
            }
            want.push(d.c as u64);
        }
        if blocks && !t.stored.is_blocks() {
            return Err(format!("{name:?}: the plan wants blocks (q8_0 or q4_0), the file has {}", t.stored.name()));
        }
        if !blocks && t.stored.is_blocks() {
            return Err(format!("{name:?}: the plan wants a dense tensor, the file has {} blocks", t.stored.name()));
        }
        if want != t.shape {
            return Err(format!("{name:?}: the plan has shape {want:?}, the file {:?}", t.shape));
        }
        if t.seen != dtype {
            return Err(format!("{name:?}: the plan's graph sees {}, the file says {}", dtype.name(), t.seen.name()));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "weights_tests.rs"]
mod tests;
