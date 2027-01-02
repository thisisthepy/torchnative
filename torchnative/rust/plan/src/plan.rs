//! The plan file: layout, reading and checking. All integers are little endian.
//!
//! ```text
//! file    = "TNPLAN\r\n" u32 format  u32 minimum-reader  u64 payload-length  sha256(payload)  payload
//! payload = section*            section = tag[4] u64 length body      (an unknown tag is skipped)
//! OPVR    = u32 n, n * (u16 op number, u16 version of its meaning)
//! GRPH    = u8 proof (0 one record, 1 two, 2 four)  4 * i64 (valid L low, high, R low, high)
//!           u32 n inputs  (u8 kind, u32 layer, string name, u8 dtype, shape)
//!           u32 n consts  (string name, u8 encoding, u8 dtype, shape)
//!           u32 n nodes   (u16 op, one value for each parameter of the op, u8 n outputs,
//!                          n * (u8 present, [u8 dtype, shape]))
//!           u32 logits node, u8 its output;  u32 n, n * u32 inputs written in place
//! LIMT    = u32 graph, u32 n, n * affine: the graph is used where none of them is negative, which may be beyond
//!           the recorded range `valid`; without this section that range is all
//! shape   = u8 rank, rank * affine           affine = u8 flags (1: a, 2: b) i64 c [i64 a] [i64 b]
//! value   = u8 tag, body (none, bool, affine, f64, dtype, device, node u32 u8, input u32, const u32, list u32 n values)
//! ```
//! An integer is `c + a*L + b*R`, L the number of tokens of the call and R the room of the cache.

use crate::ops::{self, Effect, OpInfo, Ty};
use crate::sha256::sha256;
use crate::READER;
use std::fmt;

const MAGIC: &[u8; 8] = b"TNPLAN\r\n";
const HEADER: usize = 8 + 4 + 4 + 8 + 32;
const NO_LAYER: u32 = u32::MAX;
const MAX_RANK: u8 = 64;
const MAX_DEPTH: usize = 8;

/// Why a file is not a plan, in words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanError {
    pub msg: String,
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for PlanError {}

type Res<T> = Result<T, PlanError>;

fn err<T>(msg: impl Into<String>) -> Res<T> {
    Err(PlanError { msg: msg.into() })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Affine {
    pub c: i64,
    pub a: i64,
    pub b: i64,
}

impl Affine {
    /// The value at length `l` and room `r`; `None` if it does not fit an `i64`.
    pub fn eval(&self, l: i64, r: i64) -> Option<i64> {
        let v = i128::from(self.c) + i128::from(self.a) * i128::from(l) + i128::from(self.b) * i128::from(r);
        i64::try_from(v).ok()
    }
}

impl fmt::Display for Affine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for (k, name) in [(self.a, "L"), (self.b, "R")] {
            if k == 0 {
                continue;
            }
            let sign = if k < 0 { "-" } else if first { "" } else { "+" };
            let mag = k.unsigned_abs();
            if mag == 1 {
                write!(f, "{sign}{name}")?;
            } else {
                write!(f, "{sign}{mag}{name}")?;
            }
            first = false;
        }
        if first {
            write!(f, "{}", self.c)
        } else if self.c > 0 {
            write!(f, "+{}", self.c)
        } else if self.c < 0 {
            write!(f, "{}", self.c)
        } else {
            Ok(())
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Float16,
    BFloat16,
    Float32,
    Float64,
    Int8,
    Int16,
    Int32,
    Int64,
    Uint8,
    Bool,
}

impl Dtype {
    pub(crate) fn from_code(code: u8) -> Option<Dtype> {
        Some(match code {
            1 => Dtype::Float16,
            2 => Dtype::BFloat16,
            3 => Dtype::Float32,
            4 => Dtype::Float64,
            5 => Dtype::Int8,
            6 => Dtype::Int16,
            7 => Dtype::Int32,
            8 => Dtype::Int64,
            9 => Dtype::Uint8,
            10 => Dtype::Bool,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Dtype::Float16 => "float16",
            Dtype::BFloat16 => "bfloat16",
            Dtype::Float32 => "float32",
            Dtype::Float64 => "float64",
            Dtype::Int8 => "int8",
            Dtype::Int16 => "int16",
            Dtype::Int32 => "int32",
            Dtype::Int64 => "int64",
            Dtype::Uint8 => "uint8",
            Dtype::Bool => "bool",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputKind {
    Tokens,
    Positions,
    Mask,
    CacheKeys,
    CacheValues,
    CachePosition,
    Weight,
    Buffer,
}

impl InputKind {
    fn from_code(code: u8) -> Option<InputKind> {
        Some(match code {
            1 => InputKind::Tokens,
            2 => InputKind::Positions,
            3 => InputKind::Mask,
            4 => InputKind::CacheKeys,
            5 => InputKind::CacheValues,
            6 => InputKind::CachePosition,
            7 => InputKind::Weight,
            8 => InputKind::Buffer,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            InputKind::Tokens => "tokens",
            InputKind::Positions => "positions",
            InputKind::Mask => "mask",
            InputKind::CacheKeys => "cache-keys",
            InputKind::CacheValues => "cache-values",
            InputKind::CachePosition => "cache-position",
            InputKind::Weight => "weight",
            InputKind::Buffer => "buffer",
        }
    }

    fn of_cache(self) -> bool {
        matches!(self, InputKind::CacheKeys | InputKind::CacheValues | InputKind::CachePosition)
    }

    fn named(self) -> bool {
        matches!(self, InputKind::Mask | InputKind::Weight | InputKind::Buffer)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    /// A dense tensor of the dtype given.
    Dense,
    /// Quantised: which format is a matter of the weights file.
    Quantised,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Input {
    pub kind: InputKind,
    pub layer: Option<u32>,
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<Affine>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Const {
    pub name: String,
    pub encoding: Encoding,
    pub dtype: Dtype,
    pub shape: Vec<Affine>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    None,
    Bool(bool),
    Int(Affine),
    Float(f64),
    Dtype(Dtype),
    Device,
    /// Output `.1` of the node `.0`.
    Node(u32, u8),
    Input(u32),
    Const(u32),
    List(Vec<Value>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Out {
    pub dtype: Dtype,
    pub shape: Vec<Affine>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub op: u16,
    pub args: Vec<Value>,
    pub outs: Vec<Option<Out>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Graph {
    /// 0: one record (constants only), 1: two (a line in L or in R), 2: four (a plane).
    pub proof: u8,
    /// The lengths the graph is valid for: L low and high, R low and high.
    pub valid: [i64; 4],
    /// Numbers that must not be negative where the graph is used; `None`: inside `valid` only.
    pub limits: Option<Vec<Affine>>,
    pub inputs: Vec<Input>,
    pub consts: Vec<Const>,
    pub nodes: Vec<Node>,
    pub logits: (u32, u8),
    /// The inputs that an operation writes (the cache), in order.
    pub mutated: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub format: u32,
    pub min_reader: u32,
    pub op_versions: Vec<(u16, u16)>,
    pub graphs: Vec<Graph>,
}

// ---------------------------------------------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------------------------------------------

struct Rd<'a> {
    buf: &'a [u8],
    pos: usize,
    /// Where `buf` starts in the file, for messages.
    base: usize,
}

impl<'a> Rd<'a> {
    fn new(buf: &'a [u8], base: usize) -> Rd<'a> {
        Rd { buf, pos: 0, base }
    }

    fn left(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn at(&self) -> usize {
        self.base.saturating_add(self.pos)
    }

    fn fail<T>(&self, what: &str) -> Res<T> {
        err(format!("{what} (at byte {})", self.at()))
    }

    fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        match self.pos.checked_add(n).and_then(|end| self.buf.get(self.pos..end).map(|s| (end, s))) {
            Some((end, s)) => {
                self.pos = end;
                Ok(s)
            }
            None => self.fail(&format!("the file ends inside a field of {n} bytes")),
        }
    }

    fn arr<const N: usize>(&mut self) -> Res<[u8; N]> {
        let s = self.take(N)?;
        match <[u8; N]>::try_from(s) {
            Ok(a) => Ok(a),
            Err(_) => self.fail("a short field"),
        }
    }

    fn u8(&mut self) -> Res<u8> {
        Ok(u8::from_le_bytes(self.arr()?))
    }

    fn u16(&mut self) -> Res<u16> {
        Ok(u16::from_le_bytes(self.arr()?))
    }

    fn u32(&mut self) -> Res<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }

    fn u64(&mut self) -> Res<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }

    fn i64(&mut self) -> Res<i64> {
        Ok(i64::from_le_bytes(self.arr()?))
    }

    fn f64(&mut self) -> Res<f64> {
        Ok(f64::from_le_bytes(self.arr()?))
    }

    /// A count of items that take at least `least` bytes each: never more than the rest of the body can hold.
    fn count(&mut self, least: usize, what: &str) -> Res<usize> {
        let n = self.u32()?;
        let n = usize::try_from(n).unwrap_or(usize::MAX);
        if n.checked_mul(least).map_or(true, |bytes| bytes > self.left()) {
            return self.fail(&format!("{n} {what} do not fit in what is left of the file"));
        }
        Ok(n)
    }

    fn string(&mut self) -> Res<String> {
        let n = self.u32()?;
        let n = usize::try_from(n).unwrap_or(usize::MAX);
        if n > self.left() {
            return self.fail("a name longer than the rest of the file");
        }
        let raw = self.take(n)?;
        match std::str::from_utf8(raw) {
            Ok(s) => Ok(s.to_string()),
            Err(_) => self.fail("a name that is not UTF-8"),
        }
    }

    fn dtype(&mut self) -> Res<Dtype> {
        let code = self.u8()?;
        match Dtype::from_code(code) {
            Some(d) => Ok(d),
            None => self.fail(&format!("dtype code {code} is not in the list")),
        }
    }

    fn affine(&mut self) -> Res<Affine> {
        let flags = self.u8()?;
        if flags > 3 {
            return self.fail("an integer with unknown flags");
        }
        let c = self.i64()?;
        let a = if flags & 1 != 0 { self.i64()? } else { 0 };
        let b = if flags & 2 != 0 { self.i64()? } else { 0 };
        Ok(Affine { c, a, b })
    }

    fn shape(&mut self) -> Res<Vec<Affine>> {
        let rank = self.u8()?;
        if rank > MAX_RANK {
            return self.fail(&format!("a shape of rank {rank}"));
        }
        (0..rank).map(|_| self.affine()).collect()
    }
}

/// What a body may refer to while it is read.
struct Refs<'a> {
    inputs: usize,
    consts: usize,
    /// The number of outputs of each node read so far (`None` for an output that is not there).
    nodes: &'a [Vec<bool>],
}

fn read_value(rd: &mut Rd, refs: &Refs, depth: usize) -> Res<Value> {
    if depth > MAX_DEPTH {
        return rd.fail("lists nested too deep");
    }
    let tag = rd.u8()?;
    Ok(match tag {
        0 => Value::None,
        1 => match rd.u8()? {
            0 => Value::Bool(false),
            1 => Value::Bool(true),
            _ => return rd.fail("a bool that is neither 0 nor 1"),
        },
        2 => Value::Int(rd.affine()?),
        3 => Value::Float(rd.f64()?),
        4 => Value::Dtype(rd.dtype()?),
        5 => match rd.u8()? {
            0 => Value::Device,
            d => return rd.fail(&format!("device code {d} is not the cpu")),
        },
        6 => {
            let (k, o) = (rd.u32()?, rd.u8()?);
            let ok = usize::try_from(k)
                .ok()
                .and_then(|k| refs.nodes.get(k))
                .and_then(|outs| outs.get(usize::from(o)))
                .copied()
                .unwrap_or(false);
            if !ok {
                return rd.fail(&format!("a reference to output {o} of node {k}, which is not an earlier node's"));
            }
            Value::Node(k, o)
        }
        7 => {
            let i = rd.u32()?;
            if usize::try_from(i).map_or(true, |i| i >= refs.inputs) {
                return rd.fail(&format!("a reference to input {i}, of {}", refs.inputs));
            }
            Value::Input(i)
        }
        8 => {
            let i = rd.u32()?;
            if usize::try_from(i).map_or(true, |i| i >= refs.consts) {
                return rd.fail(&format!("a reference to constant {i}, of {}", refs.consts));
            }
            Value::Const(i)
        }
        9 => {
            let n = rd.count(1, "list items")?;
            let mut items = Vec::with_capacity(n);
            for _ in 0..n {
                items.push(read_value(rd, refs, depth + 1)?);
            }
            Value::List(items)
        }
        t => return rd.fail(&format!("value tag {t} is unknown")),
    })
}

fn is_tensor(v: &Value) -> bool {
    matches!(v, Value::Node(..) | Value::Input(_) | Value::Const(_))
}

fn fits(v: &Value, ty: Ty, optional: bool) -> bool {
    match (v, ty) {
        (Value::None, _) => optional,
        (v, Ty::Tensor) => is_tensor(v),
        (Value::List(items), Ty::Tensors) => items.iter().all(is_tensor),
        (Value::List(items), Ty::Ints) => items.iter().all(|i| matches!(i, Value::Int(_))),
        (Value::Int(_), Ty::Int | Ty::Scalar) => true,
        (Value::Float(_), Ty::Float | Ty::Scalar) => true,
        (Value::Bool(_), Ty::Bool) => true,
        (Value::Dtype(_), Ty::Dtype) => true,
        (Value::Device, Ty::Device) => true,
        _ => false,
    }
}

fn read_graph(body: &[u8], base: usize) -> Res<Graph> {
    let mut rd = Rd::new(body, base);
    let proof = rd.u8()?;
    if proof > 2 {
        return rd.fail(&format!("proof level {proof}"));
    }
    let valid = [rd.i64()?, rd.i64()?, rd.i64()?, rd.i64()?];
    if valid[0] < 0 || valid[2] < 0 || valid[0] > valid[1] || valid[2] > valid[3] {
        return err(format!("the valid lengths {valid:?} are not ranges of non-negative numbers"));
    }
    if proof == 0 && (valid[0] != valid[1] || valid[2] != valid[3]) {
        return err("a graph of one record that is valid for a range");
    }

    let n_inputs = rd.count(11, "inputs")?;
    let mut inputs = Vec::with_capacity(n_inputs);
    for at in 0..n_inputs {
        let code = rd.u8()?;
        let Some(kind) = InputKind::from_code(code) else {
            return rd.fail(&format!("input {at} has kind {code}, which is unknown"));
        };
        let layer = rd.u32()?;
        let name = rd.string()?;
        if kind.of_cache() == (layer == NO_LAYER) || kind.named() == name.is_empty() || (!kind.named() && !name.is_empty()) {
            return rd.fail(&format!("input {at} ({}) has a layer or a name it cannot have", kind.name()));
        }
        let dtype = rd.dtype()?;
        let shape = rd.shape()?;
        inputs.push(Input { kind, layer: (layer != NO_LAYER).then_some(layer), name, dtype, shape });
    }

    let n_consts = rd.count(7, "constants")?;
    let mut consts = Vec::with_capacity(n_consts);
    for at in 0..n_consts {
        let name = rd.string()?;
        let encoding = match rd.u8()? {
            0 => Encoding::Dense,
            1 => Encoding::Quantised,
            e => return rd.fail(&format!("constant {at} has encoding {e}")),
        };
        let dtype = rd.dtype()?;
        let shape = rd.shape()?;
        consts.push(Const { name, encoding, dtype, shape });
    }

    let n_nodes = rd.count(3, "nodes")?;
    let mut nodes: Vec<Node> = Vec::with_capacity(n_nodes);
    let mut present: Vec<Vec<bool>> = Vec::with_capacity(n_nodes);
    for at in 0..n_nodes {
        let number = rd.u16()?;
        let Some(info) = ops::get(number) else {
            return rd.fail(&format!("node {at} has op number {number}, which is not in the table"));
        };
        let refs = Refs { inputs: inputs.len(), consts: consts.len(), nodes: &present };
        let mut args = Vec::with_capacity(info.params.len());
        for p in &info.params {
            let v = read_value(&mut rd, &refs, 0)?;
            if !fits(&v, p.ty, p.optional) {
                return rd.fail(&format!("node {at} ({}): argument {} is not a {:?}", info.name, p.name, p.ty));
            }
            args.push(v);
        }
        let n_out = rd.u8()?;
        if n_out != info.outputs {
            return rd.fail(&format!("node {at} ({}) has {n_out} outputs, the table says {}", info.name, info.outputs));
        }
        let mut outs = Vec::with_capacity(usize::from(n_out));
        for _ in 0..n_out {
            match rd.u8()? {
                0 => outs.push(None),
                1 => {
                    let dtype = rd.dtype()?;
                    outs.push(Some(Out { dtype, shape: rd.shape()? }));
                }
                _ => return rd.fail("an output that is neither there nor not there"),
            }
        }
        present.push(outs.iter().map(Option::is_some).collect());
        nodes.push(Node { op: number, args, outs });
    }

    let logits = (rd.u32()?, rd.u8()?);
    let logits_there = usize::try_from(logits.0)
        .ok()
        .and_then(|k| present.get(k))
        .and_then(|o| o.get(usize::from(logits.1)))
        .copied()
        .unwrap_or(false);
    if !logits_there {
        return err(format!("the logits are output {} of node {}, which is not there", logits.1, logits.0));
    }
    let n_mut = rd.count(4, "inputs written in place")?;
    let mut mutated = Vec::with_capacity(n_mut);
    for _ in 0..n_mut {
        let i = rd.u32()?;
        if usize::try_from(i).map_or(true, |i| i >= inputs.len()) || mutated.last().is_some_and(|&last| last >= i) {
            return rd.fail(&format!("input {i} written in place is out of range or out of order"));
        }
        mutated.push(i);
    }
    if rd.left() != 0 {
        return rd.fail("a graph has bytes left after its last field");
    }
    let graph = Graph { proof, valid, limits: None, inputs, consts, nodes, logits, mutated };
    let derived = graph.written_inputs();
    if derived != graph.mutated {
        return err(format!(
            "the inputs written in place are {:?} in the file, and {:?} by the operations",
            graph.mutated, derived
        ));
    }
    Ok(graph)
}

impl Graph {
    /// Whether the graph may be run for `l` tokens and a cache with room for `r`.
    pub fn serves(&self, l: i64, r: i64) -> bool {
        match &self.limits {
            Some(limits) => limits.iter().all(|d| d.eval(l, r).is_some_and(|v| v >= 0)),
            None => (self.valid[0]..=self.valid[1]).contains(&l) && (self.valid[2]..=self.valid[3]).contains(&r),
        }
    }

    /// The inputs that operations write, found through views, in order.
    pub fn written_inputs(&self) -> Vec<u32> {
        let mut found: Vec<u32> = Vec::new();
        for node in &self.nodes {
            let Some(info) = ops::get(node.op) else { continue };
            if let Effect::Write(at) = info.effect {
                if let Some(i) = node.args.get(at).and_then(|v| self.root_input(v)) {
                    if !found.contains(&i) {
                        found.push(i);
                    }
                }
            }
        }
        found.sort_unstable();
        found
    }

    /// The input that a tensor value is, or is a view of; `None` for the result of an operation that is no view.
    fn root_input(&self, value: &Value) -> Option<u32> {
        let mut v = value;
        // References point back only, so this ends; the bound is for a graph that was not read by `parse`.
        for _ in 0..=self.nodes.len() {
            match v {
                Value::Input(i) => return Some(*i),
                Value::Node(k, _) => {
                    let node = self.nodes.get(usize::try_from(*k).ok()?)?;
                    let info = ops::get(node.op)?;
                    let at = match info.effect {
                        Effect::View(at) | Effect::MaybeView(at) | Effect::Write(at) => at,
                        Effect::None => return None,
                    };
                    v = node.args.get(at)?;
                }
                _ => return None,
            }
        }
        None
    }

    /// Every shape of the graph at length `l` and room `r`: each number must be there and not negative.
    pub fn check_at(&self, l: i64, r: i64) -> Res<()> {
        let ok = |shape: &[Affine]| shape.iter().all(|d| d.eval(l, r).is_some_and(|v| v >= 0));
        for (i, input) in self.inputs.iter().enumerate() {
            if !ok(&input.shape) {
                return err(format!("input {i} has a negative or overflowing dimension at L={l}, R={r}"));
            }
        }
        for (i, c) in self.consts.iter().enumerate() {
            if !ok(&c.shape) {
                return err(format!("constant {i} has a negative or overflowing dimension at L={l}, R={r}"));
            }
        }
        for (i, node) in self.nodes.iter().enumerate() {
            if node.outs.iter().flatten().any(|o| !ok(&o.shape)) {
                return err(format!("node {i} has a negative or overflowing dimension at L={l}, R={r}"));
            }
            if node.args.iter().any(|v| !value_evaluates(v, l, r)) {
                return err(format!("node {i} has an integer argument that overflows at L={l}, R={r}"));
            }
        }
        Ok(())
    }

    /// `check_at` at the four corners of the valid lengths.
    pub fn check_corners(&self) -> Res<()> {
        for l in [self.valid[0], self.valid[1]] {
            for r in [self.valid[2], self.valid[3]] {
                self.check_at(l, r)?;
            }
        }
        Ok(())
    }
}

fn value_evaluates(v: &Value, l: i64, r: i64) -> bool {
    match v {
        Value::Int(a) => a.eval(l, r).is_some(),
        Value::List(items) => items.iter().all(|i| value_evaluates(i, l, r)),
        _ => true,
    }
}

/// The plan in the bytes of `file`. `Err` says why not: nothing in a file makes it panic, and nothing is
/// allocated beyond what the bytes that are there can hold.
pub fn parse(file: &[u8]) -> Res<Plan> {
    parse_with(file, true)
}

/// As `parse`; with `verify` false the hash of the payload is not looked at (tests use it to reach the structure).
pub fn parse_with(file: &[u8], verify: bool) -> Res<Plan> {
    let mut rd = Rd::new(file, 0);
    if file.len() < HEADER {
        return err(format!("{} bytes are fewer than a header of {HEADER}", file.len()));
    }
    if rd.take(8)? != MAGIC {
        return err("the magic is not that of a plan file");
    }
    let format = rd.u32()?;
    let min_reader = rd.u32()?;
    if min_reader > READER {
        return err(format!("the file needs a reader of number {min_reader}; this one is {READER}"));
    }
    if min_reader == 0 || min_reader > format {
        return err(format!("minimum reader {min_reader} with format {format}"));
    }
    let length = rd.u64()?;
    let hash: [u8; 32] = rd.arr()?;
    let have = u64::try_from(rd.left()).unwrap_or(u64::MAX);
    if length > have {
        return err(format!("the header says a payload of {length} bytes, the file holds {have}"));
    }
    if length < have {
        return err(format!("{} bytes after the payload", have - length));
    }
    let payload = rd.take(usize::try_from(length).unwrap_or(0))?;
    if verify && sha256(payload) != hash {
        return err("the hash of the payload is not the header's: the file is damaged");
    }

    let mut rd = Rd::new(payload, HEADER);
    let mut versions: Option<Vec<(u16, u16)>> = None;
    let mut graphs = Vec::new();
    while rd.left() > 0 {
        let tag: [u8; 4] = rd.arr()?;
        let len = rd.u64()?;
        if len > u64::try_from(rd.left()).unwrap_or(0) {
            return rd.fail("a section longer than the rest of the file");
        }
        let start = rd.at();
        let body = rd.take(usize::try_from(len).unwrap_or(0))?;
        match &tag {
            b"OPVR" => {
                if versions.is_some() {
                    return err("two sections of op versions");
                }
                let mut b = Rd::new(body, start);
                let n = b.count(4, "op versions")?;
                let mut list = Vec::with_capacity(n);
                for _ in 0..n {
                    list.push((b.u16()?, b.u16()?));
                }
                if b.left() != 0 {
                    return b.fail("bytes left in the op versions");
                }
                versions = Some(list);
            }
            b"GRPH" => graphs.push(read_graph(body, start)?),
            b"LIMT" => {
                let mut b = Rd::new(body, start);
                let at = b.u32()?;
                // The smallest integer is nine bytes long.
                let n = b.count(9, "limits")?;
                let limits = (0..n).map(|_| b.affine()).collect::<Res<Vec<_>>>()?;
                if b.left() != 0 {
                    return b.fail("bytes left in the limits");
                }
                let graph: Option<&mut Graph> = usize::try_from(at).ok().and_then(|at| graphs.get_mut(at));
                let Some(graph) = graph else { return err(format!("limits of graph {at}, which is not there")) };
                if graph.limits.replace(limits).is_some() {
                    return err(format!("two sections of limits for graph {at}"));
                }
                let [l0, l1, r0, r1] = graph.valid;
                if [(l0, r0), (l0, r1), (l1, r0), (l1, r1)].iter().any(|&(l, r)| !graph.serves(l, r)) {
                    return err(format!("the limits of graph {at} leave out its own records"));
                }
            }
            _ => {} // a section of a newer writer that a reader of this number may skip
        }
    }
    let Some(op_versions) = versions else { return err("no section of op versions") };
    if graphs.is_empty() {
        return err("no graph");
    }
    for &(number, version) in &op_versions {
        match ops::get(number) {
            Some(info) if info.version == version => {}
            Some(info) => {
                return err(format!("op {} is of version {version} in the file and {} here", info.name, info.version))
            }
            None => return err(format!("op number {number} is not in the table")),
        }
    }
    for g in &graphs {
        for n in &g.nodes {
            if !op_versions.iter().any(|&(number, _)| number == n.op) {
                return err(format!("a node of op {} that the file gives no version of", n.op));
            }
        }
    }
    let plan = Plan { format, min_reader, op_versions, graphs };
    Ok(plan)
}

/// The operation a node is, from the table.
pub fn info(node: &Node) -> Option<&'static OpInfo> {
    ops::get(node.op)
}

#[cfg(test)]
mod tests {
    use super::*;

    // A small writer of the format, independent of plan.py, for bytes that the tests build by hand.
    #[derive(Default, Clone)]
    struct W(Vec<u8>);

    impl W {
        fn u8(mut self, v: u8) -> W {
            self.0.push(v);
            self
        }
        fn u16(mut self, v: u16) -> W {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn u32(mut self, v: u32) -> W {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn i64(mut self, v: i64) -> W {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn bytes(mut self, v: &[u8]) -> W {
            self.0.extend_from_slice(v);
            self
        }
        fn name(self, s: &str) -> W {
            self.u32(s.len() as u32).bytes(s.as_bytes())
        }
        /// An integer `c + a*L + b*R`.
        fn aff(self, c: i64, a: i64, b: i64) -> W {
            let w = self.u8(u8::from(a != 0) | (u8::from(b != 0) << 1)).i64(c);
            let w = if a != 0 { w.i64(a) } else { w };
            if b != 0 { w.i64(b) } else { w }
        }
        fn int(self, c: i64) -> W {
            self.u8(2).aff(c, 0, 0)
        }
        fn node(self, k: u32) -> W {
            self.u8(6).u32(k).u8(0)
        }
        fn input(self, i: u32) -> W {
            self.u8(7).u32(i)
        }
        fn konst(self, i: u32) -> W {
            self.u8(8).u32(i)
        }
        fn out(self, dtype: u8, dims: &[(i64, i64, i64)]) -> W {
            let mut w = self.u8(1).u8(dtype).u8(dims.len() as u8);
            for &(c, a, b) in dims {
                w = w.aff(c, a, b);
            }
            w
        }
    }

    fn section(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
        W::default().bytes(tag).bytes(&(body.len() as u64).to_le_bytes()).bytes(body).0
    }

    fn file_with(format: u32, min_reader: u32, payload: &[u8]) -> Vec<u8> {
        W::default()
            .bytes(MAGIC)
            .u32(format)
            .u32(min_reader)
            .bytes(&(payload.len() as u64).to_le_bytes())
            .bytes(&sha256(payload))
            .bytes(payload)
            .0
    }

    const F32: u8 = 3;
    const I64: u8 = 8;

    /// Inputs: 0 tokens [1,L], 1 weight [10,4], 2 keys [1,1,R,2], 3 values [1,1,R,2], 4 cache position [].
    /// Nodes: 0 embedding, 1 quantized_linear, 2 index_copy_ on the keys, 3 slice (a view of the values),
    /// 4 index_copy_ on that view (so on the values), 5 add_ on the cache position, 6 cat (the logits).
    fn graph_body() -> Vec<u8> {
        let mut w = W::default().u8(2).i64(1).i64(16).i64(8).i64(64);
        w = w.u32(5);
        w = w.u8(1).u32(NO_LAYER).name("").u8(I64).u8(2).aff(1, 0, 0).aff(0, 1, 0);
        w = w.u8(7).u32(NO_LAYER).name("model.embed.weight").u8(F32).u8(2).aff(10, 0, 0).aff(4, 0, 0);
        w = w.u8(4).u32(0).name("").u8(F32).u8(4).aff(1, 0, 0).aff(1, 0, 0).aff(0, 0, 1).aff(2, 0, 0);
        w = w.u8(5).u32(0).name("").u8(F32).u8(4).aff(1, 0, 0).aff(1, 0, 0).aff(0, 0, 1).aff(2, 0, 0);
        w = w.u8(6).u32(0).name("").u8(I64).u8(0);
        w = w.u32(1).name("model.mlp.qweight").u8(1).u8(F32).u8(2).aff(2, 0, 0).aff(4, 0, 0);
        w = w.u32(7);
        // 0: embedding(weight=i1, indices=i0, -1, false, false)
        w = w.u16(1).input(1).input(0).int(-1).u8(1).u8(0).u8(1).u8(0).u8(1).out(F32, &[(1, 0, 0), (0, 1, 0), (4, 0, 0)]);
        // 1: quantized_linear(x=n0, weight=c0, bias=None)
        w = w.u16(29).node(0).konst(0).u8(0).u8(1).out(F32, &[(1, 0, 0), (0, 1, 0), (2, 0, 0)]);
        // 2: index_copy_(self=i2, dim=2, index=i0, source=n1)
        w = w.u16(23).input(2).int(2).input(0).node(1).u8(1).out(F32, &[(1, 0, 0), (1, 0, 0), (0, 0, 1), (2, 0, 0)]);
        // 3: slice(self=i3, dim=0, start=None, end=None, step=1)
        w = w.u16(17).input(3).int(0).u8(0).u8(0).int(1).u8(1).out(F32, &[(1, 0, 0), (1, 0, 0), (0, 0, 1), (2, 0, 0)]);
        // 4: index_copy_(self=n3, dim=2, index=i0, source=n1)
        w = w.u16(23).node(3).int(2).input(0).node(1).u8(1).out(F32, &[(1, 0, 0), (1, 0, 0), (0, 0, 1), (2, 0, 0)]);
        // 5: add_(self=i4, other=L, alpha=1)
        w = w.u16(16).input(4).u8(2).aff(0, 1, 0).int(1).u8(1).out(I64, &[]);
        // 6: cat(tensors=[n1, n1], dim=-1)
        w = w.u16(6).u8(9).u32(2).node(1).node(1).int(-1).u8(1).out(F32, &[(1, 0, 0), (0, 1, 0), (4, 0, 0)]);
        w = w.u32(6).u8(0).u32(3).u32(2).u32(3).u32(4);
        w.0
    }

    fn versions() -> Vec<u8> {
        let mut w = W::default().u32(6);
        for n in [1u16, 6, 16, 17, 23, 29] {
            w = w.u16(n).u16(1);
        }
        w.0
    }

    fn tiny_payload() -> Vec<u8> {
        [section(b"OPVR", &versions()), section(b"GRPH", &graph_body())].concat()
    }

    fn tiny() -> Vec<u8> {
        file_with(1, 1, &tiny_payload())
    }

    fn graph_only(body: &[u8]) -> Vec<u8> {
        file_with(1, 1, &[section(b"OPVR", &versions()), section(b"GRPH", body)].concat())
    }

    fn message(file: &[u8]) -> String {
        match parse(file) {
            Ok(_) => String::from("(read without an error)"),
            Err(e) => e.msg,
        }
    }

    #[test]
    fn limits_widen_a_graph_and_their_damage_is_refused() {
        let with = |bodies: &[Vec<u8>]| {
            let mut payload = tiny_payload();
            bodies.iter().for_each(|b| payload.extend(section(b"LIMT", b)));
            file_with(1, 1, &payload)
        };
        // 2 <= L and L < R
        let limits = W::default().u32(0).u32(2).aff(-2, 1, 0).aff(-1, -1, 1).0;
        // The records of the graph are L 1..16, R 8..64, which these leave out.
        assert!(message(&with(&[limits])).contains("leave out its own records"));
        let good = W::default().u32(0).u32(2).aff(-1, 1, 0).aff(16, -1, 1).0;
        let plan = parse(&with(&[good.clone()])).expect("limits");
        let g = &plan.graphs[0];
        assert!(g.serves(1, 1) && g.serves(5000, 8192) && !g.serves(0, 8) && !g.serves(100, 8));
        assert!(!g.serves(i64::MAX, i64::MIN));
        let narrow = parse(&tiny()).expect("no limits");
        assert!(narrow.graphs[0].serves(16, 64) && !narrow.graphs[0].serves(17, 64) && !narrow.graphs[0].serves(16, 7));
        assert!(message(&with(&[good.clone(), good.clone()])).contains("two sections"));
        assert!(message(&with(&[W::default().u32(1).u32(0).0])).contains("not there"));
        assert!(message(&with(&[W::default().u32(0).u32(u32::MAX).0])).contains("do not fit"));
        assert!(message(&with(&[W::default().u32(0).u32(0).u8(9).0])).contains("bytes left"));
        for n in 0..good.len() {
            assert!(parse(&with(&[good[..n].to_vec()])).is_err());
        }
    }

    /// A small generator for the flips: the test must give the same bytes every run.
    struct Xorshift(u64);

    impl Xorshift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[test]
    fn a_plan_built_by_hand_is_read() {
        let plan = parse(&tiny()).expect("the tiny plan");
        assert_eq!((plan.format, plan.min_reader, plan.graphs.len()), (1, 1, 1));
        let g = &plan.graphs[0];
        assert_eq!((g.inputs.len(), g.consts.len(), g.nodes.len()), (5, 1, 7));
        assert_eq!(g.inputs[0].kind, InputKind::Tokens);
        assert_eq!(g.inputs[0].shape[1].eval(9, 96), Some(9));
        assert_eq!(g.inputs[2].shape[2].eval(9, 96), Some(96));
        assert_eq!(g.consts[0].encoding, Encoding::Quantised);
        assert_eq!(g.logits, (6, 0));
        // The keys, the values (through the view) and the cache position are written.
        assert_eq!(g.mutated, vec![2, 3, 4]);
        assert_eq!(g.written_inputs(), vec![2, 3, 4]);
        assert!(g.check_corners().is_ok());
        assert_eq!(g.nodes[5].args[1], Value::Int(Affine { c: 0, a: 1, b: 0 }));
    }

    #[test]
    fn an_affine_prints_and_evaluates() {
        let a = Affine { c: 3, a: 2, b: -1 };
        assert_eq!(a.to_string(), "2L-R+3");
        assert_eq!(Affine { c: 0, a: 1, b: 1 }.to_string(), "L+R");
        assert_eq!(Affine { c: -1, a: 0, b: 0 }.to_string(), "-1");
        assert_eq!(a.eval(10, 4), Some(19));
        assert_eq!(Affine { c: i64::MAX, a: 1, b: 0 }.eval(1, 0), None);
    }

    #[test]
    fn an_unknown_section_is_skipped_and_a_newer_file_is_read() {
        let mut payload = section(b"ZZZZ", b"from the future");
        payload.extend(tiny_payload());
        payload.extend(section(b"YYYY", &[]));
        let plan = parse(&file_with(7, 1, &payload)).expect("newer, minimum reader 1");
        assert_eq!(plan.format, 7);
        assert_eq!(plan.graphs, parse(&tiny()).expect("tiny").graphs);
        let refused = message(&file_with(7, 2, &payload));
        assert!(refused.contains("needs a reader of number 2"), "{refused}");
        assert!(message(&file_with(1, 0, &tiny_payload())).contains("minimum reader 0"));
    }

    #[test]
    fn the_header_is_checked() {
        let good = tiny();
        let mut bad = good.clone();
        bad[0] = b'X';
        assert!(message(&bad).contains("magic"));
        let mut damaged = good.clone();
        let last = damaged.len() - 1;
        damaged[last] ^= 1;
        assert!(message(&damaged).contains("hash"));
        let mut longer = good.clone();
        longer.push(0);
        assert!(message(&longer).contains("after the payload"));
        // A length field of 2^64-1 does not allocate or read: it is beyond the file.
        let mut huge = good.clone();
        huge[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(message(&huge).contains("payload of 18446744073709551615"));
        assert!(message(&[]).contains("fewer than a header"));
        assert!(message(&good[..HEADER]).contains("header says a payload"));
        assert!(message(&file_with(1, 1, &[])).contains("no section of op versions"));
        assert!(message(&file_with(1, 1, &section(b"OPVR", &versions()))).contains("no graph"));
    }

    #[test]
    fn a_length_beyond_the_file_is_an_error_and_not_an_allocation() {
        // A section that says it is 2^40 bytes long.
        let mut payload = section(b"OPVR", &versions());
        payload.extend(b"GRPH");
        payload.extend(&(1u64 << 40).to_le_bytes());
        assert!(message(&file_with(1, 1, &payload)).contains("section longer"));
        // A graph with 2^32-1 inputs, nodes and a name of that length.
        let head = W::default().u8(2).i64(1).i64(16).i64(8).i64(64);
        assert!(message(&graph_only(&head.clone().u32(u32::MAX).0)).contains("do not fit"));
        let names = head.clone().u32(1).u8(7).u32(NO_LAYER).u32(u32::MAX).u8(0).u8(0).0;
        assert!(message(&graph_only(&names)).contains("name longer"));
        let nodes = head.clone().u32(0).u32(0).u32(u32::MAX).0;
        assert!(message(&graph_only(&nodes)).contains("nodes do not fit"));
        // A list of 2^32-1 values inside a node.
        let mut body = graph_body();
        let at = body.windows(5).position(|w| w == [9, 2, 0, 0, 0]).expect("the list of the cat node");
        body[at + 1..at + 5].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(message(&graph_only(&body)).contains("list items do not fit"));
    }

    #[test]
    fn what_a_graph_may_refer_to_is_checked() {
        let good = graph_body();
        let with = |from: &[u8], to: &[u8]| -> String {
            let at = good.windows(from.len()).position(|w| w == from).expect("the bytes to change");
            let mut body = good.clone();
            body[at..at + to.len()].copy_from_slice(to);
            message(&graph_only(&body))
        };
        // node 1: x=n0 becomes n1 (itself), a reference forward
        assert!(with(&[29, 0, 6, 0, 0, 0, 0], &[29, 0, 6, 1, 0, 0, 0]).contains("not an earlier node's"));
        // node 0: indices=i0 becomes i9
        assert!(with(&[7, 1, 0, 0, 0, 7, 0, 0, 0, 0], &[7, 1, 0, 0, 0, 7, 9, 0, 0, 0]).contains("input 9"));
        // node 1: weight=c0 becomes c5
        assert!(with(&[29, 0, 6, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0], &[29, 0, 6, 0, 0, 0, 0, 0, 8, 5, 0, 0, 0]).contains("constant 5"));
        // an op number that is not in the table
        assert!(with(&[29, 0, 6, 0], &[77, 0, 6, 0]).contains("op number 77"));
        // the last input written in place, 4, becomes 0: out of order
        let mut body = good.clone();
        let last = body.len() - 4;
        body[last] = 0;
        assert!(message(&graph_only(&body)).contains("out of range or out of order"));
        // an integer where a tensor is due: node 0's weight=i1 becomes the integer tag
        assert!(with(&[1, 0, 7, 1, 0, 0, 0], &[1, 0, 2, 0, 0, 0, 0]).contains("is not a Tensor"));
    }

    #[test]
    fn versions_and_inputs_written_in_place_are_checked() {
        let mut old = W::default().u32(6);
        for n in [1u16, 6, 16, 17, 23, 29] {
            old = old.u16(n).u16(if n == 23 { 2 } else { 1 });
        }
        let file = file_with(1, 1, &[section(b"OPVR", &old.0), section(b"GRPH", &graph_body())].concat());
        assert!(message(&file).contains("version 2 in the file and 1 here"), "{}", message(&file));
        // an op that the file gives no version of
        let few = W::default().u32(1).u16(1).u16(1).0;
        let file = file_with(1, 1, &[section(b"OPVR", &few), section(b"GRPH", &graph_body())].concat());
        assert!(message(&file).contains("gives no version"));
        // the list of inputs written says [2, 3]
        let mut body = graph_body();
        let n = body.len();
        body.truncate(n - 16);
        body.extend_from_slice(&[2, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]);
        assert!(message(&graph_only(&body)).contains("written in place are [2, 3] in the file, and [2, 3, 4]"));
    }

    #[test]
    fn a_file_cut_anywhere_is_an_error() {
        let file = tiny();
        for n in 0..file.len() {
            assert!(parse(&file[..n]).is_err(), "a prefix of {n} bytes of {} was read", file.len());
        }
        // and the payload cut anywhere, with the header made to fit it
        let payload = tiny_payload();
        for n in 0..payload.len() {
            assert!(parse(&file_with(1, 1, &payload[..n])).is_err(), "a payload cut at {n} was read");
        }
    }

    #[test]
    fn flipped_bytes_never_panic() {
        let payload = tiny_payload();
        let mut rng = Xorshift(0x9e37_79b9_7f4a_7c15);
        let mut read = 0;
        for round in 0..30_000 {
            let mut p = payload.clone();
            for _ in 0..=(round % 3) {
                let at = (rng.next() % p.len() as u64) as usize;
                p[at] ^= 1 << (rng.next() % 8);
            }
            // with the hash made to fit, so that the structure is what is read
            if parse(&file_with(1, 1, &p)).is_ok() {
                read += 1;
            }
            // and the whole file flipped, header included, with and without the hash
            let mut f = file_with(1, 1, &payload);
            let at = (rng.next() % f.len() as u64) as usize;
            f[at] ^= 1 << (rng.next() % 8);
            let _ = parse(&f);
            let _ = parse_with(&f, false);
        }
        // Some flips land in a number that is free (a dimension, a name): those are plans too.
        assert!(read > 0);
    }

    #[test]
    fn random_bytes_are_never_a_plan() {
        let mut rng = Xorshift(88172645463325252);
        for len in [0usize, 1, 7, 8, 55, 56, 57, 200] {
            for _ in 0..200 {
                let bytes: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
                assert!(parse(&bytes).is_err());
                // even with a good header and a hash that fits
                let _ = parse(&file_with(1, 1, &bytes));
            }
        }
    }

    #[test]
    fn the_file_python_wrote_is_read() {
        // tests/tiny.tnplan is written by plan.py from made-up kept data in tests/export/test_plan_file.py, which
        // also holds the two byte for byte equal.
        let bytes = include_bytes!("../tests/tiny.tnplan");
        let plan = parse(bytes).expect("the file of plan.py");
        let g = &plan.graphs[0];
        assert!(g.check_corners().is_ok());
        assert_eq!(g.logits.1, 0);
        assert_eq!(g.mutated, g.written_inputs());
        for n in 0..bytes.len() {
            assert!(parse(&bytes[..n]).is_err());
        }
    }

    /// By hand: `TN_PLAN_REAL=<file> cargo test --release -- --ignored`. A real plan, cut and flipped at random.
    #[test]
    #[ignore]
    fn a_real_plan_cut_and_flipped() {
        let Ok(path) = std::env::var("TN_PLAN_REAL") else { return };
        let file = std::fs::read(path).expect("the plan file");
        let plan = parse(&file).expect("the real plan");
        let mut rng = Xorshift(0x1234_5678_9abc_def1);
        let payload = file.get(HEADER..).expect("a payload").to_vec();
        for _ in 0..4000 {
            let n = (rng.next() % file.len() as u64) as usize;
            assert!(parse(file.get(..n).expect("a prefix")).is_err());
            let mut p = payload.clone();
            for _ in 0..=(rng.next() % 3) {
                let at = (rng.next() % p.len() as u64) as usize;
                p[at] ^= 1 << (rng.next() % 8);
            }
            let _ = parse(&file_with(plan.format, 1, &p));
        }
    }
}
