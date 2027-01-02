//! Runs the graphs of a plan file on the weights of a weights file (issue #710, step 2): no Python, one
//! sequence, CPU. Each operation is the computation that `torch._C` does for it, so the logits have the bits of a
//! compiled call in Python.
//!
//! A graph runs only for the lengths for which Python runs it, which its plan names. What this file does not know is an error with its
//! name, when the model is opened and not in the middle of an answer.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use candle_core::quantized::{rows_kernel, shared, shared_packed, GgmlDType, QStorage, QTensor};
use candle_core::{bail, DType, Device, Error, Result, Storage, CpuStorage, Tensor};
use memmap2::Mmap;
use tn_plan::ops;
use tn_plan::plan::{Dtype, Graph, InputKind, Node, Plan, Value};
use tn_plan::weights::{self, Layout, Pack, Stored};

use crate::{product, reduced, sdpa_decode, skinny_gemm};

/// The bytes of a weights file.
enum Bytes {
    Mapped(Mmap),
    /// For as long as the program runs: a part of its own file, or a file that it has mapped itself.
    Given(&'static [u8]),
}

impl std::ops::Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Mapped(map) => map,
            Bytes::Given(bytes) => bytes,
        }
    }
}

/// A piece of the weights file, which lives as long as any weight in it.
struct Piece {
    map: Arc<Bytes>,
    from: usize,
    to: usize,
}

impl AsRef<[u8]> for Piece {
    fn as_ref(&self) -> &[u8] {
        &self.map[self.from..self.to]
    }
}

/// What an argument of a node can be.
#[derive(Clone)]
enum Held {
    Dense(Tensor),
    Blocks(Arc<QTensor>),
    Table(Arc<Table>),
}

/// The table of words, which stays in the file: the rows that a call looks up are converted, and the output layer that
/// shares it multiplies with it where it lies. It is the largest dense tensor of a model.
struct Table {
    piece: Piece,
    stored: DType,
    seen: DType,
    rows: usize,
    columns: usize,
}

impl Table {
    fn rows(&self, ids: &[i64]) -> Result<Tensor> {
        let (all, row) = (self.piece.as_ref(), self.columns * self.stored.size_in_bytes());
        let mut bytes = Vec::with_capacity(ids.len() * row);
        for &id in ids {
            match usize::try_from(id) {
                Ok(id) if id < self.rows => bytes.extend_from_slice(&all[id * row..][..row]),
                _ => bail!("token {id} is not in a table of {} rows", self.rows),
            }
        }
        reduced::to_dtype(&Tensor::from_raw_buffer(&bytes, self.stored, &[ids.len(), self.columns], &Device::Cpu)?, self.seen)
    }

    /// `x` (a few rows of `float32`) times the turned table. Without the kernel for a few rows, the table is copied for the call.
    fn times(&self, x: &Tensor) -> Result<Tensor> {
        let bytes = self.piece.as_ref();
        // SAFETY: every bit pattern is a number of these types; `align_to` takes care of the alignment.
        let lying = unsafe {
            match self.stored {
                DType::BF16 => skinny_gemm::Lying::Bf16(bytes.align_to().1),
                _ => skinny_gemm::Lying::F32(bytes.align_to().1),
            }
        };
        if let Some(made) = skinny_gemm::try_mm_lying(x, lying, self.rows) {
            return made;
        }
        let whole = Tensor::from_raw_buffer(bytes, self.stored, &[self.rows, self.columns], &Device::Cpu)?;
        multiply(x, &reduced::to_dtype(&whole, self.seen)?.t()?)
    }
}

fn multiply(x: &Tensor, y: &Tensor) -> Result<Tensor> {
    match skinny_gemm::try_mm(x, y) {
        Some(made) => made,
        None => x.matmul(y),
    }
}

/// The operations of `ops.txt` by their names; a plan with another one is refused when it is opened.
#[derive(Clone, Copy, PartialEq)]
enum Op {
    Embedding, Unsqueeze, ToCopy, Mul, MulScalar, Cat, Cos, Sin, Neg, Rsqrt, Silu, PowScalar, MeanDim, AddScalar, Add,
    AddScalarInplace, Slice, Transpose, View, Reshape, Contiguous, Arange, IndexCopyInplace, Attention, Matmul, T,
    ScalarTensor, WhereScalarTensor, QuantizedLinear, Expand,
}

fn op_of(name: &str) -> Option<Op> {
    Some(match name {
        "embedding" => Op::Embedding,
        "unsqueeze" => Op::Unsqueeze,
        "to_copy" => Op::ToCopy,
        "mul" => Op::Mul,
        "mul_scalar" => Op::MulScalar,
        "cat" => Op::Cat,
        "cos" => Op::Cos,
        "sin" => Op::Sin,
        "neg" => Op::Neg,
        "rsqrt" => Op::Rsqrt,
        "silu" => Op::Silu,
        "pow_scalar" => Op::PowScalar,
        "mean_dim" => Op::MeanDim,
        "add_scalar" => Op::AddScalar,
        "add" => Op::Add,
        "add_scalar_inplace" => Op::AddScalarInplace,
        "slice" => Op::Slice,
        "transpose" => Op::Transpose,
        "view" => Op::View,
        "reshape" => Op::Reshape,
        "contiguous" => Op::Contiguous,
        "arange" => Op::Arange,
        "index_copy_inplace" => Op::IndexCopyInplace,
        "attention" => Op::Attention,
        "matmul" => Op::Matmul,
        "t" => Op::T,
        "scalar_tensor" => Op::ScalarTensor,
        "where_scalar_tensor" => Op::WhereScalarTensor,
        "quantized_linear" => Op::QuantizedLinear,
        "expand" => Op::Expand,
        _ => return None,
    })
}

fn candle_dtype(dtype: Dtype) -> Result<DType> {
    Ok(match dtype {
        Dtype::Float32 => DType::F32,
        Dtype::Float16 => DType::F16,
        Dtype::BFloat16 => DType::BF16,
        Dtype::Int64 => DType::I64,
        // As `torch._C` keeps it.
        Dtype::Bool => DType::U8,
        other => bail!("a {} tensor is not in a program without Python yet", other.name()),
    })
}

/// A graph ready to run: its operations, and after which node each result is needed no more.
struct Ready {
    graph: Graph,
    ops: Vec<Op>,
    last: Vec<usize>,
    /// The weights it reads, in the order of its inputs (`None`: not a weight) and of its constants.
    inputs: Vec<Option<Held>>,
    consts: Vec<Held>,
}

/// A plan and its weights. `Session` runs it.
pub struct Model {
    graphs: Vec<Ready>,
}

fn references(value: &Value, each: &mut impl FnMut(usize)) {
    match value {
        Value::Node(n, _) => each(*n as usize),
        Value::List(values) => values.iter().for_each(|v| references(v, each)),
        _ => {}
    }
}

/// The weights that the graphs look rows up in and read in no other way than as the matrix of a product, as the output
/// layer does that shares the table of words. `true`: there is such a product.
fn tables(plan: &Plan) -> HashMap<String, bool> {
    let (mut looked_up, mut turned, mut read) = (HashSet::new(), HashSet::new(), HashSet::new());
    fn names(graph: &Graph, value: &Value, to: &mut HashSet<String>) {
        match value {
            Value::Input(i) => drop(to.insert(graph.inputs[*i as usize].name.clone())),
            Value::Const(i) => drop(to.insert(graph.consts[*i as usize].name.clone())),
            Value::List(values) => values.iter().for_each(|v| names(graph, v, to)),
            _ => {}
        }
    }
    let name_of = |op: u16| ops::get(op).map_or("", |op| &op.name);
    for graph in &plan.graphs {
        // The nodes that something else than a product reads, and not as its matrix.
        let mut elsewhere = HashSet::from([graph.logits.0 as usize]);
        for node in &graph.nodes {
            for (at, arg) in node.args.iter().enumerate() {
                if !(name_of(node.op) == "matmul" && at == 1) {
                    references(arg, &mut |n| drop(elsewhere.insert(n)));
                }
            }
        }
        for (n, node) in graph.nodes.iter().enumerate() {
            for (at, arg) in node.args.iter().enumerate() {
                let to = match name_of(node.op) {
                    "embedding" if at == 0 => &mut looked_up,
                    "t" if !elsewhere.contains(&n) => &mut turned,
                    _ => &mut read,
                };
                names(graph, arg, to);
            }
        }
    }
    looked_up.into_iter().filter(|name| !read.contains(name)).map(|name| { let t = turned.contains(&name); (name, t) }).collect()
}

/// What a tensor of the weights file is for a graph that sees `seen`; `table`: what `tables` says of it.
fn weight(map: &Arc<Bytes>, file: &weights::Weights<'_>, name: &str, table: Option<bool>) -> Result<Held> {
    let Some(t) = file.get(name) else { bail!("{name:?} is not in the weights file") };
    let dims: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
    let bytes = file.data(t);
    let format = match t.stored {
        Stored::Q8_0 => Some(GgmlDType::Q8_0),
        Stored::Q4_0 => Some(GgmlDType::Q4_0),
        _ => None,
    };
    let from = bytes.as_ptr() as usize - map.as_ptr() as usize;
    let piece = Piece { map: map.clone(), from, to: from + bytes.len() };
    if let Some(format) = format {
        let blocks = match t.layout {
            Layout::Plain => shared(format, piece)?,
            Layout::Packed(pack) => {
                let here = rows_kernel();
                if !matches!((pack, here), (Pack::ArmSmmla, "smmla") | (Pack::ArmSdot, "sdot")) {
                    bail!("{name:?} is packed for {} and this processor multiplies with {here}", pack.name())
                }
                shared_packed(format, dims[0], piece)?
            }
        };
        return Ok(Held::Blocks(Arc::new(QTensor::new(QStorage::Cpu(blocks), dims)?)));
    }
    let stored = match t.stored {
        Stored::F32 => DType::F32,
        Stored::F16 => DType::F16,
        Stored::Bf16 => DType::BF16,
        Stored::I64 => DType::I64,
        _ => DType::U8,
    };
    let seen = candle_dtype(t.seen)?;
    if let (Some(turned), &[rows, columns]) = (table, &dims[..]) {
        if !turned || (seen == DType::F32 && matches!(stored, DType::F32 | DType::BF16)) {
            return Ok(Held::Table(Arc::new(Table { piece, stored, seen, rows, columns })));
        }
    }
    // The other dense tensors are copied.
    let tensor = Tensor::from_raw_buffer(bytes, stored, &dims, &Device::Cpu)?;
    Ok(Held::Dense(reduced::to_dtype(&tensor, seen)?))
}

impl Model {
    /// Reads the two files. The weights stay in the file, which must not change while the model lives.
    pub fn open(plan: &Path, weights: &Path) -> Result<Model> {
        // SAFETY: read only; that nobody writes to the file meanwhile is the caller's word.
        let map = unsafe { Mmap::map(&std::fs::File::open(weights)?)? };
        Model::of(&std::fs::read(plan)?, Bytes::Mapped(map))
    }

    /// The same of two files that are in memory already; the weights are not copied.
    pub fn open_bytes(plan: &[u8], weights: &'static [u8]) -> Result<Model> {
        if weights.as_ptr() as usize % 64 != 0 {
            bail!("the weights do not begin at a multiple of 64 bytes, as their file has it")
        }
        Model::of(plan, Bytes::Given(weights))
    }

    fn of(plan: &[u8], weights: Bytes) -> Result<Model> {
        crate::start();
        let plan: Plan = tn_plan::parse(plan).map_err(Error::wrap)?;
        let map = Arc::new(weights);
        let file = weights::parse(&map).map_err(Error::wrap)?;
        file.check(&plan).map_err(Error::wrap)?;
        let tables = tables(&plan);
        let mut held: HashMap<String, Held> = HashMap::new();
        let mut find = |name: &str| -> Result<Held> {
            if let Some(found) = held.get(name) {
                return Ok(found.clone());
            }
            let found = weight(&map, &file, name, tables.get(name).copied())?;
            held.insert(name.to_string(), found.clone());
            Ok(found)
        };
        let mut graphs = Vec::with_capacity(plan.graphs.len());
        for graph in plan.graphs {
            let mut ops = Vec::with_capacity(graph.nodes.len());
            let mut last = vec![0; graph.nodes.len()];
            for (at, node) in graph.nodes.iter().enumerate() {
                let name = ops::get(node.op).map_or("?", |op| &op.name);
                ops.push(op_of(name).ok_or_else(|| Error::Msg(format!("the operation {name} is not in a program without Python yet")))?);
                node.args.iter().for_each(|a| references(a, &mut |n| last[n] = at));
            }
            last[graph.logits.0 as usize] = usize::MAX;
            let mut inputs = Vec::with_capacity(graph.inputs.len());
            for input in &graph.inputs {
                let is_weight = matches!(input.kind, InputKind::Weight | InputKind::Buffer);
                inputs.push(if is_weight { Some(find(&input.name)?) } else { None });
            }
            let consts = graph.consts.iter().map(|c| find(&c.name)).collect::<Result<_>>()?;
            graphs.push(Ready { graph, ops, last, inputs, consts });
        }
        Ok(Model { graphs })
    }

    /// A conversation with room for `room` tokens.
    pub fn session(&self, room: usize) -> Session<&Model> {
        Session { model: self, room, length: 0, caches: HashMap::new() }
    }

    /// The same for a caller who keeps both as one value: the model lives as long as its last conversation.
    pub fn owned_session(self: Arc<Self>, room: usize) -> Session<Arc<Model>> {
        Session { model: self, room, length: 0, caches: HashMap::new() }
    }
}

/// The cache of one sequence, and the graphs that read and write it.
pub struct Session<M> {
    model: M,
    room: usize,
    length: usize,
    /// Keys and values by layer.
    caches: HashMap<(u32, InputKindOfCache), Tensor>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum InputKindOfCache {
    Keys,
    Values,
}

impl Ready {
    fn has_mask(&self) -> bool {
        self.graph.inputs.iter().any(|i| i.kind == InputKind::Mask)
    }

    fn takes(&self, rows: usize, room: usize) -> bool {
        self.graph.serves(rows as i64, room as i64)
    }
}

impl<M: std::ops::Deref<Target = Model>> Session<M> {
    /// How many tokens the cache holds.
    pub fn length(&self) -> usize {
        self.length
    }

    /// The most tokens that one `step` takes now; 0 where no graph of the plan fits.
    pub fn max_rows(&self) -> usize {
        let fits = |g: &&Ready| g.has_mask() || self.length == 0;
        let graphs: Vec<&Ready> = self.model.graphs.iter().filter(fits).collect();
        (1..=self.room - self.length).rev().find(|&rows| graphs.iter().any(|g| g.takes(rows, self.room))).unwrap_or(0)
    }

    /// Appends `tokens` to the sequence and gives the logits after the last one.
    pub fn step(&mut self, tokens: &[i64]) -> Result<Tensor> {
        let rows = tokens.len();
        if rows == 0 || self.length + rows > self.room {
            bail!("{rows} tokens after {} do not fit into a cache of {}", self.length, self.room)
        }
        // A graph without a mask is one of a prompt that begins the sequence.
        let fits = |g: &&Ready| g.takes(rows, self.room) && (g.has_mask() || self.length == 0);
        let Some(ready) = self.model.graphs.iter().filter(fits).min_by_key(|g| g.has_mask()) else {
            bail!("the plan has no graph for {rows} tokens after {} in a cache of {}", self.length, self.room)
        };
        let mut inputs = Vec::with_capacity(ready.inputs.len());
        for (input, held) in ready.graph.inputs.iter().zip(&ready.inputs) {
            if let Some(held) = held {
                inputs.push(held.clone());
                continue;
            }
            let dims = input.shape.iter().map(|d| size(d.eval(rows as i64, self.room as i64))).collect::<Result<Vec<_>>>()?;
            let (layer, first) = (input.layer.unwrap_or(0), self.length as i64);
            inputs.push(Held::Dense(match input.kind {
                InputKind::Tokens => Tensor::from_slice(tokens, dims, &Device::Cpu)?,
                InputKind::Positions => Tensor::from_vec((first..first + rows as i64).collect::<Vec<_>>(), dims, &Device::Cpu)?,
                InputKind::CachePosition => Tensor::from_vec(vec![first], dims, &Device::Cpu)?,
                InputKind::CacheKeys | InputKind::CacheValues => {
                    let half = if input.kind == InputKind::CacheKeys { InputKindOfCache::Keys } else { InputKindOfCache::Values };
                    let dtype = candle_dtype(input.dtype)?;
                    match self.caches.get(&(layer, half)) {
                        Some(cache) if cache.dims() == dims && cache.dtype() == dtype => cache.clone(),
                        Some(_) => bail!("two graphs of the plan keep layer {layer} in different caches"),
                        None => {
                            let cache = Tensor::zeros(dims, dtype, &Device::Cpu)?;
                            self.caches.insert((layer, half), cache.clone());
                            cache
                        }
                    }
                }
                InputKind::Mask => {
                    if input.dtype != Dtype::Bool || dims != [1, 1, rows, self.room] {
                        bail!("a mask of {} {dims:?} is not in a program without Python yet", input.dtype.name())
                    }
                    let seen = |row: usize| (0..self.room).map(move |at| u8::from(at <= row));
                    Tensor::from_vec((0..rows).flat_map(|row| seen(self.length + row)).collect::<Vec<u8>>(), dims, &Device::Cpu)?
                }
                InputKind::Weight | InputKind::Buffer => unreachable!("opened with the model"),
            }));
        }
        let mut run = Run { ready, l: rows as i64, r: self.room as i64, inputs, nodes: vec![None; ready.ops.len()] };
        let logits = run.all()?;
        self.length += rows;
        Ok(logits)
    }
}

fn size(value: Option<i64>) -> Result<usize> {
    match value.map(usize::try_from) {
        Some(Ok(value)) => Ok(value),
        _ => bail!("a size of the plan is not one for these lengths"),
    }
}

/// One call of one graph.
struct Run<'a> {
    ready: &'a Ready,
    l: i64,
    r: i64,
    inputs: Vec<Held>,
    nodes: Vec<Option<Tensor>>,
}

impl Run<'_> {
    fn all(&mut self) -> Result<Tensor> {
        let ready = self.ready;
        let mut ends: Vec<Vec<usize>> = vec![Vec::new(); ready.ops.len()];
        ready.last.iter().enumerate().filter(|(_, &end)| end != usize::MAX).for_each(|(n, &end)| ends[end.max(n)].push(n));
        for (at, node) in ready.graph.nodes.iter().enumerate() {
            let out = self.one(ready.ops[at], node).map_err(|e| e.context(format!("node {at} ({})", ops::get(node.op).map_or("?", |op| &op.name))))?;
            self.nodes[at] = Some(out);
            for &n in &ends[at] {
                self.nodes[n] = None;
            }
        }
        match self.nodes[ready.graph.logits.0 as usize].take() {
            Some(logits) => Ok(logits),
            None => bail!("the plan names no logits"),
        }
    }

    fn held(&self, value: &Value) -> Result<Held> {
        match value {
            // Only the attention has a second output, and nothing reads it.
            Value::Node(n, 0) => match &self.nodes[*n as usize] {
                Some(t) => Ok(Held::Dense(t.clone())),
                None => bail!("node {n} is read after its last use"),
            },
            Value::Input(i) => Ok(self.inputs[*i as usize].clone()),
            Value::Const(c) => Ok(self.ready.consts[*c as usize].clone()),
            other => bail!("{other:?} is no tensor of this program"),
        }
    }

    /// The table that the node `value` turns.
    fn turned(&self, value: &Value) -> Result<Option<Arc<Table>>> {
        let Value::Node(n, 0) = value else { return Ok(None) };
        let (n, ready) = (*n as usize, self.ready);
        if !matches!(ready.ops[n], Op::T) {
            return Ok(None);
        }
        Ok(match self.held(&ready.graph.nodes[n].args[0]) {
            Ok(Held::Table(table)) => Some(table),
            _ => None,
        })
    }

    fn dense(&self, value: &Value) -> Result<Tensor> {
        match self.held(value)? {
            Held::Dense(t) => Ok(t),
            Held::Blocks(_) => bail!("a quantised weight where the operation reads a dense tensor"),
            Held::Table(_) => bail!("a table of rows where the operation reads a dense tensor"),
        }
    }

    fn int(&self, value: &Value) -> Result<i64> {
        match value {
            Value::Int(a) => a.eval(self.l, self.r).ok_or_else(|| Error::Msg("a number of the plan is too large".into())),
            other => bail!("{other:?} is no whole number"),
        }
    }

    fn float(&self, value: &Value) -> Result<f64> {
        match value {
            Value::Float(x) => Ok(*x),
            other => Ok(self.int(other)? as f64),
        }
    }

    fn dim(&self, value: &Value, rank: usize) -> Result<usize> {
        let d = self.int(value)?;
        let d = if d < 0 { d + rank as i64 } else { d };
        if !(0..rank as i64).contains(&d) {
            bail!("dimension {d} of {rank}")
        }
        Ok(d as usize)
    }

    /// The sizes of a view, with -1 worked out.
    fn sizes(&self, value: &Value, count: usize) -> Result<Vec<usize>> {
        let Value::List(values) = value else { bail!("{value:?} are no sizes") };
        let sizes = values.iter().map(|v| self.int(v)).collect::<Result<Vec<_>>>()?;
        let known: i64 = sizes.iter().filter(|&&d| d != -1).product();
        sizes.iter().map(|&d| match d {
            -1 if known > 0 => Ok(count / known as usize),
            d => size(Some(d)),
        }).collect()
    }

    /// A Python number beside `t`, rounded to its type once.
    fn number(&self, value: &Value, alpha: f64, t: &Tensor) -> Result<Tensor> {
        match t.dtype() {
            DType::F32 => Tensor::new((self.float(value)? * alpha) as f32, &Device::Cpu),
            DType::I64 if alpha == 1.0 => Tensor::new(self.int(value)?, &Device::Cpu),
            other => bail!("a number beside a tensor of {other:?}"),
        }
    }

    fn one(&mut self, op: Op, node: &Node) -> Result<Tensor> {
        let a = &node.args;
        let only_f32 = |t: Tensor| if t.dtype() == DType::F32 { Ok(t) } else { bail!("{:?} where only float32 is known", t.dtype()) };
        match op {
            Op::Embedding => {
                let ids = self.dense(&a[1])?;
                let (mut dims, flat) = (ids.dims().to_vec(), ids.flatten_all()?.contiguous()?);
                let found = match self.held(&a[0])? {
                    Held::Table(table) => table.rows(&flat.to_vec1::<i64>()?)?,
                    Held::Dense(weight) => weight.index_select(&flat, 0)?,
                    Held::Blocks(_) => bail!("a lookup in a quantised table is not in a program without Python yet"),
                };
                dims.push(found.dim(1)?);
                found.reshape(dims)
            }
            Op::Unsqueeze => {
                let t = self.dense(&a[0])?;
                let dim = self.dim(&a[1], t.rank() + 1)?;
                t.unsqueeze(dim)
            }
            Op::ToCopy => {
                let t = self.dense(&a[0])?;
                let dtype = if let Value::Dtype(d) = &a[1] { candle_dtype(*d)? } else { t.dtype() };
                if dtype == t.dtype() { t.copy() } else { reduced::to_dtype(&t, dtype) }
            }
            Op::Mul => only_f32(self.dense(&a[0])?)?.broadcast_mul(&only_f32(self.dense(&a[1])?)?),
            Op::MulScalar => {
                let t = only_f32(self.dense(&a[0])?)?;
                t.broadcast_mul(&self.number(&a[1], 1.0, &t)?)
            }
            Op::Cat => {
                let Value::List(values) = &a[0] else { bail!("cat of no list") };
                let tensors = values.iter().map(|v| self.dense(v)).collect::<Result<Vec<_>>>()?;
                let Some(first) = tensors.first() else { bail!("cat of nothing") };
                let dim = self.dim(&a[1], first.rank())?;
                Tensor::cat(&tensors, dim)?.contiguous()
            }
            Op::Cos => only_f32(self.dense(&a[0])?)?.cos(),
            Op::Sin => only_f32(self.dense(&a[0])?)?.sin(),
            Op::Neg => only_f32(self.dense(&a[0])?)?.neg(),
            Op::Rsqrt => only_f32(self.dense(&a[0])?)?.sqrt()?.recip(),
            Op::Silu => only_f32(self.dense(&a[0])?)?.silu(),
            Op::PowScalar => {
                let t = only_f32(self.dense(&a[0])?)?;
                if self.float(&a[1])? != 2.0 {
                    bail!("a power other than 2")
                }
                t.mul(&t)
            }
            Op::MeanDim => {
                let t = only_f32(self.dense(&a[0])?)?;
                let Value::List(dims) = &a[1] else { bail!("the mean over no dimensions") };
                let dims = dims.iter().map(|d| self.dim(d, t.rank())).collect::<Result<Vec<_>>>()?;
                if !matches!(a[3], Value::None) {
                    bail!("a mean in another type")
                }
                if matches!(a[2], Value::Bool(true)) { t.mean_keepdim(dims) } else { t.mean(dims) }
            }
            Op::AddScalar => {
                let t = self.dense(&a[0])?;
                t.broadcast_add(&self.number(&a[1], self.float(&a[2])?, &t)?)
            }
            Op::Add => {
                if self.float(&a[2])? != 1.0 {
                    bail!("an addition with a factor")
                }
                let (x, y) = (self.dense(&a[0])?, self.dense(&a[1])?);
                x.broadcast_add(&y)
            }
            Op::AddScalarInplace => {
                let Value::Input(at) = a[0] else { bail!("a number is added in place to what is no input") };
                let t = self.dense(&a[0])?;
                let made = t.broadcast_add(&self.number(&a[1], self.float(&a[2])?, &t)?)?;
                self.inputs[at as usize] = Held::Dense(made.clone());
                Ok(made)
            }
            Op::Slice => {
                let t = self.dense(&a[0])?;
                let dim = self.dim(&a[1], t.rank())?;
                let n = t.dim(dim)? as i64;
                let end_of = |v: &Value, none: i64| -> Result<i64> {
                    if matches!(v, Value::None) {
                        return Ok(none);
                    }
                    let at = self.int(v)?;
                    Ok(if at < 0 { at + n } else { at }.clamp(0, n))
                };
                let (from, to) = (end_of(&a[2], 0)?, end_of(&a[3], n)?);
                if self.int(&a[4])? != 1 {
                    bail!("a slice with a step")
                }
                t.narrow(dim, from as usize, (to - from).max(0) as usize)
            }
            Op::Transpose => {
                let t = self.dense(&a[0])?;
                t.transpose(self.dim(&a[1], t.rank())?, self.dim(&a[2], t.rank())?)
            }
            Op::View | Op::Reshape => {
                let t = self.dense(&a[0])?;
                let sizes = self.sizes(&a[1], t.elem_count())?;
                t.reshape(sizes)
            }
            Op::Expand => {
                let t = self.dense(&a[0])?;
                let Value::List(values) = &a[1] else { bail!("{:?} are no sizes", a[1]) };
                let new = values.len().checked_sub(t.rank()).ok_or_else(|| Error::Msg("expand to fewer dimensions".into()))?;
                let sizes = values.iter().enumerate().map(|(at, v)| match self.int(v)? {
                    -1 if at >= new => Ok(t.dims()[at - new]),
                    d => size(Some(d)),
                }).collect::<Result<Vec<_>>>()?;
                t.broadcast_as(sizes)
            }
            Op::Contiguous => self.dense(&a[0])?.contiguous(),
            Op::Arange => {
                let whole = matches!(a[0], Value::Int(_)) && matches!(a[1], Value::None | Value::Dtype(Dtype::Int64));
                if !whole {
                    bail!("an arange of other than whole numbers")
                }
                Tensor::from_iter(0..self.int(&a[0])?, &Device::Cpu)
            }
            Op::IndexCopyInplace => self.index_copy(a),
            Op::Attention => {
                let (q, k, v) = (self.dense(&a[0])?, self.dense(&a[1])?, self.dense(&a[2])?);
                if self.float(&a[3])? != 0.0 {
                    bail!("attention with dropout")
                }
                let causal = matches!(a[4], Value::Bool(true));
                let mask = if matches!(a[5], Value::None) { None } else { Some(self.dense(&a[5])?) };
                let scale = if matches!(a[6], Value::None) { 1.0 / (q.dim(q.rank() - 1)?.max(1) as f64).sqrt() } else { self.float(&a[6])? };
                match sdpa_decode::try_attend(&q, &k, &v, mask.as_ref(), scale, causal) {
                    Some(out) => Ok(out?.0),
                    None => bail!("the attention kernel does not take {:?} against {:?}", q.dims(), k.dims()),
                }
            }
            Op::Matmul => {
                let x = only_f32(self.dense(&a[0])?)?;
                if let Some(table) = self.turned(&a[1])? {
                    let mut dims = x.dims().to_vec();
                    if dims.pop() != Some(table.columns) {
                        bail!("a product of {:?} and a table of {} columns", x.dims(), table.columns)
                    }
                    dims.push(table.rows);
                    return table.times(&x.reshape(((), table.columns))?)?.reshape(dims);
                }
                let y = only_f32(self.dense(&a[1])?)?;
                let (n, m) = (x.rank(), y.rank());
                if n == m && n > 2 && x.dims()[..n - 2] == y.dims()[..n - 2] && x.dims()[n - 1] == 1 && y.dims()[n - 2] == 1 {
                    // A column times a row (the angles of older versions of transformers): one product for each number,
                    // so there is no order of sums that could change a bit. 0 is added as a sum begins with it.
                    return x.broadcast_mul(&y)? + 0.0;
                }
                if y.rank() != 2 || x.rank() < 2 {
                    bail!("a product of {:?} and {:?}", x.dims(), y.dims())
                }
                let mut dims = x.dims().to_vec();
                let k = dims.pop().unwrap_or(1);
                let folded = x.reshape(((), k))?;
                dims.push(y.dim(1)?);
                multiply(&folded, &y)?.reshape(dims)
            }
            // Only a product reads a turned table, and it takes the table itself.
            Op::T if matches!(self.held(&a[0])?, Held::Table(_)) => Tensor::zeros((0, 0), DType::F32, &Device::Cpu),
            Op::T => self.dense(&a[0])?.t(),
            Op::ScalarTensor => match a[1] {
                Value::Dtype(Dtype::Float32) => Tensor::new(self.float(&a[0])? as f32, &Device::Cpu),
                _ => bail!("a number as a tensor of another type than float32"),
            },
            Op::WhereScalarTensor => {
                let (keep, other) = (self.dense(&a[0])?, only_f32(self.dense(&a[2])?)?);
                let shape = keep.shape().broadcast_shape_binary_op(other.shape(), "where")?;
                let number = Tensor::new(self.float(&a[1])? as f32, &Device::Cpu)?;
                keep.broadcast_as(&shape)?.where_cond(&number.broadcast_as(&shape)?, &other.broadcast_as(&shape)?)
            }
            Op::QuantizedLinear => {
                let x = only_f32(self.dense(&a[0])?)?.contiguous()?;
                let Held::Blocks(weight) = self.held(&a[1])? else { bail!("a quantised product with a dense weight") };
                let out = product::multiply(&weight, &x)?;
                if matches!(a[2], Value::None) { Ok(out) } else { out.broadcast_add(&only_f32(self.dense(&a[2])?)?) }
            }
        }
    }

    /// `self.index_copy_(dim, index, source)` into the cache, whose rows lie one after another.
    fn index_copy(&mut self, a: &[Value]) -> Result<Tensor> {
        let (cache, index, source) = (self.dense(&a[0])?, self.dense(&a[2])?, self.dense(&a[3])?);
        let dim = self.dim(&a[1], cache.rank())?;
        let first = {
            let (guard, layout) = index.storage_and_layout();
            let (Storage::Cpu(CpuStorage::I64(all)), Some((from, to))) = (&*guard, layout.contiguous_offsets()) else {
                bail!("the places in the cache are no whole numbers")
            };
            let at = &all[from..to];
            match at.first() {
                Some(&first) if first >= 0 && at.iter().enumerate().all(|(i, &x)| x == first + i as i64) => first as usize,
                _ => bail!("the places in the cache do not follow each other"),
            }
        };
        cache.slice_set(&reduced::to_dtype(&source.contiguous()?, cache.dtype())?, dim, first)?;
        Ok(cache)
    }
}
