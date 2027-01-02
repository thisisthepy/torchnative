//! `tn-plan list <file> [--l N] [--r N]`, `tn-plan check <file>`, `tn-plan ops`,
//! `tn-plan weights list <file>` and `tn-plan weights check <file> <plan> [--data]`.

use std::collections::BTreeMap;
use std::process::ExitCode;
use tn_plan::ops;
use tn_plan::plan::{info, Encoding, Graph, Value};
use tn_plan::weights::{self, Layout};
use tn_plan::{parse, Plan};

/// Larger than any plan we write by far; a file beyond it is not read.
const MOST: u64 = 1 << 30;

fn load(path: &str) -> Result<Plan, String> {
    let size = std::fs::metadata(path).map_err(|e| format!("{path}: {e}"))?.len();
    if size > MOST {
        return Err(format!("{path}: {size} bytes are more than a plan file is"));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    parse(&bytes).map_err(|e| format!("{path}: {e}"))
}

fn text(v: &Value) -> String {
    match v {
        Value::None => "None".into(),
        Value::Bool(b) => b.to_string(),
        Value::Int(a) => a.to_string(),
        Value::Float(x) => format!("{x:?}"),
        Value::Dtype(d) => d.name().into(),
        Value::Device => "cpu".into(),
        Value::Node(k, 0) => format!("n{k}"),
        Value::Node(k, o) => format!("n{k}.{o}"),
        Value::Input(i) => format!("i{i}"),
        Value::Const(i) => format!("c{i}"),
        Value::List(items) => format!("[{}]", items.iter().map(text).collect::<Vec<_>>().join(", ")),
    }
}

fn shape_text(shape: &[tn_plan::Affine], l: i64, r: i64) -> String {
    let dims: Vec<String> = shape
        .iter()
        .map(|d| d.eval(l, r).map_or("?".to_string(), |v| v.to_string()))
        .collect();
    format!("[{}]", dims.join(","))
}

fn summary(plan: &Plan, graph: &Graph, at: usize) {
    let quantised = graph.consts.iter().filter(|c| c.encoding == Encoding::Quantised).count();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for n in &graph.nodes {
        if let Some(i) = info(n) {
            *counts.entry(i.name.as_str()).or_insert(0) += 1;
        }
    }
    println!(
        "graph {at}: {} record(s); recorded for L {}..{}, R {}..{}{}; {} inputs, {} constants ({quantised} quantised), {} nodes; logits n{}.{}; written in place: {} inputs",
        [1, 2, 4].get(usize::from(graph.proof)).copied().unwrap_or(0),
        graph.valid[0], graph.valid[1], graph.valid[2], graph.valid[3], limits_text(graph),
        graph.inputs.len(), graph.consts.len(), graph.nodes.len(), graph.logits.0, graph.logits.1, graph.mutated.len(),
    );
    let ops: Vec<String> = counts.iter().map(|(k, v)| format!("{k} {v}")).collect();
    println!("  ops: {}", ops.join(", "));
    let _ = plan;
}

fn list(path: &str, l: Option<i64>, r: Option<i64>) -> Result<(), String> {
    let plan = load(path)?;
    println!(
        "plan format {} (reader {} or newer), {} graph(s), {} kinds of op",
        plan.format, plan.min_reader, plan.graphs.len(), plan.op_versions.len()
    );
    for (at, g) in plan.graphs.iter().enumerate() {
        summary(&plan, g, at);
        let (l, r) = (l.unwrap_or(g.valid[0]), r.unwrap_or(g.valid[2]));
        println!("  at L={l}, R={r}:");
        for (i, input) in g.inputs.iter().enumerate() {
            let layer = input.layer.map_or(String::new(), |k| format!(" layer {k}"));
            println!("  i{i:<4} {}{layer} {} {} {}", input.kind.name(), input.name, input.dtype.name(), shape_text(&input.shape, l, r));
        }
        for (i, c) in g.consts.iter().enumerate() {
            let how = if c.encoding == Encoding::Quantised { "quantised (the weights file decides)" } else { c.dtype.name() };
            println!("  c{i:<4} {} {how} {}", c.name, shape_text(&c.shape, l, r));
        }
        for (i, n) in g.nodes.iter().enumerate() {
            let Some(op) = info(n) else { continue };
            let args: Vec<String> = op.params.iter().zip(&n.args).map(|(p, v)| format!("{}={}", p.name, text(v))).collect();
            let outs: Vec<String> = n
                .outs
                .iter()
                .map(|o| o.as_ref().map_or("-".to_string(), |o| format!("{} {}", o.dtype.name(), shape_text(&o.shape, l, r))))
                .collect();
            println!("  n{i:<5} {} ({}) -> {}", op.name, args.join(", "), outs.join("; "));
        }
    }
    Ok(())
}

fn check(path: &str) -> Result<(), String> {
    let plan = load(path)?;
    for (at, g) in plan.graphs.iter().enumerate() {
        g.check_corners().map_err(|e| format!("{path}: graph {at}: {e}"))?;
    }
    println!(
        "{path}: ok, {} graph(s), {} nodes",
        plan.graphs.len(),
        plan.graphs.iter().map(|g| g.nodes.len()).sum::<usize>()
    );
    Ok(())
}

fn limits_text(graph: &Graph) -> String {
    match &graph.limits {
        None => String::from(" and run for these only"),
        Some(limits) => format!(", run where {}", limits.iter().map(|d| format!("{d} >= 0")).collect::<Vec<_>>().join(", ")),
    }
}

fn load_weights(path: &str) -> Result<Vec<u8>, String> {
    let size = std::fs::metadata(path).map_err(|e| format!("{path}: {e}"))?.len();
    if usize::try_from(size).is_err() {
        return Err(format!("{path}: {size} bytes do not fit in memory here"));
    }
    std::fs::read(path).map_err(|e| format!("{path}: {e}"))
}

fn weights_list(path: &str) -> Result<(), String> {
    let bytes = load_weights(path)?;
    let w = weights::parse(&bytes).map_err(|e| format!("{path}: {e}"))?;
    println!("weights format {} (reader {} or newer), {} tensor(s), data at {}", w.format, w.min_reader, w.tensors().len(), w.data_offset);
    for t in w.tensors() {
        let layout = match t.layout {
            Layout::Plain => "plain".to_string(),
            Layout::Packed(p) => format!("packed for {}", p.name()),
        };
        let seen = if t.stored.name() == t.seen.name() { String::new() } else { format!(", seen as {}", t.seen.name()) };
        println!("  {} stored {}{seen}, {layout}, shape {:?}, offset {}, {} bytes", t.name, t.stored.name(), t.shape, t.offset, t.length);
    }
    Ok(())
}

fn weights_check(path: &str, plan_path: &str, data: bool) -> Result<(), String> {
    let bytes = load_weights(path)?;
    let w = weights::parse(&bytes).map_err(|e| format!("{path}: {e}"))?;
    let plan = load(plan_path)?;
    w.check(&plan).map_err(|e| format!("{path}: {e}"))?;
    if data {
        w.verify_data().map_err(|e| format!("{path}: {e}"))?;
    }
    println!("{path}: ok for {plan_path}, {} tensor(s){}", w.tensors().len(), if data { ", data hashes checked" } else { "" });
    Ok(())
}

fn number(args: &[String], flag: &str) -> Result<Option<i64>, String> {
    match args.iter().position(|a| a == flag) {
        None => Ok(None),
        Some(at) => args
            .get(at + 1)
            .and_then(|v| v.parse().ok())
            .map(Some)
            .ok_or_else(|| format!("{flag} wants a number")),
    }
}

fn run(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("list") if args.len() >= 2 => list(&args[1], number(args, "--l")?, number(args, "--r")?),
        Some("check") if args.len() == 2 => check(&args[1]),
        Some("weights") => match (args.get(1).map(String::as_str), args.len()) {
            (Some("list"), 3) => weights_list(&args[2]),
            (Some("check"), 4) => weights_check(&args[2], &args[3], false),
            (Some("check"), 5) if args[4] == "--data" => weights_check(&args[2], &args[3], true),
            _ => Err("usage: tn-plan weights list <file> | weights check <file> <plan> [--data]".into()),
        },
        Some("ops") if args.len() == 1 => {
            for op in ops::table() {
                let params: Vec<String> = op.params.iter().map(|p| format!("{}:{:?}{}", p.name, p.ty, if p.optional { "?" } else { "" })).collect();
                println!("{}\t{}\tv{}\t{} out\t{:?}\t{}", op.number, op.name, op.version, op.outputs, op.effect, params.join(","));
            }
            Ok(())
        }
        _ => Err("usage: tn-plan list <file> [--l N] [--r N] | check <file> | ops | weights list <file> | weights check <file> <plan> [--data]".into()),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::from(1)
        }
    }
}
