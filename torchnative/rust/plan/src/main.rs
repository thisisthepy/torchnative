//! `tn-plan list <file> [--l N] [--r N]`, `tn-plan check <file>`, `tn-plan ops`.

use std::collections::BTreeMap;
use std::process::ExitCode;
use tn_plan::ops;
use tn_plan::plan::{info, Encoding, Graph, Value};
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
        "graph {at}: {} record(s); valid for L {}..{}, R {}..{}; {} inputs, {} constants ({quantised} quantised), {} nodes; logits n{}.{}; written in place: {} inputs",
        [1, 2, 4].get(usize::from(graph.proof)).copied().unwrap_or(0),
        graph.valid[0], graph.valid[1], graph.valid[2], graph.valid[3],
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
        Some("ops") if args.len() == 1 => {
            for op in ops::table() {
                let params: Vec<String> = op.params.iter().map(|p| format!("{}:{:?}{}", p.name, p.ty, if p.optional { "?" } else { "" })).collect();
                println!("{}\t{}\tv{}\t{} out\t{:?}\t{}", op.number, op.name, op.version, op.outputs, op.effect, params.join(","));
            }
            Ok(())
        }
        _ => Err("usage: tn-plan list <file> [--l N] [--r N] | check <file> | ops".into()),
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
