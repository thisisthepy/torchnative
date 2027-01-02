//! `tn-kernels`: one kernel on the numbers of a file, for the comparison with Python. Not a tool for users.
//!
//!     tn-kernels attend <heads> <rows> <keys> <size> <in> <out>      in: q, k, v as float32; causal when rows == keys
//!     tn-kernels multiply <q8_0|q4_0> <out> <columns> <rows> <in> <out>   in: the blocks, then x as float32
//!     tn-kernels run <plan> <weights> <room> <steps> <ids> <out>     ids: 1,2,3/4,5 are two calls, then <steps> - 1 of one
//!         token each, the likeliest; out: the logits of every call as float32

use candle_core::quantized::GgmlDType;
use candle_core::{Device, Tensor};

type Failure = Box<dyn std::error::Error>;

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

fn run(args: &[String]) -> Result<(), Failure> {
    let usage = "usage: tn-kernels attend <heads> <rows> <keys> <size> <in> <out> | multiply <format> <out> <columns> <rows> <in> <out> | run <plan> <weights> <room> <steps> <ids> <out>";
    if args.len() != 7 {
        return Err(usage.into());
    }
    if args[0] == "run" {
        return answer(args);
    }
    let data = std::fs::read(&args[5])?;
    let out = match args[0].as_str() {
        "attend" => {
            let n = args[1..5].iter().map(|a| a.parse::<usize>()).collect::<Result<Vec<_>, _>>()?;
            let (h, l, s, d) = (n[0], n[1], n[2], n[3]);
            let all = floats(&data);
            if all.len() != h * d * (l + 2 * s) {
                return Err("the file does not hold q, k and v of these sizes".into());
            }
            let part = |from: usize, rows: usize| Tensor::from_slice(&all[h * d * from..][..h * d * rows], (1, h, rows, d), &Device::Cpu);
            let (q, k, v) = (part(0, l)?, part(l, s)?, part(l + s, s)?);
            tn_native::attend(&q, &k, &v, None, 1.0 / (d as f64).sqrt(), l == s).ok_or("the kernel does not take these operands")??
        }
        "multiply" => {
            let format = match args[1].as_str() {
                "q8_0" => GgmlDType::Q8_0,
                "q4_0" => GgmlDType::Q4_0,
                other => return Err(format!("a format this program does not have: {other}").into()),
            };
            let n = args[2..5].iter().map(|a| a.parse::<usize>()).collect::<Result<Vec<_>, _>>()?;
            let (to, from, rows) = (n[0], n[1], n[2]);
            let weight = to * from / format.block_size() * format.type_size();
            if data.len() != weight + 4 * rows * from {
                return Err("the file does not hold the blocks and x of these sizes".into());
            }
            let x = Tensor::from_vec(floats(&data[weight..]), (1, rows, from), &Device::Cpu)?;
            tn_native::multiply(&tn_native::blocks(&data[..weight], format, to, from)?, &x)?
        }
        _ => return Err(usage.into()),
    };
    let bytes: Vec<u8> = out.flatten_all()?.to_vec1::<f32>()?.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(&args[6], bytes)?;
    Ok(())
}

/// Takes the likeliest token each time (the first of equal ones, as torch), and says the tokens.
fn answer(args: &[String]) -> Result<(), Failure> {
    let (room, steps) = (args[3].parse::<usize>()?, args[4].parse::<usize>()?);
    let numbers = |text: &str| text.split(',').map(|t| t.parse::<i64>()).collect::<Result<Vec<_>, _>>();
    let mut given = args[5].split('/').map(numbers).collect::<Result<std::collections::VecDeque<_>, _>>()?;
    let calls = given.len() + steps.saturating_sub(1);
    let mut tokens = given.pop_front().unwrap_or_default();
    let start = std::time::Instant::now();
    let model = tn_native::run::Model::open(std::path::Path::new(&args[1]), std::path::Path::new(&args[2]))?;
    eprintln!("opened in {:.2} s", start.elapsed().as_secs_f64());
    let (mut session, mut out) = (model.session(room), Vec::new());
    for step in 0..calls {
        let start = std::time::Instant::now();
        let logits = session.step(&tokens)?.flatten_all()?.to_vec1::<f32>()?;
        if step < 2 || step + 1 == calls {
            eprintln!("{} tokens in {:.1} ms", tokens.len(), start.elapsed().as_secs_f64() * 1e3);
        }
        let mut best = 0;
        logits.iter().enumerate().for_each(|(at, x)| if *x > logits[best] { best = at });
        println!("{best}");
        out.extend(logits.iter().flat_map(|x| x.to_le_bytes()));
        tokens = given.pop_front().unwrap_or_else(|| vec![best as i64]);
    }
    std::fs::write(&args[6], out)?;
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = run(&args) {
        eprintln!("tn-kernels: {e}");
        std::process::exit(1);
    }
}
