//! Tests of `weights.rs`, written before it: the file that `tests/export/test_weights_file.py` writes
//! (`tests/tiny.tnweights`), a small writer of the format here for the bytes that are damaged by hand, and
//! damage at every byte.

use super::*;
use crate::plan::{Affine, Dtype};
use crate::sha256::sha256;

const FIXTURE: &[u8] = include_bytes!("../tests/tiny.tnweights");
const PLAN: &[u8] = include_bytes!("../tests/tiny.tnplan");

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

fn table_len(b: &[u8]) -> usize {
    u64_at(b, 16) as usize
}

/// Puts the hash of the table right again after the table was changed.
fn rehash(b: &mut [u8]) {
    let end = 72 + table_len(b);
    let digest = sha256(&b[72..end]);
    b[24..56].copy_from_slice(&digest);
}

struct T {
    name: &'static str,
    encoding: u8,
    seen: u8,
    layout: u8,
    pack: u8,
    shape: Vec<u64>,
    offset: u64,
    data: Vec<u8>,
}

fn t(name: &'static str, encoding: u8, seen: u8, shape: &[u64], offset: u64, data: Vec<u8>) -> T {
    T { name, encoding, seen, layout: 0, pack: 0, shape: shape.to_vec(), offset, data }
}

/// A file from the lines given, in the format written out here once more, independent of the Python writer.
fn file(tensors: &[T]) -> Vec<u8> {
    let mut table = (tensors.len() as u32).to_le_bytes().to_vec();
    let mut end = 0u64;
    for x in tensors {
        table.extend((x.name.len() as u32).to_le_bytes());
        table.extend(x.name.as_bytes());
        table.extend([x.encoding, x.seen, x.layout, x.pack, x.shape.len() as u8]);
        for d in &x.shape {
            table.extend(d.to_le_bytes());
        }
        table.extend(x.offset.to_le_bytes());
        table.extend((x.data.len() as u64).to_le_bytes());
        table.extend(sha256(&x.data));
        end = end.max(x.offset + x.data.len() as u64);
    }
    let data_offset = (72 + table.len()).div_ceil(16384) * 16384;
    let mut out = b"TNWGHT\r\n".to_vec();
    out.extend(1u32.to_le_bytes());
    out.extend(1u32.to_le_bytes());
    out.extend((table.len() as u64).to_le_bytes());
    out.extend(sha256(&table));
    out.extend((data_offset as u64).to_le_bytes());
    out.extend(end.to_le_bytes());
    out.extend(&table);
    out.resize(data_offset + end as usize, 0);
    for x in tensors {
        let at = data_offset + x.offset as usize;
        out[at..at + x.data.len()].copy_from_slice(&x.data);
    }
    out
}

const F32: u8 = 1;
const F16: u8 = 2;
const BF16: u8 = 3;
const I64: u8 = 4;
const BOOL: u8 = 5;
const Q8: u8 = 6;
const Q4: u8 = 7;
const SEEN_F32: u8 = 3;

fn small() -> Vec<u8> {
    file(&[
        t("a", F32, SEEN_F32, &[2], 0, vec![1; 8]),
        t("b", I64, 8, &[1], 64, vec![2; 8]),
    ])
}

#[test]
fn the_file_of_the_python_writer_is_read() {
    let w = parse(FIXTURE).unwrap();
    assert_eq!((w.format, w.min_reader, w.data_offset % 16384), (1, 1, 0));
    let names: Vec<&str> = w.tensors().iter().map(|x| x.name.as_str()).collect();
    assert_eq!(names, ["a.f32", "b.f16", "c.bf16", "d.widened", "e.i64", "f.bool", "g.q8", "h.q4", "i.q4packed", "j.same"]);
    let a = w.get("a.f32").unwrap();
    assert_eq!((a.stored, a.seen, a.shape.clone(), a.layout, a.length), (Stored::F32, Dtype::Float32, vec![2, 3], Layout::Plain, 24));
    assert_eq!(w.data(a), (0..24u8).collect::<Vec<_>>().as_slice());
    let widened = w.get("d.widened").unwrap();
    assert_eq!((widened.stored, widened.seen, widened.length), (Stored::Bf16, Dtype::Float32, 6));
    assert_eq!(w.get("g.q8").unwrap().length, 68);
    assert_eq!(w.get("h.q4").unwrap().stored, Stored::Q4_0);
    let packed = w.get("i.q4packed").unwrap();
    assert_eq!(packed.layout, Layout::Packed(Pack::ArmSdot));
    // identical bytes are stored once: the table names both, with one place
    let (a, j) = (w.get("a.f32").unwrap(), w.get("j.same").unwrap());
    assert_eq!((a.offset, a.length), (j.offset, j.length));
    assert_eq!(w.data(a), w.data(j));
    for x in w.tensors() {
        assert_eq!(x.offset % 64, 0, "{}", x.name);
    }
    w.verify_data().unwrap();
    assert!(w.get("nothing").is_none());
}

#[test]
fn a_cut_at_any_byte_is_refused_and_never_panics() {
    for cut in 0..FIXTURE.len() {
        assert!(parse(&FIXTURE[..cut]).is_err(), "cut at {cut}");
    }
    assert!(parse(FIXTURE).is_ok());
    for extra in [1usize, 64, 20000] {
        let mut longer = FIXTURE.to_vec();
        longer.resize(FIXTURE.len() + extra, 0);
        assert!(parse(&longer).is_err(), "{extra} bytes too many");
    }
}

#[test]
fn a_flipped_bit_in_the_header_or_the_table_is_refused() {
    let end = 72 + table_len(FIXTURE);
    for at in 0..end {
        for bit in 0..8 {
            let mut b = FIXTURE.to_vec();
            b[at] ^= 1 << bit;
            let got = parse(&b);
            // the format number and the minimum reader that are lowered are legitimate files
            let format_or_minimum = (8..16).contains(&at);
            assert!(got.is_err() || format_or_minimum, "byte {at} bit {bit} was accepted");
        }
    }
}

#[test]
fn a_flipped_bit_with_a_correct_hash_never_panics_and_what_is_accepted_is_in_the_file() {
    let end = 72 + table_len(FIXTURE);
    let (mut accepted, mut refused) = (0, 0);
    for at in 72..end {
        for bit in 0..8 {
            let mut b = FIXTURE.to_vec();
            b[at] ^= 1 << bit;
            rehash(&mut b);
            match parse(&b) {
                Err(_) => refused += 1,
                Ok(w) => {
                    accepted += 1;
                    for x in w.tensors() {
                        assert_eq!(x.offset % 64, 0);
                        assert!(w.data(x).len() as u64 == x.length, "{}", x.name);
                    }
                }
            }
        }
    }
    assert!(refused > accepted, "{refused} refused, {accepted} accepted");
}

#[test]
fn bytes_made_up_never_panic_and_never_ask_for_more_than_the_file_holds() {
    // a deterministic stream of changes to several bytes at once, the hash put right
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let end = 72 + table_len(FIXTURE);
    for _ in 0..3000 {
        let mut b = FIXTURE.to_vec();
        for _ in 0..1 + next() % 4 {
            let at = 72 + (next() as usize) % (end - 72);
            b[at] = next() as u8;
        }
        rehash(&mut b);
        if let Ok(w) = parse(&b) {
            for x in w.tensors() {
                let _ = w.data(x);
            }
        }
    }
    // a count of four billion tensors in a table of a few bytes
    let mut b = small();
    b[72..76].copy_from_slice(&u32::MAX.to_le_bytes());
    rehash(&mut b);
    assert!(parse(&b).unwrap_err().to_string().contains("count"));
    // a name of four gigabytes, a rank of 255
    let mut b = small();
    b[76..80].copy_from_slice(&u32::MAX.to_le_bytes());
    rehash(&mut b);
    assert!(parse(&b).is_err());
    let mut b = small();
    b[72 + 4 + 4 + 1 + 4] = 255;
    rehash(&mut b);
    assert!(parse(&b).unwrap_err().to_string().contains("rank"));
    // a shape whose number of elements does not fit 64 bits
    let big = file(&[T { shape: vec![1 << 40, 1 << 40], ..t("a", F32, SEEN_F32, &[1], 0, vec![0; 4]) }]);
    assert!(parse(&big).is_err());
}

#[test]
fn a_tensor_out_of_range_misaligned_overlapping_or_named_twice_is_refused() {
    let words = |got: Result<Weights<'_>, WeightsError>| got.err().map(|e| e.to_string()).unwrap_or_default();
    assert!(parse(&small()).is_ok());
    // misaligned
    let msg = words(parse(&file(&[t("a", F32, SEEN_F32, &[2], 4, vec![1; 8])])));
    assert!(msg.contains("aligned"), "{msg}");
    // beyond the data: the table says 16 bytes, the data section ends before
    let mut b = small();
    let at = 72 + 4 + 4 + 1 + 5 + 8;
    assert_eq!(u64_at(&b, at), 0);
    b[at..at + 8].copy_from_slice(&(1u64 << 63).to_le_bytes());
    rehash(&mut b);
    assert!(words(parse(&b)).contains("past the end"));
    // an offset and a length whose sum wraps around
    b[at..at + 8].copy_from_slice(&u64::MAX.wrapping_sub(63).to_le_bytes());
    rehash(&mut b);
    assert!(parse(&b).is_err());
    // overlap: the second starts inside the first
    let msg = words(parse(&file(&[
        t("a", F32, SEEN_F32, &[32], 0, vec![1; 128]),
        t("b", F32, SEEN_F32, &[2], 64, vec![2; 8]),
    ])));
    assert!(msg.contains("overlap"), "{msg}");
    // the same bytes in the same place are one tensor with two names; the same place with other bytes is not
    assert!(parse(&file(&[t("a", F32, SEEN_F32, &[2], 0, vec![1; 8]), t("b", F32, SEEN_F32, &[2], 0, vec![1; 8])])).is_ok());
    let msg = words(parse(&file(&[t("a", F32, SEEN_F32, &[2], 0, vec![1; 8]), t("b", F32, SEEN_F32, &[2], 0, vec![9; 8])])));
    assert!(msg.contains("overlap"), "{msg}");
    let msg = words(parse(&file(&[t("a", F32, SEEN_F32, &[2], 0, vec![1; 8]), t("b", I64, 8, &[1], 0, vec![1; 8])])));
    assert!(msg.contains("overlap"), "{msg}");
    // a name twice
    let msg = words(parse(&file(&[t("a", F32, SEEN_F32, &[2], 0, vec![1; 8]), t("a", F32, SEEN_F32, &[2], 64, vec![2; 8])])));
    assert!(msg.contains("twice"), "{msg}");
    // a name that is empty, or not UTF-8
    assert!(parse(&file(&[t("", F32, SEEN_F32, &[2], 0, vec![1; 8])])).is_err());
    let mut b = small();
    b[80] = 0xff;
    rehash(&mut b);
    assert!(words(parse(&b)).contains("UTF-8"));
    // length that is not the shape's
    let mut b = small();
    let len_at = 72 + 4 + 4 + 1 + 5 + 8 + 8;
    assert_eq!(u64_at(&b, len_at), 8);
    b[len_at..len_at + 8].copy_from_slice(&12u64.to_le_bytes());
    rehash(&mut b);
    assert!(words(parse(&b)).contains("length"));
}

#[test]
fn an_encoding_a_dtype_or_a_layout_that_does_not_agree_is_refused() {
    let words = |b: Vec<u8>| parse(&b).err().map(|e| e.to_string()).unwrap_or_default();
    let set = |at: usize, v: u8| {
        let mut b = small();
        b[at] = v;
        rehash(&mut b);
        b
    };
    let kinds = 72 + 4 + 4 + 1; // encoding, seen, layout, pack, rank of the first tensor
    assert!(words(set(kinds, 99)).contains("encoding"));
    assert!(words(set(kinds + 1, 99)).contains("dtype"));
    assert!(words(set(kinds + 1, 6)).contains("seen"));        // float32 stored, int32 seen
    assert!(words(set(kinds + 2, 7)).contains("layout"));
    assert!(words(set(kinds + 2, 1)).contains("packed"));      // float32 cannot be packed
    assert!(words(set(kinds + 3, 1)).contains("pack"));        // a plain order has no pack class
    // stored bfloat16, seen float16 is not a widening
    let msg = words(file(&[t("a", BF16, 1, &[2], 0, vec![0; 4])]));
    assert!(msg.contains("seen"), "{msg}");
    // blocks: not whole blocks, not a matrix, four rows for a packed order
    assert!(words(file(&[t("a", Q8, SEEN_F32, &[2, 33], 0, vec![0; 68])])).contains("blocks"));
    assert!(words(file(&[t("a", Q4, SEEN_F32, &[64], 0, vec![0; 36])])).contains("rank"));
    let mut packed = t("a", Q4, SEEN_F32, &[3, 32], 0, vec![0; 54]);
    packed.layout = 1;
    packed.pack = 2;
    assert!(words(file(&[packed])).contains("four rows"));
    let mut packed = t("a", Q4, SEEN_F32, &[4, 32], 0, vec![0; 72]);
    packed.layout = 1;
    assert!(words(file(&[packed])).contains("pack class"));
    // every dense encoding is there with its length
    let ok = file(&[
        t("a", F32, SEEN_F32, &[1], 0, vec![0; 4]),
        t("b", F16, 1, &[1], 64, vec![0; 2]),
        t("c", BF16, 2, &[1], 128, vec![0; 2]),
        t("d", I64, 8, &[1], 192, vec![0; 8]),
        t("e", BOOL, 10, &[1], 256, vec![0; 1]),
        t("f", Q8, SEEN_F32, &[1, 32], 320, vec![0; 34]),
        t("g", Q4, SEEN_F32, &[1, 32], 384, vec![0; 18]),
    ]);
    assert_eq!(parse(&ok).unwrap().tensors().len(), 7);
}

#[test]
fn a_header_that_is_not_ours_or_too_new_is_refused() {
    let words = |b: &[u8]| parse(b).err().map(|e| e.to_string()).unwrap_or_default();
    let mut b = small();
    b[0] = b'X';
    assert!(words(&b).contains("magic"));
    let mut b = small();
    b[12..16].copy_from_slice(&2u32.to_le_bytes());
    assert!(words(&b).contains("reader"), "{}", words(&b));
    let mut b = small();
    b[8..12].copy_from_slice(&7u32.to_le_bytes()); // a newer format that needs no newer reader
    assert!(parse(&b).is_ok());
    let mut b = small();
    b[56..64].copy_from_slice(&0u64.to_le_bytes());
    assert!(words(&b).contains("data"));
    let mut b = small();
    b[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(parse(&b).is_err());
    assert!(parse(b"").is_err());
}

#[test]
fn a_flipped_bit_in_the_data_is_found_by_the_hash_and_named() {
    let w0 = parse(FIXTURE).unwrap();
    let e = w0.get("e.i64").unwrap().clone();
    let mut b = FIXTURE.to_vec();
    b[w0.data_offset as usize + e.offset as usize + 3] ^= 0x10;
    let w = parse(&b).unwrap(); // parse does not hash the data
    let err = w.verify_data().unwrap_err().to_string();
    assert!(err.contains("e.i64"), "{err}");
    // padding between two tensors is not a tensor
    let mut b = FIXTURE.to_vec();
    let a = w0.get("a.f32").unwrap();
    b[w0.data_offset as usize + a.offset as usize + a.length as usize] ^= 1;
    parse(&b).unwrap().verify_data().unwrap();
}

#[test]
fn the_reader_gives_slices_of_the_bytes_it_was_given() {
    let w = parse(FIXTURE).unwrap();
    let got = w.data(w.get("e.i64").unwrap());
    let base = FIXTURE.as_ptr() as usize;
    let at = got.as_ptr() as usize - base;
    assert_eq!(at, w.data_offset as usize + w.get("e.i64").unwrap().offset as usize);
    assert_eq!((got.as_ptr() as usize - base) % 64, 0);
}

// ---------------------------------------------------------------------------
// A plan against a weights file
// ---------------------------------------------------------------------------

fn aff(c: i64) -> Affine {
    Affine { c, a: 0, b: 0 }
}

/// The plan of the tiny fixture, with the quantised weight's shape made one that blocks can have.
fn plan() -> crate::Plan {
    let mut p = crate::parse(PLAN).unwrap();
    for g in &mut p.graphs {
        for c in &mut g.consts {
            if c.encoding == crate::plan::Encoding::Quantised {
                c.shape = vec![aff(4), aff(32)];
            }
        }
    }
    p
}

fn for_plan() -> Vec<T> {
    vec![
        t("model.embed_tokens.weight", BF16, SEEN_F32, &[10, 4], 0, vec![1; 80]),
        t("model.norm.weight", F32, SEEN_F32, &[4], 128, vec![2; 16]),
        t("model.rotary_emb.inv_freq", F32, SEEN_F32, &[4], 192, vec![3; 16]),
        t("model.mlp.qweight", Q8, SEEN_F32, &[4, 32], 256, vec![4; 136]),
    ]
}

#[test]
fn a_plan_whose_weights_are_all_there_with_their_shapes_passes() {
    let bytes = file(&for_plan());
    let w = parse(&bytes).unwrap();
    w.check(&plan()).unwrap();
    let q4 = {
        let mut v = for_plan();
        v[3] = t("model.mlp.qweight", Q4, SEEN_F32, &[4, 32], 256, vec![4; 72]);
        file(&v)
    };
    parse(&q4).unwrap().check(&plan()).unwrap();
}

#[test]
fn a_plan_is_refused_by_name_for_what_its_weights_file_does_not_have() {
    let words = |v: Vec<T>| {
        let bytes = file(&v);
        parse(&bytes).unwrap().check(&plan()).err().map(|e| e.to_string()).unwrap_or_default()
    };
    let without = |name: &str| for_plan().into_iter().filter(|x| x.name != name).collect::<Vec<_>>();
    assert!(words(without("model.norm.weight")).contains("model.norm.weight"));
    assert!(words(without("model.mlp.qweight")).contains("model.mlp.qweight"));
    assert!(words(without("model.rotary_emb.inv_freq")).contains("inv_freq"));
    let mut v = for_plan();
    v[1] = t("model.norm.weight", F32, SEEN_F32, &[5], 128, vec![2; 20]);
    let msg = words(v);
    assert!(msg.contains("model.norm.weight") && msg.contains("shape"), "{msg}");
    let mut v = for_plan();
    v[1] = t("model.norm.weight", I64, 8, &[4], 128, vec![2; 32]);
    assert!(words(v).contains("int64"));
    // the plan wants blocks and the file has a dense tensor, and the other way round
    let mut v = for_plan();
    v[3] = t("model.mlp.qweight", F32, SEEN_F32, &[4, 32], 256, vec![4; 512]);
    assert!(words(v).contains("blocks"));
    let mut v = for_plan();
    v[1] = t("model.norm.weight", Q8, SEEN_F32, &[1, 32], 128, vec![2; 34]);
    assert!(words(v).contains("dense"));
    // a weight that the plan says depends on the length has no place in a file
    let mut p = plan();
    p.graphs[0].inputs.iter_mut().find(|i| i.name == "model.norm.weight").unwrap().shape = vec![Affine { c: 0, a: 4, b: 0 }];
    let bytes = file(&for_plan());
    assert!(parse(&bytes).unwrap().check(&p).unwrap_err().to_string().contains("length"));
    // everything that is missing is said, not only the first
    let mut v = for_plan();
    v.truncate(1);
    let msg = words(v);
    assert!(msg.contains("model.norm.weight") && msg.contains("model.mlp.qweight"), "{msg}");
}
