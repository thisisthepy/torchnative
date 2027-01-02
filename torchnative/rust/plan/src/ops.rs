//! The closed table of operations. `ops.txt` is its one text, written by `plan.py` (`ops_text`); a test in the
//! repository holds the two equal. A line is: number, name, version of its meaning, number of outputs, effect
//! on aliasing, parameters as `name:type`, separated by tabs.

use std::sync::OnceLock;

/// The type of a parameter; a `?` in the text means that `None` is allowed too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    Tensor,
    Tensors,
    Int,
    Ints,
    Float,
    Bool,
    Dtype,
    Device,
    Scalar,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Param {
    pub name: String,
    pub ty: Ty,
    pub optional: bool,
}

/// What an operation does to the memory of its arguments. The number is the index of the parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    None,
    /// The result is a view of that argument.
    View(usize),
    /// The result may be a view of that argument (it is, if the argument is already in the wanted layout).
    MaybeView(usize),
    /// The operation changes that argument, and its result is that argument.
    Write(usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpInfo {
    pub number: u16,
    pub name: String,
    pub version: u16,
    pub outputs: u8,
    pub effect: Effect,
    pub params: Vec<Param>,
}

fn parse_type(text: &str) -> Option<(Ty, bool)> {
    let (base, optional) = match text.strip_suffix('?') {
        Some(base) => (base, true),
        None => (text, false),
    };
    let ty = match base {
        "tensor" => Ty::Tensor,
        "tensors" => Ty::Tensors,
        "int" => Ty::Int,
        "ints" => Ty::Ints,
        "float" => Ty::Float,
        "bool" => Ty::Bool,
        "dtype" => Ty::Dtype,
        "device" => Ty::Device,
        "scalar" => Ty::Scalar,
        _ => return None,
    };
    Some((ty, optional))
}

fn parse_line(line: &str) -> Option<OpInfo> {
    let mut fields = line.split('\t');
    let number = fields.next()?.parse().ok()?;
    let name = fields.next()?.to_string();
    let version = fields.next()?.parse().ok()?;
    let outputs = fields.next()?.parse().ok()?;
    let effect = fields.next()?;
    let mut params = Vec::new();
    for item in fields.next()?.split(',').filter(|s| !s.is_empty()) {
        let (pname, ty) = item.split_once(':')?;
        let (ty, optional) = parse_type(ty)?;
        params.push(Param { name: pname.to_string(), ty, optional });
    }
    if fields.next().is_some() {
        return None;
    }
    let effect = match effect.split_once(':') {
        None if effect == "none" => Effect::None,
        Some((kind, param)) => {
            let at = params.iter().position(|p| p.name == param)?;
            match kind {
                "view" => Effect::View(at),
                "maybe_view" => Effect::MaybeView(at),
                "write" => Effect::Write(at),
                _ => return None,
            }
        }
        None => return None,
    };
    Some(OpInfo { number, name, version, outputs, effect, params })
}

/// The table, in the order of numbers. Empty only if `ops.txt` is damaged, which a test rules out.
pub fn table() -> &'static [OpInfo] {
    static TABLE: OnceLock<Vec<OpInfo>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut out: Vec<OpInfo> = Vec::new();
        for line in include_str!("../ops.txt").lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
            match parse_line(line) {
                Some(op) if out.iter().all(|o| o.number != op.number) => out.push(op),
                _ => return Vec::new(),
            }
        }
        out.sort_by_key(|o| o.number);
        out
    })
}

/// The operation with this number.
pub fn get(number: u16) -> Option<&'static OpInfo> {
    let table = table();
    table.binary_search_by_key(&number, |o| o.number).ok().and_then(|at| table.get(at))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_reads_and_has_the_qwen3_kinds() {
        let t = table();
        assert!(t.len() >= 29, "ops.txt did not parse: {} operations", t.len());
        assert_eq!(get(24).map(|o| (o.name.as_str(), o.outputs)), Some(("attention", 2)));
        assert_eq!(get(23).map(|o| o.effect), Some(Effect::Write(0)));
        assert!(get(0).is_none() && get(9999).is_none());
        let mut names: Vec<&str> = t.iter().map(|o| o.name.as_str()).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), t.len(), "two operations share a name");
    }
}
