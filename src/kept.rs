//! Fields of a model file that scoring doesn't need, held compactly.
//!
//! They are mostly tables of numbers (bagged scores, standard deviations, bin
//! weights, ...), over 100 MB of text in a large model's file. As
//! `serde_json` values, each number would take 32 bytes and each row its own
//! allocation; here a table is one plain array.

use std::collections::BTreeMap;
use std::fmt;

use serde::de::value::MapAccessDeserializer;
use serde::de::{self, Deserialize, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::ser::{Serialize, SerializeSeq, Serializer};
use serde_json::Value as Json;

use crate::json::JsonF64;

/// The fields kept from one object of a model file, by name.
pub(crate) type Fields = BTreeMap<String, Kept>;

/// Any JSON value. Written back, it gives the same JSON as it was read from.
#[derive(Debug, Clone)]
pub(crate) enum Kept {
    /// A number, or a float that JSON spells as a string (`"nan"`, `"+inf"`,
    /// `"-inf"`).
    Number(Number),
    /// Numbers nested to the same depth in rows of the same length.
    Table(Box<Table>),
    /// Any other array.
    List(Vec<Kept>),
    Other(Json),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Number {
    value: f64,
    /// Written without a decimal point.
    integer: bool,
}

/// A table of numbers, row-major.
#[derive(Debug, Clone)]
pub(crate) struct Table {
    /// The length of each axis: at least one.
    shape: Vec<usize>,
    values: Vec<f64>,
    integers: Integers,
}

/// Which numbers of a table are integers.
#[derive(Debug, Clone)]
enum Integers {
    None,
    All,
    /// One entry per number.
    Some(Vec<bool>),
}

impl Integers {
    fn get(&self, i: usize) -> bool {
        match self {
            Integers::None => false,
            Integers::All => true,
            Integers::Some(each) => each[i],
        }
    }

    /// Whether all are integers, if they are all the same.
    fn same(&self) -> Option<bool> {
        match self {
            Integers::None => Some(false),
            Integers::All => Some(true),
            Integers::Some(_) => None,
        }
    }

    /// Add the kinds of `n_new` numbers after those of `n` numbers.
    fn extend(&mut self, n: usize, new: &Integers, n_new: usize) {
        if n_new == 0 {
            return;
        }
        match (&mut *self, new) {
            _ if n == 0 => *self = new.clone(),
            (Integers::None, Integers::None) | (Integers::All, Integers::All) => {}
            (Integers::Some(each), _) => each.extend((0..n_new).map(|i| new.get(i))),
            _ => {
                let old = (0..n).map(|i| self.get(i));
                *self = Integers::Some(old.chain((0..n_new).map(|i| new.get(i))).collect());
            }
        }
    }
}

impl From<bool> for Integers {
    fn from(all: bool) -> Self {
        if all { Integers::All } else { Integers::None }
    }
}

impl Table {
    /// The rows as values of their own.
    fn into_rows(self) -> Vec<Kept> {
        let rest = &self.shape[1..];
        let step: usize = rest.iter().product();
        (0..self.shape[0])
            .map(|row| {
                let cells = row * step..(row + 1) * step;
                if rest.is_empty() {
                    return Kept::Number(Number {
                        value: self.values[row],
                        integer: self.integers.get(row),
                    });
                }
                let integers = match &self.integers {
                    Integers::Some(each) => Integers::Some(each[cells.clone()].to_vec()),
                    same => same.clone(),
                };
                Kept::Table(Box::new(Table {
                    shape: rest.to_vec(),
                    values: self.values[cells].to_vec(),
                    integers,
                }))
            })
            .collect()
    }
}

impl Kept {
    pub(crate) fn float(value: f64) -> Self {
        Kept::Number(Number {
            value,
            integer: false,
        })
    }

    /// The numbers of a table of this shape, row-major.
    pub(crate) fn table(&self, shape: &[usize]) -> Option<&[f64]> {
        match self {
            Kept::Table(table) if table.shape == shape => Some(&table.values),
            _ => None,
        }
    }

    /// Like [`table`](Self::table), or why it isn't one.
    pub(crate) fn into_table(self, shape: &[usize]) -> Result<Vec<f64>, String> {
        match self {
            Kept::Table(table) if table.shape == shape => Ok(table.values),
            // Not worth a look at each variant: malformed, but for integers
            // too large for a `Table`.
            other => {
                let json = serde_json::to_value(&other).map_err(|e| e.to_string())?;
                let mut out = Vec::new();
                flatten(&json, shape, &mut out)?;
                Ok(out)
            }
        }
    }

    /// The number of entries, for an array.
    pub(crate) fn len(&self) -> Option<usize> {
        match self {
            Kept::Table(table) => Some(table.shape[0]),
            Kept::List(list) => Some(list.len()),
            Kept::Number(_) | Kept::Other(_) => None,
        }
    }
}

/// To build a model without reading it.
#[cfg(feature = "train")]
impl Kept {
    /// A table of floats.
    pub(crate) fn floats(values: Vec<f64>, shape: Vec<usize>) -> Self {
        Self::table_of(values, shape, false)
    }

    /// A table of integers.
    pub(crate) fn integers(values: impl IntoIterator<Item = usize>, shape: Vec<usize>) -> Self {
        let values = values.into_iter().map(|x| x as f64).collect();
        Self::table_of(values, shape, true)
    }

    fn table_of(values: Vec<f64>, shape: Vec<usize>, integers: bool) -> Self {
        debug_assert_eq!(shape.iter().product::<usize>(), values.len());
        Kept::Table(Box::new(Table {
            shape,
            values,
            integers: integers.into(),
        }))
    }

    pub(crate) fn integer(value: usize) -> Self {
        Kept::Number(Number {
            value: value as f64,
            integer: true,
        })
    }
}

fn flatten(v: &Json, shape: &[usize], out: &mut Vec<f64>) -> Result<(), String> {
    match shape.split_first() {
        None => {
            let x = match v {
                Json::Number(n) => n.as_f64(),
                Json::String(s) => crate::json::special_float(s),
                _ => None,
            };
            out.push(x.ok_or_else(|| format!("expected a score, found {v}"))?);
            Ok(())
        }
        Some((&n, rest)) => {
            let arr = v
                .as_array()
                .ok_or_else(|| "scores are nested too shallowly".to_string())?;
            if arr.len() != n {
                return Err(format!(
                    "expected {n} entries along an axis, found {}",
                    arr.len()
                ));
            }
            arr.iter().try_for_each(|x| flatten(x, rest, out))
        }
    }
}

/// An array being read: a table for as long as its entries allow.
enum Entries {
    Table(Table),
    List(Vec<Kept>),
}

impl Entries {
    fn new() -> Self {
        Entries::Table(Table {
            shape: vec![0],
            values: Vec::new(),
            integers: Integers::None,
        })
    }

    fn finish(self) -> Kept {
        match self {
            Entries::Table(mut table) => {
                table.values.shrink_to_fit();
                Kept::Table(Box::new(table))
            }
            Entries::List(list) => Kept::List(list),
        }
    }

    fn push(&mut self, entry: Kept) {
        let table = match self {
            Entries::List(list) => return list.push(entry),
            Entries::Table(table) => table,
        };
        let n = table.values.len();
        match entry {
            Kept::Number(number) if table.shape.len() == 1 => {
                table.integers.extend(n, &number.integer.into(), 1);
                table.values.push(number.value);
                table.shape[0] += 1;
            }
            Kept::Table(row) if table.shape[0] == 0 => {
                table.shape = [&[1], row.shape.as_slice()].concat();
                table.values = row.values;
                table.integers = row.integers;
            }
            Kept::Table(row) if table.shape[1..] == row.shape => {
                table.integers.extend(n, &row.integers, row.values.len());
                table.values.extend_from_slice(&row.values);
                table.shape[0] += 1;
            }
            entry => {
                let empty = Table {
                    shape: vec![0],
                    values: Vec::new(),
                    integers: Integers::None,
                };
                let mut list = std::mem::replace(table, empty).into_rows();
                list.push(entry);
                *self = Entries::List(list);
            }
        }
    }
}

/// Integers up to this size are exact as floats.
const MAX_EXACT: u64 = 1 << 53;

impl<'de> Deserialize<'de> for Kept {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(AnyValue)
    }
}

struct AnyValue;

impl<'de> Visitor<'de> for AnyValue {
    type Value = Kept;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }
    fn visit_bool<E>(self, v: bool) -> Result<Kept, E> {
        Ok(Kept::Other(v.into()))
    }
    fn visit_unit<E>(self) -> Result<Kept, E> {
        Ok(Kept::Other(Json::Null))
    }
    fn visit_f64<E>(self, v: f64) -> Result<Kept, E> {
        Ok(Kept::float(v))
    }
    fn visit_i64<E>(self, v: i64) -> Result<Kept, E> {
        Ok(if v.unsigned_abs() <= MAX_EXACT {
            Kept::Number(Number {
                value: v as f64,
                integer: true,
            })
        } else {
            Kept::Other(v.into())
        })
    }
    fn visit_u64<E>(self, v: u64) -> Result<Kept, E> {
        Ok(if v <= MAX_EXACT {
            Kept::Number(Number {
                value: v as f64,
                integer: true,
            })
        } else {
            Kept::Other(v.into())
        })
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Kept, E> {
        Ok(match v {
            "nan" => Kept::float(f64::NAN),
            "+inf" => Kept::float(f64::INFINITY),
            "-inf" => Kept::float(f64::NEG_INFINITY),
            _ => Kept::Other(v.into()),
        })
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Kept, A::Error> {
        let mut entries = Entries::new();
        while seq.next_element_seed(Next(&mut entries))?.is_some() {}
        Ok(entries.finish())
    }
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Kept, A::Error> {
        Json::deserialize(MapAccessDeserializer::new(map)).map(Kept::Other)
    }
}

/// The next entry of an array, read into it.
struct Next<'a>(&'a mut Entries);

impl<'de> DeserializeSeed<'de> for Next<'_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        match self.0 {
            // Most of a table is rows of a few numbers (one per class): read
            // them in place, not each into a table of its own.
            Entries::Table(table) if table.shape.len() == 2 && table.integers.same().is_some() => {
                if let Some(entry) = d.deserialize_any(Row(table))? {
                    self.0.push(entry);
                }
            }
            entries => entries.push(Kept::deserialize(d)?),
        }
        Ok(())
    }
}

/// The next row of a table of two axes, whose numbers are all integers or all
/// floats. Gives the entry back when it isn't a row like the others.
struct Row<'a>(&'a mut Table);

impl<'de> Visitor<'de> for Row<'_> {
    type Value = Option<Kept>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        AnyValue.expecting(f)
    }
    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
        AnyValue.visit_bool(v).map(Some)
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        AnyValue.visit_unit().map(Some)
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
        AnyValue.visit_f64(v).map(Some)
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        AnyValue.visit_i64(v).map(Some)
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        AnyValue.visit_u64(v).map(Some)
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        AnyValue.visit_str(v).map(Some)
    }
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        AnyValue.visit_map(map).map(Some)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let table = self.0;
        let start = table.values.len();
        let same = table.integers.same();
        let other = loop {
            match seq.next_element()? {
                Some(Kept::Number(number)) if Some(number.integer) == same => {
                    table.values.push(number.value);
                }
                other => break other,
            }
        };
        let n = table.values.len() - start;
        if other.is_none() && n == table.shape[1] {
            table.shape[0] += 1;
            return Ok(None);
        }
        // An entry of its own after all.
        let mut entries = Entries::Table(Table {
            shape: vec![n],
            values: table.values.split_off(start),
            integers: if n == 0 {
                Integers::None
            } else {
                table.integers.clone()
            },
        });
        if let Some(entry) = other {
            entries.push(entry);
            while seq.next_element_seed(Next(&mut entries))?.is_some() {}
        }
        Ok(Some(entries.finish()))
    }
}

impl Serialize for Number {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        if self.integer {
            s.serialize_i64(self.value as i64)
        } else {
            JsonF64(self.value).serialize(s)
        }
    }
}

impl Serialize for Kept {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Kept::Number(number) => number.serialize(s),
            Kept::Table(table) => Rows {
                values: &table.values,
                shape: &table.shape,
                integers: &table.integers,
                start: 0,
            }
            .serialize(s),
            Kept::List(list) => list.serialize(s),
            Kept::Other(json) => json.serialize(s),
        }
    }
}

/// A row-major table of floats, written as nested arrays.
pub(crate) fn nested<'a>(values: &'a [f64], shape: &'a [usize]) -> impl Serialize + 'a {
    Rows {
        values,
        shape,
        integers: &Integers::None,
        start: 0,
    }
}

/// Part of a table: `values` start at number `start` of it.
struct Rows<'a> {
    values: &'a [f64],
    shape: &'a [usize],
    integers: &'a Integers,
    start: usize,
}

impl Serialize for Rows<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let (&n, rest) = self.shape.split_first().expect("a table has an axis");
        let mut seq = s.serialize_seq(Some(n))?;
        if rest.is_empty() {
            for (i, &value) in self.values.iter().enumerate() {
                let integer = self.integers.get(self.start + i);
                seq.serialize_element(&Number { value, integer })?;
            }
        } else {
            let step: usize = rest.iter().product();
            for row in 0..n {
                seq.serialize_element(&Rows {
                    values: &self.values[row * step..(row + 1) * step],
                    shape: rest,
                    integers: self.integers,
                    start: self.start + row * step,
                })?;
            }
        }
        seq.end()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Kept {
        serde_json::from_str(text).unwrap()
    }

    #[test]
    fn any_json_is_written_back_as_it_was() {
        for text in [
            "1",
            "1.0",
            "-0.0",
            "\"nan\"",
            "\"+inf\"",
            "null",
            "true",
            "\"text\"",
            // Rows unlike the ones before.
            "[[1.0,2.0],[3.0,4.0],[5.0]]",
            "[[1.0,2.0],[3.0,4.0,5.0],[6.0,7.0]]",
            "[[1.0,2.0],[],[3.0,4.0]]",
            "[[],[],[1.0]]",
            "[[1.0,2.0],[3.0,4],[5,6]]",
            "[[1,2],[3,4.0],[5,6]]",
            "[[1.0,2.0],[3.0,null],[5.0,6.0]]",
            "[[1.0,2.0],[3.0,[4.0]],[5.0,6.0]]",
            "[[1.0,2.0],[\"nan\",\"text\"],[\"+inf\",6.0]]",
            "[[1.0,2.0],{\"a\":[[1,2],[3]]},5.0,[6.0,7.0]]",
            "[[[1.0,2.0],[3.0,4.0]],[[5.0,6.0],[7.0]]]",
            "[]",
            "[[],[]]",
            "[[[]]]",
            "[[],[1]]",
            "[1,2,3]",
            "[1.0,2.5,\"nan\",\"-inf\"]",
            "[1,2.0,3]",
            "[1.0,2,3.0]",
            "[[1,2],[3.5,4]]",
            "[[1.5,2.5],[3,4]]",
            "[[1,2],[3]]",
            "[[1,2],3]",
            "[1,[2,3]]",
            "[[[1.0],[2.0]],[[3],[4]]]",
            "[[[1.0],[2.0]],[[3],[\"x\"]]]",
            "[\"nan\",\"x\"]",
            "[\"inf\",1.0]",
            "[1,null]",
            "[true,[1.0,2.0]]",
            "[9007199254740992,9007199254740993,-9007199254740993,18446744073709551615]",
            "[1e+300,5e-324,0.1]",
            "{\"a\":[1,2.0],\"b\":{\"c\":\"nan\"}}",
            "[{\"a\":1},2]",
        ] {
            assert_eq!(serde_json::to_string(&read(text)).unwrap(), text);
        }
    }

    #[test]
    fn regular_arrays_of_numbers_are_tables() {
        let table = read("[[1,2.5,\"nan\"],[4,5,6]]");
        let values = table.table(&[2, 3]).unwrap();
        assert_eq!(values[..2], [1.0, 2.5]);
        assert!(values[2].is_nan());
        assert_eq!(values[3..], [4.0, 5.0, 6.0]);
        assert_eq!(table.len(), Some(2));
        assert!(table.table(&[3, 2]).is_none());
        assert!(table.table(&[6]).is_none());
        // Ragged, or not only numbers.
        for text in ["[[1,2],[3]]", "[1,\"x\"]", "[1,[2]]"] {
            assert!(matches!(read(text), Kept::List(_)), "{text}");
            assert_eq!(read(text).len(), Some(2));
        }
        assert_eq!(read("1").len(), None);
    }

    #[test]
    fn a_table_can_hold_integers_too_large_to_keep_exact() {
        let table = read("[1,18446744073709551615]").into_table(&[2]);
        assert_eq!(table.unwrap(), [1.0, 18446744073709551615.0]);
    }
}
