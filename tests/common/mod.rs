//! What several test files share: the fixtures made by
//! scripts/make_fixtures.py and how to read them.
#![allow(dead_code)] // each test file uses a part of it

use std::path::PathBuf;

use ebm::{Ebm, Value};
use serde_json::Value as Json;

/// A fixture's rows, and its whole cases file with interpret's outputs.
pub struct Cases {
    pub rows: Vec<Vec<Json>>,
    pub raw: Json,
}

/// The path of a file in `tests/fixtures`.
pub fn fixture_path(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(file)
}

pub fn fixture_cases(name: &str) -> Cases {
    let text = std::fs::read_to_string(fixture_path(&format!("{name}.cases.json"))).unwrap();
    let raw: Json = serde_json::from_str(&text).unwrap();
    let rows = raw["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_array().unwrap().clone())
        .collect();
    Cases { rows, raw }
}

pub fn fixture(name: &str) -> (Ebm, Cases) {
    let model = Ebm::from_path(fixture_path(&format!("{name}.model.json")))
        .unwrap_or_else(|e| panic!("loading {name}: {e}"));
    (model, fixture_cases(name))
}

pub fn to_value(v: &Json) -> Value<'_> {
    match v {
        Json::Null => Value::Missing,
        Json::Number(n) => Value::Number(n.as_f64().unwrap()),
        Json::String(s) => Value::Text(s),
        Json::Object(o) => match o["float"].as_str().unwrap() {
            "+inf" => Value::Number(f64::INFINITY),
            "-inf" => Value::Number(f64::NEG_INFINITY),
            other => panic!("unknown special float {other}"),
        },
        other => panic!("unexpected input value {other}"),
    }
}

pub fn bits(xs: &[f64]) -> Vec<u64> {
    xs.iter().map(|x| x.to_bits()).collect()
}
