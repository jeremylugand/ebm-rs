//! Train a model from a JSON dataset and write it as `interpret`'s JSON.
//!
//! ```text
//! cargo run --release --features train --example train_json -- data.json model.json [outer_bags] [interactions]
//! ```
//!
//! The dataset is `{"task": "classification" | "regression",
//! "features": [{"name": ..., "values": [...]}, ...], "target": [...]}`.
//! A feature whose values are all numbers or null is continuous; any other
//! is nominal. `interactions` is a number of pairs, or a multiple of the
//! number of features such as `3x`. Used by `scripts/compare_training.py`.

use std::time::Instant;

use ebm::train::{EbmTrainer, Target};
use ebm::{ClassLabel, Column};
use serde_json::Value as Json;

enum Feature {
    Numbers(Vec<f64>),
    Texts(Vec<Option<String>>),
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, data_path, model_path, rest @ ..] = args.as_slice() else {
        return Err("usage: train_json DATA.json MODEL.json [OUTER_BAGS] [INTERACTIONS]".into());
    };
    let doc: Json = serde_json::from_str(&std::fs::read_to_string(data_path)?)?;

    let mut names = Vec::new();
    let mut features = Vec::new();
    for f in doc["features"].as_array().ok_or("no features")? {
        names.push(
            f["name"]
                .as_str()
                .ok_or("feature without a name")?
                .to_owned(),
        );
        let values = f["values"].as_array().ok_or("feature without values")?;
        let numeric = values.iter().all(|v| v.is_null() || v.is_number());
        features.push(if numeric {
            Feature::Numbers(
                values
                    .iter()
                    .map(|v| v.as_f64().unwrap_or(f64::NAN))
                    .collect(),
            )
        } else {
            Feature::Texts(
                values
                    .iter()
                    .map(|v| match v {
                        Json::Null => None,
                        Json::String(s) => Some(s.clone()),
                        other => Some(other.to_string()),
                    })
                    .collect(),
            )
        });
    }
    let text_refs: Vec<Vec<Option<&str>>> = features
        .iter()
        .map(|f| match f {
            Feature::Texts(t) => t.iter().map(Option::as_deref).collect(),
            Feature::Numbers(_) => Vec::new(),
        })
        .collect();
    let columns: Vec<Column<'_>> = features
        .iter()
        .zip(&text_refs)
        .map(|(f, t)| match f {
            Feature::Numbers(x) => Column::Numbers(x),
            Feature::Texts(_) => Column::Texts(t),
        })
        .collect();
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();

    let target = doc["target"].as_array().ok_or("no target")?;
    let mut trainer = match doc["task"].as_str() {
        Some("regression") => EbmTrainer::regressor(),
        _ => EbmTrainer::classifier(),
    };
    if let Some(bags) = rest.first() {
        trainer = trainer.outer_bags(bags.parse()?);
    }
    if let Some(pairs) = rest.get(1) {
        trainer = match pairs.strip_suffix('x') {
            Some(multiple) => trainer.interactions_per_feature(multiple.parse()?),
            None => trainer.interactions(pairs.parse()?),
        };
    }
    let start = Instant::now();
    let model = if doc["task"] == "regression" {
        let y: Vec<f64> = target
            .iter()
            .map(|v| v.as_f64().unwrap_or(f64::NAN))
            .collect();
        trainer.fit(&name_refs, &columns, Target::Values(&y))?
    } else {
        let y: Vec<ClassLabel> = target
            .iter()
            .map(|v| match v {
                Json::Bool(b) => ClassLabel::Bool(*b),
                Json::String(s) => ClassLabel::Str(s.clone()),
                v if v.is_i64() => ClassLabel::Int(v.as_i64().unwrap()),
                v => ClassLabel::Float(v.as_f64().unwrap_or(f64::NAN)),
            })
            .collect();
        trainer.fit(&name_refs, &columns, Target::Classes(&y))?
    };
    eprintln!("trained in {:.2} s", start.elapsed().as_secs_f64());
    model.to_path(model_path)?;
    Ok(())
}
