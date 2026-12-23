//! Reading Arrow columns on the calling thread only. In a file of its own:
//! the check is that rayon's global pool, shared by a whole process, was
//! never started.
#![cfg(all(feature = "arrow", feature = "parallel"))]

use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, RecordBatch};
use ebm::Ebm;
use serde_json::json;

#[test]
fn only_the_par_methods_use_other_threads() {
    let names: Vec<String> = (0..4).map(|j| format!("x{j}")).collect();
    let features: Vec<_> = names
        .iter()
        .map(|name| json!({"name": name, "type": "continuous", "cuts": [[0.5]]}))
        .collect();
    let terms: Vec<_> = names
        .iter()
        .map(|name| json!({"term_features": [name], "scores": [0.0, 1.0, 2.0, 3.0]}))
        .collect();
    let m = Ebm::from_json_str(
        &json!({"version": "1.0", "ebm": {
            "outputs": [{"task": "regression", "link": "identity"}],
            "intercept": [0.0], "features": features, "terms": terms,
        }})
        .to_string(),
    )
    .unwrap();
    // Nulls, so that columns are converted, and enough rows for threads.
    let batch = RecordBatch::try_from_iter(names.iter().enumerate().map(|(j, name)| {
        let x = (0..100_000).map(|i| ((i + j) % 3 > 0).then_some((i % 7) as f64 / 7.0));
        (name, Arc::new(x.collect::<Float64Array>()) as ArrayRef)
    }))
    .unwrap();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    m.bin_arrow_batches_with(&[batch.clone(), batch.clone()], false)
        .unwrap();

    let one = m
        .with_arrow_columns(&batch, |columns| m.decision_function_batch(columns))
        .unwrap();
    let named = ebm::arrow_columns(&batch, &refs, |columns| m.decision_function_batch(columns));
    assert_eq!(named.unwrap(), one);
    // Fails once the global pool has started.
    rayon::ThreadPoolBuilder::new().build_global().unwrap();

    let many = m.with_arrow_columns_par(&batch, |columns| m.decision_function_batch_par(columns));
    assert_eq!(many.unwrap(), one);
    let named = ebm::arrow_columns_par(&batch, &refs, |c| m.decision_function_batch_par(c));
    assert_eq!(named.unwrap(), one);
}
