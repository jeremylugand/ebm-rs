# Fuzz targets

[cargo-fuzz](https://rust-fuzz.github.io/book/) targets for the `ebm` crate. They
need a nightly toolchain:

```bash
rustup toolchain install nightly && cargo install cargo-fuzz
```

| Target | Checks |
|---|---|
| `load_json` | Any input either fails to load with an error, or gives a model that scores every kind of value without panicking. |
| `model_json` | Model files built field by field and broken on purpose (wrong score shapes and depths, huge dimensions, unknown links, tasks, types and names, odd class labels, wrong value types, missing fields, arbitrary values anywhere) either fail to load with an error, or give a model that scores consistently. Reaches the loader's checks, which `load_json`'s random bytes rarely get past the JSON parser to. |
| `binning` | Arbitrary cut points and categories bin numbers, text and dictionary codes exactly like a plain reference implementation of interpret's rules. |
| `consistency` | On arbitrary models and rows, every scoring path (row by row, batches of each column type, sequential and parallel) gives the same result; explanations sum to the score; probabilities sum to 1. |
| `train` | Training on arbitrary small data (every column type, NaN and infinite values, weights, every kind of target) gives an error or a model with finite scores that scores its training rows consistently. A few inputs known to diverge are only checked not to panic (`known_to_diverge`). |

Run one, from this directory:

```bash
cargo +nightly fuzz run binning -- -max_total_time=300
```

Seed the loader with real models for better coverage:

```bash
mkdir -p corpus/load_json && cp ../tests/fixtures/*.model.json corpus/load_json/
```

A failing input is saved under `artifacts/<target>/`; replay it with
`cargo +nightly fuzz run <target> artifacts/<target>/<file>`.
