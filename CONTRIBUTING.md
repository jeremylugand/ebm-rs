# Contributing to ebm-rs

Thanks for helping. Bug reports, model files that score differently from
`interpret`, and pull requests are all welcome.

## The one rule

ebm-rs must give the same outputs as `interpret`, to floating-point rounding. Every
change keeps the parity tests passing at a tolerance of 1e-12. If you find a model
where the two disagree, that's a bug: please open an issue, with the model JSON if
you can share it.

## Setup

You need a Rust toolchain (1.88 or newer) and, for the Python bindings, Python 3.12+
(the pinned lint tools need it; the package itself supports 3.10+) and
[uv](https://docs.astral.sh/uv/) or pip.

```bash
git clone https://github.com/jeremylugand/ebm-rs && cd ebm-rs
```

```bash
uv venv --python 3.12 && uv pip install --group python/pyproject.toml:dev
```

```bash
.venv/bin/maturin develop --release -m python/Cargo.toml
```

## Checks

CI runs all of these on every pull request:

```bash
cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings
```

```bash
cargo clippy -p ebm --all-targets --all-features -- -D warnings
```

```bash
cargo test && cargo test --no-default-features
```

```bash
.venv/bin/pytest python/tests
```

```bash
.venv/bin/ruff check . && .venv/bin/ruff format --check . && (cd python && ../.venv/bin/mypy)
```

`python/tests/test_random_models.py` trains random models with `interpret` (random
tasks, feature types, binning, interactions and class labels) and checks that ebm-rs
gives the same outputs, including on binning edge cases. CI runs a fixed set of 200
models on every push, and a weekly workflow (`weekly.yml`) runs 10,000 fresh
ones against the newest `interpret`. On failure, Hypothesis prints the smallest
failing model and a `@reproduce_failure` line to replay it. To run more locally:

```bash
HYPOTHESIS_PROFILE=thorough .venv/bin/pytest python/tests/test_random_models.py
```

Robustness checks:

- `python/tests/test_robustness.py` feeds arbitrary Python values to the bindings
  in every container type: they must score or raise an ordinary Python error, never
  panic, and agree across containers. It also scores from 16 threads at once. Paths
  are compared on a model whose categories spell integers and floats around every
  precision boundary (2^53, 10^16, 2^63, 2^64), so a path that changes a value's
  type or precision changes the score; checking paths against each other only finds
  bugs on a model where a different bin gives a different result.
- A property test checks that a row scores the same alone and in any batch (next
  to missing values, text or huge numbers, at any position, shuffled, across the
  512-row chunks and on the multi-threaded path), in every input type. An EBM
  scores each row on its own, so any difference is a bug; most input bugs so far
  broke this, and checking it needs no expected values.
- Random models include degenerate ones: a single class, constant features,
  features missing in every training row, and a few training rows only.
- The random-model test also scores each model through every input type (lists,
  one-row batches, dicts, numpy, typed pandas, polars, Arrow) against `interpret`.
- `python/tests/test_pairwise.py` tests every pair of conditions that can change
  how a value is read (value, representation, container, other rows, feature type,
  model) together, and every triple of the most sensitive ones, against
  `interpret`: a few thousand generated cases (`pairwise.py`) that take seconds.
  Bugs come from conditions combined; each one alone was usually already tested.
  Its last suite has Hypothesis generate the values (numeric-looking text with
  Unicode digits and spaces, underscores, NUL padding; numbers of any size).
- Oracle coverage: `EBM_ORACLE_COVERAGE=.oracle.cov pytest python/tests`, then
  `python scripts/oracle_coverage.py .oracle.cov --details`, measures which of
  `interpret`'s prediction-time input code our comparisons reach, and lists every
  line never run: each is a rule of `interpret`'s never compared with ebm-rs. The
  weekly workflow fails if this drops below a floor (new `interpret` rules, or tests
  that stopped reaching some). `test_input_rules_match_interpret` holds the cases
  added from it.
- The release workflow runs all of these, including the comparisons with
  `interpret`, on every built wheel, and fails if any test is skipped.
- `fuzz/` holds [cargo-fuzz](https://rust-fuzz.github.io/book/) targets for the
  loader (raw bytes, and model files broken field by field), binning, scoring
  consistency and training. CI fuzzes each for 60 seconds; the weekly
  workflow for 20 minutes. See [fuzz/README.md](fuzz/README.md).
- Mutation testing with [cargo-mutants](https://mutants.rs) runs weekly and must
  catch every mutant (`cargo mutants -p ebm`; skipped functions are listed with
  reasons in `.cargo/mutants.toml`). Training is tested by a job of its own,
  configured in `.cargo/mutants-train.toml`, which reports the mutants it misses
  without failing.

CI also measures line coverage and fails if it drops below the floors set in the
`coverage` job of [`.github/workflows/ci.yml`](.github/workflows/ci.yml). To see it
locally (needs `cargo install cargo-llvm-cov` and
`uv pip install --group python/pyproject.toml:coverage`):

```bash
source .venv/bin/activate && eval "$(cargo llvm-cov show-env --sh)" && cargo llvm-cov clean --workspace && cargo test --all-features && (cd python && maturin develop --uv) && pytest python/tests --cov=ebm_rs --cov-report=term-missing && cargo llvm-cov report --workspace
```

## Test fixtures

`tests/fixtures/` holds models trained with `interpret`, with `interpret`'s own
outputs on sample and edge-case rows. Both the Rust and the Python tests compare
against them. To add a model or regenerate them (for example after upgrading
`interpret`):

```bash
uv pip install -r scripts/requirements.txt && .venv/bin/python scripts/make_fixtures.py
```

Training is seeded, so regenerating without changes gives byte-identical files.

## Performance changes

If a change is meant to make something faster, include before and after numbers from
`cargo run --release --example bench` (Rust) or `scripts/bench_bindings.py` (Python),
and the machine you ran them on. See [BENCHMARKS.md](BENCHMARKS.md).

## Pull requests

- Keep each pull request to one change, and add a test for it.
- Add a line to the `Unreleased` section of [CHANGELOG.md](CHANGELOG.md) for anything
  users would notice.
- By contributing, you agree that your contribution is licensed under the MIT license.
