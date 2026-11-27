# Security policy

## Reporting a vulnerability

Please report security issues privately, through GitHub's
[private vulnerability reporting](https://github.com/jeremylugand/ebm-rs/security/advisories/new),
not in a public issue. You'll get a reply within a week.

Examples of what counts: a model file that makes the loader crash, hang or use
unbounded memory, or any memory-safety issue in the Rust code or the Python bindings.

## Supported versions

Only the latest release gets security fixes.

## Dependencies

CI checks every Rust dependency against the RustSec advisory database (`cargo audit`)
and every Python dependency against PyPI's advisories (`pip-audit`), on each push and
weekly.
