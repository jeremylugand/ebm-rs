# Releasing

Releases are published by the `Release` workflow when a `v*` tag is pushed. It builds
and tests wheels for Linux (x86_64, aarch64), macOS (arm64, x86_64) and Windows, plus
an sdist, then publishes to PyPI and crates.io and creates a GitHub release.

## One-time setup

1. **PyPI:** add a [trusted publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
   for project `ebm-rs`: owner `jeremylugand`, repository `ebm-rs`, workflow
   `release.yml`, environment `pypi`. For the first release, add it as a "pending"
   publisher.
2. **crates.io:** trusted publishing only works for a crate that already exists, so
   publish the first version by hand (`cargo login`, then `cargo publish -p ebm`).
   Then, in the crate's settings on crates.io, add a trusted publisher: repository
   `jeremylugand/ebm-rs`, workflow `release.yml`, environment `crates-io`. The
   workflow skips a version that's already on crates.io, so tagging that first
   version still publishes the Python package and the GitHub release.
3. **GitHub:** create the `pypi` and `crates-io` environments (Settings →
   Environments). Adding yourself as a required reviewer makes each publish wait for
   your approval.

## Each release

1. Set the same version in `Cargo.toml`, `python/Cargo.toml`, `python/pyproject.toml`
   and `__version__` in `python/ebm_rs/__init__.py`; the workflow checks they agree
   with each other and with the tag.
2. Move the `Unreleased` notes in `CHANGELOG.md` under the new version.
3. Commit, then tag and push:

```bash
git tag -s v0.2.0 -m v0.2.0 && git push origin v0.2.0
```

To check the builds without publishing, run the `Release` workflow by hand from the
Actions tab.
