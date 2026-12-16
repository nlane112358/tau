# Delivery validation

- Parsed workspace manifest, crate manifest and lockfile using Python TOML parser: passed.
- Parsed Python feature script and ran it against a deterministic fixture: 15 rows, correct forward annualized variance and lagged returns, disjoint whole-path splits: passed.
- Rust build, Rust tests, clippy and rustfmt: not run; no Rust toolchain available and toolchain download could not resolve the host in the delivery environment. Run `cargo fmt --all`, `cargo test -p tau-synthetic --locked`, and `cargo clippy -p tau-synthetic --all-targets -- -D warnings` locally. Treat this as an uncompiled implementation until those checks pass.
- No historical market calibration or real-world strategy returns have been established.
