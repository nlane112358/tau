# Refactor validation

Static checks passed: parsed all workspace manifests and the seed lockfile;
checked local dependency paths and binary feature gates; confirmed removal of
old Rust imports and package directories; compared synthetic implementation
files, Python package files and core runtime sources against the input archive.
The synthetic implementation is unchanged except module-relative imports.

Not verified: Rust compilation, rustfmt, Clippy, Rust tests, Python wheel build,
Python integration tests, live IBKR connection or complete dependency resolution.
The delivery environment has no Rust toolchain and DNS for the toolchain and
crate index failed. The old IBKR package was outside workspace formatting and
Clippy checks, so the first all-features verification may reveal additional
issues in that previously excluded code.

The root Cargo.lock is a partial migration seed, not a valid locked dependency
graph for `tau-data`. Resolve it with Cargo and commit it before using locked
builds. See README.md for the commands. The new tests exercise the shared
source contract, synthetic exhaustion, channel idle and end, buffered raw tick
recovery and supervised IBKR errors without contacting a broker.
