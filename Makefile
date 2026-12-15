.DEFAULT_GOAL := check

.PHONY: all build check test fmt fmt-check clippy python-check python-wheel python-dev clean

all: build

build:
	cargo build -p tau

check:
	cargo check --workspace --all-targets

test:
	cargo test -p tau

fmt:
	cargo fmt --all

fmt-check:
	cargo fmt --all -- --check

clippy:
	cargo clippy --workspace --all-targets --all-features -- -D warnings

python-check:
	cargo check -p tau-py

python-wheel:
	maturin build --manifest-path crates/tau-py/Cargo.toml --release --generate-stubs

python-dev:
	maturin develop --manifest-path crates/tau-py/Cargo.toml --generate-stubs

clean:
	cargo clean
