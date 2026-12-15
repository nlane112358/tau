.DEFAULT_GOAL := check

.PHONY: all build check test fmt fmt-check clippy clean

all: build

build:
	cargo build

check:
	cargo check --all-targets

test:
	cargo test

fmt:
	cargo fmt --all

fmt-check:
	cargo fmt --all -- --check

clippy:
	cargo clippy --all-targets --all-features -- -D warnings

clean:
	cargo clean
