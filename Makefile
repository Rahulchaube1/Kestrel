.PHONY: build test test-rust test-python lint bench preflight daemon clean

build:
	cargo build --release --bin kestrel

test: test-rust test-python

test-rust:
	cargo test --workspace

test-python: build
	.venv/bin/pytest -v

lint:
	cargo clippy --workspace --all-targets -- -D warnings
	.venv/bin/ruff check python tests benchmarks examples

bench: build
	.venv/bin/python benchmarks/bench_sandbox_cow.py
	.venv/bin/python benchmarks/bench_tbdl_detection.py
	.venv/bin/python benchmarks/bench_router_throughput.py

preflight: build
	.venv/bin/kestrel-rl preflight --precision fp8_e4m3

daemon: build
	./target/release/kestrel daemon --host 127.0.0.1 --port 7890

clean:
	cargo clean
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
