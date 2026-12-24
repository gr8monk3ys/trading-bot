.PHONY: check core

# Same gates CI runs: lint, format, strict-warning unit tests.
check:
	@if command -v cargo >/dev/null; then $(MAKE) core; \
	else echo "cargo not found: the Rust parity tests will skip"; fi
	uv run ruff check .
	uv run black --check .
	uv run pytest tests/unit/ --no-cov -W error -W ignore::DeprecationWarning -W ignore::PendingDeprecationWarning -W ignore::pytest.PytestUnraisableExceptionWarning
	python3 scripts/agent_ratchet.py

# The fast loop behind `main.py optimize` (docs/adr/0014). Needs cargo (rustup.rs).
core:
	cargo build --release --locked --manifest-path rust/Cargo.toml
