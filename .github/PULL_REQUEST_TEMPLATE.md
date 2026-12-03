## Summary
Describe what changed and why.

## Checklist
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passes
- [ ] `cargo test --workspace` passes
- [ ] `ruff check python tests benchmarks examples` passes
- [ ] `pytest -v` passes
- [ ] Updated benchmarks/docs if hot paths changed
