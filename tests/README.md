# Tests

Run the full standalone `worldflux-cli` test suite with:

```sh
uv run --with-editable . --with pytest --with pyyaml --extra all pytest tests -q
```

This public repository contains the complete Apache-2.0 `worldflux-cli` Python package and its self-contained unit, CLI, security, RFC 3161, MCP, curation, redaction, and contract tests.

Cross-runtime Python/TypeScript parity tests that import `landing-page/app/audit/mcap-browser-parser.ts` or read sibling sample assets (and tests for `worldflux/safety-gate-action`) run in the full workspace CI. Eleven individual parity test functions inside shared test files are skipped automatically by `tests/conftest.py` when those sibling directories are absent.
