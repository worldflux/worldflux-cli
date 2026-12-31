# Tests

Run the full standalone `worldflux-cli` test suite with:

```sh
uv run --with-editable . --with pytest --with pyyaml --extra all pytest tests -q
```

This public repository contains the complete BUSL-1.1 `worldflux-cli` Python package and its self-contained unit, CLI, security, RFC 3161, MCP, curation, redaction, and contract tests.

Cross-runtime Python/TypeScript parity tests that import `landing-page/app/audit/mcap-browser-parser.ts` or read sibling sample assets (and tests for `worldflux/safety-gate-action`) run in the full workspace CI. 7 monorepo-only test files (ignored via `collect_ignore`) and 12 individual parity test functions inside shared test files (`_MONOREPO_ONLY_TESTS`) are skipped automatically by `tests/conftest.py` when those sibling directories are absent.

## Git hooks

Activate the versioned `pre-commit` (staged index) and `pre-push` (pushed commit archive(s) + sibling parity) documentation-truth hooks once per clone:

```sh
git config core.hooksPath .githooks
```

Both hooks run `scripts/verify_doc_truth.py` (stdlib only). For CLI release bumps across docs and sibling repos, run `worldflux-data/scripts/sync_cli_version_docs.py --to <X.Y.Z> --include-siblings` (dry-run first, then `--apply`) before committing.
