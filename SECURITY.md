# Security Policy

## Scope

`worldflux-cli` (`wflux`) runs locally on recorded robot logs (`.mcap`, `.db3`, `.bag`, LeRobot `.parquet`/`.jsonl`) and static `.onnx` files with zero required third-party dependencies and zero outbound network calls by default (`0 bytes uploaded`).

Optional outbound network behavior is strictly opt-in:
- `wflux sign <input> --key-file <key> --tsa-url <https://...>`: posts only a 32-byte SHA-256 digest to the configured RFC 3161 TSA (plaintext `http://` and redirects blocked by default).

## Reporting a Vulnerability

Please email security reports privately to **yoshi@worldflux.ai** rather than opening a public issue. Include:
- Affected version (`wflux --version`)
- Reproduction steps or minimal synthetic input
- Expected vs. actual behavior

We aim to acknowledge reports within 2 business days and ship a fix PR or advisory promptly.
