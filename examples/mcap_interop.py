"""Offline MCAP interoperability experiment. See mcap-interop.md for setup."""

from __future__ import annotations

import argparse
from collections import Counter
from importlib.metadata import version
import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from mcap.reader import NonSeekingReader, make_reader
from mcap.writer import CompressionType, Writer
from rosbags.rosbag2.writer import CompressionFormat, CompressionMode, StoragePlugin
from rosbags.rosbag2.writer import Writer as RosWriter
from rosbags.typesys import Stores, get_typestore

from worldflux_cli import audit_bytes
from worldflux_cli.mcap_parser import inspect_mcap_channels


def generated(**options) -> bytes:
    buf = io.BytesIO()
    writer = Writer(buf, **{"enable_data_crcs": True, "use_chunking": False, **options})
    writer.start(library="example")
    schema = writer.register_schema("state", "jsonschema", b"{}")
    channel = writer.register_channel("/motion", "json", schema)
    for i in range(4):
        t = i * 100_000_000
        writer.add_message(channel, t, b'{"ego_speed_mps":0.4,"nearest_human_dist_m":1.6}', t, i)
    writer.add_attachment(12, 12, "lab-notes.txt", "text/plain", b"notes")
    writer.finish()
    return buf.getvalue()


def locate(raw: bytes, kind: int, index: int = 0) -> tuple[int, int]:
    """Read record boundaries in the unmodified reference files only."""
    pos = 8
    matches = []
    while pos < len(raw) - 8:
        op, size = struct.unpack_from("<BQ", raw, pos)
        end = pos + 9 + size
        if op == kind:
            matches.append((pos, end))
        pos = end
    return matches[index]


def flip(data: bytes, *positions: int) -> bytes:
    raw = bytearray(data)
    for pos in positions:
        raw[pos] ^= 1
    return bytes(raw)


def overwrite(raw: bytes, pos: int, replacement: bytes) -> bytes:
    return raw[:pos] + replacement + raw[pos + len(replacement) :]


def shorten(raw: bytes, op: int, skip: int) -> bytes:
    at, end = locate(raw, op)
    body = raw[at + 9 : end - skip] if skip else b""
    return raw[:at] + struct.pack("<BQ", op, len(body)) + body + raw[end:]


def initial() -> dict[str, bytes]:
    """26 baseline cases. Six valid controls, then framing and checksum defects."""
    valid = generated()
    raw = generated(enable_data_crcs=False, enable_crcs=False)
    no_data_crc = generated(enable_data_crcs=False)
    chunk = generated(enable_data_crcs=False, use_chunking=True, compression=CompressionType.NONE)
    data_end, summary = locate(raw, 15)
    footer, _ = locate(raw, 2)
    msg, following = locate(raw, 5)
    _, header_end = locate(raw, 1)
    return {
        "valid_uncompressed": valid,
        "valid_without_crcs": raw,
        "valid_no_summary_offsets": generated(use_summary_offsets=False),
        "valid_chunked": chunk,
        "valid_zstd": generated(use_chunking=True),
        "valid_lz4": generated(use_chunking=True, compression=CompressionType.LZ4),
        "data_crc_mismatch": valid.replace(b"0.4", b"0.5", 1),
        "chunk_crc_mismatch": chunk.replace(b"0.4", b"0.5", 1),
        "summary_crc_mismatch": flip(valid, -12),
        "attachment_crc_mismatch": no_data_crc.replace(b"notes", b"noTes", 1),
        "missing_footer": raw[:footer] + raw[-8:],
        "missing_data_end": raw[:data_end] + raw[summary:],
        "messages_after_data_end": raw[:summary] + raw[msg:following] + raw[summary:],
        "undeclared_channel": flip(raw, msg + 9),
        "misplaced_summary_start": flip(raw, footer + 9),
        "misplaced_summary_offsets": flip(raw, footer + 17),
        "invalid_header": raw[:8] + raw[header_end:],
        "undeclared_schema": flip(raw, locate(raw, 4)[0] + 12),
        "invalid_footer_length": shorten(raw, 2, 0),
        "truncated_trailing_magic": raw[:-1],
        "invalid_data_end_length": shorten(raw, 15, 0),
        "extra_data_end": raw[:summary] + raw[data_end:],
        "duplicate_header": raw[:header_end] + raw[8:],
        "invalid_message_size": shorten(raw, 5, 0),
        "missing_channel_metadata": shorten(raw, 4, 4),
        "invalid_schema_size": shorten(raw, 3, 2),
    }


def write_rosbag(directory: Path, compress: bool) -> Path:
    writer = RosWriter(directory, version=9, storage_plugin=StoragePlugin.MCAP)
    if compress:
        writer.set_compression(CompressionMode.STORAGE, CompressionFormat.ZSTD)
    with writer:
        store = get_typestore(Stores.ROS2_JAZZY)
        channels = [
            writer.add_connection(topic, "geometry_msgs/msg/Twist", typestore=store)
            for topic in ("/cmd_vel", "/velocity")
        ]
        for i in range(40):
            stamp = 1_700_000_000_000_000_123 + i * 50_000_000
            cdr = b"\x00\x01\x00\x00" + struct.pack("<6d", 0.23 + 0.1 * (i % 8), 0, 0, 0, 0, 0)
            writer.write(channels[i % 2], stamp, cdr)
    return next(directory.glob("*.mcap"))


def independent(work: Path, tool: str) -> dict[str, bytes]:
    """44 additional cases produced with two independent ROS 2 and Rust writers."""
    base = write_rosbag(work / "rosbags", False)
    cases = {
        "valid_dual_channel": base.read_bytes(),
        "valid_dual_zstd": write_rosbag(work / "rosbags_zstd", True).read_bytes(),
    }
    for codec in ("none", "lz4", "zstd"):
        for crc in (True, False):
            name = "valid_chunked_" + codec + ("_with_crc" if crc else "_no_crc")
            output = work / (name + ".mcap")
            cmd = [
                tool,
                "compress",
                "--compression",
                codec,
                "--chunk-size",
                "550",
                "--order",
                "preserve",
                "-o",
                str(output),
                str(base),
            ]
            if not crc:
                cmd.append("--no-crc")
            subprocess.run(cmd, check=True, timeout=30)
            cases[name] = output.read_bytes()

    # Disable outer checksums to test index/data agreement independently of CRCs.
    raw = cases["valid_chunked_none_no_crc"]
    index = locate(raw, 7)[0]
    chunk_index = locate(raw, 8)[0]
    stats = locate(raw, 11)[0]
    summary = locate(raw, 14)[0]
    footer = locate(raw, 2)[0]
    entry = index + 9 + 2 + 4
    for op, occurrence in [(6, -1), (7, 1), (15, 0), (4, -1), (11, 0), (8, -1), (14, 0), (2, 0)]:
        cases[f"truncate_before_{op}"] = raw[: locate(raw, op, occurrence)[0]] + raw[-8:]
    cases.update(
        {
            "summary_channel_changed": flip(raw, locate(raw, 4, -1)[0] + 9 + 8),
            "summary_schema_changed": flip(raw, locate(raw, 3, -1)[0] + 9 + 8),
            "summary_offset_group_changed": flip(raw, summary + 9 + 1),
            "summary_offset_size_changed": flip(raw, summary + 9 + 9),
            "statistics_message_count": flip(raw, stats + 9),
            "statistics_chunk_count": flip(raw, stats + 9 + 22),
            "statistics_start_one_nanosecond": flip(raw, stats + 9 + 26),
            "statistics_per_channel_count": flip(raw, stats + 9 + 48),
            "chunk_index_start": flip(raw, chunk_index + 9 + 16),
            "chunk_index_declared_length": flip(raw, chunk_index + 9 + 24),
            "chunk_index_start_time": flip(raw, chunk_index + 9),
            "chunk_index_channel_offset": flip(raw, chunk_index + 9 + 38),
            "message_index_time": flip(raw, entry),
            "message_index_offset": flip(raw, entry + 8),
            "message_index_repeat": overwrite(raw, entry + 16, raw[entry : entry + 16]),
            "message_index_channel": flip(raw, index + 9),
            "message_index_declared_length": flip(raw, index + 11),
            "unknown_chunk_schema": flip(raw, locate(raw, 6)[0] + 9 + 40 + 9),
            "invalid_footer_omitted_summary": overwrite(raw, footer + 9, bytes(16)),
            "invalid_footer_trailing_data": raw[:-8] + raw[footer:-8] + raw[-8:],
            "multifault_time_and_summary": flip(raw, entry, stats + 9),
            "multifault_count_and_offsets": flip(raw, stats + 9, summary + 9 + 9),
        }
    )
    for codec in ("zstd", "lz4"):
        data = cases[f"valid_chunked_{codec}_with_crc"]
        last = locate(data, 6, -1)[0]
        cases[f"corrupted_{codec}_compressed_data"] = flip(data, last + 9 + 40 + len(codec) + 15)
        cases[f"corrupted_{codec}_chunk_crc"] = flip(data, last + 9 + 24)
        cases[f"corrupted_{codec}_summary_crc"] = flip(data, -11)
    return cases


def probe(fn, raw: bytes | Path) -> dict:
    try:
        return {"accepted": True, "count": fn(raw)}
    except Exception as exc:
        return {"accepted": False, "exception": type(exc).__name__, "detail": str(exc)}


def upstream_reader(data: bytes) -> int:
    return sum(1 for _ in make_reader(io.BytesIO(data), validate_crcs=True).iter_messages())


def upstream_stream(data: bytes) -> int:
    # The upstream docs recommend this reader for Data End CRC validation.
    reader = NonSeekingReader(io.BytesIO(data), validate_crcs=True)
    return sum(1 for _ in reader.iter_messages(log_time_order=False))


def audit(data: bytes) -> int:
    return audit_bytes("run.mcap", data).frame_count


def readiness(data: bytes) -> int:
    return sum(ch.total_messages for ch in inspect_mcap_channels(data).values())


def sdk_inventory(path: Path) -> int:
    from worldflux import inspect_mcap

    return inspect_mcap(path)["message_count"]


def browser(paths: dict[str, Path], *, inspect_only: bool = False) -> dict:
    script = Path(__file__).with_suffix(".mjs")
    args = ["node", "--experimental-strip-types", str(script)]
    if inspect_only:
        args.append("--inspect-only")
    response = subprocess.run(
        args,
        input=json.dumps({k: str(v) for k, v in paths.items()}),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=120,
    )
    return json.loads(response.stdout)


def compare(
    tool: str, work: Path, cases: dict[str, bytes], with_browser: bool, count: int, *, sdk: bool = False
) -> dict:
    paths = {name: work / (name + ".mcap") for name in cases}
    for name, path in paths.items():
        path.write_bytes(cases[name])
    web = browser(paths) if with_browser else {}
    results = {}
    correct = Counter()
    for name, path in paths.items():
        raw = cases[name]
        # A non-zero doctor exit rejects the file. A usage error or a crash
        # invalidates the experiment rather than scoring as a correct rejection.
        result = subprocess.run(
            [tool, "doctor", str(path)], capture_output=True, text=True, timeout=30
        )
        if result.returncode not in (0, 1):
            raise RuntimeError(result.stderr)
        probes = {
            "doctor": {"accepted": result.returncode == 0, "detail": result.stderr.strip()},
            "reader": probe(upstream_reader, raw),
            "stream": probe(upstream_stream, raw),
            "audit": probe(audit, raw),
            "readiness": probe(readiness, raw),
            **web.get(name, {}),
        }
        if sdk:
            probes["sdk"] = probe(sdk_inventory, path)
        expected = name.startswith("valid_")
        results[name] = {
            "expected_accept": expected,
            "expected_messages": count if expected else None,
            "probes": probes,
        }
        for key, row in probes.items():
            if row["accepted"] != expected:
                continue
            if expected and key != "doctor" and row["count"] != count:
                continue
            if not expected and key in ("audit", "readiness") and row["exception"] != "ValueError":
                continue
            if not expected and key.startswith("browser_") and row["exception"] != "Error":
                continue
            if not expected and key == "sdk" and row["exception"] != "InteractionContractError":
                continue
            correct[key] += 1
    return {"total": len(results), "correct": dict(correct), "cases": results}


def conformance(directory: Path, with_browser: bool, *, sdk: bool = False) -> dict:
    paths = {p.relative_to(directory).as_posix(): p for p in sorted(directory.rglob("*.mcap"))}
    if not paths:
        raise ValueError(f"No MCAP files found in {directory}")
    web = browser(paths, inspect_only=True) if with_browser else {}
    counts = {
        "NoData": 0,
        "OneMetadata": 0,
        "OneAttachment": 0,
        "OneMessage": 1,
        "OneSchemalessMessage": 1,
        "TenMessages": 10,
    }
    failures = {}
    for name, path in paths.items():
        data = path.read_bytes()
        if data.startswith(b"version https://git-lfs"):
            raise ValueError(
                "Conformance files are Git LFS pointers. Fetch the actual files first."
            )
        readings = {"readiness": probe(readiness, data), **web.get(name, {})}
        if sdk:
            readings["sdk"] = probe(sdk_inventory, path)
        expected = counts.get(path.stem.split("-", 1)[0])
        if any(
            not r["accepted"] or (expected is not None and r["count"] != expected)
            for r in readings.values()
        ):
            failures[name] = {"expected_messages": expected, "probes": readings}
    return {"files": len(paths), "failures": failures}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcap", default="mcap", help="Path or command for the upstream MCAP CLI")
    parser.add_argument("--conformance", type=Path, help="Local upstream MCAP conformance data")
    parser.add_argument("--sdk", action="store_true", help="Also verify the separately installed SDK inventory")
    parser.add_argument(
        "--browser", action="store_true", help="Also run the browser parser with Node"
    )
    args = parser.parse_args()
    tool = shutil.which(args.mcap)
    if not tool:
        parser.error("Install the MCAP CLI or supply --mcap PATH")
    versions = {package: version(package) for package in ("mcap", "rosbags", "worldflux-cli")}
    if args.sdk:
        try:
            import worldflux
            versions["worldflux-sdk"] = worldflux.__version__
            if not callable(getattr(worldflux, "inspect_mcap", None)):
                parser.error("The selected SDK predates inspect_mcap")
        except ImportError:
            parser.error("Install the SDK with inspect_mcap before using --sdk")
    versions["mcap-cli"] = subprocess.check_output([tool, "--version"], text=True).strip()
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        suites = {
            "initial": compare(tool, directory, initial(), args.browser, 4, sdk=args.sdk),
            "independent": compare(tool, directory, independent(directory, tool), args.browser, 40, sdk=args.sdk),
        }
    corpus = conformance(args.conformance, args.browser, sdk=args.sdk) if args.conformance else None
    print(json.dumps({"versions": versions, "suites": suites, "conformance": corpus}, indent=2))
    required = ["audit", "readiness"]
    if args.sdk:
        required.append("sdk")
    if args.browser:
        required += ["browser_audit", "browser_readiness"]
    passed = all(
        suite["correct"].get(key) == suite["total"] for suite in suites.values() for key in required
    )
    return 0 if passed and not (corpus and corpus["failures"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
