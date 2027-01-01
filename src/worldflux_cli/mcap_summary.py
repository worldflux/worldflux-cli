"""Seek-first, zero-decompression MCAP v0 summary fallback and CLI handler (ABI v3)."""

from __future__ import annotations

import argparse
from array import array
from bisect import bisect_left
import json
import os
from pathlib import Path
import sys
from typing import Any

from ._native import NativeInvalidInputError, mcap_summary_file as _native_summary_file  # noqa: F401
from .mcap_parser import MAX_RAW_INPUT_BYTES, read_bounded_input_bytes  # noqa: F401

_MAX_SUMMARY_RECORDS = 1_000_000
_MAX_DATA_RECORDS = 1_000_000
_MAX_SUMMARY_BYTES = 128 * 1024 * 1024


def _validate_summary_offsets(buf: bytes, start: int, group_end: int) -> None:
    """Check groups against already validated records, including overlapping ranges."""
    import struct

    # The Summary byte limit allows relative uint32 offsets. Keep no Python
    # object per record, and allocate these two arrays only for files with offsets.
    positions = array("I")
    runs = array("I")
    pos = 0
    previous = None
    while pos < len(buf):
        positions.append(pos)
        if buf[pos] != previous:
            runs.append(pos)
            previous = buf[pos]
        pos += 9 + struct.unpack_from("<Q", buf, pos + 1)[0]
    positions.append(pos)
    runs.append(pos)
    for i in range(len(positions) - 1):
        pos = positions[i]
        if buf[pos] != 0x0E:
            continue
        op, first, length = struct.unpack_from("<BQQ", buf, pos + 9)
        if first < start or first + length > group_end:
            raise ValueError("SummaryOffset points outside MCAP v0 Summary section.")
        first -= start
        end = first + length
        if (positions[bisect_left(positions, first)] != first
                or positions[bisect_left(positions, end)] != end):
            raise ValueError("SummaryOffset does not align to Summary record boundaries.")
        if length and (buf[first] != op or runs[bisect_left(runs, first + 1)] < end):
            raise ValueError("SummaryOffset group spans mismatched record opcodes.")


def _python_mcap_summary_stream(fh: Any, file_size: int) -> dict[str, Any]:
    """Pure-Python strictly validated, seek-first, output-bounded MCAP v0 summary (ABI v2)."""
    import struct as _st
    import zlib as _zlib

    magic = b"\x89MCAP0\r\n"
    max_header_bytes = 16 * 1024 * 1024
    max_metadata_bytes = 16 * 1024 * 1024
    max_summary_json_bytes = 16 * 1024 * 1024
    summary_json_core_cap = max_summary_json_bytes - 64
    max_index_checks = 65_536

    if file_size < 75:
        raise ValueError("MCAP file too short (<75 bytes for magic + header + data end + footer + magic).")

    def _read_exact(n: int) -> bytes:
        chunk = fh.read(n)
        if len(chunk) != n:
            raise ValueError("Truncated MCAP input while reading.")
        return chunk

    def _pstr_utf8(buf: bytes | memoryview, off: int) -> tuple[str, int]:
        if off + 4 > len(buf):
            raise ValueError("Truncated MCAP length-prefixed string.")
        (n,) = _st.unpack_from("<I", buf, off)
        end = off + 4 + n
        if end > len(buf):
            raise ValueError("Truncated MCAP string payload.")
        if n > max_metadata_bytes:
            raise ValueError("MCAP metadata exceeds maximum cumulative retained size.")
        try:
            text = str(buf[off + 4 : end], "utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ValueError("Invalid UTF-8 in MCAP string field.") from exc
        return text, end

    def _skip_pbytes(buf: bytes | memoryview, off: int) -> int:
        if off + 4 > len(buf):
            raise ValueError("Truncated MCAP length-prefixed bytes.")
        (n,) = _st.unpack_from("<I", buf, off)
        end = off + 4 + n
        if end > len(buf):
            raise ValueError("Truncated MCAP bytes payload.")
        return end

    fh.seek(0)
    head_prefix = _read_exact(17)
    if head_prefix[:8] != magic:
        raise ValueError("Invalid MCAP v0 leading magic.")
    if head_prefix[8] != 0x01:
        raise ValueError("Missing MCAP v0 Header record (opcode 0x01) after magic.")
    (hlen,) = _st.unpack_from("<Q", head_prefix, 9)
    if hlen > max_header_bytes:
        raise ValueError("MCAP v0 Header record exceeds maximum allowed size.")
    footer_pos = file_size - 37
    header_end = 17 + hlen
    if header_end + 13 > footer_pos:
        raise ValueError("MCAP v0 Header record extends past Data End / Footer.")
    hp = _read_exact(hlen)
    profile, n1 = _pstr_utf8(hp, 0)
    library, _n2 = _pstr_utf8(hp, n1)
    del hp
    # MCAP v0 spec allows forward-compatible trailing bytes at the end of known record types.

    fh.seek(footer_pos)
    tail = _read_exact(37)
    if tail[29:37] != magic:
        raise ValueError("Invalid MCAP v0 trailing magic.")
    if tail[0] != 0x02:
        raise ValueError("Missing MCAP v0 Footer record (opcode 0x02) before trailer.")
    (flen,) = _st.unpack_from("<Q", tail, 1)
    if flen != 20:
        raise ValueError("Invalid MCAP v0 Footer record length (expected 20).")
    summary_start, summary_offset_start, stored_summary_crc = _st.unpack_from("<QQI", tail, 9)
    if summary_start != 0 and (summary_start < header_end + 13 or summary_start > footer_pos):
        raise ValueError("MCAP v0 Footer summary_start out of bounds.")
    if summary_offset_start != 0:
        if summary_start == 0:
            raise ValueError("MCAP v0 Footer has summary_offset_start without summary_start.")
        if summary_offset_start < summary_start or summary_offset_start > footer_pos:
            raise ValueError("MCAP v0 Footer summary_offset_start out of bounds.")
    if summary_start == 0 and stored_summary_crc != 0:
        raise ValueError("MCAP v0 Footer has non-zero summary_crc without Summary section.")

    # B01: Verify mandatory Data End record (0x0F, 13 bytes) right before Summary/Footer.
    data_end_limit = summary_start if summary_start > 0 else footer_pos
    data_section_end = data_end_limit - 13
    if data_end_limit < header_end + 13:
        raise ValueError("Missing mandatory MCAP v0 Data End record (opcode 0x0F).")
    fh.seek(data_section_end)
    de = _read_exact(13)
    if de[0] != 0x0F or _st.unpack_from("<Q", de, 1)[0] != 4:
        raise ValueError("Missing or invalid mandatory MCAP v0 Data End record (opcode 0x0F).")

    schemas: dict[int, dict[str, str]] = {}
    channels: dict[int, dict[str, Any]] = {}
    metadata_bytes = 0
    has_summary = False
    has_statistics = False
    stats_message_count: int | None = None
    stats_schema_count: int | None = None
    stats_channel_count: int | None = None
    stats_chunk_count: int | None = None
    stats_start_ns: int | None = None
    stats_end_ns: int | None = None
    has_stats_channel_counts = False
    stats_channel_counts: dict[int, int] = {}

    chunk_index_count = 0
    observed_data_chunk_count = 0
    observed_data_message_count = 0
    data_channel_counts: dict[int, int] = {}
    observed_start_ns: int | None = None
    observed_end_ns: int | None = None

    def _parse_schema(pl: bytes | memoryview) -> None:
        nonlocal metadata_bytes
        if len(pl) < 2:
            raise ValueError("Truncated Schema id.")
        (sid,) = _st.unpack_from("<H", pl, 0)
        sname, s1 = _pstr_utf8(pl, 2)
        senc, s2 = _pstr_utf8(pl, s1)
        _skip_pbytes(pl, s2)
        # Count UTF-8 wire bytes, excluding the id and two length prefixes.
        metadata_bytes += s2 - 10 + 32
        if metadata_bytes > max_metadata_bytes:
            raise ValueError("MCAP metadata exceeds maximum cumulative retained size.")
        schemas[sid] = {"name": sname, "encoding": senc}

    def _parse_channel(pl: bytes | memoryview) -> None:
        nonlocal metadata_bytes
        if len(pl) < 4:
            raise ValueError("Truncated Channel header.")
        cid, sid = _st.unpack_from("<HH", pl, 0)
        topic, c1 = _pstr_utf8(pl, 4)
        cenc, c2 = _pstr_utf8(pl, c1)
        if c2 + 4 > len(pl):
            raise ValueError("Truncated Channel metadata length.")
        (meta_len,) = _st.unpack_from("<I", pl, c2)
        meta_start = c2 + 4
        meta_end = meta_start + meta_len
        if meta_end > len(pl):
            raise ValueError("Truncated Channel metadata payload.")
        metadata_bytes += c2 - 12 + meta_len + 32
        if metadata_bytes > max_metadata_bytes:
            raise ValueError("MCAP metadata exceeds maximum cumulative retained size.")
        mp = meta_start
        meta_view = memoryview(pl)[:meta_end]
        while mp < meta_end:
            _, m1 = _pstr_utf8(meta_view, mp)
            _, mp = _pstr_utf8(meta_view, m1)
        channels[cid] = {"topic": topic, "schema_id": sid, "encoding": cenc}

    if summary_start > 0:
        has_summary = True
        summary_len = footer_pos - summary_start
        if summary_len > _MAX_SUMMARY_BYTES:
            raise ValueError("MCAP v0 Summary section exceeds maximum allowed size.")
        fh.seek(summary_start)
        sbuf = _read_exact(summary_len)

        # H01: Verify non-zero summary_crc over [summary_start .. footer_pos + 25].
        if stored_summary_crc != 0:
            computed = _zlib.crc32(tail[:25], _zlib.crc32(sbuf)) & 0xFFFFFFFF
            if computed != stored_summary_crc:
                raise ValueError("MCAP v0 Summary CRC32 mismatch.")

        summary_group_end = summary_offset_start if summary_offset_start > 0 else footer_pos
        metadata_index_checks: list[tuple[int, int]] = []
        chunk_index_checks: list[tuple[int, int]] = []
        offset_aligned = summary_offset_start in (0, footer_pos)
        has_offsets = False
        summary_records = 0
        smv = memoryview(sbuf)
        pos = 0
        while pos < summary_len:
            abs_pos = summary_start + pos
            summary_records += 1
            if summary_records > _MAX_SUMMARY_RECORDS:
                raise ValueError("MCAP v0 Summary section exceeds maximum record limit.")
            if abs_pos == summary_offset_start:
                offset_aligned = True
            if pos + 9 > summary_len:
                raise ValueError("Truncated record header in MCAP v0 Summary section.")
            op = sbuf[pos]
            (rlen,) = _st.unpack_from("<Q", sbuf, pos + 1)
            pos += 9
            rend = pos + rlen
            if rend > summary_len:
                raise ValueError("Truncated record payload in MCAP v0 Summary section.")
            pl = smv[pos:rend]
            if op == 0x03:
                _parse_schema(pl)
            elif op == 0x04:
                _parse_channel(pl)
            elif op == 0x08:
                if len(pl) < 64:
                    raise ValueError("Truncated ChunkIndex record in MCAP v0 Summary (expected >=64 bytes).")
                s_ns, e_ns, chunk_off, chunk_len, idx_map_len = _st.unpack_from("<QQQQI", pl, 0)
                idx_map_end = 36 + idx_map_len
                if idx_map_end > len(pl) or (idx_map_len % 10) != 0:
                    raise ValueError("Malformed ChunkIndex message_index_offsets map.")
                comp_end = _skip_pbytes(pl, idx_map_end + 8)
                if comp_end + 16 > len(pl):
                    raise ValueError("Truncated ChunkIndex compressed/uncompressed sizes.")
                if chunk_len < 49:
                    raise ValueError("ChunkIndex references Chunk smaller than minimum 49 bytes.")
                if chunk_off < header_end or chunk_off + chunk_len > data_section_end:
                    raise ValueError("ChunkIndex points outside MCAP v0 data section.")
                if len(chunk_index_checks) >= max_index_checks:
                    raise ValueError("Too many ChunkIndex records to verify safely.")
                chunk_index_checks.append((chunk_off, chunk_len))
                chunk_index_count += 1
                observed_start_ns = s_ns if observed_start_ns is None else min(observed_start_ns, s_ns)
                observed_end_ns = e_ns if observed_end_ns is None else max(observed_end_ns, e_ns)
            elif op == 0x0B:
                if len(pl) < 46:
                    raise ValueError("Truncated Statistics record in MCAP v0 Summary (expected >=46 bytes).")
                mc, sc, cc, _ac, _mtc, chc, s_ns, e_ns, mb = _st.unpack_from("<QHIIIIQQI", pl, 0)
                map_end = 46 + mb
                if map_end > len(pl) or (mb % 10) != 0:
                    raise ValueError("Malformed Statistics channel_message_counts map.")
                has_statistics = True
                stats_message_count = mc
                stats_schema_count = sc
                stats_channel_count = cc
                stats_chunk_count = chc
                if mc > 0:
                    stats_start_ns = s_ns
                    stats_end_ns = e_ns
                else:
                    stats_start_ns = None
                    stats_end_ns = None
                stats_channel_counts.clear()
                has_stats_channel_counts = mb > 0
                mp = 46
                while mp < map_end:
                    cid, cnt = _st.unpack_from("<HQ", pl, mp)
                    stats_channel_counts[cid] = cnt
                    mp += 10
            elif op == 0x0D:
                if len(pl) < 20:
                    raise ValueError("Truncated MetadataIndex record in MCAP v0 Summary.")
                m_off, m_len = _st.unpack_from("<QQ", pl, 0)
                _pstr_utf8(pl, 16)
                if m_off < header_end or m_off + m_len > data_section_end or m_len < 9:
                    raise ValueError("MetadataIndex points outside MCAP v0 data section.")
                if len(metadata_index_checks) >= max_index_checks:
                    raise ValueError("Too many MetadataIndex records to verify safely.")
                metadata_index_checks.append((m_off, m_len))
            elif op == 0x0E:
                if len(pl) < 17:
                    raise ValueError("Truncated SummaryOffset record in MCAP v0 Summary.")
                if summary_offset_start > 0 and abs_pos < summary_offset_start:
                    raise ValueError("SummaryOffset record appears before summary_offset_start.")
                has_offsets = True
            elif op == 0x02:
                raise ValueError("Unexpected Footer record inside MCAP v0 Summary section.")
            pos = rend
        if not offset_aligned:
            raise ValueError("MCAP v0 Footer summary_offset_start does not align to a record boundary.")
        if has_offsets:
            _validate_summary_offsets(sbuf, summary_start, summary_group_end)
        if summary_records:
            del pl
        del smv, sbuf

        # Retain only requested index entries. Pop every matching reference
        # while walking top-level headers, never indexing the entire data section.
        chunk_index_checks.sort(reverse=True)
        metadata_index_checks.sort(reverse=True)
        data_rec_count = 0
        dpos = header_end
        while dpos < data_section_end:
            data_rec_count += 1
            if data_rec_count > _MAX_DATA_RECORDS:
                raise ValueError("MCAP v0 data section exceeds maximum top-level record limit.")
            if dpos + 9 > data_section_end:
                raise ValueError("Truncated record header in MCAP v0 data section.")
            fh.seek(dpos)
            dhdr = _read_exact(9)
            dop = dhdr[0]
            (drlen,) = _st.unpack_from("<Q", dhdr, 1)
            drend = dpos + 9 + drlen
            if drend > data_section_end:
                raise ValueError("Truncated record payload in MCAP v0 data section.")
            if dop == 0x06 and drlen < 40:
                raise ValueError("Truncated Chunk record in MCAP v0 data section (expected >=40 bytes).")
            if dop == 0x02:
                raise ValueError("Unexpected Footer record inside MCAP v0 data section.")
            if dop in (0x06, 0x0C):
                checks = chunk_index_checks if dop == 0x06 else metadata_index_checks
                while checks and checks[-1] == (dpos, 9 + drlen):
                    checks.pop()
            dpos = drend

        if chunk_index_checks:
            raise ValueError("ChunkIndex does not point to a real top-level Chunk (0x06) record.")
        if metadata_index_checks:
            raise ValueError("MetadataIndex does not point to a real top-level Metadata (0x0C) record.")
    else:
        data_end_pos = footer_pos - 13
        fh.seek(header_end)
        pos = header_end
        data_rec_count = 0
        metadata_read = 0
        while pos < data_end_pos:
            data_rec_count += 1
            if data_rec_count > _MAX_DATA_RECORDS:
                raise ValueError("MCAP v0 data section exceeds maximum top-level record limit.")
            if pos + 9 > data_end_pos:
                raise ValueError("Truncated record header in MCAP v0 data section.")
            rec_hdr = _read_exact(9)
            op = rec_hdr[0]
            (rlen,) = _st.unpack_from("<Q", rec_hdr, 1)
            payload_pos = pos + 9
            rend = payload_pos + rlen
            if rend > data_end_pos:
                raise ValueError("Truncated record payload in MCAP v0 data section.")
            if op in (0x03, 0x04):
                # Schema bodies are not retained, but reading them still costs I/O.
                if rlen > max_metadata_bytes:
                    raise ValueError("MCAP v0 Schema or Channel record exceeds limit.")
                metadata_read += rlen
                if metadata_read > _MAX_SUMMARY_BYTES:
                    raise ValueError("MCAP v0 data metadata exceeds maximum scan size.")
                if op == 0x03:
                    _parse_schema(_read_exact(rlen))
                else:
                    _parse_channel(_read_exact(rlen))
            elif op == 0x05:
                if rlen < 22:
                    raise ValueError("Truncated Message record in MCAP v0 data section.")
                msg_hdr = _read_exact(14)
                (cid,) = _st.unpack_from("<H", msg_hdr, 0)
                (ts,) = _st.unpack_from("<Q", msg_hdr, 6)
                observed_data_message_count += 1
                data_channel_counts[cid] = data_channel_counts.get(cid, 0) + 1
                observed_start_ns = ts if observed_start_ns is None else min(observed_start_ns, ts)
                observed_end_ns = ts if observed_end_ns is None else max(observed_end_ns, ts)
                fh.seek(rend)
            elif op == 0x06:
                if rlen < 40:
                    raise ValueError("Truncated Chunk record in MCAP v0 data section (expected >=40 bytes).")
                observed_data_chunk_count += 1
                fh.seek(rend)
            elif op == 0x02:
                raise ValueError("Unexpected Footer record inside MCAP v0 data section.")
            else:
                fh.seek(rend)
            pos = rend

    if has_statistics:
        chunk_count: int | None = int(stats_chunk_count or 0)
        chunk_count_source = "statistics"
        message_count: int | None = stats_message_count
        message_count_source = "statistics"
    elif has_summary:
        if chunk_index_count > 0:
            chunk_count = chunk_index_count
            chunk_count_source = "chunk_index"
        else:
            chunk_count = None
            chunk_count_source = "unavailable"
        message_count = None
        message_count_source = "unavailable"
    else:
        chunk_count = observed_data_chunk_count
        chunk_count_source = "data_scan"
        if observed_data_chunk_count == 0:
            message_count = observed_data_message_count
            message_count_source = "uncompressed_scan"
        else:
            message_count = None
            message_count_source = "unavailable"

    completeness = "complete" if message_count is not None else "partial"
    if has_statistics:
        if (stats_message_count or 0) > 0:
            start_ns, end_ns = stats_start_ns, stats_end_ns
        else:
            start_ns, end_ns = None, None
    else:
        start_ns, end_ns = observed_start_ns, observed_end_ns

    duration_s = (
        round((end_ns - start_ns) / 1e9, 6)
        if (start_ns is not None and end_ns is not None and end_ns >= start_ns)
        else None
    )

    out_channels: list[dict[str, Any]] = []
    # Lower-bound pre-check (never overestimates!) + exact compact JSON check below.
    lower_json_bytes = len(profile.encode("utf-8")) + len(library.encode("utf-8"))
    for _k, v in sorted(schemas.items()):
        lower_json_bytes += len(v["name"].encode("utf-8")) + len(v["encoding"].encode("utf-8"))
    for cid, ch in sorted(channels.items()):
        if has_stats_channel_counts:
            mcnt: int | None = stats_channel_counts.get(cid, 0)
        elif has_statistics and stats_message_count == 0:
            mcnt = 0
        elif message_count_source == "uncompressed_scan":
            mcnt = data_channel_counts.get(cid, 0)
        else:
            mcnt = None
        sname = schemas.get(ch["schema_id"], {}).get("name", "")
        lower_json_bytes += len(ch["topic"].encode("utf-8")) + len(sname.encode("utf-8")) + len(ch["encoding"].encode("utf-8"))
        if lower_json_bytes > summary_json_core_cap:
            raise ValueError("MCAP summary JSON exceeds maximum allowed output size.")
        out_channels.append(
            {
                "id": cid,
                "topic": ch["topic"],
                "schema_id": ch["schema_id"],
                "schema": sname,
                "encoding": ch["encoding"],
                "message_count": mcnt,
            }
        )

    result = {
        "engine": "python-fallback",
        "profile": profile,
        "library": library,
        "file_bytes": file_size,
        "has_footer": True,
        "has_summary": has_summary,
        "has_statistics": has_statistics,
        "decompressed": False,
        "completeness": completeness,
        "message_count_source": message_count_source,
        "chunk_count_source": chunk_count_source,
        "schema_count": len(schemas),
        "statistics_schema_count": stats_schema_count,
        "channel_count": len(channels),
        "statistics_channel_count": stats_channel_count,
        "chunk_count": chunk_count,
        "chunk_index_count": chunk_index_count,
        "statistics_chunk_count": stats_chunk_count,
        "message_count": message_count,
        "start_time_ns": start_ns,
        "end_time_ns": end_ns,
        "duration_s": duration_s,
        "schemas": [{"id": k, **v} for k, v in sorted(schemas.items())],
        "channels": out_channels,
    }
    encoded_len = len(json.dumps(result, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    if (encoded_len - len(result["engine"].encode("utf-8"))) > summary_json_core_cap:
        raise ValueError("MCAP summary JSON exceeds maximum allowed output size.")
    return result


def _python_mcap_summary_file(path: Path) -> dict[str, Any]:
    import stat as _stat

    st = os.lstat(path)
    if _stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Refusing to read symlink MCAP file: {path}")
    if not _stat.S_ISREG(st.st_mode):
        raise ValueError(f"MCAP path is not a regular file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        fh = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with fh:
        opened = os.fstat(fh.fileno())
        if not _stat.S_ISREG(opened.st_mode) or not os.path.samestat(st, opened):
            raise ValueError("MCAP input changed while opening the file.")
        return _python_mcap_summary_stream(fh, opened.st_size)


def _python_mcap_summary_json(data: bytes) -> dict[str, Any]:
    """Pure-Python zero-decompression MCAP v0 summary from bytes."""
    import io as _io

    return _python_mcap_summary_stream(_io.BytesIO(data), len(data))


def _cmd_summary(args: argparse.Namespace) -> int:

    # Only fall back to pure Python when the native library is unavailable (returns None).
    # NativeInvalidInputError / NativeInternalError MUST propagate so rejected inputs never exit 0.
    summary = _native_summary_file(args.input)
    if summary is None:
        summary = _python_mcap_summary_file(args.input)
    if getattr(args, "format", "json") == "text":
        chunk_str = "unknown" if summary["chunk_count"] is None else str(summary["chunk_count"])
        msg_str = "unknown" if summary["message_count"] is None else str(summary["message_count"])
        dur_str = "unknown" if summary["duration_s"] is None else f"{summary['duration_s']:.3f}s"
        print(
            f"MCAP Summary ({summary['engine']}): {args.input.name} "
            f"({summary['file_bytes'] / 1e6:.2f} MB, profile={summary['profile'] or '-'}, "
            f"completeness={summary['completeness']})"
        )
        print(
            f"  chunks={chunk_str} ({summary['chunk_count_source']}) messages={msg_str} ({summary['message_count_source']}) "
            f"schemas={summary['schema_count']} channels={summary['channel_count']} "
            f"duration={dur_str}"
        )
        for ch in summary["channels"]:
            ccnt = "unknown" if ch["message_count"] is None else f"x{ch['message_count']}"
            print(f"  - {ch['topic']} ({ch['schema'] or ch['encoding']}) {ccnt}")
    else:
        rendered = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        core_bytes = len(rendered.encode("utf-8")) - len(summary["engine"].encode("utf-8"))
        if core_bytes > (16 * 1024 * 1024 - 64):
            raise ValueError("MCAP summary JSON exceeds maximum allowed output size (16 MiB).")
        sys.stdout.write(rendered)
    return 0


