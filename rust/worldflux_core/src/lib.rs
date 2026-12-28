//! Zero-dependency native core for WorldFlux CLI & future WASM frontend.
//!
//! ABI version 3:
//! - Release profile uses `panic = "unwind"` so `catch_unwind` is effective at C ABI boundaries.
//! - Uniform FFI return codes:
//!   - `0` = OK
//!   - `1` = INVALID_ARG (null pointer, mismatched buffer length, bad dimensions, bad UTF-8 path)
//!   - `2` = INVALID_INPUT (malformed MCAP, CRC mismatch, budget exceeded, symlink/non-regular file, IO error)
//!   - `3` = INTERNAL_PANIC (caught Rust panic across FFI boundary)

pub mod abi_v3;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::OpenOptions;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::slice;

pub const WF_ABI_VERSION: u32 = 3;
pub const WF_FEAT_CDR_NF_FLAGS: u64 = 1 << 0;

const MCAP_MAGIC: &[u8; 8] = b"\x89MCAP0\r\n";
const MAX_HEADER_BYTES: u64 = 16 * 1024 * 1024;
const MAX_SUMMARY_BYTES: u64 = 128 * 1024 * 1024;
const MAX_METADATA_BYTES: usize = 16 * 1024 * 1024;
const MAX_SUMMARY_JSON_BYTES: usize = 16 * 1024 * 1024;
const SUMMARY_JSON_CORE_CAP: usize = MAX_SUMMARY_JSON_BYTES - 64;
const MAX_INDEX_CHECKS: usize = 65_536;
const MAX_DATA_RECORDS: usize = 1_000_000;
const RUST_ENGINE_NAME: &str = "worldflux-core-rust";
const MIN_MCAP_BYTES: u64 = 75; // 8 magic + 17 min header + 13 data end + 29 footer + 8 magic

pub const WF_OK: i32 = 0;
pub const WF_ERR_INVALID_ARG: i32 = 1;
pub const WF_ERR_INVALID_INPUT: i32 = 2;
pub const WF_ERR_INTERNAL_PANIC: i32 = 3;

/// Standard IEEE 802.3 CRC-32 (matching MCAP v0 spec and Python `zlib.crc32`).
fn crc32_ieee(slices: &[&[u8]]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for data in slices {
        for &b in *data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
    }
    !crc
}

#[inline]
pub fn count_nonfinite_weights(dtype: i32, data: &[u8]) -> usize {
    match dtype {
        1 | 14 => {
            let mut bad = 0usize;
            for c in data.chunks_exact(4) {
                let bits = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if (bits & 0x7F80_0000) == 0x7F80_0000 {
                    bad += 1;
                }
            }
            bad
        }
        11 | 15 => {
            let mut bad = 0usize;
            for c in data.chunks_exact(8) {
                let bits = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                if (bits & 0x7FF0_0000_0000_0000) == 0x7FF0_0000_0000_0000 {
                    bad += 1;
                }
            }
            bad
        }
        10 => {
            let mut bad = 0usize;
            for c in data.chunks_exact(2) {
                if (c[1] & 0x7C) == 0x7C {
                    bad += 1;
                }
            }
            bad
        }
        16 => {
            let mut bad = 0usize;
            for c in data.chunks_exact(2) {
                let bits = u16::from_le_bytes([c[0], c[1]]);
                if (bits & 0x7F80) == 0x7F80 {
                    bad += 1;
                }
            }
            bad
        }
        17 => data.iter().filter(|&&b| (b & 0x7F) == 0x7F).count(),
        18 | 20 => data.iter().filter(|&&b| b == 0x80).count(),
        19 => data.iter().filter(|&&b| (b & 0x7C) == 0x7C).count(),
        24 => data.iter().filter(|&&b| b == 0xFF).count(),
        _ => 0,
    }
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> Option<u16> {
    let s = buf.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> Option<u32> {
    let s = buf.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> Option<u64> {
    let s = buf.get(off..off.checked_add(8)?)?;
    Some(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

/// Strictly validates UTF-8 for mandatory MCAP string fields (no lossy replacement).
fn read_prefixed_utf8(buf: &[u8], off: usize) -> Result<(String, usize), &'static str> {
    let len = read_u32_le(buf, off).ok_or("Truncated string length")? as usize;
    let start = off.checked_add(4).ok_or("String offset overflow")?;
    let end = start.checked_add(len).ok_or("String length overflow")?;
    let raw = buf.get(start..end).ok_or("Truncated string payload")?;
    let s = std::str::from_utf8(raw).map_err(|_| "Invalid UTF-8 in MCAP string field")?;
    Ok((s.to_owned(), end))
}

fn skip_prefixed_bytes(buf: &[u8], off: usize) -> Option<usize> {
    let len = read_u32_le(buf, off)? as usize;
    let start = off.checked_add(4)?;
    let end = start.checked_add(len)?;
    if end > buf.len() {
        return None;
    }
    Some(end)
}

fn json_escape_into(out: &mut String, s: &str, max_bytes: usize) -> Result<(), &'static str> {
    if out.len().saturating_add(2) > max_bytes {
        return Err("MCAP summary JSON exceeds maximum allowed output size");
    }
    out.push('"');
    for ch in s.chars() {
        let extra = match ch {
            '"' | '\\' | '\x08' | '\x0c' | '\n' | '\r' | '\t' => 2,
            c if (c as u32) < 0x20 => 6,
            c => c.len_utf8(),
        };
        if out.len().saturating_add(extra + 1) > max_bytes {
            return Err("MCAP summary JSON exceeds maximum allowed output size");
        }
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    Ok(())
}

fn checked_push_str(out: &mut String, s: &str, max_bytes: usize) -> Result<(), &'static str> {
    if out.len().saturating_add(s.len()) > max_bytes {
        return Err("MCAP summary JSON exceeds maximum allowed output size");
    }
    out.push_str(s);
    Ok(())
}

fn read_exact_or_err<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<(), &'static str> {
    r.read_exact(buf).map_err(|_| "Truncated MCAP input while reading")
}

fn seek_abs<R: Seek>(r: &mut R, pos: u64) -> Result<(), &'static str> {
    r.seek(SeekFrom::Start(pos))
        .map_err(|_| "Seek failed on MCAP input")?;
    Ok(())
}

fn verify_data_end<R: Read + Seek>(r: &mut R, data_end_pos: u64, header_end: u64) -> Result<(), &'static str> {
    if data_end_pos < header_end.saturating_add(13) {
        return Err("Missing mandatory MCAP v0 Data End record (opcode 0x0F)");
    }
    seek_abs(r, data_end_pos - 13)?;
    let mut de = [0u8; 13];
    read_exact_or_err(r, &mut de)?;
    if de[0] != 0x0F {
        return Err("Missing mandatory MCAP v0 Data End record (opcode 0x0F) before Summary/Footer");
    }
    let delen = read_u64_le(&de, 1).ok_or("Truncated Data End length")?;
    if delen != 4 {
        return Err("Invalid MCAP v0 Data End record length (expected 4)");
    }
    Ok(())
}

#[derive(Default)]
struct McapSchema {
    name: String,
    encoding: String,
}

#[derive(Default)]
struct McapChannel {
    topic: String,
    schema_id: u16,
    encoding: String,
}

/// Strictly validated, seek-first, output-bounded MCAP v0 summary without decompressing chunks.
pub fn mcap_summary_reader<R: Read + Seek>(r: &mut R, file_size: u64) -> Result<String, &'static str> {
    if file_size < MIN_MCAP_BYTES {
        return Err("MCAP file too short (<75 bytes for magic + header + data end + footer + magic)");
    }

    // 1. Leading magic (8 bytes) + Header record prefix (1B opcode + 8B length)
    seek_abs(r, 0)?;
    let mut head_prefix = [0u8; 17];
    read_exact_or_err(r, &mut head_prefix)?;
    if &head_prefix[..8] != MCAP_MAGIC {
        return Err("Invalid MCAP v0 leading magic");
    }
    if head_prefix[8] != 0x01 {
        return Err("Missing MCAP v0 Header record (opcode 0x01) after magic");
    }
    let hlen = u64::from_le_bytes([
        head_prefix[9], head_prefix[10], head_prefix[11], head_prefix[12],
        head_prefix[13], head_prefix[14], head_prefix[15], head_prefix[16],
    ]);
    if hlen > MAX_HEADER_BYTES {
        return Err("MCAP v0 Header record exceeds maximum allowed size");
    }
    let footer_pos = file_size - 37; // 29B footer record + 8B trailing magic
    let header_end = 17u64
        .checked_add(hlen)
        .ok_or("MCAP v0 Header length overflow")?;
    if header_end.saturating_add(13) > footer_pos {
        return Err("MCAP v0 Header record extends past Data End / Footer");
    }
    let mut header_payload = vec![0u8; hlen as usize];
    read_exact_or_err(r, &mut header_payload)?;
    let (profile, n1) = read_prefixed_utf8(&header_payload, 0)?;
    let (library, _n2) = read_prefixed_utf8(&header_payload, n1)?;
    // MCAP v0 spec allows forward-compatible trailing bytes at the end of known record types.

    // 2. Footer record (29B) + trailing magic (8B)
    seek_abs(r, footer_pos)?;
    let mut tail = [0u8; 37];
    read_exact_or_err(r, &mut tail)?;
    if &tail[29..37] != MCAP_MAGIC {
        return Err("Invalid MCAP v0 trailing magic");
    }
    if tail[0] != 0x02 {
        return Err("Missing MCAP v0 Footer record (opcode 0x02) before trailer");
    }
    let flen = read_u64_le(&tail, 1).ok_or("Truncated Footer length")?;
    if flen != 20 {
        return Err("Invalid MCAP v0 Footer record length (expected 20)");
    }
    let summary_start = read_u64_le(&tail, 9).ok_or("Truncated Footer summary_start")?;
    let summary_offset_start = read_u64_le(&tail, 17).ok_or("Truncated Footer summary_offset_start")?;
    let stored_summary_crc = read_u32_le(&tail, 25).ok_or("Truncated Footer summary_crc")?;

    if summary_start != 0 && (summary_start < header_end.saturating_add(13) || summary_start > footer_pos) {
        return Err("MCAP v0 Footer summary_start out of bounds");
    }
    if summary_offset_start != 0 {
        if summary_start == 0 {
            return Err("MCAP v0 Footer has summary_offset_start without summary_start");
        }
        if summary_offset_start < summary_start || summary_offset_start > footer_pos {
            return Err("MCAP v0 Footer summary_offset_start out of bounds");
        }
    }
    if summary_start == 0 && stored_summary_crc != 0 {
        return Err("MCAP v0 Footer has non-zero summary_crc without Summary section");
    }

    // B01: Verify mandatory Data End record (0x0F, 13 bytes) right before Summary/Footer.
    let data_end_limit = if summary_start > 0 { summary_start } else { footer_pos };
    verify_data_end(r, data_end_limit, header_end)?;
    let data_section_end = data_end_limit - 13;

    let mut schemas: BTreeMap<u16, McapSchema> = BTreeMap::new();
    let mut channels: BTreeMap<u16, McapChannel> = BTreeMap::new();
    let mut metadata_bytes: usize = 0;

    // Independent counters (never mix Statistics and ChunkIndex counts)
    let mut has_summary = false;
    let mut has_statistics = false;
    let mut stats_message_count: Option<u64> = None;
    let mut stats_schema_count: Option<u16> = None;
    let mut stats_channel_count: Option<u32> = None;
    let mut stats_chunk_count: Option<u32> = None;
    let mut stats_start_ns: Option<u64> = None;
    let mut stats_end_ns: Option<u64> = None;
    let mut has_stats_channel_counts = false;
    let mut stats_channel_counts: BTreeMap<u16, u64> = BTreeMap::new();

    let mut chunk_index_count: u64 = 0;
    let mut observed_data_chunk_count: u64 = 0;
    let mut observed_data_message_count: u64 = 0;
    let mut data_channel_counts: BTreeMap<u16, u64> = BTreeMap::new();
    let mut observed_start_ns: Option<u64> = None;
    let mut observed_end_ns: Option<u64> = None;

    let parse_schema_payload = |payload: &[u8], schemas: &mut BTreeMap<u16, McapSchema>, meta_b: &mut usize| -> Result<(), &'static str> {
        let id = read_u16_le(payload, 0).ok_or("Truncated Schema id")?;
        let (name, n1) = read_prefixed_utf8(payload, 2)?;
        let (enc, n2) = read_prefixed_utf8(payload, n1)?;
        let _end = skip_prefixed_bytes(payload, n2).ok_or("Truncated Schema data bytes")?;
        let added = name.len().saturating_add(enc.len()).saturating_add(32);
        *meta_b = meta_b.checked_add(added).ok_or("Metadata size overflow")?;
        if *meta_b > MAX_METADATA_BYTES {
            return Err("MCAP metadata exceeds maximum cumulative retained size");
        }
        schemas.insert(id, McapSchema { name, encoding: enc });
        Ok(())
    };

    let parse_channel_payload = |payload: &[u8], channels: &mut BTreeMap<u16, McapChannel>, meta_b: &mut usize| -> Result<(), &'static str> {
        let id = read_u16_le(payload, 0).ok_or("Truncated Channel id")?;
        let sid = read_u16_le(payload, 2).ok_or("Truncated Channel schema_id")?;
        let (topic, n1) = read_prefixed_utf8(payload, 4)?;
        let (enc, n2) = read_prefixed_utf8(payload, n1)?;
        let meta_len = read_u32_le(payload, n2).ok_or("Truncated Channel metadata length")? as usize;
        let meta_start = n2.checked_add(4).ok_or("Channel metadata offset overflow")?;
        let meta_end = meta_start.checked_add(meta_len).ok_or("Channel metadata length overflow")?;
        if meta_end > payload.len() {
            return Err("Truncated Channel metadata payload");
        }
        let mut added = topic.len().saturating_add(enc.len()).saturating_add(32);
        let mut mp = meta_start;
        while mp < meta_end {
            let (mk, m1) = read_prefixed_utf8(&payload[..meta_end], mp)?;
            let (mv, m2) = read_prefixed_utf8(&payload[..meta_end], m1)?;
            added = added.saturating_add(mk.len()).saturating_add(mv.len()).saturating_add(8);
            mp = m2;
        }
        *meta_b = meta_b.checked_add(added).ok_or("Metadata size overflow")?;
        if *meta_b > MAX_METADATA_BYTES {
            return Err("MCAP metadata exceeds maximum cumulative retained size");
        }
        channels.insert(id, McapChannel { topic, schema_id: sid, encoding: enc });
        Ok(())
    };

    if summary_start > 0 {
        has_summary = true;
        let summary_len = footer_pos - summary_start;
        if summary_len > MAX_SUMMARY_BYTES {
            return Err("MCAP v0 Summary section exceeds maximum allowed size");
        }
        seek_abs(r, summary_start)?;
        let mut summary_buf = vec![0u8; summary_len as usize];
        read_exact_or_err(r, &mut summary_buf)?;

        // H01: Verify non-zero summary_crc over [summary_start .. footer_pos + 25].
        if stored_summary_crc != 0 {
            let computed = crc32_ieee(&[&summary_buf, &tail[..25]]);
            if computed != stored_summary_crc {
                return Err("MCAP v0 Summary CRC32 mismatch");
            }
        }

        let summary_group_end = if summary_offset_start > 0 {
            summary_offset_start
        } else {
            footer_pos
        };
        let mut metadata_index_checks: Vec<(u64, u64)> = Vec::new();
        let mut chunk_index_checks: Vec<(u64, u64)> = Vec::new();
        let mut record_boundaries: BTreeSet<u64> = BTreeSet::new();
        let mut record_ops: Vec<(u64, u8)> = Vec::new();
        let mut summary_offset_checks: Vec<(u8, u64, u64)> = Vec::new();

        let mut p = 0usize;
        while p < summary_buf.len() {
            let abs_pos = summary_start + p as u64;
            record_boundaries.insert(abs_pos);
            if p + 9 > summary_buf.len() {
                return Err("Truncated record header in MCAP v0 Summary section");
            }
            let op = summary_buf[p];
            record_ops.push((abs_pos, op));
            let rlen_u64 = read_u64_le(&summary_buf, p + 1).ok_or("Truncated record length")?;
            p += 9;
            let rlen = usize::try_from(rlen_u64).map_err(|_| "Summary record length overflow")?;
            let rend = p.checked_add(rlen).ok_or("Summary record end overflow")?;
            if rend > summary_buf.len() {
                return Err("Truncated record payload in MCAP v0 Summary section");
            }
            let payload = &summary_buf[p..rend];
            match op {
                0x03 => parse_schema_payload(payload, &mut schemas, &mut metadata_bytes)?,
                0x04 => parse_channel_payload(payload, &mut channels, &mut metadata_bytes)?,
                0x08 => {
                    // ChunkIndex (MCAP v0 spec): min 64 bytes
                    if payload.len() < 64 {
                        return Err("Truncated ChunkIndex record in MCAP v0 Summary (expected >=64 bytes)");
                    }
                    let s_ns = read_u64_le(payload, 0).ok_or("Truncated ChunkIndex start")?;
                    let e_ns = read_u64_le(payload, 8).ok_or("Truncated ChunkIndex end")?;
                    let chunk_off = read_u64_le(payload, 16).ok_or("Truncated ChunkIndex offset")?;
                    let chunk_len = read_u64_le(payload, 24).ok_or("Truncated ChunkIndex length")?;
                    let idx_map_len = read_u32_le(payload, 32).ok_or("Truncated ChunkIndex map len")? as usize;
                    let idx_map_end = 36usize.checked_add(idx_map_len).ok_or("ChunkIndex map overflow")?;
                    if idx_map_end > payload.len() || (idx_map_len % 10) != 0 {
                        return Err("Malformed ChunkIndex message_index_offsets map");
                    }
                    let comp_off = idx_map_end.checked_add(8).ok_or("ChunkIndex compression offset overflow")?;
                    let _comp_end = skip_prefixed_bytes(payload, comp_off)
                        .ok_or("Truncated ChunkIndex compression string")?;
                    if _comp_end.checked_add(16).map_or(true, |e| e > payload.len()) {
                        return Err("Truncated ChunkIndex compressed/uncompressed sizes");
                    }
                    if chunk_len < 49 {
                        return Err("ChunkIndex references Chunk smaller than minimum 49 bytes");
                    }
                    let chunk_end = chunk_off.checked_add(chunk_len).ok_or("ChunkIndex offset overflow")?;
                    if chunk_off < header_end || chunk_end > data_section_end {
                        return Err("ChunkIndex points outside MCAP v0 data section");
                    }
                    if chunk_index_checks.len() >= MAX_INDEX_CHECKS {
                        return Err("Too many ChunkIndex records to verify safely");
                    }
                    chunk_index_checks.push((chunk_off, chunk_len));
                    chunk_index_count = chunk_index_count.saturating_add(1);
                    observed_start_ns = Some(observed_start_ns.map_or(s_ns, |cur| cur.min(s_ns)));
                    observed_end_ns = Some(observed_end_ns.map_or(e_ns, |cur| cur.max(e_ns)));
                }
                0x0B => {
                    // Statistics (MCAP v0 spec): min 46 bytes (includes map byte_len u32)
                    if payload.len() < 46 {
                        return Err("Truncated Statistics record in MCAP v0 Summary (expected >=46 bytes)");
                    }
                    let mc = read_u64_le(payload, 0).ok_or("Truncated Statistics message_count")?;
                    let sc = read_u16_le(payload, 8).ok_or("Truncated Statistics schema_count")?;
                    let cc = read_u32_le(payload, 10).ok_or("Truncated Statistics channel_count")?;
                    let chc = read_u32_le(payload, 22).ok_or("Truncated Statistics chunk_count")?;
                    let s_ns = read_u64_le(payload, 26).ok_or("Truncated Statistics start_time")?;
                    let e_ns = read_u64_le(payload, 34).ok_or("Truncated Statistics end_time")?;
                    let map_bytes = read_u32_le(payload, 42).ok_or("Truncated channel_message_counts")? as usize;
                    let map_end = 46usize
                        .checked_add(map_bytes)
                        .ok_or("Statistics channel_message_counts overflow")?;
                    if map_end > payload.len() || (map_bytes % 10) != 0 {
                        return Err("Malformed Statistics channel_message_counts map");
                    }
                    has_statistics = true;
                    stats_message_count = Some(mc);
                    stats_schema_count = Some(sc);
                    stats_channel_count = Some(cc);
                    stats_chunk_count = Some(chc);
                    if mc > 0 {
                        stats_start_ns = Some(s_ns);
                        stats_end_ns = Some(e_ns);
                    } else {
                        stats_start_ns = None;
                        stats_end_ns = None;
                    }
                    stats_channel_counts.clear();
                    has_stats_channel_counts = map_bytes > 0;
                    let mut mp = 46usize;
                    while mp < map_end {
                        let cid = read_u16_le(payload, mp).ok_or("Truncated map cid")?;
                        let cnt = read_u64_le(payload, mp + 2).ok_or("Truncated map count")?;
                        stats_channel_counts.insert(cid, cnt);
                        mp += 10;
                    }
                }
                0x0D => {
                    // MetadataIndex: offset(8) + length(8) + name(pstr)
                    if payload.len() < 20 {
                        return Err("Truncated MetadataIndex record in MCAP v0 Summary");
                    }
                    let m_off = read_u64_le(payload, 0).ok_or("Truncated MetadataIndex offset")?;
                    let m_len = read_u64_le(payload, 8).ok_or("Truncated MetadataIndex length")?;
                    let (_m_name, _) = read_prefixed_utf8(payload, 16)?;
                    let m_end = m_off.checked_add(m_len).ok_or("MetadataIndex end overflow")?;
                    if m_off < header_end || m_end > data_section_end || m_len < 9 {
                        return Err("MetadataIndex points outside MCAP v0 data section");
                    }
                    if metadata_index_checks.len() >= MAX_INDEX_CHECKS {
                        return Err("Too many MetadataIndex records to verify safely");
                    }
                    metadata_index_checks.push((m_off, m_len));
                }
                0x0E => {
                    // SummaryOffset: group_opcode(1) + group_start(8) + group_length(8)
                    if payload.len() < 17 {
                        return Err("Truncated SummaryOffset record in MCAP v0 Summary");
                    }
                    if summary_offset_start > 0 && abs_pos < summary_offset_start {
                        return Err("SummaryOffset record appears before summary_offset_start");
                    }
                    let g_op = payload[0];
                    let g_start = read_u64_le(payload, 1).ok_or("Truncated SummaryOffset start")?;
                    let g_len = read_u64_le(payload, 9).ok_or("Truncated SummaryOffset length")?;
                    let g_end = g_start.checked_add(g_len).ok_or("SummaryOffset end overflow")?;
                    if g_start < summary_start || g_end > summary_group_end {
                        return Err("SummaryOffset points outside MCAP v0 Summary section");
                    }
                    summary_offset_checks.push((g_op, g_start, g_len));
                }
                0x02 => {
                    return Err("Unexpected Footer record inside MCAP v0 Summary section");
                }
                _ => {}
            }
            p = rend;
        }
        record_boundaries.insert(footer_pos);

        // N01: Precompute contiguous same-opcode run ends in O(N) reverse pass so SummaryOffset checks are O(log N).
        let m = record_ops.len();
        let mut group_end: Vec<usize> = vec![m; m];
        if m > 1 {
            for i in (0..m - 1).rev() {
                group_end[i] = if record_ops[i].1 == record_ops[i + 1].1 {
                    group_end[i + 1]
                } else {
                    i + 1
                };
            }
        }
        if summary_offset_start > 0 && !record_boundaries.contains(&summary_offset_start) {
            return Err("MCAP v0 Footer summary_offset_start does not align to a record boundary");
        }
        for (g_op, g_start, g_len) in summary_offset_checks {
            let g_end = g_start.checked_add(g_len).ok_or("SummaryOffset end overflow")?;
            if !record_boundaries.contains(&g_start) || !record_boundaries.contains(&g_end) {
                return Err("SummaryOffset does not align to Summary record boundaries");
            }
            if g_len > 0 {
                let start_idx = record_ops.partition_point(|&(pos, _)| pos < g_start);
                let end_idx = record_ops.partition_point(|&(pos, _)| pos < g_end);
                if start_idx >= m || record_ops[start_idx].1 != g_op || end_idx > group_end[start_idx] {
                    return Err("SummaryOffset group spans mismatched record opcodes");
                }
            }
        }

        // B01: Seek-walk top-level Data section record headers (9B each, zero payload reads)
        // so Chunk/Metadata references MUST match real top-level records and no <40B Chunk hides inside Data.
        let mut data_records: BTreeMap<u64, (u8, u64)> = BTreeMap::new();
        let mut data_rec_count: usize = 0;
        let mut dpos = header_end;
        let mut dhdr = [0u8; 9];
        while dpos < data_section_end {
            data_rec_count += 1;
            if data_rec_count > MAX_DATA_RECORDS {
                return Err("MCAP v0 data section exceeds maximum top-level record limit");
            }
            if dpos + 9 > data_section_end {
                return Err("Truncated record header in MCAP v0 data section");
            }
            seek_abs(r, dpos)?;
            read_exact_or_err(r, &mut dhdr)?;
            let dop = dhdr[0];
            let drlen = u64::from_le_bytes([
                dhdr[1], dhdr[2], dhdr[3], dhdr[4],
                dhdr[5], dhdr[6], dhdr[7], dhdr[8],
            ]);
            let drend = dpos.checked_add(9).and_then(|v| v.checked_add(drlen)).ok_or("Data record length overflow")?;
            if drend > data_section_end {
                return Err("Truncated record payload in MCAP v0 data section");
            }
            if dop == 0x06 && drlen < 40 {
                return Err("Truncated Chunk record in MCAP v0 data section (expected >=40 bytes)");
            }
            if dop == 0x02 {
                return Err("Unexpected Footer record inside MCAP v0 data section");
            }
            if dop == 0x06 || dop == 0x0C {
                data_records.insert(dpos, (dop, 9 + drlen));
            }
            dpos = drend;
        }

        // B01: Verify EVERY ChunkIndex points to a real top-level Chunk (0x06) record.
        for (chunk_off, chunk_len) in chunk_index_checks {
            match data_records.get(&chunk_off) {
                Some(&(0x06, total_len)) if total_len == chunk_len && chunk_len >= 49 => {}
                _ => return Err("ChunkIndex does not point to a real top-level Chunk (0x06) record"),
            }
        }

        // B01: Verify EVERY MetadataIndex points to a real top-level Metadata (0x0C) record.
        for (m_off, m_len) in metadata_index_checks {
            match data_records.get(&m_off) {
                Some(&(0x0C, total_len)) if total_len == m_len => {}
                _ => return Err("MetadataIndex does not point to a real top-level Metadata (0x0C) record"),
            }
        }
    } else {
        // No summary section: stream top-level records up to data_section_end.
        let data_end_pos = data_section_end;
        seek_abs(r, header_end)?;
        let mut pos = header_end;
        let mut rec_hdr = [0u8; 9];
        while pos < data_end_pos {
            if pos + 9 > data_end_pos {
                return Err("Truncated record header in MCAP v0 data section");
            }
            read_exact_or_err(r, &mut rec_hdr)?;
            let op = rec_hdr[0];
            let rlen = u64::from_le_bytes([
                rec_hdr[1], rec_hdr[2], rec_hdr[3], rec_hdr[4],
                rec_hdr[5], rec_hdr[6], rec_hdr[7], rec_hdr[8],
            ]);
            let payload_pos = pos + 9;
            let rend = payload_pos.checked_add(rlen).ok_or("MCAP v0 record length overflow")?;
            if rend > data_end_pos {
                return Err("Truncated record payload in MCAP v0 data section");
            }
            match op {
                0x03 => {
                    if rlen > MAX_METADATA_BYTES as u64 {
                        return Err("MCAP v0 Schema record exceeds limit");
                    }
                    let mut payload = vec![0u8; rlen as usize];
                    read_exact_or_err(r, &mut payload)?;
                    parse_schema_payload(&payload, &mut schemas, &mut metadata_bytes)?;
                }
                0x04 => {
                    if rlen > MAX_METADATA_BYTES as u64 {
                        return Err("MCAP v0 Channel record exceeds limit");
                    }
                    let mut payload = vec![0u8; rlen as usize];
                    read_exact_or_err(r, &mut payload)?;
                    parse_channel_payload(&payload, &mut channels, &mut metadata_bytes)?;
                }
                0x05 => {
                    if rlen < 22 {
                        return Err("Truncated Message record in MCAP v0 data section");
                    }
                    let mut msg_hdr = [0u8; 14];
                    read_exact_or_err(r, &mut msg_hdr)?;
                    let cid = u16::from_le_bytes([msg_hdr[0], msg_hdr[1]]);
                    let ts = u64::from_le_bytes([
                        msg_hdr[6], msg_hdr[7], msg_hdr[8], msg_hdr[9],
                        msg_hdr[10], msg_hdr[11], msg_hdr[12], msg_hdr[13],
                    ]);
                    observed_data_message_count = observed_data_message_count.saturating_add(1);
                    *data_channel_counts.entry(cid).or_insert(0) += 1;
                    observed_start_ns = Some(observed_start_ns.map_or(ts, |cur| cur.min(ts)));
                    observed_end_ns = Some(observed_end_ns.map_or(ts, |cur| cur.max(ts)));
                    seek_abs(r, rend)?;
                }
                0x06 => {
                    // Chunk (MCAP v0 spec): start(8)+end(8)+uncomp_size(8)+uncomp_crc(4)+comp_len(4)+rec_len(8) >= 40
                    if rlen < 40 {
                        return Err("Truncated Chunk record in MCAP v0 data section (expected >=40 bytes)");
                    }
                    observed_data_chunk_count = observed_data_chunk_count.saturating_add(1);
                    seek_abs(r, rend)?;
                }
                0x02 => {
                    return Err("Unexpected Footer record inside MCAP v0 data section");
                }
                _ => {
                    seek_abs(r, rend)?;
                }
            }
            pos = rend;
        }
    }

    // Order-independent resolution (never guess 0 for unknown counts — H03)
    let (chunk_count, chunk_count_source): (Option<u64>, &'static str) = if has_statistics {
        (Some(stats_chunk_count.unwrap_or(0) as u64), "statistics")
    } else if has_summary {
        if chunk_index_count > 0 {
            (Some(chunk_index_count), "chunk_index")
        } else {
            (None, "unavailable")
        }
    } else {
        (Some(observed_data_chunk_count), "data_scan")
    };

    let (message_count, message_count_source): (Option<u64>, &'static str) = if has_statistics {
        (stats_message_count, "statistics")
    } else if !has_summary && observed_data_chunk_count == 0 {
        (Some(observed_data_message_count), "uncompressed_scan")
    } else {
        (None, "unavailable")
    };

    let completeness = if message_count.is_some() { "complete" } else { "partial" };

    // M03: When Statistics explicitly confirms 0 messages, message timestamps/duration are null
    // (never echo empty-chunk 0ns values as observed message timestamps).
    let (start_ns, end_ns) = if has_statistics {
        if stats_message_count.unwrap_or(0) > 0 {
            (stats_start_ns, stats_end_ns)
        } else {
            (None, None)
        }
    } else {
        (observed_start_ns, observed_end_ns)
    };

    let duration_s: Option<f64> = match (start_ns, end_ns) {
        (Some(s), Some(e)) if e >= s => Some((e - s) as f64 / 1e9),
        _ => None,
    };

    // B02: Engine-independent output budget so Rust & Python agree byte-for-byte at the 16 MiB boundary.
    let json_cap = SUMMARY_JSON_CORE_CAP + RUST_ENGINE_NAME.len();
    let mut out = String::with_capacity(1024);
    checked_push_str(&mut out, "{\"engine\":\"worldflux-core-rust\",\"profile\":", json_cap)?;
    json_escape_into(&mut out, &profile, json_cap)?;
    checked_push_str(&mut out, ",\"library\":", json_cap)?;
    json_escape_into(&mut out, &library, json_cap)?;
    checked_push_str(
        &mut out,
        &format!(
            ",\"file_bytes\":{},\"has_footer\":true,\"has_summary\":{},\"has_statistics\":{},\"decompressed\":false,\"completeness\":",
            file_size, has_summary, has_statistics
        ),
        json_cap,
    )?;
    json_escape_into(&mut out, completeness, json_cap)?;
    checked_push_str(&mut out, ",\"message_count_source\":", json_cap)?;
    json_escape_into(&mut out, message_count_source, json_cap)?;
    checked_push_str(&mut out, ",\"chunk_count_source\":", json_cap)?;
    json_escape_into(&mut out, chunk_count_source, json_cap)?;
    checked_push_str(
        &mut out,
        &format!(
            ",\"schema_count\":{},\"statistics_schema_count\":{},\"channel_count\":{},\"statistics_channel_count\":{},\"chunk_count\":{},\"chunk_index_count\":{},\"statistics_chunk_count\":{},\"message_count\":{},\"start_time_ns\":{},\"end_time_ns\":{},\"duration_s\":{},\"schemas\":[",
            schemas.len(),
            stats_schema_count.map_or_else(|| "null".to_string(), |v| v.to_string()),
            channels.len(),
            stats_channel_count.map_or_else(|| "null".to_string(), |v| v.to_string()),
            chunk_count.map_or_else(|| "null".to_string(), |v| v.to_string()),
            chunk_index_count,
            stats_chunk_count.map_or_else(|| "null".to_string(), |v| v.to_string()),
            message_count.map_or_else(|| "null".to_string(), |v| v.to_string()),
            start_ns.map_or_else(|| "null".to_string(), |v| v.to_string()),
            end_ns.map_or_else(|| "null".to_string(), |v| v.to_string()),
            duration_s.map_or_else(|| "null".to_string(), |v| format!("{:.6}", v)),
        ),
        json_cap,
    )?;

    for (i, (id, sc)) in schemas.iter().enumerate() {
        if i > 0 {
            checked_push_str(&mut out, ",", json_cap)?;
        }
        checked_push_str(&mut out, &format!("{{\"id\":{},\"name\":", id), json_cap)?;
        json_escape_into(&mut out, &sc.name, json_cap)?;
        checked_push_str(&mut out, ",\"encoding\":", json_cap)?;
        json_escape_into(&mut out, &sc.encoding, json_cap)?;
        checked_push_str(&mut out, "}", json_cap)?;
    }

    checked_push_str(&mut out, "],\"channels\":[", json_cap)?;
    for (i, (id, ch)) in channels.iter().enumerate() {
        if i > 0 {
            checked_push_str(&mut out, ",", json_cap)?;
        }
        let sname = schemas.get(&ch.schema_id).map(|s| s.name.as_str()).unwrap_or("");
        let mcnt: Option<u64> = if has_stats_channel_counts {
            Some(stats_channel_counts.get(id).copied().unwrap_or(0))
        } else if has_statistics && stats_message_count == Some(0) {
            Some(0)
        } else if message_count_source == "uncompressed_scan" {
            Some(data_channel_counts.get(id).copied().unwrap_or(0))
        } else {
            None
        };
        checked_push_str(&mut out, &format!("{{\"id\":{},\"topic\":", id), json_cap)?;
        json_escape_into(&mut out, &ch.topic, json_cap)?;
        checked_push_str(&mut out, &format!(",\"schema_id\":{},\"schema\":", ch.schema_id), json_cap)?;
        json_escape_into(&mut out, sname, json_cap)?;
        checked_push_str(&mut out, ",\"encoding\":", json_cap)?;
        json_escape_into(&mut out, &ch.encoding, json_cap)?;
        checked_push_str(
            &mut out,
            &format!(",\"message_count\":{}}}", mcnt.map_or_else(|| "null".to_string(), |v| v.to_string())),
            json_cap,
        )?;
    }
    checked_push_str(&mut out, "]}", json_cap)?;
    Ok(out)
}

/// Zero-decompression MCAP v0 summary from an in-memory byte slice.
pub fn mcap_summary_json(data: &[u8]) -> Result<String, &'static str> {
    let mut cur = Cursor::new(data);
    mcap_summary_reader(&mut cur, data.len() as u64)
}

/// TOCTOU-free, seek-first MCAP v0 summary directly from a regular file path (M01).
pub fn mcap_summary_file(path: &Path) -> Result<String, &'static str> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd", target_os = "openbsd", target_os = "netbsd"))]
        const O_NOFOLLOW: i32 = 0x0100;
        #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd", target_os = "openbsd", target_os = "netbsd"))]
        const O_NONBLOCK: i32 = 0x0004;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        const O_NOFOLLOW: i32 = 0o400000;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        const O_NONBLOCK: i32 = 0o4000;
        // O_NONBLOCK prevents blocking forever if the path points to an unread FIFO (M09).
        opts.custom_flags(O_NOFOLLOW | O_NONBLOCK);
    }
    let mut f = opts.open(path).map_err(|_| "Cannot open MCAP file (or symlink refused)")?;
    // fstat on the already-open file descriptor (zero TOCTOU).
    let meta = f.metadata().map_err(|_| "Cannot stat open MCAP file")?;
    if !meta.is_file() {
        return Err("MCAP path is not a regular file");
    }
    mcap_summary_reader(&mut f, meta.len())
}

#[repr(C)]
#[derive(Debug, Default, PartialEq)]
pub struct KinematicsStats {
    pub nonfinite_count: u64,
    pub max_step_l2: f64,
    pub duplicate_pairs: u64,
    pub stale_runs: u64,
    pub valid_pairs: u64,
    pub overflow_pairs: u64,
}

#[inline]
fn read_f64_le_at(data: &[u8], idx: usize) -> f64 {
    let off = idx * 8;
    f64::from_le_bytes([
        data[off], data[off + 1], data[off + 2], data[off + 3],
        data[off + 4], data[off + 5], data[off + 6], data[off + 7],
    ])
}

/// Overflow-safe, alignment-safe flat row-major [n_frames x dim] little-endian f64 matrix audit.
pub fn audit_kinematics_f64_bytes(
    raw: &[u8],
    n_frames: usize,
    dim: usize,
    stale_eps: f64,
) -> Result<KinematicsStats, &'static str> {
    if stale_eps.is_nan() || stale_eps < 0.0 {
        return Err("stale_eps must be non-negative and not NaN");
    }
    let total = n_frames.checked_mul(dim).ok_or("n_frames * dim overflow")?;
    let expected_bytes = total.checked_mul(8).ok_or("expected byte length overflow")?;
    if expected_bytes > isize::MAX as usize {
        return Err("expected byte length exceeds isize::MAX");
    }
    if raw.len() != expected_bytes {
        return Err("input byte length does not match n_frames * dim * 8");
    }
    let mut stats = KinematicsStats::default();
    if n_frames == 0 || dim == 0 {
        return Ok(stats);
    }

    let mut prev_all_finite = false;
    let mut cur_stale: u64 = 0;

    for r in 0..n_frames {
        let row_base = r * dim;
        let mut row_all_finite = true;
        for c in 0..dim {
            let v = read_f64_le_at(raw, row_base + c);
            if !v.is_finite() {
                stats.nonfinite_count = stats.nonfinite_count.saturating_add(1);
                row_all_finite = false;
            }
        }
        if r > 0 {
            if !prev_all_finite || !row_all_finite {
                cur_stale = 0;
            } else {
                stats.valid_pairs = stats.valid_pairs.saturating_add(1);
                let prev_base = (r - 1) * dim;
                let mut exact_eq = true;
                let mut max_abs = 0.0f64;
                let mut diff_overflow = false;
                for c in 0..dim {
                    let a = read_f64_le_at(raw, prev_base + c);
                    let b = read_f64_le_at(raw, row_base + c);
                    if a != b {
                        exact_eq = false;
                    }
                    let d = (b - a).abs();
                    if !d.is_finite() {
                        diff_overflow = true;
                    } else if d > max_abs {
                        max_abs = d;
                    }
                }
                if diff_overflow {
                    stats.overflow_pairs = stats.overflow_pairs.saturating_add(1);
                    stats.max_step_l2 = f64::INFINITY;
                    cur_stale = 0;
                } else {
                    let l2 = if max_abs == 0.0 {
                        0.0
                    } else {
                        let mut sum_sq = 0.0f64;
                        for c in 0..dim {
                            let a = read_f64_le_at(raw, prev_base + c);
                            let b = read_f64_le_at(raw, row_base + c);
                            let scaled = (b - a).abs() / max_abs;
                            sum_sq += scaled * scaled;
                        }
                        max_abs * sum_sq.sqrt()
                    };
                    if !l2.is_finite() {
                        stats.overflow_pairs = stats.overflow_pairs.saturating_add(1);
                        stats.max_step_l2 = f64::INFINITY;
                        cur_stale = 0;
                    } else {
                        if l2 > stats.max_step_l2 {
                            stats.max_step_l2 = l2;
                        }
                        if exact_eq {
                            stats.duplicate_pairs = stats.duplicate_pairs.saturating_add(1);
                        }
                        if l2 <= stale_eps {
                            cur_stale = cur_stale.saturating_add(1);
                            if cur_stale == 4 {
                                stats.stale_runs = stats.stale_runs.saturating_add(1);
                            }
                        } else {
                            cur_stale = 0;
                        }
                    }
                }
            }
        }
        prev_all_finite = row_all_finite;
    }

    Ok(stats)
}

pub fn audit_kinematics_f64(data: &[f64], n_frames: usize, dim: usize, stale_eps: f64) -> KinematicsStats {
    let mut raw = Vec::with_capacity(data.len() * 8);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    audit_kinematics_f64_bytes(&raw, n_frames, dim, stale_eps).unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Panic-free C ABI exports (ABI v2; release profile uses panic = "unwind")
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn wf_abi_version() -> u32 {
    WF_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn wf_abi_features() -> u64 {
    WF_FEAT_CDR_NF_FLAGS
}

#[no_mangle]
pub unsafe extern "C" fn wf_count_nonfinite_weights(dtype: i32, ptr: *const u8, len: usize) -> i64 {
    if len == 0 {
        return 0;
    }
    if ptr.is_null() || len > isize::MAX as usize {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let slice = slice::from_raw_parts(ptr, len);
        count_nonfinite_weights(dtype, slice) as i64
    }))
    .unwrap_or(-1)
}

unsafe fn write_json_out(json: String, out_ptr: *mut *mut u8, out_len: *mut usize) -> Result<(), &'static str> {
    let mut boxed = json.into_bytes().into_boxed_slice();
    let blen = boxed.len();
    let bptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);
    *out_ptr = bptr;
    *out_len = blen;
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn wf_mcap_summary_json(
    ptr: *const u8,
    len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if out_ptr.is_null() || out_len.is_null() || (len > 0 && ptr.is_null()) || len > isize::MAX as usize {
        return WF_ERR_INVALID_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let slice = if len == 0 { &[] } else { slice::from_raw_parts(ptr, len) };
        let json = mcap_summary_json(slice)?;
        write_json_out(json, out_ptr, out_len)
    }));
    match res {
        Ok(Ok(())) => WF_OK,
        Ok(Err(_)) => WF_ERR_INVALID_INPUT,
        Err(_) => WF_ERR_INTERNAL_PANIC,
    }
}

#[no_mangle]
pub unsafe extern "C" fn wf_mcap_summary_file(
    path_ptr: *const u8,
    path_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if out_ptr.is_null() || out_len.is_null() || path_ptr.is_null() || path_len == 0 || path_len > isize::MAX as usize {
        return WF_ERR_INVALID_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let raw_path = slice::from_raw_parts(path_ptr, path_len);
        let path_str = match std::str::from_utf8(raw_path) {
            Ok(s) => s,
            Err(_) => return Err((WF_ERR_INVALID_ARG, "non-utf8 path")),
        };
        let json = mcap_summary_file(Path::new(path_str)).map_err(|e| (WF_ERR_INVALID_INPUT, e))?;
        write_json_out(json, out_ptr, out_len).map_err(|e| (WF_ERR_INTERNAL_PANIC, e))
    }));
    match res {
        Ok(Ok(())) => WF_OK,
        Ok(Err((code, _))) => code,
        Err(_) => WF_ERR_INTERNAL_PANIC,
    }
}

#[no_mangle]
pub unsafe extern "C" fn wf_free_buffer(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        let _ = Box::from_raw(slice::from_raw_parts_mut(ptr, len));
    }
}

#[no_mangle]
pub unsafe extern "C" fn wf_audit_kinematics_f64(
    ptr: *const u8,
    byte_len: usize,
    n_frames: usize,
    dim: usize,
    stale_eps: f64,
    out: *mut KinematicsStats,
) -> i32 {
    if out.is_null() || byte_len > isize::MAX as usize || (byte_len > 0 && ptr.is_null()) {
        return WF_ERR_INVALID_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let total = n_frames.checked_mul(dim).ok_or("overflow")?;
        let expected_bytes = total.checked_mul(8).ok_or("byte overflow")?;
        if expected_bytes != byte_len {
            return Err("byte length mismatch");
        }
        let raw = if byte_len == 0 { &[] } else { slice::from_raw_parts(ptr, byte_len) };
        *out = audit_kinematics_f64_bytes(raw, n_frames, dim, stale_eps)?;
        Ok::<(), &'static str>(())
    }));
    match res {
        Ok(Ok(())) => WF_OK,
        Ok(Err(_)) => WF_ERR_INVALID_ARG,
        Err(_) => WF_ERR_INTERNAL_PANIC,
    }
}

#[no_mangle]
pub unsafe extern "C" fn wf_sha256_bytes(ptr: *const u8, len: usize, out32: *mut u8) -> i32 {
    if out32.is_null() || len > isize::MAX as usize || (len > 0 && ptr.is_null()) {
        return WF_ERR_INVALID_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let data = if len == 0 { &[] } else { slice::from_raw_parts(ptr, len) };
        let digest = abi_v3::sha256_bytes(data);
        std::ptr::copy_nonoverlapping(digest.as_ptr(), out32, 32);
    }));
    match res {
        Ok(()) => WF_OK,
        Err(_) => WF_ERR_INTERNAL_PANIC,
    }
}

#[no_mangle]
pub unsafe extern "C" fn wf_crc32_bytes(ptr: *const u8, len: usize, out_crc: *mut u32) -> i32 {
    if out_crc.is_null() || len > isize::MAX as usize || (len > 0 && ptr.is_null()) {
        return WF_ERR_INVALID_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let data = if len == 0 { &[] } else { slice::from_raw_parts(ptr, len) };
        *out_crc = crc32_ieee(&[data]);
    }));
    match res {
        Ok(()) => WF_OK,
        Err(_) => WF_ERR_INTERNAL_PANIC,
    }
}

#[no_mangle]
pub unsafe extern "C" fn wf_lerobot_kinematics_json(
    actions_ptr: *const u8,
    actions_byte_len: usize,
    n_frames: usize,
    dim: usize,
    states_ptr: *const u8,
    states_byte_len: usize,
    state_dim: usize,
    has_state_ptr: *const u8,
    has_state_len: usize,
    orig_idx_ptr: *const i64,
    orig_idx_len: usize,
    episodes_ptr: *const i64,
    episodes_len: usize,
    frame_idx_ptr: *const i64,
    frame_idx_len: usize,
    has_frame_idx_ptr: *const u8,
    has_frame_idx_len: usize,
    timestamps_ptr: *const f64,
    timestamps_len: usize,
    has_ts_ptr: *const u8,
    has_ts_len: usize,
    cont_idx_ptr: *const u32,
    n_cont: usize,
    action_unit_scale: f64,
    lerobot_ts_scale: f64,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    let i64_bytes = match n_frames.checked_mul(8) {
        Some(v) if v <= isize::MAX as usize => v,
        _ => return WF_ERR_INVALID_ARG,
    };
    let cont_bytes = match n_cont.checked_mul(4) {
        Some(v) if v <= isize::MAX as usize => v,
        _ => return WF_ERR_INVALID_ARG,
    };
    let _ = i64_bytes;
    let _ = cont_bytes;
    if out_ptr.is_null()
        || out_len.is_null()
        || n_frames > isize::MAX as usize
        || actions_byte_len > isize::MAX as usize
        || states_byte_len > isize::MAX as usize
        || has_state_len != n_frames
        || orig_idx_len != n_frames
        || episodes_len != n_frames
        || frame_idx_len != n_frames
        || has_frame_idx_len != n_frames
        || timestamps_len != n_frames
        || has_ts_len != n_frames
        || (actions_byte_len > 0 && actions_ptr.is_null())
        || (states_byte_len > 0 && states_ptr.is_null())
        || (n_frames > 0
            && (has_state_ptr.is_null()
                || orig_idx_ptr.is_null()
                || episodes_ptr.is_null()
                || frame_idx_ptr.is_null()
                || has_frame_idx_ptr.is_null()
                || timestamps_ptr.is_null()
                || has_ts_ptr.is_null()))
        || (n_cont > 0 && cont_idx_ptr.is_null())
    {
        return WF_ERR_INVALID_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let act_exp = n_frames
            .checked_mul(dim)
            .and_then(|v| v.checked_mul(8))
            .ok_or("actions overflow")?;
        if act_exp != actions_byte_len {
            return Err("actions byte length mismatch");
        }
        if state_dim > 0 {
            let st_exp = n_frames
                .checked_mul(state_dim)
                .and_then(|v| v.checked_mul(8))
                .ok_or("states overflow")?;
            if st_exp != states_byte_len {
                return Err("states byte length mismatch");
            }
        } else if states_byte_len != 0 {
            return Err("unexpected non-empty states buffer");
        }
        let act = if actions_byte_len == 0 { &[] } else { slice::from_raw_parts(actions_ptr, actions_byte_len) };
        let st = if states_byte_len == 0 { &[] } else { slice::from_raw_parts(states_ptr, states_byte_len) };
        let hs = if n_frames == 0 { &[] } else { slice::from_raw_parts(has_state_ptr, has_state_len) };
        let oi = if n_frames == 0 { &[] } else { slice::from_raw_parts(orig_idx_ptr, orig_idx_len) };
        let ep = if n_frames == 0 { &[] } else { slice::from_raw_parts(episodes_ptr, episodes_len) };
        let fi = if n_frames == 0 { &[] } else { slice::from_raw_parts(frame_idx_ptr, frame_idx_len) };
        let hfi = if n_frames == 0 { &[] } else { slice::from_raw_parts(has_frame_idx_ptr, has_frame_idx_len) };
        let ts = if n_frames == 0 { &[] } else { slice::from_raw_parts(timestamps_ptr, timestamps_len) };
        let hts = if n_frames == 0 { &[] } else { slice::from_raw_parts(has_ts_ptr, has_ts_len) };
        let ci = if n_cont == 0 { &[] } else { slice::from_raw_parts(cont_idx_ptr, n_cont) };
        let json = abi_v3::lerobot_kinematics_json(
            act, n_frames, dim, st, state_dim, hs, oi, ep, fi, hfi, ts, hts, ci,
            action_unit_scale, lerobot_ts_scale,
        )?;
        write_json_out(json, out_ptr, out_len)
    }));
    match res {
        Ok(Ok(())) => WF_OK,
        Ok(Err(_)) => WF_ERR_INVALID_ARG,
        Err(_) => WF_ERR_INTERNAL_PANIC,
    }
}

#[no_mangle]
pub unsafe extern "C" fn wf_decode_cdr_joint_trajectory_json(
    ptr: *const u8,
    len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if out_ptr.is_null() || out_len.is_null() || (len > 0 && ptr.is_null()) || len > isize::MAX as usize {
        return WF_ERR_INVALID_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let data = if len == 0 { &[] } else { slice::from_raw_parts(ptr, len) };
        let json = abi_v3::decode_cdr_joint_trajectory_json(data)?;
        write_json_out(json, out_ptr, out_len)
    }));
    match res {
        Ok(Ok(())) => WF_OK,
        Ok(Err(_)) => WF_ERR_INVALID_INPUT,
        Err(_) => WF_ERR_INTERNAL_PANIC,
    }
}

#[no_mangle]
pub unsafe extern "C" fn wf_decode_cdr_joint_state_json(
    ptr: *const u8,
    len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if out_ptr.is_null() || out_len.is_null() || (len > 0 && ptr.is_null()) || len > isize::MAX as usize {
        return WF_ERR_INVALID_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let data = if len == 0 { &[] } else { slice::from_raw_parts(ptr, len) };
        let json = abi_v3::decode_cdr_joint_state_json(data)?;
        write_json_out(json, out_ptr, out_len)
    }));
    match res {
        Ok(Ok(())) => WF_OK,
        Ok(Err(_)) => WF_ERR_INVALID_INPUT,
        Err(_) => WF_ERR_INTERNAL_PANIC,
    }
}

#[no_mangle]
pub unsafe extern "C" fn wf_walk_mcap_chunk_ros2_json(
    chunk_ptr: *const u8,
    chunk_len: usize,
    channel_ids_ptr: *const u16,
    channel_ids_len: usize,
    schema_kinds_ptr: *const u8,
    schema_kinds_len: usize,
    max_messages: i64,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    let ch_bytes_ok = channel_ids_len.checked_mul(2).map_or(false, |v| v <= isize::MAX as usize);
    if out_ptr.is_null()
        || out_len.is_null()
        || chunk_len > isize::MAX as usize
        || channel_ids_len != schema_kinds_len
        || !ch_bytes_ok
        || schema_kinds_len > isize::MAX as usize
        || (chunk_len > 0 && chunk_ptr.is_null())
        || (channel_ids_len > 0 && (channel_ids_ptr.is_null() || schema_kinds_ptr.is_null()))
    {
        return WF_ERR_INVALID_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let chunk = if chunk_len == 0 { &[] } else { slice::from_raw_parts(chunk_ptr, chunk_len) };
        let cids = if channel_ids_len == 0 { &[] } else { slice::from_raw_parts(channel_ids_ptr, channel_ids_len) };
        let kinds = if schema_kinds_len == 0 { &[] } else { slice::from_raw_parts(schema_kinds_ptr, schema_kinds_len) };
        let json = abi_v3::walk_mcap_chunk_ros2_json(chunk, cids, kinds, max_messages)?;
        write_json_out(json, out_ptr, out_len)
    }));
    match res {
        Ok(Ok(())) => WF_OK,
        Ok(Err(_)) => WF_ERR_INVALID_INPUT,
        Err(_) => WF_ERR_INTERNAL_PANIC,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mcap_rec(op: u8, payload: &[u8]) -> Vec<u8> {
        let mut v = Vec::with_capacity(9 + payload.len());
        v.push(op);
        v.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        v.extend_from_slice(payload);
        v
    }

    fn pstr(s: &str) -> Vec<u8> {
        let mut v = Vec::with_capacity(4 + s.len());
        v.extend_from_slice(&(s.len() as u32).to_le_bytes());
        v.extend_from_slice(s.as_bytes());
        v
    }

    fn make_header(profile: &str, library: &str) -> Vec<u8> {
        let mut hp = pstr(profile);
        hp.extend_from_slice(&pstr(library));
        mcap_rec(0x01, &hp)
    }

    fn make_footer(summary_start: u64, summary_offset_start: u64, summary_crc: u32) -> Vec<u8> {
        let mut fp = Vec::with_capacity(20);
        fp.extend_from_slice(&summary_start.to_le_bytes());
        fp.extend_from_slice(&summary_offset_start.to_le_bytes());
        fp.extend_from_slice(&summary_crc.to_le_bytes());
        mcap_rec(0x02, &fp)
    }

    fn make_stats(mc: u64, sc: u16, cc: u32, chc: u32, s_ns: u64, e_ns: u64, ch_counts: &[(u16, u64)]) -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(&mc.to_le_bytes());
        p.extend_from_slice(&sc.to_le_bytes());
        p.extend_from_slice(&cc.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&chc.to_le_bytes());
        p.extend_from_slice(&s_ns.to_le_bytes());
        p.extend_from_slice(&e_ns.to_le_bytes());
        p.extend_from_slice(&((ch_counts.len() * 10) as u32).to_le_bytes());
        for &(cid, cnt) in ch_counts {
            p.extend_from_slice(&cid.to_le_bytes());
            p.extend_from_slice(&cnt.to_le_bytes());
        }
        mcap_rec(0x0B, &p)
    }

    fn make_chunk_index_valid(s_ns: u64, e_ns: u64, chunk_off: u64, chunk_len: u64) -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(&s_ns.to_le_bytes());
        p.extend_from_slice(&e_ns.to_le_bytes());
        p.extend_from_slice(&chunk_off.to_le_bytes());
        p.extend_from_slice(&chunk_len.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes()); // message_index_offsets len
        p.extend_from_slice(&0u64.to_le_bytes()); // message_index_length
        p.extend_from_slice(&pstr("")); // compression
        p.extend_from_slice(&0u64.to_le_bytes()); // compressed_size
        p.extend_from_slice(&0u64.to_le_bytes()); // uncompressed_size
        assert!(p.len() >= 64);
        mcap_rec(0x08, &p)
    }

    fn make_channel(id: u16, sid: u16, topic: &str, enc: &str) -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(&id.to_le_bytes());
        p.extend_from_slice(&sid.to_le_bytes());
        p.extend_from_slice(&pstr(topic));
        p.extend_from_slice(&pstr(enc));
        p.extend_from_slice(&0u32.to_le_bytes());
        mcap_rec(0x04, &p)
    }

    #[test]
    fn test_abi_version() {
        assert_eq!(wf_abi_version(), WF_ABI_VERSION);
        assert_ne!(wf_abi_features() & WF_FEAT_CDR_NF_FLAGS, 0);
    }

    #[test]
    fn test_nonfinite_all_dtypes() {
        let vals_f32: [f32; 8] = [0.0, -0.0, 1.0, -3.5, 1e-42, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        let bytes: Vec<u8> = vals_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(count_nonfinite_weights(1, &bytes), 3);

        let vals_f64: [f64; 5] = [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
        let b64: Vec<u8> = vals_f64.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(count_nonfinite_weights(11, &b64), 3);

        let vals_f16: [u16; 5] = [0x0000, 0x3C00, 0x7C00, 0xFC00, 0x7E00];
        let b16: Vec<u8> = vals_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(count_nonfinite_weights(10, &b16), 3);

        let vals_bf16: [u16; 4] = [0x0000, 0x7F80, 0xFF80, 0x7FC0];
        let bf: Vec<u8> = vals_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(count_nonfinite_weights(16, &bf), 3);
    }

    #[test]
    fn test_b01_strict_validation() {
        let hdr = make_header("ros2", "lib");
        // Missing Data End must fail
        let mut no_de = Vec::new();
        no_de.extend_from_slice(MCAP_MAGIC);
        no_de.extend_from_slice(&hdr);
        no_de.extend_from_slice(&make_footer(0, 0, 0));
        no_de.extend_from_slice(MCAP_MAGIC);
        assert!(mcap_summary_json(&no_de).is_err());

        // Invalid UTF-8 in Header must fail
        let mut bad_utf8_hp = Vec::new();
        bad_utf8_hp.extend_from_slice(&2u32.to_le_bytes());
        bad_utf8_hp.extend_from_slice(&[0xFF, 0xFE]);
        bad_utf8_hp.extend_from_slice(&0u32.to_le_bytes());
        let mut bad_h = Vec::new();
        bad_h.extend_from_slice(MCAP_MAGIC);
        bad_h.extend_from_slice(&mcap_rec(0x01, &bad_utf8_hp));
        bad_h.extend_from_slice(&mcap_rec(0x0F, &0u32.to_le_bytes()));
        bad_h.extend_from_slice(&make_footer(0, 0, 0));
        bad_h.extend_from_slice(MCAP_MAGIC);
        assert!(mcap_summary_json(&bad_h).is_err());

        // 0-byte Chunk record must fail
        let mut bad_ch = Vec::new();
        bad_ch.extend_from_slice(MCAP_MAGIC);
        bad_ch.extend_from_slice(&hdr);
        bad_ch.extend_from_slice(&mcap_rec(0x06, &[]));
        bad_ch.extend_from_slice(&mcap_rec(0x0F, &0u32.to_le_bytes()));
        bad_ch.extend_from_slice(&make_footer(0, 0, 0));
        bad_ch.extend_from_slice(MCAP_MAGIC);
        assert!(mcap_summary_json(&bad_ch).is_err());
    }

    #[test]
    fn test_f04_f05_f06_h01_h03_m03_summary() {
        let hdr = make_header("ros2", "lib");
        let ch = make_channel(1, 0, "/a", "json");
        let mut chunk_body = Vec::new();
        chunk_body.extend_from_slice(&0u64.to_le_bytes()); // start
        chunk_body.extend_from_slice(&1_000_000_000u64.to_le_bytes()); // end
        chunk_body.extend_from_slice(&0u64.to_le_bytes()); // uncomp size
        chunk_body.extend_from_slice(&0u32.to_le_bytes()); // uncomp crc
        chunk_body.extend_from_slice(&pstr("")); // compression
        chunk_body.extend_from_slice(&0u64.to_le_bytes()); // records len
        let chunk_rec = mcap_rec(0x06, &chunk_body);
        let chunk_off = (8 + hdr.len()) as u64;
        let chunk_len = chunk_rec.len() as u64;
        let st = make_stats(2, 0, 1, 1, 0, 1_000_000_000, &[(1, 2)]);
        let ci = make_chunk_index_valid(0, 1_000_000_000, chunk_off, chunk_len);
        let de = mcap_rec(0x0F, &0u32.to_le_bytes());

        for stats_first in [true, false] {
            let mut b = Vec::new();
            b.extend_from_slice(MCAP_MAGIC);
            b.extend_from_slice(&hdr);
            b.extend_from_slice(&chunk_rec);
            b.extend_from_slice(&de);
            let sum_start = b.len();
            b.extend_from_slice(&ch);
            if stats_first {
                b.extend_from_slice(&st);
                b.extend_from_slice(&ci);
            } else {
                b.extend_from_slice(&ci);
                b.extend_from_slice(&st);
            }
            let footer_pre = make_footer(sum_start as u64, 0, 0);
            let crc = crc32_ieee(&[&b[sum_start..], &footer_pre[..25]]);
            b.extend_from_slice(&make_footer(sum_start as u64, 0, crc));
            b.extend_from_slice(MCAP_MAGIC);
            let j = mcap_summary_json(&b).unwrap();
            assert!(j.contains("\"chunk_count\":1,"), "{}", j);
            assert!(j.contains("\"start_time_ns\":0,"), "{}", j);
            assert!(j.contains("\"duration_s\":1.000000,"), "{}", j);

            // H01: corrupt 1 bit inside Summary -> CRC mismatch
            b[sum_start + 10] ^= 1;
            assert!(mcap_summary_json(&b).is_err());
        }

        // H01: non-zero summary_crc without summary_start -> rejected
        let mut bad_crc = Vec::new();
        bad_crc.extend_from_slice(MCAP_MAGIC);
        bad_crc.extend_from_slice(&hdr);
        bad_crc.extend_from_slice(&de);
        bad_crc.extend_from_slice(&make_footer(0, 0, 1));
        bad_crc.extend_from_slice(MCAP_MAGIC);
        assert!(mcap_summary_json(&bad_crc).is_err());

        // H03: Summary without Statistics and without ChunkIndex -> chunk_count null
        let mut h03 = Vec::new();
        h03.extend_from_slice(MCAP_MAGIC);
        h03.extend_from_slice(&hdr);
        h03.extend_from_slice(&de);
        let ss = h03.len() as u64;
        h03.extend_from_slice(&ch);
        h03.extend_from_slice(&make_footer(ss, 0, 0));
        h03.extend_from_slice(MCAP_MAGIC);
        let jh = mcap_summary_json(&h03).unwrap();
        assert!(jh.contains("\"chunk_count\":null,"), "{}", jh);
        assert!(jh.contains("\"chunk_count_source\":\"unavailable\","), "{}", jh);

        // M03: Statistics with 0 messages -> null start/end/duration
        let mut m03 = Vec::new();
        m03.extend_from_slice(MCAP_MAGIC);
        m03.extend_from_slice(&hdr);
        m03.extend_from_slice(&chunk_rec);
        m03.extend_from_slice(&de);
        let ss3 = m03.len() as u64;
        m03.extend_from_slice(&make_stats(0, 0, 0, 1, 0, 0, &[]));
        m03.extend_from_slice(&ci);
        m03.extend_from_slice(&make_footer(ss3, 0, 0));
        m03.extend_from_slice(MCAP_MAGIC);
        let jm = mcap_summary_json(&m03).unwrap();
        assert!(jm.contains("\"start_time_ns\":null,"), "{}", jm);
        assert!(jm.contains("\"duration_s\":null,"), "{}", jm);
    }

    #[test]
    fn test_kinematics_f01_f07_f08() {
        assert!(audit_kinematics_f64_bytes(&[0u8; 8], 2, 1, 1e-6).is_err());
        let data = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0, f64::NAN, 0.0];
        let st = audit_kinematics_f64(&data, 7, 2, 1e-6);
        assert_eq!(st.nonfinite_count, 1);
        assert_eq!(st.duplicate_pairs, 4);
        assert_eq!(st.stale_runs, 1);
        assert_eq!(st.valid_pairs, 5);
        assert_eq!(st.overflow_pairs, 0);
        assert!((st.max_step_l2 - 5.0).abs() < 1e-12);

        let huge = audit_kinematics_f64(&[0.0, 1e200], 2, 1, 1e-6);
        assert!((huge.max_step_l2 - 1e200).abs() / 1e200 < 1e-12);
        assert_eq!(huge.overflow_pairs, 0);

        let ovf = audit_kinematics_f64(&[-1e308, 1e308], 2, 1, 1e-6);
        assert!(ovf.max_step_l2.is_infinite());
        assert_eq!(ovf.overflow_pairs, 1);

        let nans = audit_kinematics_f64(&[f64::NAN; 5], 5, 1, 1e-6);
        assert_eq!(nans.nonfinite_count, 5);
        assert_eq!(nans.valid_pairs, 0);
        assert_eq!(nans.stale_runs, 0);
    }
}
