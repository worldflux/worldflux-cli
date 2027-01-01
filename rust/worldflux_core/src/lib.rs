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

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::{self, Write};
use std::fs::OpenOptions;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::panic::{catch_unwind, UnwindSafe};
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
const MAX_SUMMARY_RECORDS: usize = 1_000_000;
const RUST_ENGINE_NAME: &str = "worldflux-core-rust";
const MIN_MCAP_BYTES: u64 = 75; // 8 magic + 17 min header + 13 data end + 29 footer + 8 magic

pub const WF_OK: i32 = 0;
pub const WF_ERR_INVALID_ARG: i32 = 1;
pub const WF_ERR_INVALID_INPUT: i32 = 2;
pub const WF_ERR_INTERNAL_PANIC: i32 = 3;

/// Reflected IEEE 802.3 CRC-32, as used by MCAP v0 and zlib. Generate the
/// slicing tables at compile time. Row k includes k trailing zero bytes.
const CRC32_TABLES: [[u32; 256]; 8] = {
    let mut table = [[0; 256]; 8];
    let mut i = 0;
    while i < table[0].len() {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
            bit += 1;
        }
        table[0][i] = crc;
        i += 1;
    }
    let mut row = 1;
    while row < table.len() {
        i = 0;
        while i < table[0].len() {
            let previous = table[row - 1][i];
            table[row][i] = (previous >> 8) ^ table[0][previous as u8 as usize];
            i += 1;
        }
        row += 1;
    }
    table
};

fn crc32_ieee(slices: &[&[u8]]) -> u32 {
    let t = &CRC32_TABLES;
    let mut crc = u32::MAX;
    for data in slices {
        // Byte arrays need no alignment. All eight lookups are independent.
        let (blocks, tail) = data.as_chunks::<8>();
        for &[a, b, c, d, e, f, g, h] in blocks {
            let [w, x, y, z] = crc.to_le_bytes();
            crc = t[7][(a ^ w) as usize] ^ t[6][(b ^ x) as usize]
                ^ t[5][(c ^ y) as usize] ^ t[4][(d ^ z) as usize]
                ^ t[3][e as usize] ^ t[2][f as usize]
                ^ t[1][g as usize] ^ t[0][h as usize];
        }
        for &b in tail {
            crc = (crc >> 8) ^ t[0][(crc as u8 ^ b) as usize];
        }
    }
    !crc
}

#[inline]
pub fn count_nonfinite_weights(dtype: i32, data: &[u8]) -> usize {
    // Test only the exponent. as_chunks excludes any incomplete trailing scalar.
    match dtype {
        1 | 14 => data.as_chunks::<4>().0.iter()
            .filter(|&&c| u32::from_le_bytes(c) & 0x7F80_0000 == 0x7F80_0000).count(),
        11 | 15 => data.as_chunks::<8>().0.iter()
            .filter(|&&c| u64::from_le_bytes(c) & 0x7FF0_0000_0000_0000 == 0x7FF0_0000_0000_0000).count(),
        10 => data.as_chunks::<2>().0.iter().filter(|c| c[1] & 0x7C == 0x7C).count(),
        16 => data.as_chunks::<2>().0.iter()
            .filter(|&&c| u16::from_le_bytes(c) & 0x7F80 == 0x7F80).count(),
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
fn read_prefixed_utf8(buf: &[u8], off: usize) -> Result<(&str, usize), &'static str> {
    let len = read_u32_le(buf, off).ok_or("Truncated string length")? as usize;
    let start = off.checked_add(4).ok_or("String offset overflow")?;
    let end = start.checked_add(len).ok_or("String length overflow")?;
    let raw = buf.get(start..end).ok_or("Truncated string payload")?;
    if len > MAX_METADATA_BYTES {
        return Err("MCAP metadata exceeds maximum cumulative retained size");
    }
    let s = std::str::from_utf8(raw).map_err(|_| "Invalid UTF-8 in MCAP string field")?;
    Ok((s, end))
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

// The budget applies as each fragment is written, including escaped names and
// exponents. An oversized field cannot create an unbounded temporary String.
struct LimitedJson<'a> {
    out: &'a mut String,
    limit: usize,
}

impl Write for LimitedJson<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if s.len() > self.limit.saturating_sub(self.out.len()) {
            return Err(fmt::Error);
        }
        self.out.try_reserve(s.len()).map_err(|_| fmt::Error)?;
        self.out.push_str(s);
        Ok(())
    }
}

impl LimitedJson<'_> {
    fn quoted(&mut self, s: &str) -> fmt::Result {
        if s.len() + 2 > self.limit.saturating_sub(self.out.len()) {
            return Err(fmt::Error);
        }
        self.write_char('"')?;
        // All escape points are ASCII, hence valid UTF-8 slice boundaries.
        // Copy runs of ordinary bytes in one bounded write.
        let mut start = 0;
        for (i, b) in s.bytes().enumerate() {
            let escape = match b {
                b'"' => "\\\"",
                b'\\' => "\\\\",
                8 => "\\b",
                12 => "\\f",
                b'\n' => "\\n",
                b'\r' => "\\r",
                b'\t' => "\\t",
                0..=31 => "",
                _ => continue,
            };
            self.write_str(&s[start..i])?;
            if escape.is_empty() {
                write!(self, "\\u{b:04x}")?;
            } else {
                self.write_str(escape)?;
            }
            start = i + 1;
        }
        self.write_str(&s[start..])?;
        self.write_char('"')
    }
}

// Forward precision (notably duration_s's six decimal places) without allocating.
struct JsonNumber<T>(Option<T>);

impl<T: fmt::Display> fmt::Display for JsonNumber<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Some(value) => value.fmt(f),
            None => f.write_str("null"),
        }
    }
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
    stats_messages: u64,
}

/// Validate previously bounds-checked SummaryOffset records in O(N + K log N).
/// The final position is the end of the section, a legal empty-group boundary.
fn validate_summary_groups(
    buf: &[u8],
    base: u64,
    group_limit: u64,
    record_count: usize,
) -> Result<(), &'static str> {
    // Only construct the boundary index for summaries that actually contain
    // offsets. The first pass validated every record and the 128 MiB section cap.
    let mut positions = Vec::with_capacity(record_count + 1);
    let mut pos = 0;
    while pos < buf.len() {
        positions.push(pos as u32);
        let len = read_u64_le(buf, pos + 1).ok_or("Truncated record length")?;
        pos += 9 + len as usize;
    }
    positions.push(pos as u32);
    let records = &positions[..positions.len() - 1];
    let mut run_end = vec![0u32; records.len()];
    let mut end = buf.len() as u32;
    for (i, &pos) in records.iter().enumerate().rev() {
        if let Some(&next) = records.get(i + 1) {
            if buf[pos as usize] != buf[next as usize] {
                end = next;
            }
        }
        run_end[i] = end;
    }
    for &pos in records {
        let off = pos as usize;
        if buf[off] != 0x0E {
            continue;
        }
        let op = buf[off + 9];
        let start = read_u64_le(buf, off + 10).ok_or("Truncated SummaryOffset start")?;
        let len = read_u64_le(buf, off + 18).ok_or("Truncated SummaryOffset length")?;
        let end = start.checked_add(len).ok_or("SummaryOffset end overflow")?;
        if start < base || end > group_limit {
            return Err("SummaryOffset points outside MCAP v0 Summary section");
        }
        let end = (end - base) as u32;
        let start = (start - base) as u32;
        let err = "SummaryOffset does not align to Summary record boundaries";
        let idx = positions.binary_search(&start).map_err(|_| err)?;
        positions.binary_search(&end).map_err(|_| err)?;
        if len != 0 && (buf[start as usize] != op || end > run_end[idx]) {
            return Err("SummaryOffset group spans mismatched record opcodes");
        }
    }
    Ok(())
}

/// Strictly validated, seek-first, output-bounded MCAP v0 summary without decompressing chunks.
pub fn mcap_summary_reader<R: Read + Seek>(r: &mut R, file_size: u64) -> Result<String, &'static str> {
    read_summary(r, file_size, None)
}

fn read_summary<R: Read + Seek>(r: &mut R, file_size: u64, memory: Option<&[u8]>) -> Result<String, &'static str> {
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
        schemas.insert(id, McapSchema { name: name.to_owned(), encoding: enc.to_owned() });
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
        // Every key/value pair includes two four-byte prefixes in meta_len.
        let added = topic.len() + enc.len() + meta_len + 32;
        *meta_b = meta_b.checked_add(added).ok_or("Metadata size overflow")?;
        if *meta_b > MAX_METADATA_BYTES {
            return Err("MCAP metadata exceeds maximum cumulative retained size");
        }
        let mut mp = meta_start;
        while mp < meta_end {
            let (_, m1) = read_prefixed_utf8(&payload[..meta_end], mp)?;
            (_, mp) = read_prefixed_utf8(&payload[..meta_end], m1)?;
        }
        channels.insert(id, McapChannel {
            topic: topic.to_owned(), schema_id: sid, encoding: enc.to_owned(), stats_messages: 0,
        });
        Ok(())
    };

    if summary_start > 0 {
        has_summary = true;
        let summary_len = footer_pos - summary_start;
        if summary_len > MAX_SUMMARY_BYTES {
            return Err("MCAP v0 Summary section exceeds maximum allowed size");
        }
        // In-memory callers already own a contiguous, bounds-checked section.
        let section = if let Some(data) = memory {
            Cow::Borrowed(&data[summary_start as usize..footer_pos as usize])
        } else {
            seek_abs(r, summary_start)?;
            let mut storage = vec![0u8; summary_len as usize];
            read_exact_or_err(r, &mut storage)?;
            Cow::Owned(storage)
        };
        let summary_buf = section.as_ref();

        // H01: Verify non-zero summary_crc over [summary_start .. footer_pos + 25].
        if stored_summary_crc != 0 {
            let computed = crc32_ieee(&[summary_buf, &tail[..25]]);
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
        let mut offset_aligned = summary_offset_start == 0 || summary_offset_start == footer_pos;
        let mut has_offsets = false;
        let mut last_counts: &[[u8; 10]] = &[];
        let mut record_count = 0;
        let mut p = 0usize;
        while p < summary_buf.len() {
            record_count += 1;
            if record_count > MAX_SUMMARY_RECORDS {
                return Err("MCAP v0 Summary section exceeds maximum record limit");
            }
            let abs_pos = summary_start + p as u64;
            offset_aligned |= abs_pos == summary_offset_start;
            if p + 9 > summary_buf.len() {
                return Err("Truncated record header in MCAP v0 Summary section");
            }
            let op = summary_buf[p];
            let rlen_u64 = read_u64_le(summary_buf, p + 1).ok_or("Truncated record length")?;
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
                    if idx_map_end > payload.len() || !idx_map_len.is_multiple_of(10) {
                        return Err("Malformed ChunkIndex message_index_offsets map");
                    }
                    let comp_off = idx_map_end.checked_add(8).ok_or("ChunkIndex compression offset overflow")?;
                    let _comp_end = skip_prefixed_bytes(payload, comp_off)
                        .ok_or("Truncated ChunkIndex compression string")?;
                    if _comp_end.checked_add(16).is_none_or(|e| e > payload.len()) {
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
                    if map_end > payload.len() || !map_bytes.is_multiple_of(10) {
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
                    // Validate every map, but only the last Statistics record wins.
                    last_counts = payload[46..map_end].as_chunks::<10>().0;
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
                    has_offsets = true;
                }
                0x02 => {
                    return Err("Unexpected Footer record inside MCAP v0 Summary section");
                }
                _ => {}
            }
            p = rend;
        }
        if !offset_aligned {
            return Err("MCAP v0 Footer summary_offset_start does not align to a record boundary");
        }
        if has_offsets {
            validate_summary_groups(summary_buf, summary_start, summary_group_end, record_count)?;
        }
        // Statistics may precede Channel records. Resolve once, with no second
        // tree of counts, preserving last-entry-wins for repeated channel IDs.
        has_stats_channel_counts = !last_counts.is_empty();
        for &[lo, hi, a, b, c, d, e, f, g, h] in last_counts {
            if let Some(channel) = channels.get_mut(&u16::from_le_bytes([lo, hi])) {
                channel.stats_messages = u64::from_le_bytes([a, b, c, d, e, f, g, h]);
            }
        }
        drop(section);

        // Scan top-level headers against only the requested indexes. Reverse sorting
        // lets us pop all references to each record (including repeated indexes).
        chunk_index_checks.sort_unstable_by(|a, b| b.cmp(a));
        metadata_index_checks.sort_unstable_by(|a, b| b.cmp(a));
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
            let checks = match dop {
                0x06 => Some(&mut chunk_index_checks),
                0x0C => Some(&mut metadata_index_checks),
                _ => None,
            };
            if let Some(checks) = checks {
                while checks.last() == Some(&(dpos, drend - dpos)) {
                    checks.pop();
                }
            }
            dpos = drend;
        }
        if !chunk_index_checks.is_empty() {
            return Err("ChunkIndex does not point to a real top-level Chunk (0x06) record");
        }
        if !metadata_index_checks.is_empty() {
            return Err("MetadataIndex does not point to a real top-level Metadata (0x0C) record");
        }
    } else {
        // No summary section: stream top-level records up to data_section_end.
        let data_end_pos = data_section_end;
        seek_abs(r, header_end)?;
        let mut pos = header_end;
        let mut rec_hdr = [0u8; 9];
        let mut payload = Vec::new();
        let mut data_rec_count = 0;
        let mut metadata_read = 0;
        while pos < data_end_pos {
            data_rec_count += 1;
            if data_rec_count > MAX_DATA_RECORDS {
                return Err("MCAP v0 data section exceeds maximum top-level record limit");
            }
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
                0x03 | 0x04 => {
                    // Count the full wire cost, including ignored schema bodies.
                    if rlen > MAX_METADATA_BYTES as u64 {
                        return Err("MCAP v0 Schema or Channel record exceeds limit");
                    }
                    metadata_read += rlen;
                    if metadata_read > MAX_SUMMARY_BYTES {
                        return Err("MCAP v0 data metadata exceeds maximum scan size");
                    }
                    payload.resize(rlen as usize, 0);
                    read_exact_or_err(r, &mut payload)?;
                    if op == 0x03 {
                        parse_schema_payload(&payload, &mut schemas, &mut metadata_bytes)?;
                    } else {
                        parse_channel_payload(&payload, &mut channels, &mut metadata_bytes)?;
                    }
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
    let mut writer = LimitedJson { out: &mut out, limit: json_cap };
    let mut write_summary = || -> fmt::Result {
        writer.write_str("{\"engine\":\"worldflux-core-rust\",\"profile\":")?;
        writer.quoted(profile)?;
        writer.write_str(",\"library\":")?;
        writer.quoted(library)?;
        write!(
            writer,
            ",\"file_bytes\":{file_size},\"has_footer\":true,\"has_summary\":{has_summary},\
             \"has_statistics\":{has_statistics},\"decompressed\":false,\"completeness\":\"{completeness}\",\
             \"message_count_source\":\"{message_count_source}\",\"chunk_count_source\":\"{chunk_count_source}\",\
             \"schema_count\":{},\"statistics_schema_count\":{},\"channel_count\":{},\"statistics_channel_count\":{},\
             \"chunk_count\":{},\"chunk_index_count\":{chunk_index_count},\"statistics_chunk_count\":{},\
             \"message_count\":{},\"start_time_ns\":{},\"end_time_ns\":{},\"duration_s\":{:.6},\"schemas\":[",
            schemas.len(), JsonNumber(stats_schema_count), channels.len(), JsonNumber(stats_channel_count),
            JsonNumber(chunk_count), JsonNumber(stats_chunk_count), JsonNumber(message_count),
            JsonNumber(start_ns), JsonNumber(end_ns), JsonNumber(duration_s),
        )?;
        for (i, (id, sc)) in schemas.iter().enumerate() {
            if i > 0 {
                writer.write_char(',')?;
            }
            write!(writer, "{{\"id\":{id},\"name\":")?;
            writer.quoted(&sc.name)?;
            writer.write_str(",\"encoding\":")?;
            writer.quoted(&sc.encoding)?;
            writer.write_char('}')?;
        }
        writer.write_str("],\"channels\":[")?;
        for (i, (id, ch)) in channels.iter().enumerate() {
            if i > 0 {
                writer.write_char(',')?;
            }
            let sname = schemas.get(&ch.schema_id).map(|s| s.name.as_str()).unwrap_or("");
            let mcnt = if has_stats_channel_counts {
                Some(ch.stats_messages)
            } else if has_statistics && stats_message_count == Some(0) {
                Some(0)
            } else if message_count_source == "uncompressed_scan" {
                Some(data_channel_counts.get(id).copied().unwrap_or(0))
            } else {
                None
            };
            write!(writer, "{{\"id\":{id},\"topic\":")?;
            writer.quoted(&ch.topic)?;
            write!(writer, ",\"schema_id\":{},\"schema\":", ch.schema_id)?;
            writer.quoted(sname)?;
            writer.write_str(",\"encoding\":")?;
            writer.quoted(&ch.encoding)?;
            write!(writer, ",\"message_count\":{}}}", JsonNumber(mcnt))?;
        }
        writer.write_str("]}")
    };
    write_summary().map_err(|_| "MCAP summary JSON exceeds maximum allowed output size")?;
    Ok(out)
}

/// Zero-decompression MCAP v0 summary from an in-memory byte slice.
pub fn mcap_summary_json(data: &[u8]) -> Result<String, &'static str> {
    let mut cur = Cursor::new(data);
    read_summary(&mut cur, data.len() as u64, Some(data))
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
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // Inspect the link itself so the handle's is_file check rejects it.
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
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
    Ok(audit_rows(raw.as_chunks::<8>().0, dim, stale_eps, f64::from_le_bytes))
}

fn audit_rows<T: Copy>(
    data: &[T],
    dim: usize,
    stale_eps: f64,
    decode: impl Fn(T) -> f64,
) -> KinematicsStats {
    let mut stats = KinematicsStats::default();
    if dim == 0 {
        return stats;
    }

    let mut rows = data.chunks_exact(dim);
    let Some(mut prev) = rows.next() else {
        return stats;
    };
    stats.nonfinite_count = prev.iter().filter(|&&v| !decode(v).is_finite()).count() as u64;
    let mut prev_finite = stats.nonfinite_count == 0;
    let mut stale = 0usize;
    for row in rows {
        // Count invalid elements and find the scale for a stable L2 norm in
        // the same pass. A rejected row must invalidate both adjacent pairs.
        let mut bad = 0;
        let mut scale = 0.0f64;
        for (&a, &b) in prev.iter().zip(row) {
            let v = decode(b);
            bad += u64::from(!v.is_finite());
            let delta = (v - decode(a)).abs();
            if delta > scale {
                scale = delta;
            }
        }
        stats.nonfinite_count += bad;
        if prev_finite && bad == 0 {
            stats.valid_pairs += 1;
            let l2 = if scale == 0.0 {
                stats.duplicate_pairs += 1;
                0.0
            } else if !scale.is_finite() {
                f64::INFINITY
            } else {
                let mut sum_sq = 0.0;
                for (&a, &b) in prev.iter().zip(row) {
                    let scaled = (decode(b) - decode(a)).abs() / scale;
                    sum_sq += scaled * scaled;
                }
                scale * sum_sq.sqrt()
            };
            stats.max_step_l2 = stats.max_step_l2.max(l2);
            if !l2.is_finite() {
                stats.overflow_pairs += 1;
                stale = 0;
            } else if l2 <= stale_eps {
                stale += 1;
                if stale == 4 {
                    stats.stale_runs += 1;
                }
            } else {
                stale = 0;
            }
        } else {
            stale = 0;
        }
        prev_finite = bad == 0;
        prev = row;
    }
    stats
}

pub fn audit_kinematics_f64(data: &[f64], n_frames: usize, dim: usize, stale_eps: f64) -> KinematicsStats {
    if stale_eps.is_nan() || stale_eps < 0.0 || n_frames.checked_mul(dim) != Some(data.len()) {
        return KinematicsStats::default();
    }
    audit_rows(data, dim, stale_eps, |v| v)
}

// ---------------------------------------------------------------------------
// Panic-contained C ABI exports (ABI v3; release profile uses panic = "unwind")
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn wf_abi_version() -> u32 {
    WF_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn wf_abi_features() -> u64 {
    WF_FEAT_CDR_NF_FLAGS
}

// The caller still owns allocation validity and lifetime. Check the structural
// preconditions here: a failed from_raw_parts assertion can abort before unwind.
fn valid_region<T>(ptr: *const T, len: usize) -> bool {
    len == 0
        || (!ptr.is_null()
            && ptr.is_aligned()
            && len.checked_mul(std::mem::size_of::<T>()).is_some_and(|bytes| {
                bytes <= isize::MAX as usize && (ptr as usize).checked_add(bytes).is_some()
            }))
}

/// # Safety
/// Nonempty, structurally valid ranges must be initialized in one live allocation
/// and remain readable and immutable for the duration of the returned borrow.
unsafe fn ffi_slice<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], i32> {
    if len == 0 {
        Ok(&[])
    } else if valid_region(ptr, len) {
        Ok(unsafe { slice::from_raw_parts(ptr, len) })
    } else {
        Err(WF_ERR_INVALID_ARG)
    }
}

fn ffi_status(f: impl FnOnce() -> Result<(), i32> + UnwindSafe) -> i32 {
    match catch_unwind(f) {
        Ok(Ok(())) => WF_OK,
        Ok(Err(code)) => code,
        Err(_) => WF_ERR_INTERNAL_PANIC,
    }
}

/// # Safety
/// Output slots must be writable and disjoint from all inputs. On success, the
/// caller owns the returned byte slice and must pass it once to wf_free_buffer.
unsafe fn ffi_json(
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
    build: impl FnOnce() -> Result<String, i32> + UnwindSafe,
) -> i32 {
    if !valid_region(out_ptr, 1) || !valid_region(out_len, 1) || out_ptr.cast::<usize>() == out_len {
        return WF_ERR_INVALID_ARG;
    }
    // Clear even on rejected input or unwind. Transfer only a completed allocation.
    unsafe {
        out_ptr.write(std::ptr::null_mut());
        out_len.write(0);
    }
    ffi_status(|| {
        let bytes = build()?.into_bytes().into_boxed_slice();
        let len = bytes.len();
        unsafe {
            out_ptr.write(Box::into_raw(bytes).cast::<u8>());
            out_len.write(len);
        }
        Ok(())
    })
}

/// # Safety
/// Nonempty input must be readable and immutable for the call in one allocation.
#[no_mangle]
pub unsafe extern "C" fn wf_count_nonfinite_weights(dtype: i32, ptr: *const u8, len: usize) -> i64 {
    catch_unwind(|| match unsafe { ffi_slice(ptr, len) } {
        Ok(data) => count_nonfinite_weights(dtype, data) as i64,
        Err(_) => -1,
    })
    .unwrap_or(-1)
}

/// # Safety
/// Each nonempty input must be readable and immutable in one allocation.
/// Supply separate writable output slots. Free successful results with wf_free_buffer.
#[no_mangle]
pub unsafe extern "C" fn wf_mcap_summary_json(
    ptr: *const u8,
    len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    unsafe {
        ffi_json(out_ptr, out_len, || {
            let data = ffi_slice(ptr, len)?;
            mcap_summary_json(data).map_err(|_| WF_ERR_INVALID_INPUT)
        })
    }
}

/// # Safety
/// Each nonempty input must be readable and immutable in one allocation.
/// Supply separate writable output slots. Free successful results with wf_free_buffer.
#[no_mangle]
pub unsafe extern "C" fn wf_decode_cdr_joint_trajectory_json(
    ptr: *const u8,
    len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    unsafe {
        ffi_json(out_ptr, out_len, || {
            let data = ffi_slice(ptr, len)?;
            abi_v3::decode_cdr_joint_trajectory_json(data).map_err(|_| WF_ERR_INVALID_INPUT)
        })
    }
}

/// # Safety
/// Each nonempty input must be readable and immutable in one allocation.
/// Supply separate writable output slots. Free successful results with wf_free_buffer.
#[no_mangle]
pub unsafe extern "C" fn wf_decode_cdr_joint_state_json(
    ptr: *const u8,
    len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    unsafe {
        ffi_json(out_ptr, out_len, || {
            let data = ffi_slice(ptr, len)?;
            abi_v3::decode_cdr_joint_state_json(data).map_err(|_| WF_ERR_INVALID_INPUT)
        })
    }
}

/// # Safety
/// Each nonempty input must be readable and immutable in one allocation.
/// Supply separate writable output slots. Free successful results with wf_free_buffer.
#[no_mangle]
pub unsafe extern "C" fn wf_mcap_summary_file(
    path_ptr: *const u8,
    path_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    unsafe {
        ffi_json(out_ptr, out_len, || {
            let raw = ffi_slice(path_ptr, path_len)?;
            if raw.is_empty() {
                return Err(WF_ERR_INVALID_ARG);
            }
            let path = std::str::from_utf8(raw).map_err(|_| WF_ERR_INVALID_ARG)?;
            mcap_summary_file(Path::new(path)).map_err(|_| WF_ERR_INVALID_INPUT)
        })
    }
}

/// # Safety
/// Pass only the original pointer and byte count from a successful JSON call,
/// exactly once, after all readers have finished. Null is a no-op.
#[no_mangle]
pub unsafe extern "C" fn wf_free_buffer(ptr: *mut u8, len: usize) {
    if len != 0 && valid_region(ptr, len) {
        let raw = std::ptr::slice_from_raw_parts_mut(ptr, len);
        unsafe { drop(Box::from_raw(raw)) };
    }
}

/// # Safety
/// The nonempty input must be readable and immutable in one allocation.
/// Supply a separate writable KinematicsStats output.
#[no_mangle]
pub unsafe extern "C" fn wf_audit_kinematics_f64(
    ptr: *const u8,
    byte_len: usize,
    n_frames: usize,
    dim: usize,
    stale_eps: f64,
    out: *mut KinematicsStats,
) -> i32 {
    ffi_status(|| {
        if !valid_region(out, 1) || matrix_bytes(n_frames, dim) != Some(byte_len) {
            return Err(WF_ERR_INVALID_ARG);
        }
        let raw = unsafe { ffi_slice(ptr, byte_len) }?;
        let stats =
            audit_kinematics_f64_bytes(raw, n_frames, dim, stale_eps).map_err(|_| WF_ERR_INVALID_ARG)?;
        unsafe { out.write(stats) };
        Ok(())
    })
}

/// # Safety
/// The nonempty input must be readable and immutable in one allocation.
/// Supply a separate writable output of at least 32 bytes.
#[no_mangle]
pub unsafe extern "C" fn wf_sha256_bytes(ptr: *const u8, len: usize, out32: *mut u8) -> i32 {
    ffi_status(|| {
        if !valid_region(out32, 32) {
            return Err(WF_ERR_INVALID_ARG);
        }
        let data = unsafe { ffi_slice(ptr, len) }?;
        let digest = abi_v3::sha256_bytes(data);
        unsafe { out32.cast::<[u8; 32]>().write(digest) };
        Ok(())
    })
}

/// # Safety
/// The nonempty input must be readable and immutable in one allocation.
/// Supply a separate writable u32 output.
#[no_mangle]
pub unsafe extern "C" fn wf_crc32_bytes(ptr: *const u8, len: usize, out_crc: *mut u32) -> i32 {
    ffi_status(|| {
        if !valid_region(out_crc, 1) {
            return Err(WF_ERR_INVALID_ARG);
        }
        let data = unsafe { ffi_slice(ptr, len) }?;
        unsafe { out_crc.write(crc32_ieee(&[data])) };
        Ok(())
    })
}

fn matrix_bytes(rows: usize, cols: usize) -> Option<usize> {
    rows.checked_mul(cols)?.checked_mul(8)
}

/// # Safety
/// Each nonempty input must be readable and immutable in one allocation.
/// Supply separate writable output slots. Free successful results with wf_free_buffer.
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
    unsafe {
        ffi_json(out_ptr, out_len, || {
            if matrix_bytes(n_frames, dim) != Some(actions_byte_len)
                || matrix_bytes(n_frames, state_dim) != Some(states_byte_len)
                || has_state_len != n_frames
                || orig_idx_len != n_frames
                || episodes_len != n_frames
                || frame_idx_len != n_frames
                || has_frame_idx_len != n_frames
                || timestamps_len != n_frames
                || has_ts_len != n_frames
                || n_frames > isize::MAX as usize / 8
                || n_cont > isize::MAX as usize / 4
                || n_cont > dim
            {
                return Err(WF_ERR_INVALID_ARG);
            }
            abi_v3::lerobot_kinematics_json(
                ffi_slice(actions_ptr, actions_byte_len)?,
                n_frames,
                dim,
                ffi_slice(states_ptr, states_byte_len)?,
                state_dim,
                ffi_slice(has_state_ptr, has_state_len)?,
                ffi_slice(orig_idx_ptr, orig_idx_len)?,
                ffi_slice(episodes_ptr, episodes_len)?,
                ffi_slice(frame_idx_ptr, frame_idx_len)?,
                ffi_slice(has_frame_idx_ptr, has_frame_idx_len)?,
                ffi_slice(timestamps_ptr, timestamps_len)?,
                ffi_slice(has_ts_ptr, has_ts_len)?,
                ffi_slice(cont_idx_ptr, n_cont)?,
                action_unit_scale,
                lerobot_ts_scale,
            )
            .map_err(|_| WF_ERR_INVALID_ARG)
        })
    }
}

/// # Safety
/// Each nonempty input must be readable and immutable in one allocation.
/// Supply separate writable output slots. Free successful results with wf_free_buffer.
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
    unsafe {
        ffi_json(out_ptr, out_len, || {
            if channel_ids_len != schema_kinds_len || channel_ids_len > abi_v3::CHANNEL_COUNT {
                return Err(WF_ERR_INVALID_ARG);
            }
            abi_v3::walk_mcap_chunk_ros2_json(
                ffi_slice(chunk_ptr, chunk_len)?,
                ffi_slice(channel_ids_ptr, channel_ids_len)?,
                ffi_slice(schema_kinds_ptr, schema_kinds_len)?,
                max_messages,
            )
            .map_err(|_| WF_ERR_INVALID_INPUT)
        })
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
    fn ffi_rejects_impossible_ranges_and_clears_outputs() {
        let mut sentinel = 123u8;
        for (ptr, size) in
            [(std::ptr::null(), 1), (&sentinel as *const u8, usize::MAX), (usize::MAX as *const u8, 1)]
        {
            let mut out = &mut sentinel as *mut u8;
            let mut len = 42;
            // The supplied ranges fail structural checks without being borrowed.
            unsafe {
                assert_eq!(wf_count_nonfinite_weights(1, ptr, size), -1);
                assert_eq!(wf_mcap_summary_json(ptr, size, &mut out, &mut len), WF_ERR_INVALID_ARG);
            }
            assert!(out.is_null());
            assert_eq!(len, 0);
        }
        let mut stats = KinematicsStats::default();
        unsafe {
            assert_eq!(
                wf_audit_kinematics_f64(std::ptr::null(), 0, usize::MAX, 8, 0.0, &mut stats),
                WF_ERR_INVALID_ARG
            );
            assert_eq!(wf_audit_kinematics_f64(std::ptr::null(), 0, 0, 8, 0.0, &mut stats), WF_OK);
            assert_eq!(wf_crc32_bytes(std::ptr::null(), 0, std::ptr::null_mut()), WF_ERR_INVALID_ARG);
            assert_eq!(
                wf_sha256_bytes(std::ptr::null(), 0, (usize::MAX - 16) as *mut u8),
                WF_ERR_INVALID_ARG
            );
        }
    }

    #[test]
    fn ffi_typed_regions_require_alignment_and_byte_bounds() {
        let mut storage = [0u64; 8];
        let ptr = storage.as_mut_ptr().cast::<u8>().wrapping_add(1);
        let mut len = 0;
        let mut out = std::ptr::null_mut();
        let kind = [1u8];
        unsafe {
            assert_eq!(wf_crc32_bytes(std::ptr::null(), 0, ptr.cast()), WF_ERR_INVALID_ARG);
            assert_eq!(wf_mcap_summary_json(std::ptr::null(), 0, ptr.cast(), &mut len), WF_ERR_INVALID_ARG);
            assert_eq!(
                wf_walk_mcap_chunk_ros2_json(
                    std::ptr::null(),
                    0,
                    ptr.cast(),
                    1,
                    kind.as_ptr(),
                    1,
                    0,
                    &mut out,
                    &mut len,
                ),
                WF_ERR_INVALID_ARG
            );
            assert_eq!(ffi_slice(storage.as_ptr(), isize::MAX as usize / 8 + 1), Err(WF_ERR_INVALID_ARG));
            assert_eq!(ffi_slice(ptr.cast::<i64>(), 1), Err(WF_ERR_INVALID_ARG));
            assert_eq!(ffi_slice(ptr.cast::<f64>(), 1), Err(WF_ERR_INVALID_ARG));
            assert!(ffi_slice(ptr.cast::<u32>(), 0).unwrap().is_empty());
            let alias = &mut len as *mut usize;
            assert_eq!(wf_mcap_summary_json(std::ptr::null(), 0, alias.cast(), alias), WF_ERR_INVALID_ARG);
        }
    }

    #[test]
    fn ffi_json_owns_exactly_one_buffer_on_success_only() {
        let mut out = std::ptr::null_mut();
        let mut len = 123;
        unsafe {
            assert_eq!(ffi_json(&mut out, &mut len, || panic!("simulated panic")), WF_ERR_INTERNAL_PANIC);
            assert!(out.is_null());
            assert_eq!(len, 0);
            assert_eq!(wf_mcap_summary_file([0xff].as_ptr(), 1, &mut out, &mut len), WF_ERR_INVALID_ARG);
            assert_eq!(
                wf_decode_cdr_joint_state_json(std::ptr::null(), 0, &mut out, &mut len),
                WF_ERR_INVALID_INPUT
            );
            assert!(out.is_null());
            assert_eq!(len, 0);
            let empty = std::ptr::null();
            assert_eq!(
                wf_walk_mcap_chunk_ros2_json(empty, 0, std::ptr::null(), 0, empty, 0, 0, &mut out, &mut len,),
                WF_OK
            );
            assert_eq!(slice::from_raw_parts(out, len), br#"{"records":[]}"#);
            wf_free_buffer(out, len);
            wf_free_buffer(std::ptr::null_mut(), 0);
        }
    }

    #[test]
    fn summary_offsets_must_match_whole_records_of_one_opcode() {
        let mut prefix = MCAP_MAGIC.to_vec();
        prefix.extend(make_header("", ""));
        prefix.extend(mcap_rec(0x0f, &[0; 4]));
        let base = prefix.len() as u64;
        let mut group = mcap_rec(0x80, &[]);
        group.extend(mcap_rec(0x80, &[]));
        group.extend(mcap_rec(0x81, &[]));
        let end = base + group.len() as u64;
        for (start, len, ok) in [
            (base, 18, true),
            (base + 9, 9, true),
            (end, 0, true),
            (base, 27, false),
            (base + 1, 8, false),
            (base, 8, false),
            (0, 0, false),
            (base, u64::MAX, false),
        ] {
            let mut file = prefix.clone();
            file.extend(&group);
            let mut offset = vec![0x80];
            offset.extend(start.to_le_bytes());
            offset.extend(len.to_le_bytes());
            file.extend(mcap_rec(0x0e, &offset));
            for offset in [end, 0] {
                let mut data = file.clone();
                data.extend(make_footer(base, offset, 0));
                data.extend(MCAP_MAGIC);
                assert_eq!(mcap_summary_json(&data).is_ok(), ok, "{start} {len} {offset}");
            }
        }
    }

    #[test]
    fn unsorted_repeated_indexes_match_only_top_level_records() {
        let mut prefix = MCAP_MAGIC.to_vec();
        prefix.extend(make_header("", ""));
        let chunk = mcap_rec(6, &[0; 40]);
        let a = prefix.len() as u64;
        prefix.extend(&chunk);
        let b = prefix.len() as u64;
        prefix.extend(&chunk);
        prefix.extend(mcap_rec(0x0f, &[0; 4]));
        let base = prefix.len() as u64;
        for (last, ok) in [(a, true), (b, true), (a + 1, false)] {
            let mut file = prefix.clone();
            for off in [b, a, last] {
                file.extend(make_chunk_index_valid(0, 10, off, chunk.len() as u64));
            }
            file.extend(make_footer(base, 0, 0));
            file.extend(MCAP_MAGIC);
            assert_eq!(mcap_summary_json(&file).is_ok(), ok);
        }
    }

    #[test]
    fn abi_v3_status_codes_are_stable_and_distinct() {
        assert_eq!(wf_abi_version(), 3);
        assert_eq!(ffi_status(|| Ok(())), 0);
        assert_eq!(ffi_status(|| Err(WF_ERR_INVALID_ARG)), 1);
        assert_eq!(ffi_status(|| Err(WF_ERR_INVALID_INPUT)), 2);
        assert_eq!(ffi_status(|| panic!("test unwind")), 3);
    }

    fn crc_bitwise_step(mut crc: u32, byte: u8) -> u32 {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ if crc & 1 != 0 { 0xedb8_8320 } else { 0 };
        }
        crc
    }

    #[test]
    fn crc_slices_match_independent_bitwise_reference() {
        let data: Vec<u8> = (0..=255).collect();
        let mut crc = u32::MAX;
        for end in 0..=data.len() {
            let (a, b) = data[..end].split_at(end / 2);
            assert_eq!(crc32_ieee(&[a, &[], b]), !crc);
            if let Some(&byte) = data.get(end) {
                crc = crc_bitwise_step(crc, byte);
            }
        }
        assert_eq!(crc32_ieee(&[b"123456789"]), 0xcbf4_3926);
    }

    #[test]
    fn crc_unaligned_blocks_tails_and_large_buffers() {
        assert_eq!(crc32_ieee(&[]), 0);
        assert_eq!(crc32_ieee(&[b"", b""]), 0);
        let data: Vec<u8> = (0..=255).cycle().take((1 << 20) + 63).collect();
        for off in 0..8 {
            let mut crc = u32::MAX;
            for len in 1..=63 {
                let buf = &data[off..off + len];
                crc = crc_bitwise_step(crc, buf[len - 1]);
                assert_eq!(crc32_ieee(&[buf]), !crc, "offset {off}, length {len}");
                for split in 0..=len {
                    assert_eq!(crc32_ieee(&[&buf[..split], &[], &buf[split..]]), !crc);
                }
            }
        }
        // Independent zlib.crc32 values for repeating bytes 0..=255.
        assert_eq!(crc32_ieee(&[&data[..1 << 20]]), 0x04d0_e435);
        assert_eq!(crc32_ieee(&[&data]), 0x4fc8_4ec5);
        assert_eq!(crc32_ieee(&[&data[..7], &data[7..data.len() - 25], &data[data.len() - 25..]]), 0x4fc8_4ec5);
    }

    #[test]
    fn summary_last_statistics_resolves_late_channels_and_exact_json() {
        let mut file = MCAP_MAGIC.to_vec();
        file.extend(make_header("ros2", "測定\n\t\"\\\x08\x0c\r\x1f"));
        file.extend(mcap_rec(0x0f, &[0; 4]));
        let start = file.len() as u64;
        file.extend(make_stats(4, 0, 2, 0, 0, 1, &[(0, 4)]));
        file.extend(make_stats(u64::MAX, 0, 2, 0, 0, 123_456_789, &[
            (u16::MAX, 1), (27, 9), (u16::MAX, u64::MAX),
        ]));
        file.extend(make_channel(u16::MAX, 0, "old", "cdr"));
        file.extend(make_channel(u16::MAX, 0, "/🦀", "cdr"));
        file.extend(make_channel(0, 0, "/other", "cdr"));
        let footer = make_footer(start, 0, 0);
        let crc = crc32_ieee(&[&file[start as usize..], &footer[..25]]);
        file.extend(make_footer(start, 0, crc));
        file.extend(MCAP_MAGIC);
        let expected = mcap_summary_json(&file).unwrap();
        assert_eq!(mcap_summary_reader(&mut Cursor::new(&file), file.len() as u64).unwrap(), expected);
        assert!(expected.contains(r#""library":"測定\n\t\"\\\b\f\r\u001f""#));
        assert!(expected.contains(r#""duration_s":0.123457"#));
        assert!(expected.ends_with(concat!(
            r#""channels":[{"id":0,"topic":"/other","schema_id":0,"schema":"","encoding":"cdr","message_count":0},"#,
            r#"{"id":65535,"topic":"/🦀","schema_id":0,"schema":"","encoding":"cdr","message_count":18446744073709551615}]}"#
        )));
        file[start as usize + 10] ^= 0x80;
        assert_eq!(mcap_summary_json(&file), Err("MCAP v0 Summary CRC32 mismatch"));
        assert_eq!(mcap_summary_reader(&mut Cursor::new(&file), file.len() as u64), mcap_summary_json(&file));
    }

    #[test]
    fn ieee_exponent_boundaries_and_partial_weights() {
        // Every exponent with both signs, and zero, signaling and full mantissas.
        for sign in [0u64, 1] {
            for exp in 0..=0x7ffu64 {
                for fraction in [0, 1, (1 << 52) - 1] {
                    let bits = (sign << 63) | (exp << 52) | fraction;
                    let value = f64::from_bits(bits);
                    let bytes = bits.to_le_bytes();
                    for dtype in [11, 15] {
                        assert_eq!(count_nonfinite_weights(dtype, &bytes), usize::from(!value.is_finite()));
                        assert_eq!(count_nonfinite_weights(dtype, &bytes[..7]), 0);
                    }
                }
            }
            for exp in 0..=0xffu32 {
                for fraction in [0, 1, (1 << 23) - 1] {
                    let bits = ((sign as u32) << 31) | (exp << 23) | fraction;
                    let value = f32::from_bits(bits);
                    let bytes = bits.to_le_bytes();
                    for dtype in [1, 14] {
                        assert_eq!(count_nonfinite_weights(dtype, &bytes), usize::from(!value.is_finite()));
                        assert_eq!(count_nonfinite_weights(dtype, &bytes[..3]), 0);
                    }
                }
            }
        }
        for word in 0..=u16::MAX {
            let bytes = word.to_le_bytes();
            assert_eq!(count_nonfinite_weights(10, &bytes), usize::from((word >> 10) & 31 == 31));
            let bf = f32::from_bits(u32::from(word) << 16);
            assert_eq!(count_nonfinite_weights(16, &bytes), usize::from(!bf.is_finite()));
        }
    }

    #[test]
    fn matrix_boundaries_and_invalid_row_resets() {
        for (rows, cols) in [(0, usize::MAX), (usize::MAX, 0), (0, 0)] {
            assert_eq!(audit_kinematics_f64_bytes(&[], rows, cols, 0.0), Ok(KinematicsStats::default()));
        }
        for rows in [usize::MAX, usize::MAX / 8, isize::MAX as usize / 8 + 1] {
            assert!(audit_kinematics_f64_bytes(&[], rows, 1, 0.0).is_err());
        }
        let mut values = vec![-0.0; 5];
        values.extend([f64::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0, f64::from_bits(1)]);
        let mut unaligned = vec![0xff];
        unaligned.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        let stats = audit_kinematics_f64_bytes(&unaligned[1..], values.len(), 1, 0.0).unwrap();
        assert_eq!(stats, audit_kinematics_f64(&values, values.len(), 1, 0.0));
        assert_eq!(stats.nonfinite_count, 1);
        assert_eq!(stats.stale_runs, 2);
        assert_eq!(stats.duplicate_pairs, 8);
        assert_eq!(stats.valid_pairs, 9);
        assert_eq!(stats.max_step_l2.to_bits(), 1);
        let overflowing_norm = audit_kinematics_f64(&[0.0, 0.0, f64::MAX, f64::MAX], 2, 2, f64::INFINITY);
        assert_eq!(overflowing_norm.overflow_pairs, 1);
    }

    #[test]
    fn summary_and_no_summary_scans_bound_dense_records() {
        let private = mcap_rec(0x80, &[]);
        for summary in [false, true] {
            let mut file = MCAP_MAGIC.to_vec();
            file.extend(make_header("", ""));
            let data_end = mcap_rec(0x0f, &[0; 4]);
            let base = if summary {
                file.extend(&data_end);
                file.len() as u64
            } else {
                0
            };
            let cap = if summary { MAX_SUMMARY_RECORDS } else { MAX_DATA_RECORDS };
            file.extend(private.repeat(cap + 1));
            if !summary {
                file.extend(&data_end);
            }
            file.extend(make_footer(base, 0, 0));
            file.extend(MCAP_MAGIC);
            assert!(mcap_summary_json(&file).unwrap_err().contains("record limit"));
            // Remove one whole private record to hit the inclusive limit.
            let first = MCAP_MAGIC.len() + make_header("", "").len()
                + if summary { data_end.len() } else { 0 };
            file.drain(first..first + private.len());
            assert!(mcap_summary_json(&file).is_ok());
        }
    }

    #[test]
    fn summary_rejects_malformed_utf8_and_every_truncated_prefix() {
        let mut data = MCAP_MAGIC.to_vec();
        data.extend(make_header("ros2", "語"));
        data.extend(mcap_rec(0x0f, &[0; 4]));
        let start = data.len() as u64;
        data.extend(make_channel(1, 0, "/topic", "cdr"));
        data.extend(make_footer(start, 0, 0));
        data.extend(MCAP_MAGIC);
        assert!(mcap_summary_json(&data).is_ok());
        for n in 0..data.len() {
            assert!(mcap_summary_json(&data[..n]).is_err(), "prefix {n}");
        }
        for idx in [21, start as usize + 17] {
            let mut bad = data.clone();
            bad[idx] = 0xff;
            assert_eq!(mcap_summary_json(&bad), Err("Invalid UTF-8 in MCAP string field"));
        }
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
