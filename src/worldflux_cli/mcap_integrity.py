"""Validate MCAP v0 framing and indexes as telemetry records are decoded.

Offsets in the file are absolute. Offsets in Message Index records are relative
to the beginning of the uncompressed chunk. Unknown extension fields follow
the known fields and aren't included when comparing repeated definitions.
https://mcap.dev/spec
"""

from __future__ import annotations

from collections import Counter
import hashlib
import struct
import zlib

MCAP_MAGIC = b"\x89MCAP0\r\n"
OP_HEADER = 0x01
OP_FOOTER = 0x02
OP_SCHEMA = 0x03
OP_CHANNEL = 0x04
OP_MESSAGE = 0x05
OP_CHUNK = 0x06
OP_MESSAGE_INDEX = 0x07
OP_CHUNK_INDEX = 0x08
OP_ATTACHMENT = 0x09
OP_ATTACHMENT_INDEX = 0x0A
OP_STATISTICS = 0x0B
OP_METADATA = 0x0C
OP_METADATA_INDEX = 0x0D
OP_SUMMARY_OFFSET = 0x0E
OP_DATA_END = 0x0F
_LEGACY_WRITERS = {b"worldflux-mcap", b"worldflux-cli", b"worldflux-mutation-bench"}


def _require(valid: bool, detail: str, at: int) -> None:
    if not valid:
        raise ValueError(f"MCAP {detail} at byte {at}.")


def _field(buf: memoryview, pos: int, at: int, width: int = 4) -> tuple[memoryview, int]:
    _require(pos + width <= len(buf), "truncated length prefix", at)
    size = struct.unpack_from("<I" if width == 4 else "<Q", buf, pos)[0]
    start = pos + width
    end = start + size
    _require(end <= len(buf), "field exceeds record length", at)
    return buf[start:end], end


def _check_map(buf: memoryview, at: int) -> None:
    pos = 0
    while pos < len(buf):
        _, pos = _field(buf, pos, at)
        _, pos = _field(buf, pos, at)


def _counts(buf: memoryview, at: int) -> dict[int, int]:
    _require(len(buf) % 10 == 0 and len(buf) <= 65536 * 10, "invalid channel map length", at)
    result = dict(struct.iter_unpack("<HQ", buf))
    _require(len(result) * 10 == len(buf), "duplicate channel key", at)
    return result


def _check_crc(buf: memoryview, expected: int, name: str, at: int) -> None:
    if expected:
        actual = zlib.crc32(buf)
        if actual != expected:
            raise ValueError(
                f"MCAP {name} CRC32 mismatch at byte {at}. "
                f"Expected {expected:08x}, calculated {actual:08x}."
            )


class McapIntegrity:
    """One file, one scan. Hold at most one decompressed chunk for index checks."""

    def __init__(self, raw: bytes) -> None:
        if not (raw.startswith(MCAP_MAGIC) and raw.endswith(MCAP_MAGIC)):
            raise ValueError("Expected MCAP v0 magic at both ends of the file.")
        self.raw = memoryview(raw)
        self.end = len(raw) - len(MCAP_MAGIC)
        self.legacy = False
        self._old_writer = False
        self._summary = 0
        self._offsets = 0
        self._groups: dict[int, tuple[int, int]] = {}
        self._footer = False
        self._schemas: dict[int, bytes] = {}
        self._channels: dict[int, bytes] = {}
        self._summary_schemas: dict[int, bytes] = {}
        self._summary_channels: dict[int, bytes] = {}
        self._messages: Counter[int] = Counter()
        self._first = (1 << 64) - 1
        self._last = 0
        self._chunks: set[int] = set()
        self._attachments: set[int] = set()
        self._metadata: set[int] = set()
        self._indexed: set[int] = set()
        self._index_next = 0
        self._chunk = memoryview(b"")
        self._starts = bytearray()
        self._remaining: Counter[int] = Counter()

    def begin_chunk(self, data: bytes) -> None:
        if self._index_next:
            self._chunk = memoryview(data)
            # One bit per byte marks actual record boundaries. Never allocate
            # per-message Python objects based on an untrusted index count.
            self._starts = bytearray((len(data) + 7) // 8)

    def accept(self, op: int, payload: memoryview, at: int, *, nested: bool) -> bool:
        """Return true only for data records that the telemetry decoder should see."""
        if nested:
            if op == OP_CHUNK:
                raise ValueError("Nested MCAP chunk is invalid.")
            if op not in (OP_SCHEMA, OP_CHANNEL, OP_MESSAGE) and op <= OP_DATA_END:
                raise ValueError(f"Invalid MCAP record 0x{op:02x} inside a chunk at byte {at}.")
        else:
            if self._index_next and op != OP_MESSAGE_INDEX:
                _require(not self._remaining, "incomplete Message Index", at)
                self._index_next = 0
                self._chunk = memoryview(b"")
                self._starts = bytearray()
            following = at + 9 + len(payload)
            _require((at == 8) == (op == OP_HEADER), "expected one initial Header", at)
            if op == OP_HEADER:
                _, pos = _field(payload, 0, at)
                library, _ = _field(payload, pos, at)
                self._old_writer = len(library) <= 32 and bytes(library) in _LEGACY_WRITERS
                return False
            if op == OP_FOOTER:
                self._check_footer(payload, at, following)
                return False
            if self._summary:
                self._check_summary(op, payload, at, following)
                return False
            # Early WorldFlux writers emitted a zero-length-index sentinel in
            # place of Data End. Restrict compatibility to their exact trailer.
            if (
                self._old_writer
                and op == OP_CHUNK_INDEX
                and payload == bytes(4)
                and self.raw[following : self.end] == struct.pack("<BQ", OP_FOOTER, 20) + bytes(20)
            ):
                self.legacy = True
                op = OP_DATA_END
            if op == OP_DATA_END:
                _require(len(payload) == 4, "invalid Data End length", at)
                _check_crc(self.raw[:at], struct.unpack_from("<I", payload)[0], "data", at)
                self._summary = following
                return False
            if op == OP_CHUNK:
                self._chunks.add(at)
                if following < self.end and self.raw[following] == OP_MESSAGE_INDEX:
                    self._index_next = following
                return True
            if op == OP_MESSAGE_INDEX:
                self._check_message_index(payload, at, following)
                return False
            if op == OP_ATTACHMENT:
                _, pos = _field(payload, 16, at)
                _, pos = _field(payload, pos, at)
                _, pos = _field(payload, pos, at, 8)
                _require(pos + 4 <= len(payload), "truncated attachment CRC32", at)
                _check_crc(
                    payload[:pos], struct.unpack_from("<I", payload, pos)[0], "attachment", at
                )
                self._attachments.add(at)
                return False
            if op == OP_METADATA:
                _, pos = _field(payload, 0, at)
                entries, _ = _field(payload, pos, at)
                _check_map(entries, at)
                self._metadata.add(at)
                return False
            if op not in (OP_SCHEMA, OP_CHANNEL, OP_MESSAGE) and op <= OP_DATA_END:
                raise ValueError(f"Unexpected MCAP record 0x{op:02x} in data at byte {at}.")

        if op in (OP_CHANNEL, OP_SCHEMA):
            return self._definition(op, payload, at)
        if op == OP_MESSAGE:
            _require(len(payload) >= 22, "truncated Message", at)
            channel, _, stamp = struct.unpack_from("<HIQ", payload)
            _require(
                channel in self._channels, f"Message references undeclared channel {channel}", at
            )
            self._messages[channel] += 1
            self._first = min(self._first, stamp)
            self._last = max(self._last, stamp)
            if nested and self._index_next:
                self._starts[at >> 3] |= 1 << (at & 7)
                self._remaining[channel] += 1
            return True
        return False

    def _definition(self, op: int, payload: memoryview, at: int) -> bool:
        schema = op == OP_SCHEMA
        kind = "schema" if schema else "channel"
        _require(len(payload) >= 4, f"truncated {kind}", at)
        identifier = struct.unpack_from("<H", payload)[0]
        if schema and identifier == 0:
            return False  # The v0 spec reserves schema zero for schemaless data.
        if not schema:
            ref = struct.unpack_from("<H", payload, 2)[0]
            _require(
                not ref
                or ref in self._schemas
                or (self._summary and ref in self._summary_schemas),
                f"channel references undeclared schema {ref}",
                at,
            )
        _, pos = _field(payload, 2 if schema else 4, at)
        _, pos = _field(payload, pos, at)
        fields, pos = _field(payload, pos, at)
        if not schema:
            _check_map(fields, at)
        digest = hashlib.sha256(payload[:pos]).digest()
        data_defs = self._schemas if schema else self._channels
        if self._summary:
            # MCAP v0 permits Summary-section Schema/Channel records for 0-message topics
            # (emitted routinely by `ros2 bag record -a`). Preserve strict conflict checks
            # against data definitions and disallow summary-only channels that had messages.
            sum_defs = self._summary_schemas if schema else self._summary_channels
            if identifier in data_defs:
                if data_defs[identifier] != digest:
                    raise ValueError(
                        f"Conflicting MCAP {kind} definition for ID {identifier} at byte {at}."
                    )
                sum_defs.setdefault(identifier, digest)
            else:
                if not schema:
                    _require(self._messages[identifier] == 0, f"unknown summary {kind}", at)
                if sum_defs.setdefault(identifier, digest) != digest:
                    raise ValueError(
                        f"Conflicting MCAP {kind} definition for ID {identifier} at byte {at}."
                    )
        else:
            if data_defs.setdefault(identifier, digest) != digest:
                raise ValueError(
                    f"Conflicting MCAP {kind} definition for ID {identifier} at byte {at}."
                )
        return True

    def _check_message_index(self, payload: memoryview, at: int, following: int) -> None:
        _require(at == self._index_next, "Message Index without preceding chunk", at)
        entries, _ = _field(payload, 2, at)
        channel = struct.unpack_from("<H", payload)[0]
        count = self._remaining.pop(channel, 0)
        _require(count > 0 and len(entries) == 16 * count, "Message Index count mismatch", at)
        for stamp, off in struct.iter_unpack("<QQ", entries):
            mask = 1 << (off & 7)
            _require(
                off < len(self._chunk) and bool(self._starts[off >> 3] & mask),
                "invalid or repeated Message Index offset",
                at,
            )
            self._starts[off >> 3] ^= mask
            actual, _, log = struct.unpack_from("<HIQ", self._chunk, off + 9)
            _require((actual, log) == (channel, stamp), "Message Index channel/time mismatch", at)
        self._index_next = following

    def _check_summary(self, op: int, payload: memoryview, at: int, following: int) -> None:
        if op == OP_SUMMARY_OFFSET:
            self._offsets = self._offsets or at
            _require(len(payload) >= 17, "truncated Summary Offset", at)
            group, start, length = struct.unpack_from("<BQQ", payload)
            if length:
                _require(
                    self._groups.get(group) == (start, start + length),
                    "Summary Offset does not match its group",
                    at,
                )
            else:
                _require(self._summary <= start <= self._offsets, "invalid empty summary group", at)
            return
        _require(not self._offsets, "summary record after Summary Offset section", at)
        start, previous = self._groups.get(op, (at, at))
        _require(previous == at, "unordered summary group", at)
        self._groups[op] = start, following
        if op in (OP_SCHEMA, OP_CHANNEL):
            self._definition(op, payload, at)
        elif op == OP_STATISTICS:
            _require(start == at and len(payload) >= 46, "duplicate or truncated Statistics", at)
            (
                msg_count,
                schema_count,
                channel_count,
                att_count,
                meta_count,
                chunk_count,
                first_ts,
                last_ts,
            ) = struct.unpack_from("<QHIIIIQQ", payload)
            all_schemas = self._schemas.keys() | self._summary_schemas.keys()
            all_channels = self._channels.keys() | self._summary_channels.keys()
            _require(
                (msg_count, att_count, meta_count, chunk_count, first_ts, last_ts)
                == (
                    sum(self._messages.values()),
                    len(self._attachments),
                    len(self._metadata),
                    len(self._chunks),
                    self._first if self._messages else 0,
                    self._last,
                )
                and schema_count in (len(self._schemas), len(all_schemas))
                and channel_count in (len(self._channels), len(all_channels)),
                "Statistics disagree with data records",
                at,
            )
            entries, _ = _field(payload, 42, at)
            if entries:
                reported = _counts(entries, at)
                nonzero_reported = {k: v for k, v in reported.items() if v > 0}
                _require(
                    reported.keys() <= all_channels
                    and Counter(nonzero_reported) == self._messages,
                    "Statistics channel counts disagree with messages",
                    at,
                )
        elif op in (OP_CHUNK_INDEX, OP_ATTACHMENT_INDEX, OP_METADATA_INDEX):
            self._check_index(op, payload, at)
        elif op <= OP_DATA_END:
            raise ValueError(f"Unexpected MCAP record 0x{op:02x} after Data End at byte {at}.")

    def _check_index(self, op: int, payload: memoryview, at: int) -> None:
        target = {
            OP_CHUNK_INDEX: self._chunks,
            OP_ATTACHMENT_INDEX: self._attachments,
            OP_METADATA_INDEX: self._metadata,
        }[op]
        cursor = 16 if op == OP_CHUNK_INDEX else 0
        _require(len(payload) >= cursor + 16, "truncated index", at)
        off, length = struct.unpack_from("<QQ", payload, cursor)
        _require(off in target and off not in self._indexed, "invalid or repeated index offset", at)
        self._indexed.add(off)
        _require(
            length == struct.unpack_from("<Q", self.raw, off + 1)[0] + 9,
            "index length disagrees with record",
            at,
        )
        original = self.raw[off + 9 : off + length]
        if op == OP_METADATA_INDEX:
            name, _ = _field(payload, 16, at)
            _require(_field(original, 0, off)[0] == name, "Metadata Index name mismatch", at)
        elif op == OP_ATTACHMENT_INDEX:
            name, pos = _field(payload, 40, at)
            mime, _ = _field(payload, pos, at)
            actual_name, pos = _field(original, 16, off)
            actual_mime, pos = _field(original, pos, off)
            _require(
                payload[16:32] == original[:16]
                and payload[32:40] == original[pos : pos + 8]
                and name == actual_name
                and mime == actual_mime,
                "Attachment Index mismatch",
                at,
            )
        else:
            entries, pos = _field(payload, 32, at)
            codec, sizes = _field(payload, pos + 8, at)
            actual_codec, data = _field(original, 28, off)
            _require(
                payload[:16] == original[:16]
                and codec == actual_codec
                and payload[sizes : sizes + 8] == original[data : data + 8]
                and payload[sizes + 8 : sizes + 16] == original[16:24],
                "Chunk Index mismatch",
                at,
            )
            offsets = _counts(entries, at)
            end = off + length
            while self.raw[end] == OP_MESSAGE_INDEX:
                size, channel = struct.unpack_from("<QH", self.raw, end + 1)
                _require(
                    offsets.pop(channel, None) == end, "Chunk Index message offset mismatch", at
                )
                end += size + 9
            _require(
                not offsets and struct.unpack_from("<Q", payload, pos)[0] == end - off - length,
                "Chunk Index message index length mismatch",
                at,
            )

    def _check_footer(self, payload: memoryview, at: int, following: int) -> None:
        _require(bool(self._summary), "missing Data End before Footer", at)
        _require(following == self.end and len(payload) == 20, "invalid Footer", at)
        summary, offsets, crc = struct.unpack_from("<QQI", payload)
        _require(
            summary == (self._summary if self._summary != at else 0),
            "Footer summary start does not match Data End",
            at,
        )
        _require(offsets == self._offsets, "Footer summary offset start mismatch", at)
        _check_crc(self.raw[self._summary : following - 4], crc, "summary", at)
        self._footer = True

    def finish(self) -> None:
        if not self._footer:
            raise ValueError(f"Missing MCAP Footer at byte {self.end}.")
