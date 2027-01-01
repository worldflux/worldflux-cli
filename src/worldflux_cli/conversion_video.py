"""Optional exact decoded-video verification with no RGB conversion or frame sampling."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import io
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .conversion import Dataset, Evidence, Record

from .delivery import MAX_ROWS
from .mcap_parser import DecodeLimitError, UnsupportedCompressionError

# 8-bit, software-decoded planar or packed layouts. Padding is not part of the image.
_PLANES = {
    "gray": 1,
    "yuv420p": 3,
    "yuvj420p": 3,
    "yuvj422p": 3,
    "yuvj444p": 3,
    "yuv422p": 3,
    "yuv444p": 3,
    "gbrp": 3,
    "rgb24": 1,
    "bgr24": 1,
}
MAX_PIXELS = 4096 * 2160
MAX_DECODED = 4 * 1024**3


@dataclass(frozen=True)
class Picture:
    pts_ns: Fraction
    digest: bytes


@dataclass
class VideoBudget:
    remaining_bytes: int = MAX_DECODED
    remaining_frames: int = MAX_ROWS


def _active_digest(frame, aspect, budget: VideoBudget) -> bytes:
    fmt = frame.format.name
    if fmt not in _PLANES or len(frame.planes) != _PLANES[fmt]:
        raise UnsupportedCompressionError("Unsupported pixel layout.")
    if (frame.width <= 0 or frame.height <= 0 or frame.width * frame.height > MAX_PIXELS
            or budget.remaining_frames <= 0):
        raise DecodeLimitError("Video decode budget exceeded.")
    budget.remaining_frames -= 1
    # Normalize the legacy full-range pixel format without hiding display changes.
    full_range = fmt.startswith("yuvj")
    pixel_format = fmt.replace("yuvj", "yuv")
    display = (
        2 if full_range else frame.color_range,
        frame.colorspace,
        getattr(frame, "color_primaries", None),
        getattr(frame, "color_trc", None),
        getattr(frame, "rotation", None),
        str(aspect or 1),
    )
    digest = hashlib.sha256(
        f"{pixel_format}:{frame.width}:{frame.height}:{display}:".encode("ascii")
    )
    for index, plane in enumerate(frame.planes):
        # A short chroma plane could otherwise omit active pixels from a digest.
        chroma = index > 0 and pixel_format in ("yuv420p", "yuv422p")
        expected_width = (frame.width + 1) // 2 if chroma else frame.width
        expected_height = (frame.height + 1) // 2 if chroma and pixel_format == "yuv420p" else frame.height
        if plane.width != expected_width or plane.height != expected_height:
            raise ValueError("Unexpected video plane dimensions.")
        view = memoryview(plane)
        width = plane.width * (3 if fmt in ("rgb24", "bgr24") else 1)
        stride = plane.line_size
        if stride < width or len(view) < stride * plane.height:
            raise ValueError("Unsupported stride.")
        budget.remaining_bytes -= width * plane.height
        if budget.remaining_bytes < 0:
            raise DecodeLimitError("Video byte budget exceeded.")
        if stride == width:
            digest.update(view[: stride * plane.height])
        else:
            for y in range(plane.height):
                digest.update(view[y * stride : y * stride + width])
    return digest.digest()


def decode_clip(raw: bytes, budget: VideoBudget) -> list[Picture]:
    try:
        import av
    except ImportError as exc:
        raise UnsupportedCompressionError("Install worldflux-cli[video].") from exc
    result = []
    try:
        # Explicit MOV/MP4 demuxer and in-memory input; never open referenced paths.
        with av.open(
            io.BytesIO(raw),
            mode="r",
            format="mov",
            options={
                "enable_drefs": "0",
                "use_absolute_path": "0",
                "protocol_whitelist": "pipe",
                "max_pixels": str(MAX_PIXELS),
            },
        ) as container:
            if len(container.streams.video) != 1:
                raise ValueError("Exactly one video track per clip is required.")
            stream = container.streams.video[0]
            decoder = stream.codec_context
            if decoder.width * decoder.height > MAX_PIXELS:
                raise DecodeLimitError("Unsupported frame dimensions.")
            decoder.thread_count = 1
            decoder.options = {"err_detect": "explode", "max_pixels": str(MAX_PIXELS)}
            for frame in container.decode(stream):
                if (
                    frame.pts is None
                    or not frame.time_base
                    or frame.time_base <= 0
                    or frame.is_corrupt
                ):
                    raise ValueError("Missing PTS or corrupt picture.")
                pts = Fraction(frame.pts) * frame.time_base * 1_000_000_000
                if result and pts <= result[-1].pts_ns:
                    raise ValueError("Non-increasing video PTS.")
                aspect = (
                    stream.sample_aspect_ratio
                    or getattr(frame, "sample_aspect_ratio", None)
                    or getattr(decoder, "sample_aspect_ratio", None)
                )
                result.append(Picture(pts, _active_digest(frame, aspect, budget)))
    except av.FFmpegError as exc:
        raise ValueError("Video not decodable.") from exc
    if not result:
        raise ValueError("No video frames.")
    return result


def check_cameras(a: Dataset, b: Dataset, doc: Record, ev: Evidence) -> int:
    """Each ordered clip packs whole episodes. Align against the supplied timeline, not nearest PTS."""
    total = 0
    for camera, plan in sorted(doc.get("cameras", {}).items()):
        if any(name not in ds.clips for ds in (a, b) for name in plan[ds.side]):
            continue
        sides = []
        for dataset in (a, b):
            keys = sorted(dataset.frames)
            pos = 0
            decoded: dict[tuple[int, int], tuple[bytes, str, int]] = {}
            overflow = False
            for name in plan[dataset.side]:
                if overflow:
                    break
                for offset, picture in enumerate(dataset.clips[name]):
                    if pos >= len(keys):
                        overflow = True
                        ev.add(
                            "EXTRA_PICTURE",
                            camera=camera,
                            side=dataset.side,
                            file=name,
                            offset=offset,
                        )
                        break
                    ep, idx = keys[pos]
                    if offset == 0 and pos > 0 and keys[pos - 1][0] == ep:
                        ev.add(
                            "CLIP_SPLITS_EPISODE",
                            camera=camera,
                            side=dataset.side,
                            file=name,
                            episode=ep,
                            frame=idx,
                        )
                    if not offset or keys[pos - 1][0] != ep:
                        origin = picture.pts_ns
                        first = dataset.frames[ep, idx].ns
                    delta = abs(
                        (picture.pts_ns - origin) - Fraction(dataset.frames[ep, idx].ns - first)
                    )
                    if delta > doc["time_atol_ns"]:
                        ev.add(
                            "VIDEO_TIME",
                            camera=camera,
                            side=dataset.side,
                            episode=ep,
                            frame=idx,
                            file=name,
                            offset=offset,
                            error_ns=str(delta),
                        )
                    decoded[ep, idx] = (picture.digest, name, offset)
                    pos += 1
            if pos < len(keys):
                ep, idx = keys[pos]
                ev.add(
                    "MISSING_PICTURES",
                    camera=camera,
                    side=dataset.side,
                    episode=ep,
                    frame=idx,
                    count=len(keys) - pos,
                )
            sides.append(decoded)
        left, right = sides
        for ep, idx in sorted(left.keys() & right.keys()):
            total += 1
            x, y = left[ep, idx], right[ep, idx]
            if x[0] != y[0]:
                ev.add(
                    "PICTURE_CHANGED",
                    camera=camera,
                    episode=ep,
                    frame=idx,
                    source_file=x[1],
                    source_offset=x[2],
                    target_file=y[1],
                    target_offset=y[2],
                )
    return total
