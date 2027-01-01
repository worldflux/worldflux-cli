"""End-to-end controls for keyed trajectories, source adapters and receipt binding."""

import hashlib
import json
from pathlib import Path
import runpy
import sys

import pytest

from worldflux_cli import conversion as c
from worldflux_cli.cli import run_cli

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
GEN = runpy.run_path(str(EXAMPLES / "conversion_cases.py"))
save = GEN["save"]
rows = GEN["rows"]


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf8")
    return path


def fixture(root):
    root.mkdir(parents=True, exist_ok=True)
    GEN["build"](root / "controls")
    return root / "controls"


def execute(src, dst, contract, *extras):
    return run_cli(
        ["verify-conversion", str(src), str(dst), "--contract", str(contract), *map(str, extras)]
    )


@pytest.mark.parametrize(
    "case,reason",
    [
        ("base", None),
        ("move", None),
        ("1ns", "TIME_SHIFT"),
        ("duplicate", "DUPLICATE_KEY"),
        ("frame", "MISSING_FRAME"),
        ("episode", "MISSING_FRAME"),
        ("extra", "EXTRA_FRAME"),
        ("state", "STATE_DRIFT"),
        ("swap", "ACTION_DRIFT"),
        ("dim", "DIMENSION"),
        ("task", "TASK_INDEX"),
        ("gap", "FRAME_GAP"),
        ("clock", "CLOCK_ORDER"),
        ("initial", "FRAME_GAP"),
        ("sentinel", "INVALID_INPUT"),
        ("float_index", "INVALID_INPUT"),
        ("nan", "INVALID_INPUT"),
        ("clock_mix", "INVALID_INPUT"),
        ("nanoseconds", None),
        ("tolerance", None),
        ("state_tol", None),
        ("relative", None),
        ("action_tol", None),
        ("parquet", None),
        ("parquet_error", "ACTION_DRIFT"),
    ],
)
def test_controls(tmp_path, case, reason, capsys):
    base = fixture(tmp_path)
    src = base / "source"
    dst = base / "candidate.jsonl"
    config = dict(GEN["RULES"])
    data = rows()
    if case == "move":
        data = data[6:] + data[:6]
    if case == "1ns":
        data[4]["timestamp_ns"] += 1
    if case == "duplicate":
        data.append(data[7])
    if case == "frame":
        data.pop(2)
    if case == "episode":
        data = data[6:]
    if case == "extra":
        data.append(dict(data[-1], frame_index=6, timestamp_ns=data[-1]["timestamp_ns"] + 1))
    if case == "state":
        data[7]["observation.state"][1] += 1
    if case == "swap":
        data[5]["action"].reverse()
    if case == "dim":
        data[0]["action"].pop()
    if case == "task":
        data[2]["task_index"] = 7
    if case == "gap":
        data[-1]["frame_index"] = 7
    if case == "clock":
        data[2]["timestamp_ns"] = data[1]["timestamp_ns"]
    if case == "initial":
        data.pop(0)
    if case == "sentinel":
        data[1]["action"] = [True, 1]
    if case == "float_index":
        data[0]["frame_index"] = 0.5
    if case == "nan":
        data[1]["action"][0] = float("nan")
    if case == "clock_mix":
        data[1]["timestamp"] = 1
    if case == "relative":
        config["clock"] = "episode_relative"
        for row in data:
            row["timestamp_ns"] -= GEN["EPOCH"]
    if case == "tolerance":
        config["time_atol_ns"] = 1
        data[3]["timestamp_ns"] += 1
    if case == "state_tol":
        config["state_atol"] = 0.125
        data[4]["observation.state"][0] += 0.125
    if case == "action_tol":
        config["action_atol"] = 0.25
        data[4]["action"][0] += 0.25
    if case.startswith("parquet"):
        pa = pytest.importorskip("pyarrow")
        pq = pytest.importorskip("pyarrow.parquet")
        if case == "parquet_error":
            data[2]["action"][1] += 1
        dst = dst.with_suffix(".parquet")
        pq.write_table(pa.Table.from_pylist(data), dst)
    else:
        save(dst, data)
    if case == "nanoseconds":
        import re

        text = dst.read_text()
        text = re.sub(
            r'"timestamp_ns": (\d+)', lambda m: '"timestamp": ' + m[1][:-9] + "." + m[1][-9:], text
        )
        dst.write_text(text)
    policy = write(base / "policy.json", config)

    code = 0 if not reason else 3 if reason == "INVALID_INPUT" else 1
    assert execute(src, dst, policy, "--format", "json") == code
    result = json.loads(capsys.readouterr().out)
    assert result["verdict"] == {0: "MATCH", 1: "MISMATCH", 3: "INCOMPLETE"}[code]
    if reason:
        assert result["counts"][reason] >= 1
    if case == "1ns":
        assert result["summary"]["max_abs_error"]["time_ns"] == "1"
    if case == "swap":
        assert result["findings"][0]["frame"] == 5
    if case == "nan":
        assert result["findings"][0]["row"] == 1
    if not code:
        assert result["summary"]["matched_keys"] == 12
        assert result == c.verify_conversion(src, dst, policy)


@pytest.mark.parametrize(
    "change,issue",
    [
        ({}, None),
        ({"chunk": True}, None),
        ({"skew": 2_000_001}, "PAIR_SKEW"),
        ({"drop": True}, "UNPAIRED_MESSAGES"),
        ({"swap": True}, "JOINT_ORDER"),
        ({"duplicate": True}, "MULTIPLE_CHANNELS"),
        ({"empty": True}, "NO_JOINT_SAMPLES"),
    ],
)
def test_mcap_original_messages(tmp_path, change, issue):
    base = fixture(tmp_path)
    path = base / "robot.mcap"
    path.write_bytes(GEN["mcap"](**change))
    r = c.verify_conversion(path, base / "robot.jsonl", base / "ros.json")
    assert r["exit_code"] == (3 if issue else 0)
    if issue:
        assert r["counts"].keys() == {issue}
    else:
        assert r["summary"]["matched_keys"] == 6


def test_acceptance_and_clobber_guard(tmp_path, capsys, monkeypatch):
    root = tmp_path / "lot"
    data = []
    for i in range(40):
        data.append(
            {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": i / 30,
                "action": [i / 90],
                "observation.state": [i / 90],
            }
        )
    file = root / "part.jsonl"
    save(file, data)
    src = tmp_path / "source.jsonl"
    save(src, data)
    inventory = tmp_path / "inventory.json"
    prior = tmp_path / "acceptance.json"
    policy = write(tmp_path / "policy.json", GEN["RULES"])
    assert (
        run_cli(
            ["delivery-manifest", str(root), "--out", str(inventory), "--delivery-id", "arm-017"]
        )
        == 0
    )
    assert (
        run_cli(
            [
                "accept",
                str(root),
                "--manifest",
                str(inventory),
                "--requirements",
                str(EXAMPLES / "delivery-trajectory.json"),
                "--json",
                str(prior),
            ]
        )
        == 0
    )
    report = tmp_path / "result.json"
    args = [src, root, policy, "--acceptance", prior, "--json", report]
    assert execute(*args) == 0
    got = json.loads(report.read_bytes())
    assert got["target_acceptance_sha256"] == json.loads(prior.read_bytes())["report_sha256"]
    before = prior.read_bytes()
    for path in [file, src, prior, policy, root / "new.html", report]:
        assert execute(*args, "--report", path) == 2
    assert prior.read_bytes() == before and not (root / "new.html").exists()
    assert execute(src, src, policy) == 2
    assert execute(root, file, policy) == 2
    write(prior, {**json.loads(before), "verdict": "REJECT"})
    assert execute(*args) == 2
    prior.write_bytes(before)
    save(file, data[:-1])
    assert execute(*args) == 2
    assert "inventory" in capsys.readouterr().err


@pytest.mark.parametrize(
    "patch",
    [
        {"clock": "auto"},
        {"action_atol": -1},
        {"action_atol": True},
        {"state_atol": float("inf")},
        {"time_atol_ns": -1},
        {"time_atol_ns": "1"},
        {"unknown": 1},
        {"cameras": {"bad": {}}},
        {"cameras": {"cam": {"source": ["../file.mp4"], "target": ["videos/file.mp4"]}}},
        {"mcap_source": GEN["JOINTS"], "cameras": {"front": {}}},
    ],
)
def test_bad_contract(tmp_path, patch):
    base = fixture(tmp_path)
    p = write(tmp_path / "bad.json", {**GEN["RULES"], **patch})
    assert execute(base / "source", base / "target", p) == 2


def test_unreadable_and_no_decoder(tmp_path, monkeypatch):
    base = fixture(tmp_path)
    src, dst, doc = base / "source", base / "target", base / "rules.json"
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    (dst / "extra.parquet").write_bytes(b"PAR1")
    assert "DECODER_UNAVAILABLE" in c.verify_conversion(src, dst, doc)["counts"]

    def unreadable(*args):
        raise OSError("private")

    monkeypatch.setattr(c, "_files", unreadable)
    out = c.verify_conversion(src, dst, doc)
    assert out["counts"] == {"READ_ERROR": 2} and "private" not in json.dumps(out)


def test_evidence_bounded_escaped_and_private(tmp_path, capsys, monkeypatch):
    base = fixture(tmp_path)
    raw = rows(1, 80)
    src = base / "private.jsonl"
    dst = base / "out.jsonl"
    save(src, raw)
    for frame in raw:
        frame["action"][0] = 123456789
    save(dst, raw)
    receipt = base / "report.json"
    html = base / "report.html"
    monkeypatch.setenv("GITHUB_OUTPUT", str(base / "out"))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(base / "summary"))
    assert (
        execute(
            src,
            dst,
            base / "rules.json",
            "--github-summary",
            "--format",
            "summary",
            "--json",
            receipt,
            "--report",
            html,
        )
        == 1
    )
    data = json.loads(receipt.read_bytes())
    assert len(data["findings"]) == 50 and data["finding_count"] == 80
    digest = data.pop("report_sha256")
    assert (
        hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        == digest
    )
    assert digest in (base / "out").read_text()
    summary = (base / "summary").read_text(encoding="utf8") + capsys.readouterr().out
    assert "private.jsonl" not in summary and "123456789" not in summary
    assert "Content-Security-Policy" in html.read_text(encoding="utf8")


@pytest.mark.parametrize(
    "case,reason",
    [
        ("repacked", None),
        ("shift", "PICTURE_CHANGED"),
        ("rate", "VIDEO_TIME"),
        ("missing", "MISSING_CLIP"),
        ("omitted", "UNMAPPED_VIDEO"),
        ("short", "MISSING_PICTURES"),
        ("extra", "EXTRA_PICTURE"),
        ("split", "CLIP_SPLITS_EPISODE"),
        ("no-av", "DECODER_UNAVAILABLE"),
        ("budget", "DECODE_LIMIT"),
        ("corrupt", "INVALID_INPUT"),
        ("two-cameras", None),
    ],
)
def test_cameras(tmp_path, monkeypatch, case, reason):
    pytest.importorskip("av")
    from worldflux_cli import conversion_video as video

    build, clip = GEN["build"], GEN["clip"]
    root = tmp_path / "movies"
    build(root, video=True)
    src = root / "source"
    dst = root / ("wrong" if case == "shift" else "target")
    rules = root / ("rules.json" if case == "omitted" else "camera.json")
    a, b = dst / "videos/a.mp4", dst / "videos/b.mp4"
    if case == "missing":
        b.unlink()
    if case == "short":
        clip(b, range(6, 11))
    if case == "extra":
        clip(b, range(6, 14))
    if case == "split":
        clip(a, range(5))
        clip(b, range(5, 12))
    if case == "rate":
        clip(b, range(6, 12), rate=20)
    if case == "no-av":
        monkeypatch.setitem(sys.modules, "av", None)
    if case == "budget":
        monkeypatch.setattr(c, "VideoBudget", lambda: video.VideoBudget(remaining_frames=10))
    if case == "corrupt":
        b.write_bytes(b"bad")
    if case == "two-cameras":
        for dataset in [src, dst]:
            clip(dataset / "videos/wrist.mp4", range(12))
        doc = json.loads(rules.read_bytes())
        doc["cameras"]["wrist"] = {"source": ["videos/wrist.mp4"], "target": ["videos/wrist.mp4"]}
        write(rules, doc)
    result = c.verify_conversion(src, dst, rules)
    if not reason:
        assert result["verdict"] == "MATCH"
        assert result["summary"]["compared_pictures"] == (24 if case == "two-cameras" else 12)
    else:
        expected = {"shift": 6, "rate": 5, "omitted": 3, "budget": 2, "no-av": 2}
        assert result["counts"] == {reason: expected.get(case, 1)}, result
        assert result["exit_code"] == (
            3 if case in ("omitted", "missing", "budget", "no-av", "corrupt") else 1
        )
    if case == "shift":
        first = result["findings"][0]
        assert (
            first["episode"],
            first["frame"],
            first["source_offset"],
            first["target_offset"],
        ) == (1, 0, 6, 0)
    if case in ("corrupt", "budget"):
        assert all(x["file"].endswith(".mp4") for x in result["findings"])
    if case == "missing":
        assert "MISSING_PICTURES" not in result["counts"]


@pytest.mark.parametrize("mode", ["absent", "symlink", "wrong-spec", "missing-spec"])
def test_paths_and_formats(tmp_path, mode):
    d = fixture(tmp_path)
    source = d / "source"
    contract = d / "rules.json"
    if mode == "absent":
        source = d / "no-file"
    if mode == "symlink":
        link = d / "link"
        try:
            link.symlink_to(source, target_is_directory=True)
        except OSError:
            pytest.skip("links unavailable")
        source = link
    if mode == "wrong-spec":
        contract = d / "ros.json"
    if mode == "missing-spec":
        source = d / "robot.mcap"
    assert execute(source, d / "target", contract) == 2


def test_bad_cdr_and_clock_fail_closed(tmp_path):
    import struct

    d = fixture(tmp_path)
    src = d / "robot.mcap"
    raw = GEN["mcap"]()
    t = GEN["EPOCH"]
    clock = struct.pack("<QQ", t + 100_000_000, t + 100_000_000)
    for broken, reason in [
        (raw.replace(clock, struct.pack("<QQ", t, t)), "POSITIONS_OR_CLOCK"),
        (
            raw.replace(
                struct.pack("<QQ", t, t) + b"\x00\x01", struct.pack("<QQ", t, t) + b"\x00\x07"
            ),
            "BAD_CDR",
        ),
    ]:
        assert broken != raw
        src.write_bytes(broken)
        out = c.verify_conversion(src, d / "robot.jsonl", d / "ros.json")
        assert out["counts"] == {"INVALID_INPUT": 1}
        assert out["exit_code"] == 3 and out["findings"][0]["reason"] == reason


def test_html_escaping(tmp_path):
    from worldflux_cli.conversion_report import conversion_html

    d = fixture(tmp_path)
    result = c.verify_conversion(d / "source", d / "shifted.jsonl", d / "rules.json")
    for field in ("source_file", "topic", "reason"):
        result["findings"][0][field] = "<script>danger</script>"
    html = conversion_html(result)
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_link_overlap_and_uppercase(tmp_path):
    import os

    d = fixture(tmp_path)
    src = d / "robot.mcap"
    other = src.with_suffix(".MCAP")
    src.rename(other)
    assert execute(other, d / "robot.jsonl", d / "ros.json") == 0
    assert execute(d / "source", d / "source/data", d / "rules.json") == 2
    linked = d / "alias.mcap"
    os.link(other, linked)
    assert execute(linked, d / "robot.jsonl", d / "ros.json") == 2


def test_both_ambiguous_mcap_channels(tmp_path, monkeypatch):
    real = c.visit_mcap_messages

    def duplicate(raw, visit):
        channels = real(raw, visit)
        return {**channels, 3: channels[1], 4: channels[2]}

    monkeypatch.setattr(c, "visit_mcap_messages", duplicate)
    d = fixture(tmp_path)
    result = c.verify_conversion(d / "robot.mcap", d / "robot.jsonl", d / "ros.json")
    assert result["counts"] == {"MULTIPLE_CHANNELS": 2}
    assert {i["topic"] for i in result["findings"]} == {"/joint_states", "/target_joints"}


def test_video_no_cascade_when_numeric_keys_disagree(tmp_path):
    pytest.importorskip("av")
    d = tmp_path / "clips"
    GEN["build"](d, video=True)
    save(d / "source/data/all.jsonl", rows()[:5] + rows()[6:])
    result = c.verify_conversion(d / "source", d / "target", d / "camera.json")
    assert result["counts"] == {"EXTRA_FRAME": 1}
    assert result["summary"]["camera_check"] == "SKIPPED_KEY_MISMATCH"
    assert result["summary"]["compared_pictures"] == 0


def test_pixel_stride_budget_and_format():
    av = pytest.importorskip("av")
    from worldflux_cli.conversion_video import _active_digest, VideoBudget

    frame = av.VideoFrame(7, 4, "rgb24")
    plane = frame.planes[0]
    assert plane.line_size > 21

    def digest(padding, aspect=1):
        plane.update((bytes(21) + bytes([padding]) * (plane.line_size - 21)) * 4)
        return _active_digest(frame, aspect, VideoBudget())

    assert digest(0) == digest(255)
    assert digest(0) != digest(0, 2)
    with pytest.raises(c.DecodeLimitError):
        _active_digest(frame, 1, VideoBudget(83))
    with pytest.raises(c.UnsupportedCompressionError):
        _active_digest(av.VideoFrame(32, 32, "yuv420p10le"), 1, VideoBudget())


def test_multitrack(tmp_path):
    av = pytest.importorskip("av")
    from worldflux_cli.conversion_video import decode_clip, VideoBudget

    path = tmp_path / "two.mp4"
    with av.open(str(path), "w") as out:
        streams = [out.add_stream("libx264", rate=10) for _ in range(2)]
        for stream in streams:
            stream.codec_context.width = 64
            stream.codec_context.height = 48
            stream.codec_context.pix_fmt = "yuv420p"
        for stream in streams:
            f = av.VideoFrame(64, 48, "yuv420p")
            for plane in f.planes:
                plane.update(bytes(plane.buffer_size))
            for packet in stream.encode(f) + stream.encode():
                out.mux(packet)
    with pytest.raises(ValueError, match="Exactly one"):
        decode_clip(path.read_bytes(), VideoBudget())


def test_linked_ancestor(tmp_path):
    d = fixture(tmp_path)
    link = tmp_path / "alias"
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(d), str(link))
    else:
        link.symlink_to(d, target_is_directory=True)
    try:
        with pytest.raises(ValueError, match="Linked conversion"):
            c.verify_conversion(link / "source", d / "target", d / "rules.json")
    finally:
        if sys.platform == "win32":
            link.rmdir()
        else:
            link.unlink()


def test_changed_root(tmp_path):
    d = fixture(tmp_path)
    path = d / "robot.jsonl"
    stream = c._files(path)
    next(stream)
    path.rename(d / "moved")
    path.write_bytes((d / "moved").read_bytes())
    with pytest.raises(ValueError, match="changed"):
        next(stream)


@pytest.mark.parametrize("layout", ["420p", "422p", "444p"])
def test_full_range(layout):
    av = pytest.importorskip("av")
    from worldflux_cli.conversion_video import _active_digest, VideoBudget

    def digest(prefix, color):
        f = av.VideoFrame(32, 32, prefix + layout)
        f.color_range = color
        for plane in f.planes:
            plane.update(bytes(plane.buffer_size))
        return _active_digest(f, 1, VideoBudget())

    assert digest("yuvj", 0) == digest("yuv", 2) != digest("yuv", 1)


def test_decode_limits_and_clock(monkeypatch):
    from types import SimpleNamespace
    from contextlib import nullcontext
    from fractions import Fraction

    av = pytest.importorskip("av")
    from worldflux_cli.conversion_video import decode_clip, VideoBudget, MAX_PIXELS

    codec = SimpleNamespace(width=MAX_PIXELS, height=2)
    stream = SimpleNamespace(codec_context=codec, sample_aspect_ratio=None)
    frame = av.VideoFrame(32, 32, "gray")
    frame.pts = 1
    frame.time_base = Fraction(1, 10)
    obj = SimpleNamespace(streams=SimpleNamespace(video=[stream]), decode=lambda s: [frame, frame])

    def probe(*args, **kwargs):
        assert kwargs["options"]["max_pixels"] == str(MAX_PIXELS)
        return nullcontext(obj)

    monkeypatch.setattr(av, "open", probe)
    with pytest.raises(c.DecodeLimitError):
        decode_clip(b"", VideoBudget())
    codec.width = 32
    with pytest.raises(ValueError, match="Non-increasing"):
        decode_clip(b"", VideoBudget())
    obj.decode = lambda s: [frame]
    frame.planes[0].update(bytes(frame.planes[0].buffer_size))
    with pytest.raises(c.DecodeLimitError):
        decode_clip(b"", VideoBudget(remaining_bytes=100))
    codec.sample_aspect_ratio = Fraction(4, 3)
    anamorphic = decode_clip(b"", VideoBudget())
    codec.sample_aspect_ratio = Fraction(1)
    assert decode_clip(b"", VideoBudget()) != anamorphic
    stream.sample_aspect_ratio = Fraction(4, 3)
    assert decode_clip(b"", VideoBudget()) == anamorphic


def test_conversion_rollback_and_ci_output_alias(tmp_path, monkeypatch):
    import os

    src, dst = tmp_path / "src.jsonl", tmp_path / "target.jsonl"
    save(src, rows())
    save(dst, rows())
    config = write(tmp_path / "config.json", GEN["RULES"])
    html, output = tmp_path / "summary.html", tmp_path / "receipt.json"
    args = [src, dst, config, "--report", html, "--json", output]
    original = src.read_bytes()
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(src))
    assert execute(*args, "--github-summary") == 2
    assert src.read_bytes() == original and not html.exists()
    monkeypatch.delenv("GITHUB_STEP_SUMMARY")
    replace = os.replace
    published = []

    def fail_json(stage, dest):
        if dest == output:
            raise OSError("publication failure")
        if dest == html:
            published.append(dest)
        return replace(stage, dest)

    monkeypatch.setattr(os, "replace", fail_json)
    assert execute(*args) == 2
    assert published == [html]
    assert not html.exists() and not output.exists()


@pytest.mark.parametrize("patch", [{"exit_code": False}, {"findings": [{"code": "MISMATCH"}]}])
def test_conversion_acceptance_rejects_inconsistent_rehashed_receipt(tmp_path, patch):
    prior = {
        "schemaVersion": c.RECEIPT, "delivery_id": "lot", "kind": "trajectory",
        "verdict": "ACCEPT", "exit_code": 0, "counts": {}, "findings": [],
        "inventory": {"data.jsonl": {"bytes": 100, "sha256": "a" * 64}}, **patch,
    }
    prior["report_sha256"] = c._digest(prior)
    with pytest.raises(ValueError, match="intact ACCEPT"):
        c._acceptance(write(tmp_path / "receipt.json", prior), {"delivery_id": "lot"})


def test_conversion_rejects_missing_active_pixels_in_chroma_plane():
    from types import SimpleNamespace
    from worldflux_cli.conversion_video import _active_digest, VideoBudget

    class Plane(bytes):
        line_size = 3

    luma, chroma = Plane(9), Plane(6)
    luma.width = luma.height = 3
    chroma.width = chroma.height = 2
    frame = SimpleNamespace(
        width=3, height=3, format=SimpleNamespace(name="yuv420p"), color_range=1,
        colorspace=1, planes=[luma, chroma, chroma],
    )
    assert _active_digest(frame, 1, VideoBudget())
    chroma.width = 1
    with pytest.raises(ValueError, match="plane dimensions"):
        _active_digest(frame, 1, VideoBudget())
