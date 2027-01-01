"""Synthetic telemetry only. Every inline test checks the whole surrounding string."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy

import pytest

from worldflux_cli.cli import run_cli
from worldflux_cli.evaluator import sanitize_file
from worldflux_cli.mcap_parser import parse_container_bytes
from worldflux_cli.redaction import scrub_text, strip_biometrics


MASK = "[REDACTED_PII]"
MARKER = "SYNTHETIC_PRIVATE_72"


def test_unseen_standard_and_structured_controls():
    harness = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "verify_redaction.py"))
    checked = harness["evaluate"]()
    summary = checked["summary"]
    assert summary["mask"]["total"] == 26 and summary["safe"]["total"] == 37
    # Preserve the measured floor while allowing future improvements.
    assert summary["mask"]["exact"] == 26
    assert summary["safe"]["exact"] >= 35
    assert checked["strict_rows"] == 65


@pytest.mark.parametrize("cohort, count", [("holdout", 144), ("regressions", 64)])
def test_encoded_mail_preserves_surrounding_bytes_and_is_idempotent(cohort, count):
    source = Path(__file__).parents[1] / "examples" / f"encoded-mail-{cohort}.json"
    cases = json.loads(source.read_bytes())
    assert len(cases) == count
    for row in cases:
        clean, hits = scrub_text(row["source"])
        assert clean == row["expected"], row["name"]
        assert hits == clean.count(MASK) - row["source"].count(MASK), row["name"]
        assert scrub_text(clean) == (clean, 0), row["name"]


@pytest.mark.parametrize(
    ("before", "token", "after"),
    [
        ("https://example.net/u/", "pilot@example.org", "/status"),
        ("receiver=", "u%40example.com", "&type=local"),
        ("receiver=", "r%40example%2Enet", "&type=local"),
        ("file=%2E", "agent%2540example%252Eorg", ";ok"),
        ("https://example.org/?u=", "a%26b%40unit.test", "&phase=2"),
        ("owner=", "a&b#c@unit.test", "?"),
        ("tel:", "+12025550187;ext=21", "."),
        ("call ", "202/555/0192", " now"),
        ("call ", "202\u202f555\u202f0196", " now"),
        ("office ", "(202)555-0196 extension 110", " now"),
        ("issue '", "o'hara@example.org", "' closed"),
        ("owner=", "Δοκιμή+9@example.com", " · ok"),
        ("送信 ", "担当＠example．net", " 終了"),
        ("ticket ", "000‐00‐0000", " ended"),
        ("camera=http://", "198.51.100.71", ":8500/stream"),
        ("camera=http://[", "2001:db8::b", "]:8500/stream"),
        ("camera ", "::ffff:203.0.113.7", " here"),
        ("contact ", "4111 1111 1111 1111", " done"),
        ("Bearer ", "FAKE_TOKEN_0123", " next"),
        ("api_key=", "DEMO_ACCESS_VALUE", "; method=sensor"),
    ],
)
def test_complete_match_with_context(before, token, after):
    assert scrub_text(before + token + after) == (before + MASK + after, 1)


def test_multiple_replacements_keep_offsets_and_repeat_safely():
    original = "send a@example.org and x@example.net to +1 202 555 0198 or 203.0.113.85."
    expected = f"send {MASK} and {MASK} to {MASK} or {MASK}."
    assert scrub_text(original) == (expected, 4)
    assert scrub_text(expected) == (expected, 0)
    assert scrub_text("A" * 500_000)[1] == 1


@pytest.mark.parametrize(
    "name",
    [
        "operatorName",
        "PROFILE.Operator-ID",
        "observation.images.dynamic" + MARKER,
        "observation/IMAGE/front_" + MARKER,
        "rawAudio",
        "faceMesh",
        "self.report.phoneNumber",
        "user.email",
        "UserName",
        "e\u200bmail",
        "ｅｍａｉｌ",
        "gpsLatitude",
        "person_id",
        "IP_ADDRESS",
        "APIKey",
        "api%255fkey",
        "record%2E%65mail",
        "private%2E%75ser%255Fid",
        "abc%2540example%252Eorg",
        "refreshToken",
        "auth.client_secret",
        "client.ip_address",
        "contact@example.org",
        "__proto__",
        "constructor",
    ],
)
def test_untrusted_names_never_appear_in_category_list(name):
    fields = set()
    row, hits = strip_biometrics({"samples": [{name: MARKER}]}, fields)
    assert hits == 1 and row == {"samples": [{}]}
    assert MARKER not in str(fields)
    assert "@" not in str(fields)


@pytest.mark.parametrize("suffix", ["jsonl", "json"])
def test_strict_output_preserves_measurement_values_and_excludes_metadata(tmp_path, capsys, suffix):
    src, dst = tmp_path / f"{MARKER}.jsonl", tmp_path / f"output-{MARKER}.{suffix}"
    keep = {
        "timestamp_ns": 1798685500123456879,
        "timestamp": 0.000000001,
        "action": [0, -0.0, 2.0000000000003],
        "observation.state": [0.2, 0.33, -0.02],
        "navigation": {"ego_speed_mps": 0.9, "nearest_human_dist_m": 0.3},
        "contacts": {"collision": False},
        "interlock": {"unsigned_override": True},
        "sensor_state": {"rgb_glare_active": 0},
        "dynamics": {"zmp_x_m": -0.03},
    }
    dirty = {
        **keep,
        MARKER: "unknown field",
        "note": MARKER,
        "phone": MARKER,
        "navigation": {**keep["navigation"], "notes": MARKER, "pose_y_m": MARKER},
        "requested_action": [1, MARKER, 3],
        "chunk_state": {"abort_prob": {"caption": MARKER}},
        "task_index": [1, 2, MARKER],
        "safety_override_active": 55,
        "observation.images." + MARKER: MARKER,
    }
    src.write_text(json.dumps(dirty) + "\n" + json.dumps({"message": MARKER}), encoding="utf-8")
    before = src.read_bytes()
    assert run_cli(["sanitize", str(src), "--out", str(dst), "--strict-allowlist"]) == 0
    output = capsys.readouterr()
    assert MARKER not in output.out + output.err
    assert MARKER.encode() not in dst.read_bytes() and before == src.read_bytes()
    report = json.loads(output.out)
    assert report["output_written"] and report["coverage_status"] == "COMPLETE"
    assert report["mode"] == "telemetry_only" and report["empty_frame_count"] == 1
    assert report["input_file"] is None and report["output_file"] is None
    assert report["output_sha256"] == hashlib.sha256(dst.read_bytes()).hexdigest()
    assert report["allowlist_dropped_count"] >= 8
    assert report["warnings"] and "position" in report["warnings"][0]
    rows = (
        json.loads(dst.read_text())["frames"]
        if suffix == "json"
        else [json.loads(line) for line in dst.read_text().splitlines()]
    )
    assert rows == [keep, {}] and "-0.0" in dst.read_text()


def test_default_filter_preserves_unrecognized_prose_and_warns(tmp_path):
    src = tmp_path / "record.jsonl"
    dst = tmp_path / "clean.jsonl"
    src.write_text(json.dumps({"text": MARKER, "contacts": {"email": MARKER}}))
    report = sanitize_file(src, dst)
    assert json.loads(dst.read_text()) == {"text": MARKER, "contacts": {}}
    assert report.input_file == src.name and report.output_file == str(dst)
    assert any("--strict-allowlist" in warning for warning in report.warnings)


def test_robot_vectors_keep_shape_order_and_numbers_even_when_card_shaped(tmp_path):
    src = tmp_path / "robot.jsonl"
    dst = tmp_path / "measurements.jsonl"
    measurements = {
        name: [0.000000012, 1.25, -0.625, 4111111111111111]
        for name in (
            "action", "observation.state", "requested_action", "executed_action",
            "joint_positions", "joint_velocities",
        )
    }
    src.write_text(json.dumps({**measurements, "custom_joint_data": [1.2, 3.4]}))
    report = sanitize_file(src, dst, strict_allowlist=True)
    assert json.loads(dst.read_bytes()) == measurements
    assert report.allowlist_dropped_count == 1


def test_csv_normalization_does_not_publish_private_column_names():
    data = b"timestamp,ego_speed_mps,agent@example.com,operatorName\n0,0.75,SAMPLE,SAMPLE\n"
    assert parse_container_bytes(data).clean_frames == [{"t": 0, "speed_mps": 0.75}]


def test_csv_header_quoting_cannot_hide_or_merge_sensitive_fields():
    data = (
        b"timestamp,ego_speed_mps,api%255fkey,apiKey,owner%2540example.org,abc%40demo.org,"
        b"em%61il,encoded%2EoperatorId,observation%252Eimages.front,%5f%5fproto%5f%5f\n"
        b"0,0.8,TOKEN,SECRET,OWNER,OTHER,MAIL,OPERATOR,FRAME,UNTRUSTED\n"
    )
    parsed = parse_container_bytes(data)
    assert parsed.clean_frames == parsed.runtime_frames == [{"t": 0, "speed_mps": 0.8}]
    assert parsed.stripped_biometric_count == 8
    assert parsed.stripped_biometric_keys == ["api_key", "email", "observation.images", "operator_id", "pii"]


@pytest.mark.parametrize("suffix", [b'{"speed_mps":NaN}', b"{bad", b"[]"])
def test_incomplete_sanitation_never_replaces_previous_output(tmp_path, capsys, suffix):
    src, dst = tmp_path / f"{MARKER}.jsonl", tmp_path / "existing.jsonl"
    src.write_bytes(b'{"speed_mps":1}\n' + suffix)
    dst.write_bytes(b"previous data")
    for strict in ([], ["--strict-allowlist"]):
        assert run_cli(["sanitize", str(src), "--out", str(dst), *strict]) == 1
        output = capsys.readouterr()
        if strict:
            assert MARKER not in output.out + output.err
        report = json.loads(output.out)
        assert not report["output_written"] and report["output_sha256"] is None
        assert report["coverage_status"] == "INCOMPLETE" and dst.read_bytes() == b"previous data"


def test_row_limit_source_alias_and_failed_commit_are_non_destructive(tmp_path, monkeypatch, capsys):
    src = tmp_path / f"{MARKER}.jsonl"
    dst = tmp_path / "old.jsonl"
    src.write_bytes(b'{"timestamp":1}\n{"timestamp":2}\n')
    dst.write_bytes(b"previous")
    before = src.read_bytes()

    def check(source, output, code):
        assert run_cli(["sanitize", str(source), "--out", str(output), "--strict-allowlist"]) == code
        console = capsys.readouterr()
        assert MARKER not in console.out + console.err
        assert dst.read_bytes() == b"previous" and src.read_bytes() == before

    check(src, src, 2)
    link = tmp_path / "duplicate.jsonl"
    link.hardlink_to(src)
    check(src, link, 2)
    check(tmp_path / (MARKER + "-missing"), dst, 2)
    with monkeypatch.context() as patch:
        patch.setattr("worldflux_cli.mcap_parser.MAX_FRAMES", 1)
        check(src, dst, 1)
    with monkeypatch.context() as patch:

        def fail_replace(_self, _target):
            raise OSError(MARKER)

        patch.setattr(Path, "replace", fail_replace)
        check(src, dst, 2)
    assert not list(tmp_path.glob(".worldflux-*"))


def test_csv_time_and_coordinates_survive_row_projection(tmp_path):
    src, dst = tmp_path / "robot.csv", tmp_path / "projected.jsonl"
    src.write_text(
        "timestamp_ns,action_2,action_1,state_0,joint_positions_1,joint_positions_0,"
        "joint_velocities_0,requested_action_0,executed_action_0,alias\n"
        "1798685500123456879,-1.25,0.125,2.5,-4,5,1,0.3,0.4,PRIVATE\n"
    )
    assert sanitize_file(src, dst, strict_allowlist=True).output_written
    assert json.loads(dst.read_text()) == {
        "timestamp_ns": 1798685500123456879, "action": [.125, -1.25],
        "observation.state": [2.5], "joint_positions": [5, -4], "joint_velocities": [1],
        "requested_action": [.3], "executed_action": [.4],
    }


@pytest.mark.parametrize("coordinate", ["", "bad"])
def test_incomplete_csv_vector_cannot_shift_the_remaining_coordinates(tmp_path, coordinate):
    src, dst = tmp_path / "robot.csv", tmp_path / "projected.jsonl"
    src.write_text(
        "timestamp,action_0,action_1,action_2,qpos_0\n"
        f"1,0.1,{coordinate},0.9,1.4\n"
    )
    parsed = parse_container_bytes(src.read_bytes())
    assert parsed.corrupt_line_count == 1
    assert any("invalid CSV row" in warning for warning in parsed.warnings)
    assert "action" not in parsed.clean_frames[0]
    assert parsed.clean_frames[0]["observation.state"] == [1.4]
    assert not sanitize_file(src, dst, strict_allowlist=True).output_written
    assert not dst.exists()


@pytest.mark.parametrize("header", ["action_0,action_2", "state_0,qpos_0", "joint_positions_1,joint_positions_1"])
def test_unknown_csv_coordinate_order_is_unsupported(header):
    with pytest.raises(ValueError, match="coordinates"):
        parse_container_bytes(f"timestamp,{header}\n0,1,2\n".encode())


def test_parquet_integer_clocks_and_joint_measurements(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    src, dst = tmp_path / "robot.parquet", tmp_path / "projected.jsonl"
    expected = {
        "timestamp_ns": 1798685500123456879, "log_time_ns": 1798685500123456880,
        "joint_positions": [0.9, -.2], "joint_velocities": [0.2, 1.25],
    }
    pq.write_table(pa.Table.from_pylist([{**expected, "operator_name": MARKER}]), src)
    assert sanitize_file(src, dst, strict_allowlist=True).output_written
    assert json.loads(dst.read_text()) == expected


@pytest.mark.parametrize(
    "prefix,token,suffix",
    [
        ('{"password":"', 'a b%zz!#', '"}'),
        ("client_secret=", "a#b!z", "&phase=1"),
        ("refresh_token=", "short", "; ok"),
        ("Authorization: Basic ", "QUJDREU=", " next"),
        ("api_key=", "pilot@example.com!more", " done"),
        (r'password=\"', "hunter22xyz", r'\" next'),
        (r"password=\'", "hunter22xyz", r"\' next"),
        ('password="', "hunter22xyz", ""),
        ("password='", "hunter22xyz with spaces", "\nnext"),
        (r'password=\"', "hunter22xyz", "\r\nnext"),
        ('password="', r'hunter\"22xyz', '" next'),
        ("Authorization: Bearer ", "abc", " next"),
        ("pwd='", "a b", "'"),
    ],
)
def test_mask_complete_inline_credential_and_preserve_boundaries(prefix, token, suffix):
    expected = prefix + MASK + suffix
    assert scrub_text(prefix + token + suffix) == (expected, 1)
    assert scrub_text(expected) == (expected, 0)


def test_reserved_keys_after_format_and_compatibility_normalization():
    assert strip_biometrics({"__pro\u200bto__": 1, "ｃonstructor": 2, "action": [1]}, set()) == (
        {"action": [1]}, 2
    )


def test_bearer_in_ordinary_prose_is_not_a_credential():
    message = "the bearer of this letter"
    assert scrub_text(message) == (message, 0)
