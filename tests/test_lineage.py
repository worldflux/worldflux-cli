"""End-to-end receipt continuity, trust pins, tamper and privacy controls."""

import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import sys

import pytest

from worldflux_cli import lineage as lin
from worldflux_cli.cli import run_cli

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
GEN = runpy.run_path(str(EXAMPLES / "lineage_cases.py"))
save = GEN["save"]


def digest(body):
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def change(path, patch, sign=True):
    data = json.loads(path.read_bytes())
    data.update(patch)
    if sign:
        data.pop("report_sha256")
        data["report_sha256"] = digest(data)
    save(path, data)
    return data


@pytest.fixture
def lot(tmp_path, monkeypatch):
    for k in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY"):
        monkeypatch.delenv(k, raising=False)
    root = (tmp_path / "customer-private").resolve()
    GEN["build"](root)
    return root


def check(lot, expect=None, source=True):
    return lin.verify_lineage(
        lot / "final",
        lot / "evidence",
        source=lot / "original" if source else None,
        record=expect is None,
        expect=expect,
    )


def invoke(lot, *args):
    return run_cli(
        [
            "lineage",
            str(lot / "final"),
            "--source",
            str(lot / "original"),
            "--evidence",
            str(lot / "evidence"),
            *map(str, args),
        ]
    )


def test_pinned_endpoints_and_external_pin(lot, tmp_path, monkeypatch, capsys):
    r = check(lot)
    assert r["verdict"] == "RECORDED" and r["exit_code"] == 0
    events = r["events"]
    assert [e["stage"] for e in events] == [0, 1, 1, 2, 2]
    assert r["lineage_sha256"] == digest(
        {
            "schemaVersion": "wf-lineage-v1",
            "source_checked": True,
            "delivery_id": "arm-017",
            "receipts": [[e["stage"], e["type"], e["report_sha256"]] for e in events],
            "target_inventory_sha256": r["observed_inventory_sha256"]["target"],
        }
    )
    relocated = tmp_path / "copy"
    shutil.copytree(lot, relocated)
    pin = r["lineage_sha256"]
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out"))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    assert invoke(lot, "--record", "--format", "json") == 0
    assert not (tmp_path / "out").exists()
    assert json.loads(capsys.readouterr().out) == r
    report = tmp_path / "lineage.html"
    receipt = tmp_path / "lineage.json"
    assert (
        invoke(
            relocated,
            "--expect",
            pin,
            "--format",
            "summary",
            "--github-summary",
            "--json",
            receipt,
            "--report",
            report,
        )
        == 0
    )
    data = json.loads(receipt.read_bytes())
    assert data == check(lot, pin) == check(relocated, pin)
    assert data["verdict"] == "VERIFIED"
    assert data["report_sha256"] == check(lot, pin)["report_sha256"]
    stamp = data.pop("report_sha256")
    assert digest(data) == stamp and stamp in (tmp_path / "out").read_text()
    html = report.read_text(encoding="utf8")
    assert pin in html and stamp in html and "Content-Security-Policy" in html
    summary = capsys.readouterr().out + (tmp_path / "summary").read_text(encoding="utf8")
    for x in ["arm-017", pin, "customer-private", "stage-0-0.jsonl"]:
        assert x not in summary
    assert "stage-0-0.jsonl" not in html + json.dumps(data)
    assert invoke(lot, "--expect", "a" * 64) == 1
    assert "PIN_MISMATCH" in capsys.readouterr().out


@pytest.mark.parametrize("side", ["original", "final"])
@pytest.mark.parametrize("mode", ["tail", "rename", "extra", "missing"])
def test_live_inventory(lot, side, mode):
    pin = check(lot)["lineage_sha256"]
    path = next((lot / side).iterdir())
    if mode == "tail":
        path.write_bytes(path.read_bytes()[:-1] + b" ")
    elif mode == "rename":
        path.rename(path.with_name("new.jsonl"))
    elif mode == "missing":
        path.unlink()
    else:
        (path.parent / "extra.jsonl").write_bytes(b"x")
    r = check(lot, pin)
    assert r["exit_code"] == 1 and r["lineage_sha256"] is None
    assert r["finding"] == {
        "code": "DATASET_CHANGED",
        "type": "source" if side == "original" else "target",
    }


@pytest.mark.parametrize(
    "mode,issue",
    [
        ("digest", "RECEIPT_DIGEST"),
        ("invalid", "INVALID_RECEIPT"),
        ("duplicate-key", "INVALID_RECEIPT"),
        ("nan", "INVALID_RECEIPT"),
        ("version", "UNSUPPORTED_VERSION"),
        ("schema", "WRONG_SCHEMA"),
        ("different", "DIFFERENT_LOT"),
        ("duplicate", "DUPLICATE_RECEIPT"),
        ("gap", "MISSING_CONVERSION"),
        ("missing", "FINAL_ACCEPTANCE_REQUIRED"),
        ("reference", "ACCEPTANCE_REFERENCE"),
        ("unresolved", "ACCEPTANCE_REFERENCE"),
        ("orphan", "MISSING_CONVERSION"),
        ("name", "UNEXPECTED_ENTRY"),
        ("subdir", "UNEXPECTED_ENTRY"),
        ("limit", "BUNDLE_LIMIT"),
        ("doc-limit", "BUNDLE_LIMIT"),
        ("slot", "UNEXPECTED_ENTRY"),
        ("zero", "INVALID_SLOT"),
        ("empty", "NO_RECEIPTS"),
        ("review", "INSPECTION_NOT_PASSED"),
        ("mismatch", "INSPECTION_NOT_PASSED"),
        ("incomplete", "INCOMPLETE_INSPECTION"),
        ("field", "INVALID_RECEIPT"),
        ("frames", "INVALID_RECEIPT"),
        ("clock", "INVALID_RECEIPT"),
        ("cameras", "INVALID_RECEIPT"),
        ("broken-link", "DISCONNECTED_SOURCE"),
        ("swap", "DISCONNECTED_SOURCE"),
        ("threshold", "OUTSIDE_TOLERANCE"),
        ("replace-all", "PIN_MISMATCH"),
        ("accept", "ACCEPTANCE_INVENTORY"),
        ("check", "INVALID_RECEIPT"),
        ("hash", "INVALID_RECEIPT"),
        ("count", "INVALID_RECEIPT"),
        ("bool", "INVALID_RECEIPT"),
        ("size", "INVALID_RECEIPT"),
        ("escape", "INVALID_RECEIPT"),
        ("kind", "INVALID_RECEIPT"),
        ("receipt-finding", "INVALID_RECEIPT"),
    ],
)
def test_fail_closed(lot, mode, issue, monkeypatch):
    pin = check(lot)["lineage_sha256"]
    e = lot / "evidence"
    a = e / "000-accept.json"
    c = e / "001-conversion.json"
    b = e / "001-accept.json"
    d = e / "002-conversion.json"
    last = e / "002-accept.json"
    receipt = json.loads(c.read_bytes())
    delivery = json.loads(a.read_bytes())
    if mode == "digest":
        change(c, {"foo": "bar"}, False)
    elif mode == "invalid":
        c.write_bytes(b"[]")
    elif mode == "duplicate-key":
        c.write_bytes(b'{"exit_code":0,' + c.read_bytes()[1:])
    elif mode == "nan":
        c.write_bytes(b'{"extra":NaN,' + c.read_bytes()[1:])
    elif mode == "schema":
        shutil.copyfile(a, c)
    elif mode == "duplicate":
        shutil.copyfile(c, d)
    elif mode == "gap":
        c.unlink()
    elif mode == "missing":
        last.unlink()
    elif mode == "unresolved":
        b.unlink()
    elif mode == "orphan":
        shutil.copyfile(last, e / "003-accept.json")
    elif mode == "name":
        (e / "notes").touch()
    elif mode == "subdir":
        (e / "folder").mkdir()
    elif mode in ("limit", "doc-limit"):
        monkeypatch.setattr(lin, "MAX_EVIDENCE" if mode == "limit" else "MAX_DOCUMENT", 10)
    elif mode == "slot":
        d.rename(e / "033-conversion.json")
    elif mode == "zero":
        d.rename(e / "000-conversion.json")
    elif mode == "empty":
        for path in e.iterdir():
            path.unlink()
    elif mode == "review":
        change(a, {"verdict": "REVIEW"})
    elif mode == "broken-link":
        receipt["datasets"]["source"]["inventory_sha256"] = "0" * 64
        change(c, receipt)
    elif mode == "swap":
        x = c.read_bytes()
        c.write_bytes(d.read_bytes())
        d.write_bytes(x)
    elif mode == "replace-all":
        # An internally consistent replacement policy still changes the reviewed chain.
        change(c, {"contract_sha256": "e" * 64})
        assert check(lot)["verdict"] == "RECORDED"
    elif mode == "accept":
        delivery["inventory"]["stage-0-0.jsonl"]["sha256"] = "f" * 64
        stamp = change(
            b,
            {
                "inventory": delivery["inventory"],
                "file_checks": delivery["file_checks"],
                "received_files": 1,
                "expected_files": 1,
                "passed_files": 1,
                "telemetry_files": 1,
                "received_bytes": delivery["received_bytes"],
            },
        )["report_sha256"]
        change(c, {"target_acceptance_sha256": stamp})
    elif mode == "check":
        delivery["file_checks"]["stage-0-0.jsonl"]["status"] = "REJECT"
        change(a, delivery)
    elif mode == "escape":
        delivery["inventory"]["../outside"] = delivery["inventory"].pop("stage-0-0.jsonl")
        change(a, delivery)
    elif mode in ("hash", "count", "size", "kind"):
        change(
            a,
            {
                "hash": {"manifest_sha256": "0"},
                "count": {"passed_files": False},
                "size": {"received_bytes": 1},
                "kind": {"kind": "labels"},
            }[mode],
        )
    else:
        summary, scope = receipt["summary"], receipt["scope"]
        change(
            c,
            {
                "version": {"tool_version": "3.9.0"},
                "different": {"delivery_id": "other"},
                "reference": {"target_acceptance_sha256": "f" * 64},
                "mismatch": {"verdict": "MISMATCH"},
                "incomplete": {"verdict": "INCOMPLETE"},
                "field": {"datasets": None},
                "frames": {"summary": {**summary, "matched_keys": 41}},
                "clock": {"scope": {**scope, "clock": "wrong"}},
                "cameras": {"scope": {**scope, "cameras": ["front"]}},
                "bool": {"exit_code": False},
                "threshold": {
                    "summary": {
                        **summary,
                        "max_abs_error": {**summary["max_abs_error"], "state": "1"},
                    }
                },
                "receipt-finding": {"findings": [{}]},
            }[mode],
        )
    result = check(lot, pin)
    assert result["finding"]["code"] == issue, result["finding"]
    assert result["exit_code"] == (
        3
        if mode in ("incomplete", "missing", "empty", "orphan", "gap", "limit", "doc-limit")
        else 1
    )


def test_raw_and_scoped_legacy_chain(lot):
    root = lot / "evidence"
    raw = lot / "raw"
    raw.mkdir()
    shutil.copyfile(root / "000-accept.json", raw / "000-accept.json")
    change(raw / "000-accept.json", {"tool_version": "3.9.0"})
    r = lin.verify_lineage(lot / "original", raw, record=True)
    assert r["verdict"] == "RECORDED"
    assert (
        lin.verify_lineage(lot / "original", raw, expect=r["lineage_sha256"])["verdict"]
        == "VERIFIED"
    )
    assert (
        lin.verify_lineage(lot / "original", raw, source=lot / "final", record=True)["finding"][
            "code"
        ]
        == "SOURCE_WITHOUT_CONVERSION"
    )
    assert check(lot, source=False)["finding"]["code"] == "ORIGINAL_REQUIRED"
    (root / "000-accept.json").unlink()
    (root / "001-accept.json").unlink()
    change(
        root / "001-conversion.json", {"tool_version": "3.10.0", "target_acceptance_sha256": None}
    )
    unbound = check(lot, source=False)
    assert unbound["verdict"] == "RECORDED"
    assert check(lot, unbound["lineage_sha256"])["finding"]["code"] == "PIN_MISMATCH"


@pytest.mark.parametrize("bad", ["", "0", "a" * 63, "A" * 64, "g" * 64, "0" * 64 + "\n"])
def test_invalid_pin(lot, bad):
    assert invoke(lot, "--expect", bad) == 2


def test_protect_evidence(lot, tmp_path):
    e = lot / "evidence"
    a = e / "000-accept.json"
    before = a.read_bytes()
    for path in [a, e / "new", lot / "original/nested/test", lot / "final/out"]:
        assert invoke(lot, "--record", "--report", path) == 2
        assert not path.exists() or path == a
    out = tmp_path / "out"
    assert invoke(lot, "--record", "--json", out, "--report", out) == 2
    assert not out.exists()
    os.link(a, out)
    assert invoke(lot, "--record", "--report", out) == 2
    assert a.read_bytes() == before


def test_links_and_mutation(lot, tmp_path, monkeypatch):
    link = tmp_path / "link"
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(lot), str(link))
    else:
        link.symlink_to(lot, target_is_directory=True)
    try:
        assert invoke(link, "--record") == 2
        assert invoke(link, "--record", "--json", tmp_path / "new.json") == 2
        assert not (tmp_path / "new.json").exists()
        assert invoke(lot, "--record", "--report", link) == 2
        assert invoke(lot, "--record", "--json", link / "new") == 2
    finally:
        if sys.platform == "win32":
            link.rmdir()
        else:
            link.unlink()
    original = lin._snapshot

    def mutate(root, inventory):
        for item in original(root, inventory):
            yield item
            if item[0] == "002-accept.json":
                (root / item[0]).write_bytes(b"{}")

    monkeypatch.setattr(lin, "_snapshot", mutate)
    assert check(lot)["exit_code"] == 3


def test_mcap_accepted_source(tmp_path, monkeypatch):
    from worldflux_cli.delivery import inspect_delivery, make_manifest
    from worldflux_cli.conversion import verify_conversion

    other = runpy.run_path(str(EXAMPLES / "conversion_cases.py"))
    staging = tmp_path / "staging"
    staging.mkdir()
    root = tmp_path / "receipts"
    root.mkdir()
    raw = staging / "arm.mcap"

    def joint_rows(n):
        return [
            {
                "episode_index": 0,
                "frame_index": i,
                "timestamp_ns": other["EPOCH"] + i * 100000000,
                "action": [i / 64, i / 128],
                "observation.state": [i / 64, i / 128],
            }
            for i in range(40)
        ]

    monkeypatch.setitem(other["mcap"].__globals__, "rows", joint_rows)
    raw.write_bytes(other["mcap"]())
    config = {
        "schemaVersion": "wf-mcap-input-contract-v2",
        "required": {
            k: {
                "schema": "sensor_msgs/msg/JointState",
                "encoding": "cdr",
                "clock": "log_time",
                "min_messages": 6,
                "min_rate_hz": 9,
                "max_gap_ms": 110,
            }
            for k in ("/joint_states", "/target_joints")
        },
        "optional": {},
        "pairs": [
            {"reference": "/joint_states", "target": "/target_joints", "max_skew_ns": 2000000}
        ],
    }
    policy = {"delivery_id": "arm-017", "schemaVersion": "wf-delivery-requirements-v1"}

    def accept(data, slot, **params):
        result = inspect_delivery(
            data,
            save(tmp_path / "manifest", make_manifest(data, "arm-017")),
            save(tmp_path / "requirements", {**policy, **params}),
        )
        assert result["verdict"] == "ACCEPT", result["findings"]
        return save(root / f"{slot:03}-accept.json", result)

    accept(staging, 0, kind="mcap", input_contract=config, min_recordings=1)
    target = tmp_path / "data"
    values = joint_rows(1)
    for i, row in enumerate(values):
        del row["timestamp_ns"]
        row["timestamp"] = i / 10
    other["save"](target / "arm.jsonl", values)
    accepted = accept(
        target, 1, kind="trajectory", min_frames=6, min_episodes=1, action_dim=2, state_dim=2
    )
    contract = save(
        tmp_path / "mapping",
        {**other["RULES"], "mcap_source": other["JOINTS"], "clock": "episode_relative"},
    )
    match = verify_conversion(raw, target, contract, accepted)
    assert match["verdict"] == "MATCH"
    save(root / "001-conversion.json", match)
    result = lin.verify_lineage(target, root, source=raw, record=True)
    assert result["verdict"] == "RECORDED"
    accept_path = root / "000-accept.json"
    original = accept_path.read_bytes()
    summary = json.loads(original)["summary"]
    change(accept_path, {"summary": {**summary, "min_recordings": 2}})
    invalid = lin.verify_lineage(target, root, source=raw, record=True)
    assert invalid["finding"]["code"] == "INVALID_RECEIPT"
    accept_path.write_bytes(original)
    raw.write_bytes(other["mcap"](skew=0))
    assert (
        lin.verify_lineage(target, root, source=raw, expect=result["lineage_sha256"])["finding"][
            "code"
        ]
        == "DATASET_CHANGED"
    )


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_error(lot, value):
    path = lot / "evidence/001-conversion.json"
    summary = json.loads(path.read_bytes())["summary"]
    summary["max_abs_error"]["state"] = value
    change(path, {"summary": summary})
    assert check(lot)["finding"]["code"] == "INVALID_RECEIPT"


def test_redelivery_and_video_boundaries(lot):
    path = lot / "evidence/000-accept.json"
    change(
        path,
        {"redelivery": {"previous_sha256": "f" * 64, "added": [], "removed": [], "changed": []}},
    )
    result = check(lot)
    assert result["verdict"] == "RECORDED"
    assert result["events"][0]["external_previous_sha256"] == "f" * 64
    change(path, {"redelivery": {"previous_sha256": "bad"}})
    assert check(lot)["finding"]["code"] == "INVALID_RECEIPT"
    # The producing verifier budgets 250,000 pictures across all cameras per side.
    doc = json.loads((lot / "evidence/001-conversion.json").read_bytes())
    doc["scope"]["cameras"] = ["front", "wrist"]
    for frames in [125000, 125001]:
        for dataset in doc["datasets"].values():
            dataset.update(frames=frames, file_count=3)
        doc["summary"].update(
            matched_keys=frames, camera_check="CHECKED", compared_pictures=frames * 2
        )
        if frames == 125000:
            assert lin._conversion(doc)[2]["camera_count"] == 2
        else:
            with pytest.raises(lin._Issue):
                lin._conversion(doc)


def test_destination_errors_and_ci_aliases(lot, tmp_path, monkeypatch):
    from worldflux_cli import cli

    regular = tmp_path / "file"
    regular.write_text("ordinary file")
    assert invoke(lot, "--record", "--json", regular / "out") == 2
    assert regular.read_text() == "ordinary file"
    pin = check(lot)["lineage_sha256"]
    control = lot / "evidence/000-accept.json"
    original = control.read_bytes()
    monkeypatch.setenv("GITHUB_OUTPUT", str(control))
    assert invoke(lot, "--expect", pin) == 2
    assert control.read_bytes() == original
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "outputs"))

    def fail(*args, **kwargs):
        raise OSError("cannot write")

    monkeypatch.setattr(cli, "_atomic_write_text", fail)
    assert invoke(lot, "--expect", pin, "--json", tmp_path / "out") == 2
    assert not (tmp_path / "outputs").exists()


def test_single_file_endpoints(lot):
    e = lot / "evidence"
    (e / "000-accept.json").unlink()
    final = next((lot / "final").iterdir())
    original = next((lot / "original").iterdir())
    pin = lin.verify_lineage(final, e, source=original, record=True)["lineage_sha256"]
    assert lin.verify_lineage(final, e, source=original, expect=pin)["verdict"] == "VERIFIED"
    final.write_bytes(final.read_bytes() + b" ")
    assert (
        lin.verify_lineage(final, e, source=original, expect=pin)["finding"]["code"]
        == "DATASET_CHANGED"
    )


def test_live_multicamera_lot(lot):
    pytest.importorskip("av")
    from worldflux_cli.delivery import inspect_delivery, make_manifest
    from worldflux_cli.conversion import verify_conversion

    clip = runpy.run_path(str(EXAMPLES / "conversion_cases.py"))["clip"]
    evidence = lot / "camera-evidence"
    evidence.mkdir()
    source, target = lot / "original", lot / "final"
    rules = json.loads((lot / "conversion.json").read_bytes())
    rules["cameras"] = {}
    for camera in ("front", "wrist"):
        name = f"videos/{camera}.mp4"
        rules["cameras"][camera] = {"source": [name], "target": [name]}
        clip(source / name, range(40), rate=30)
        clip(target / name, range(40), rate=30)
    rules["time_atol_ns"] = 1
    manifest = save(lot / "video-inventory.json", make_manifest(target, "arm-017"))
    accepted = inspect_delivery(target, manifest, lot / "buyer.json")
    assert accepted["verdict"] == "ACCEPT"
    a = save(evidence / "001-accept.json", accepted)
    conv = verify_conversion(source, target, save(lot / "camera-rules.json", rules), a)
    assert conv["verdict"] == "MATCH" and conv["summary"]["compared_pictures"] == 80
    save(evidence / "001-conversion.json", conv)
    pin = lin.verify_lineage(target, evidence, source=source, record=True)["lineage_sha256"]
    result = lin.verify_lineage(target, evidence, source=source, expect=pin)
    assert result["verdict"] == "VERIFIED" and result["events"][0]["camera_count"] == 2
    clip(target / "videos/wrist.mp4", range(1, 41), rate=30)
    assert (
        lin.verify_lineage(target, evidence, source=source, expect=pin)["finding"]["code"]
        == "DATASET_CHANGED"
    )


def test_dangling_link_output(lot, tmp_path):
    link = tmp_path / "dangling"
    folder = tmp_path / "missing"
    folder.mkdir()
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(folder), str(link))
    else:
        link.symlink_to(folder, target_is_directory=True)
    folder.rmdir()
    try:
        for path in [link, link / "sub" / "out"]:
            with pytest.raises(ValueError):
                lin.guard_paths(lot / "final", lot / "evidence", lot / "original", [path])
        assert not folder.exists()
    finally:
        if sys.platform == "win32":
            link.rmdir()
        else:
            link.unlink()


def test_second_write_failure(lot, tmp_path, monkeypatch):
    from worldflux_cli import cli

    original = cli._atomic_write_text
    calls = []

    def fail_second(*args, **kwargs):
        calls.append(args[0])
        if len(calls) == 2:
            raise OSError("full")
        original(*args, **kwargs)

    monkeypatch.setattr(cli, "_atomic_write_text", fail_second)
    out = tmp_path / "existing.html"
    out.write_bytes(b"prior")
    receipt = tmp_path / "nested" / "out.json"
    assert invoke(lot, "--record", "--json", receipt, "--report", out) == 2
    assert len(calls) == 2 and out.read_bytes() == b"prior" and not receipt.exists()


def test_special_file_output(lot, tmp_path):
    if hasattr(os, "mkfifo"):
        pipe = tmp_path / "pipe"
        os.mkfifo(pipe)
        with pytest.raises(ValueError):
            lin.guard_paths(lot / "final", lot / "evidence", None, [pipe])
    else:
        assert invoke(lot, "--record", "--json", lot / "evidence") == 2


def test_sub_ns_value(lot):
    doc = json.loads((lot / "evidence/001-conversion.json").read_bytes())
    doc["scope"]["time_atol_ns"] = 1
    doc["summary"]["max_abs_error"]["time_ns"] = "0.5"
    assert lin._conversion(doc)[2]["limits"]["time_atol_ns"] == 1


@pytest.mark.parametrize("exists", [True, False])
def test_second_replace_failure(lot, tmp_path, monkeypatch, exists):
    html, receipt = tmp_path / "previous.html", tmp_path / "locked.json"
    if exists:
        html.write_bytes(b"previous")
    receipt.write_bytes(b"locked")
    original = os.replace

    def replace(src, dest):
        if Path(dest) == receipt:
            raise PermissionError("locked destination")
        return original(src, dest)

    monkeypatch.setattr(os, "replace", replace)
    assert invoke(lot, "--record", "--report", html, "--json", receipt) == 2
    assert html.exists() == exists
    if exists:
        assert html.read_bytes() == b"previous"
    assert receipt.read_bytes() == b"locked"


def test_unsafe_output_before_read(lot, tmp_path, monkeypatch):
    output = tmp_path / "alias"
    source = tmp_path / "some-file"
    source.write_bytes(b"original")
    os.link(source, output)

    def unexpected(*args):
        pytest.fail("unsafe output was not rejected before reading")

    monkeypatch.setattr(lin, "_bundle", unexpected)
    assert invoke(lot, "--record", "--json", output) == 2
    assert output.read_bytes() == b"original"


def test_non_mapping_and_nontext_version(lot):
    path = lot / "evidence/001-accept.json"
    change(path, {"tool_version": False})
    assert check(lot)["finding"]["code"] == "INVALID_RECEIPT"
    path.write_bytes(b'["bad"]')
    assert check(lot)["finding"]["code"] == "INVALID_RECEIPT"


@pytest.mark.parametrize("failure", ["none", "publish", "rollback", "unlink"])
def test_portable_reports(lot, tmp_path, monkeypatch, failure):
    from worldflux_cli.lineage_report import write_reports
    from worldflux_cli.cli import _atomic_write_text

    result = check(lot)
    html = tmp_path / "existing.html"
    output = tmp_path / "receipt.json"
    if failure != "unlink":
        html.write_bytes(b"prior")
    original = os.replace
    unlink = Path.unlink

    def no_link(*args):
        raise OSError("filesystem has no hard links")

    def replace(src, dst):
        if failure != "none" and dst == output:
            raise OSError("primary error")
        if failure == "rollback" and Path(src).name == "previous":
            raise OSError("secondary error")
        return original(src, dst)

    def locked(path, *args, **kwargs):
        if path == html:
            raise OSError("cannot remove")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "link", no_link)
    monkeypatch.setattr(os, "replace", replace)
    if failure == "unlink":
        monkeypatch.setattr(Path, "unlink", locked)
    args = html, output, result, json.dumps(result), _atomic_write_text
    if failure == "none":
        write_reports(*args)
        assert json.loads(output.read_bytes()) == result
        assert result["report_sha256"] in html.read_text(encoding="utf8")
    else:
        with pytest.raises(OSError, match="primary error"):
            write_reports(*args)
        assert not output.exists()
        if failure == "publish":
            assert html.read_bytes() == b"prior"
