"""Delivery tests use local synthetic bytes. No vendor data or network calls."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import runpy

import pytest

from worldflux_cli import delivery as d
from worldflux_cli.cli import run_cli

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
STUDY = runpy.run_path(str(EXAMPLES / "input_contract_cases.py"))


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def frames(n=40):
    return [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 30,
            "action": [i / 90],
            "observation.state": [i / 90],
        }
        for i in range(n)
    ]


def jsonl(path, rows):
    path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")


class Lot:
    def __init__(self, tmp, kind="mcap"):
        self.root = tmp / "box"
        self.root.mkdir()
        self.manifest = tmp / "inventory.json"
        self.req = tmp / "buyer.json"
        self.receipt = tmp / "receipt.json"
        self.html = tmp / "report.html"
        self.policy = {"schemaVersion": d.REQUIREMENTS, "delivery_id": "arm-017", "kind": kind}
        if kind == "mcap":
            self.policy.update(
                min_recordings=1,
                input_contract=json.loads((EXAMPLES / "paired-input-contract.json").read_bytes()),
            )
            self.file = self.root / "run.mcap"
            self.file.write_bytes(STUDY["build"]("base"))
        else:
            self.policy.update(min_episodes=1, min_frames=40, action_dim=1, state_dim=1)
            self.file = self.root / "demo.jsonl"
            jsonl(self.file, frames())
        write(self.req, self.policy)
        self.seal()

    def seal(self):
        write(self.manifest, d.make_manifest(self.root, "arm-017"))

    def scan(self, prev=None):
        return d.inspect_delivery(self.root, self.manifest, self.req, prev)

    def run(self, *extra):
        return run_cli(
            list(
                map(
                    str,
                    [
                        "accept",
                        self.root,
                        "--manifest",
                        self.manifest,
                        "--requirements",
                        self.req,
                        "--json",
                        self.receipt,
                        "--report",
                        self.html,
                        *extra,
                    ],
                )
            )
        )


@pytest.mark.parametrize("case", STUDY["CASES"])
def test_delivery_mcap_cases(tmp_path, case):
    lot = Lot(tmp_path)
    lot.file.write_bytes(STUDY["build"](case))
    lot.seal()
    rejected = STUDY["CASES"][case][0] == 3
    assert lot.run() == int(rejected)
    data = json.loads(lot.receipt.read_bytes())
    assert data["verdict"] == ("REJECT" if rejected else "ACCEPT")
    assert data["report_sha256"] in lot.html.read_text(encoding="utf-8")
    assert data == lot.scan()
    assert data["report_sha256"] == d._digest(
        {k: v for k, v in data.items() if k != "report_sha256"}
    )
    assert data["requirements_sha256"] == hashlib.sha256(lot.req.read_bytes()).hexdigest()
    if case == "blackout":
        html = lot.html.read_text(encoding="utf-8")
        assert "/scan · 1050.0 ms gap (limit 60 ms)" in html
        assert "11955000000 to 13005000000 ns" in html
        assert "80 messages (minimum 90)" in html and "80 matched within" in html
    if case == "entire_period":
        assert data["findings"][0]["violations"][0]["matched"] == 99


def test_delivery_resubmission(tmp_path):
    lot = Lot(tmp_path)
    lot.file.write_bytes(STUDY["build"]("blackout"))
    lot.seal()
    assert lot.run() == 1
    old = tmp_path / "old.json"
    lot.receipt.rename(old)
    lot.file.write_bytes(STUDY["build"]("base"))
    assert lot.scan()["findings"][0]["code"] == "MISMATCH"
    lot.seal()
    assert lot.run("--previous", old) == 0
    doc = json.loads(lot.receipt.read_bytes())
    assert doc["redelivery"]["changed"] == ["run.mcap"]
    assert doc["redelivery"]["previous_sha256"] == json.loads(old.read_bytes())["report_sha256"]
    assert doc["verdict"] == lot.scan()["verdict"] == "ACCEPT"
    old_bytes = old.read_bytes()
    write(old, {**json.loads(old_bytes), "verdict": "ACCEPT"})
    with pytest.raises(ValueError):
        lot.scan(old)
    old.write_bytes(old_bytes)
    write(lot.req, {**lot.policy, "min_recordings": 2})
    with pytest.raises(ValueError):
        lot.scan(old)


@pytest.mark.parametrize(
    "problem", ["missing", "extra", "changed", "duplicate", "foreign", "id", "quantity", "broken"]
)
def test_delivery_inventory_problems(tmp_path, problem):
    lot = Lot(tmp_path)
    if problem == "missing":
        lot.file.unlink()
    if problem == "extra":
        (lot.root / "extra").write_bytes(b"x")
    if problem == "changed":
        lot.file.write_bytes(lot.file.read_bytes()[:-1] + b"x")
    if problem == "duplicate":
        (lot.root / "dup.mcap").write_bytes(lot.file.read_bytes())
        lot.seal()
    if problem == "foreign":
        (lot.root / "readme").write_bytes(b"x")
        lot.seal()
    if problem == "id":
        write(lot.req, {**lot.policy, "delivery_id": "other"})
    if problem == "quantity":
        write(lot.req, {**lot.policy, "min_recordings": 2})
    if problem == "broken":
        lot.file.write_bytes(b"broken")
        lot.seal()
    assert lot.scan()["verdict"] == "REJECT"


@pytest.mark.parametrize("bad", ["../x", "/absolute", "a//b", "C:/root", "x\\y", "a/./b", "x."])
def test_delivery_manifest_path_validation(tmp_path, bad):
    lot = Lot(tmp_path)
    m = json.loads(lot.manifest.read_bytes())
    m["files"][bad] = m["files"]["run.mcap"]
    write(lot.manifest, m)
    with pytest.raises(ValueError):
        lot.scan()


def test_delivery_refuses_aliased_paths_and_output_in_source(tmp_path):
    lot = Lot(tmp_path)
    original = lot.file.read_bytes()
    assert lot.run("--json", lot.file) == 2
    assert lot.run("--report", lot.root / "new.htm") == 2
    assert lot.run("--report", lot.req) == 2
    assert lot.run("--report", lot.receipt) == 2
    assert not lot.receipt.exists() and lot.file.read_bytes() == original
    os.link(lot.file, tmp_path / "alias")
    with pytest.raises(ValueError):
        lot.scan()


def test_delivery_refuses_symlinks(tmp_path):
    lot = Lot(tmp_path)
    try:
        (lot.root / "linked").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(ValueError):
        lot.scan()


def test_delivery_mutation_during_inspection(tmp_path, monkeypatch):
    lot = Lot(tmp_path)
    fn = d._recording

    def mutate(*args):
        (lot.root / "new").write_bytes(b"changed")
        return fn(*args)

    monkeypatch.setattr(d, "_recording", mutate)
    with pytest.raises(ValueError, match="changed"):
        lot.scan()


def test_accept_distinguishes_inventory_only_files(tmp_path, monkeypatch, capsys):
    from worldflux_cli.delivery_report import delivery_summary, delivery_text

    lot = Lot(tmp_path, "trajectory")
    assert "INVENTORY_ONLY" not in delivery_text(lot.scan())
    (lot.root / "videos").mkdir()
    (lot.root / "videos/a.mp4").write_bytes(b"broken mp4")
    (lot.root / "meta").mkdir()
    write(lot.root / "meta/info.json", {})
    lot.seal()
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "outputs"))
    assert lot.run("--format", "summary", "--github-summary") == 0
    receipt = json.loads(lot.receipt.read_bytes())
    assert receipt["verdict"] == "ACCEPT"
    assert receipt == lot.scan()
    assert receipt["report_sha256"] == d._digest(
        {k: v for k, v in receipt.items() if k != "report_sha256"}
    )
    warning = "Not content-inspected (INVENTORY_ONLY): 2 files (bytes hashed only; content not verified)"
    header = lot.html.read_text(encoding="utf-8").split("<h1>ACCEPT</h1>")[1].split("</header>")[0]
    for section in (
        "\n".join(delivery_summary(receipt)[:3]),
        "\n".join(delivery_text(receipt).splitlines()[:4]),
        header,
    ):
        assert "1 of 1 eligible files passed individual checks" in section
        assert warning in section
    for aggregate in (capsys.readouterr().out, summary.read_text(encoding="utf-8")):
        assert warning in aggregate
        for private in (*receipt["file_checks"], receipt["delivery_id"]):
            assert private not in aggregate


def test_delivery_does_not_echo_names_to_ci(tmp_path, monkeypatch, capsys):
    lot = Lot(tmp_path)
    (lot.root / "customer-private.txt").write_bytes(b"secret")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "outputs"))
    assert lot.run("--format", "summary", "--github-summary") == 1
    shown = capsys.readouterr().out + (tmp_path / "summary").read_text(encoding="utf8")
    assert "REJECT" in shown and "customer-private" not in shown and "secret" not in shown
    assert "verdict=REJECT" in (tmp_path / "outputs").read_text(encoding="utf8")
    assert "secret" not in lot.receipt.read_text(encoding="utf8")


@pytest.mark.parametrize(
    "kind",
    [
        "clean",
        "missing_action",
        "nan",
        "short",
        "dim",
        "clock",
        "idx",
        "episode",
        "constant",
        "cap",
        "both",
        "parquet",
    ],
)
def test_delivery_trajectory(tmp_path, kind, monkeypatch):
    lot = Lot(tmp_path, "trajectory")
    data = frames()
    expected = "REJECT"
    if kind == "clean":
        expected = "ACCEPT"
    if kind == "missing_action":
        del data[1]["action"]
    if kind == "nan":
        data[1]["action"] = [float("nan")]
    if kind == "short":
        data.pop()
    if kind == "dim":
        data[3]["observation.state"].append(1)
    if kind == "clock":
        data[4]["timestamp"] = 0
    if kind == "idx":
        data[2]["frame_index"] = 0
    if kind == "episode":
        write(lot.req, {**lot.policy, "min_episodes": 2})
    if kind == "constant":
        for row in data:
            row["action"] = [1.0]
        expected = "REVIEW"
    if kind in ("cap", "both"):
        monkeypatch.setattr(d, "MAX_ROWS", 3)
        expected = "INCOMPLETE" if kind == "cap" else "REJECT"
    jsonl(lot.file, data)
    if kind == "parquet":
        pa = pytest.importorskip("pyarrow")
        pq = pytest.importorskip("pyarrow.parquet")
        lot.file.unlink()
        chunk = lot.root / "data" / "chunk-000"
        chunk.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(data), chunk / "file-000.parquet")
        expected = "ACCEPT"
    lot.seal()
    if kind == "both":
        (lot.root / "extra").write_text("abc")
    report = lot.scan()
    assert report["verdict"] == expected
    if kind == "both":
        assert report["counts"] == {"INCOMPLETE": 1, "REJECT": 1}
    assert lot.run() == d.EXIT[expected]


def test_manifest_creation_duplicate_keys_and_empty(tmp_path):
    lot = Lot(tmp_path)
    actual = tmp_path / "manifest.json"
    assert (
        run_cli(
            ["delivery-manifest", str(lot.root), "--delivery-id", "arm-017", "--out", str(actual)]
        )
        == 0
    )
    assert json.loads(actual.read_bytes()) == json.loads(lot.manifest.read_bytes())
    lot.req.write_text('{"kind":"bad",' + lot.req.read_text()[1:])
    assert lot.run() == 2
    lot.file.unlink()
    with pytest.raises(ValueError):
        d.make_manifest(lot.root, "empty")


def test_html_escapes_filenames(tmp_path):
    from worldflux_cli.delivery_report import delivery_html

    doc = Lot(tmp_path).scan()
    doc["findings"] = [{"code": "MISSING", "file": "<script>unsafe</script>", "severity": "REJECT"}]
    html = delivery_html(doc)
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "Content-Security-Policy" in html


@pytest.mark.parametrize("payload", [b"", b"{bad json}", b"\xff", b'{"action":[],"action":[1]}'])
def test_trajectory_rejects_empty_and_malformed(tmp_path, payload):
    lot = Lot(tmp_path, "trajectory")
    lot.file.write_bytes(payload)
    lot.seal()
    assert lot.scan()["verdict"] == "REJECT"


def test_shard_order_and_row_budget(tmp_path, monkeypatch):
    lot = Lot(tmp_path, "trajectory")
    monkeypatch.setattr(d, "MAX_ROWS", 40)
    rows = frames()
    jsonl(lot.file, rows[20:])
    second = lot.root / "b.jsonl"
    jsonl(second, rows[:20])
    lot.seal()
    assert lot.scan()["verdict"] == "ACCEPT"
    jsonl(second, rows[:19] + [{}])
    jsonl(lot.root / "c.jsonl", rows[:20])
    lot.seal()
    data = lot.scan()
    assert data["counts"] == {"REJECT": 1}
    assert data["passed_files"] == 2


def test_mcap_meets_quantity_only_after_checks(tmp_path, monkeypatch):
    lot = Lot(tmp_path)
    lot.file.write_bytes(STUDY["build"]("blackout"))
    lot.seal()
    result = lot.scan()
    assert result["summary"]["recordings"] == 0
    assert "MIN_RECORDINGS" in [f["code"] for f in result["findings"]]

    def unavailable(*args):
        raise d.DecodeLimitError("budget")

    monkeypatch.setattr(d, "check_mcap_bytes", unavailable)
    result = lot.scan()
    assert result["verdict"] == "INCOMPLETE"
    assert result["summary"]["unverified"] == 1


def test_manifest_case_alias_and_size_limit(tmp_path, monkeypatch):
    lot = Lot(tmp_path)
    original = json.loads(lot.manifest.read_bytes())
    original["files"]["RUN.MCAP"] = original["files"]["run.mcap"]
    write(lot.manifest, original)
    with pytest.raises(ValueError):
        lot.scan()
    monkeypatch.setattr(d, "MAX_FILES", 1)
    (lot.root / "other.mcap").write_bytes(b"other")
    with pytest.raises(ValueError):
        lot.seal()


@pytest.mark.parametrize(
    "error,status",
    [
        ("ArrowNotImplementedError", "INCOMPLETE"),
        ("ArrowMemoryError", "INCOMPLETE"),
        ("ArrowInvalid", "REJECT"),
        ("budget", "INCOMPLETE"),
        ("warning", "REJECT"),
    ],
)
def test_delivery_parquet_limits_and_corruption(tmp_path, monkeypatch, error, status):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from worldflux_cli import mcap_parser as parser

    lot = Lot(tmp_path, "trajectory")
    lot.file.unlink()
    pq.write_table(pa.Table.from_pylist(frames()), lot.root / "data.parquet")
    lot.seal()
    if error == "budget":
        monkeypatch.setattr(parser, "MAX_TOTAL_UNCOMPRESSED_BYTES", 1)
    else:

        def bad(raw, warnings):
            if error == "warning":
                warnings.append("unexpected")
                return frames()
            raise getattr(pa, error)("not for export")

        monkeypatch.setattr(parser, "_parse_parquet_bytes", bad)
    result = lot.scan()
    assert result["verdict"] == status
    expected = {
        "ArrowNotImplementedError": ("CHECK_UNAVAILABLE", "UNSUPPORTED_CODEC"),
        "ArrowMemoryError": ("CHECK_UNAVAILABLE", "DECODE_BUDGET"),
        "budget": ("CHECK_UNAVAILABLE", "DECODE_BUDGET"),
        "warning": ("UNREADABLE_DATA", "INVALID_FORMAT"),
        "ArrowInvalid": ("UNREADABLE_DATA", "INVALID_FORMAT"),
    }
    (issue,) = result["findings"]
    assert (issue["code"], issue["reason"]) == expected[error]
    assert "not for export" not in json.dumps(result)


def test_delivery_output_limits(tmp_path, monkeypatch):
    lot = Lot(tmp_path)
    monkeypatch.setattr(d, "MAX_DOCUMENT", 10)
    target = tmp_path / "new.json"
    assert (
        run_cli(["delivery-manifest", str(lot.root), "--delivery-id", "abc", "--out", str(target)])
        == 2
    )
    assert not target.exists()
    assert lot.run() == 2
    assert not lot.receipt.exists() and not lot.html.exists()


@pytest.mark.parametrize(
    "size,groups,verdict,code,reason",
    [
        (0, 1, "INCOMPLETE", "CHECK_UNAVAILABLE", "DECODE_BUDGET"),
        (2, 1, "INCOMPLETE", "CHECK_UNAVAILABLE", "DECODE_BUDGET"),
        (None, 1, "REJECT", "UNREADABLE_DATA", "INVALID_FORMAT"),
        (-1, 1, "REJECT", "UNREADABLE_DATA", "INVALID_FORMAT"),
        (0, -1, "REJECT", "UNREADABLE_DATA", "INVALID_FORMAT"),
        (1, None, "REJECT", "UNREADABLE_DATA", "INVALID_FORMAT"),
        (1, True, "REJECT", "UNREADABLE_DATA", "INVALID_FORMAT"),
    ],
)
def test_parquet_streaming_budget(tmp_path, monkeypatch, size, groups, verdict, code, reason):
    from types import SimpleNamespace
    from worldflux_cli import mcap_parser as parser

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    batch = pa.RecordBatch.from_pylist(frames())

    def iter_batches(*, columns, batch_size):
        assert "action" in columns and batch_size <= 512
        yield batch

    meta = SimpleNamespace(
        num_rows=40,
        num_row_groups=groups,
        row_group=lambda i: SimpleNamespace(total_byte_size=size),
    )
    monkeypatch.setattr(
        pq,
        "ParquetFile",
        lambda stream: SimpleNamespace(
            metadata=meta, schema_arrow=batch.schema, iter_batches=iter_batches
        ),
    )
    monkeypatch.setattr(parser, "MAX_TOTAL_UNCOMPRESSED_BYTES", 1)
    lot = Lot(tmp_path, "trajectory")
    lot.file.rename(lot.root / "numeric.parquet")
    lot.seal()
    result = lot.scan()
    assert result["verdict"] == verdict
    (issue,) = result["findings"]
    assert (issue["code"], issue["reason"]) == (code, reason)


def test_no_parquet_dependency(tmp_path, monkeypatch):
    import sys

    lot = Lot(tmp_path, "trajectory")
    lot.file.rename(lot.root / "data.parquet")
    lot.seal()
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    result = lot.scan()
    assert result["verdict"] == "INCOMPLETE"
    (issue,) = result["findings"]
    assert (issue["code"], issue["reason"]) == ("CHECK_UNAVAILABLE", "UNSUPPORTED_CODEC")


def test_delivery_guard_hardlink_and_oserror(tmp_path, monkeypatch, capsys):
    lot = Lot(tmp_path)
    alias = tmp_path / "alias.json"
    os.link(lot.req, alias)
    before = lot.req.read_bytes()
    assert lot.run("--json", alias) == 2
    assert lot.req.read_bytes() == before

    def unavailable(self, path):
        raise OSError("metadata race")

    assert "different files" in capsys.readouterr().err
    monkeypatch.setattr(Path, "samefile", unavailable)
    assert lot.run("--json", alias) == 2
    assert "metadata race" in capsys.readouterr().err
    assert lot.req.read_bytes() == before and not lot.html.exists()


def test_accept_rollback_on_json_publish_failure(tmp_path, monkeypatch):
    import errno

    lot = Lot(tmp_path)
    lot.html.write_bytes(b"prior html")
    lot.receipt.write_bytes(b"prior json")
    original = os.replace

    def fail_json(src, dst):
        if dst == lot.receipt:
            raise OSError(errno.EXDEV, "cross-device link")
        return original(src, dst)

    monkeypatch.setattr(os, "replace", fail_json)
    before = set(tmp_path.iterdir())
    assert lot.run() == 2
    assert lot.html.read_bytes() == b"prior html"
    assert lot.receipt.read_bytes() == b"prior json"
    assert set(tmp_path.iterdir()) == before


def test_accept_protects_implicit_ci_destinations(tmp_path, monkeypatch):
    lot = Lot(tmp_path)
    for path in (lot.file, lot.root / "new", lot.req, lot.receipt):
        before = path.read_bytes() if path.exists() else None
        monkeypatch.setenv("GITHUB_OUTPUT", str(path))
        assert lot.run() == 2
        assert (path.read_bytes() if path.exists() else None) == before
        assert not lot.html.exists()


def test_snapshot_rejects_same_length_substitution_before_yield(tmp_path, monkeypatch):
    root = tmp_path / "lot"
    root.mkdir()
    member = root / "sample"
    member.write_bytes(b"good")
    inventory = d._inventory(root)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"swap")
    original = os.open

    def replace_on_open(path, flags, *args, **kwargs):
        if Path(path).name == member.name:
            replacement.replace(member)
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", replace_on_open)
    if original in os.supports_dir_fd:
        monkeypatch.setattr(os, "supports_dir_fd", os.supports_dir_fd | {replace_on_open})
    with pytest.raises(ValueError, match="changed"):
        next(d._snapshot(root, inventory))


def test_previous_receipt_cannot_substitute_boolean_for_byte_count(tmp_path):
    lot = Lot(tmp_path)
    receipt = lot.scan()
    receipt.pop("report_sha256")
    receipt["inventory"]["run.mcap"]["bytes"] = True
    receipt["report_sha256"] = d._digest(receipt)
    with pytest.raises(ValueError, match="size or digest"):
        lot.scan(write(lot.receipt, receipt))
