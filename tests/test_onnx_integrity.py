"""CPU-only checks for standard ONNX graph fields and storage diagnostics."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

import pytest

from worldflux_cli import inspect_onnx_bytes, inspect_onnx_file
from worldflux_cli.cli import run_cli
from worldflux_cli.mod_gate import _evaluate_onnx_drift


def varint(value):
    raw = bytearray()
    while value > 127:
        raw.append(128 | value & 127)
        value >>= 7
    return bytes(raw) + bytes([value])


def field(key, value):
    if isinstance(value, int):
        return varint(key << 3) + varint(value)
    if isinstance(value, str):
        value = value.encode()
    return varint((key << 3) | 2) + varint(len(value)) + value


def tensor(dtype, dims, values, name="weights", storage=9):
    return (
        b"".join(field(1, n) for n in dims)
        + field(2, dtype)
        + field(8, name)
        + (field(storage, values) if values is not None else b"")
    )


def model(graph, extra=b""):
    return field(1, 14) + field(7, graph) + field(8, field(2, 23)) + extra


def node(name, attrs=b""):
    return field(1, field(4, name) + attrs)


def attribute(name, key, value, kind):
    # AttributeProto.type is the discriminator. It is not the wire field ID.
    return field(5, field(1, name) + field(key, value) + field(20, kind))


def external(name, location, *, shape=(2,), dtype=1, **meta):
    entries = {"location": location, **meta}
    return (
        tensor(dtype, shape, None, name)
        + b"".join(
            field(13, field(1, key) + field(2, str(value))) for key, value in entries.items()
        )
        + field(14, 1)
    )


def _vectors():
    for dtype, size in [(21, 3), (22, 3), (23, 3), (25, 2), (26, 2), (27, 4), (28, 4)]:
        for adjustment in [0, -1, 1]:
            yield (
                f"raw_{dtype}_{adjustment}",
                model(node("Identity") + field(5, tensor(dtype, [5], bytes(size + adjustment)))),
                (0, int(adjustment != 0)),
            )
        count = 5 if dtype in (27, 28) else size
        yield (
            f"typed_{dtype}",
            model(node("Identity") + field(5, tensor(dtype, [5], bytes(count), storage=5))),
            (0, 0),
        )
    for dtype, values, storage, numel, nonfinite in [
        (1, struct.pack("<f", float("nan")), 4, 1, 1),
        (11, struct.pack("<d", float("inf")), 10, 1, 1),
        (14, struct.pack("<ff", float("inf"), float("nan")), 9, 1, 2),
        (15, struct.pack("<dd", float("nan"), 1.0), 10, 1, 1),
        (16, struct.pack("<H", 0x7F80), 9, 1, 1),
        (24, b"\x00\xff\xfe", 9, 3, 1),
        (24, b"\xff\x01", 5, 1, 1),
    ]:
        yield (
            f"typed_nonfinite_{dtype}_{storage}",
            model(node("Identity") + field(5, tensor(dtype, [numel], values, storage=storage))),
            (nonfinite, 0),
        )
    yield "empty", model(node("Identity") + field(5, tensor(1, [1, 0, 11], b""))), (0, 0)
    yield "scalar", model(node("Identity") + field(5, tensor(1, [], bytes(4)))), (0, 0)
    yield "bool_invalid", model(node("Identity") + field(5, tensor(9, [1], b"\x02"))), (0, 1)
    yield "missing", model(node("Identity") + field(5, tensor(1, [3], None))), (0, 1)
    yield (
        "typed_invalid",
        model(node("Identity") + field(5, tensor(1, [1], b"\x01", storage=5))),
        (0, 1),
    )
    yield (
        "mixed_storage",
        model(node("Identity") + field(5, tensor(1, [1], bytes(4)) + field(4, bytes(4)))),
        (0, 1),
    )
    yield (
        "packed_numbers",
        model(
            node(
                "Custom", attribute("ints", 8, b"\x00\x01", 7) + attribute("floats", 7, bytes(8), 6)
            )
        ),
        (0, 0),
    )
    bad = tensor(1, [2], struct.pack("<f", float("nan")), name="bad_length")
    nonfinite = tensor(1, [1], struct.pack("<f", float("inf")), name="bad_number")
    graph = node("Constant", attribute("value", 5, nonfinite, 4)) + field(5, bad)
    yield (
        "continue_after_defect",
        model(field(5, bad) + node("If", attribute("else_branch", 6, graph, 5))),
        (3, 2),
    )
    yield "repeated_graphs", model(node("Custom", attribute("branches", 11, graph, 10))), (2, 1)
    yield "list_tensors", model(node("Custom", attribute("values", 10, nonfinite, 9))), (1, 0)
    yield (
        "sparse_list",
        model(
            node(
                "Custom",
                attribute(
                    "values", 23, field(1, nonfinite) + field(2, tensor(7, [1], bytes(8))), 12
                ),
            )
        ),
        (1, 0),
    )
    yield (
        "scalar_constant",
        model(
            node(
                "Constant",
                field(
                    5,
                    field(1, "value_float")
                    + varint((2 << 3) | 5)
                    + struct.pack("<f", float("nan"))
                    + field(20, 1),
                ),
            )
        ),
        (1, 0),
    )
    yield (
        "packed_constants",
        model(
            node(
                "Constant",
                attribute("value_floats", 7, struct.pack("<2f", float("inf"), float("nan")), 6),
            )
        ),
        (2, 0),
    )
    fn = field(1, "nested") + field(7, field(4, "Constant") + attribute("value", 5, nonfinite, 4))
    yield "local_function", model(node("nested"), field(25, fn)), (1, 0)
    for _ in range(9):
        graph = node("Loop", attribute("body", 6, graph, 5))
    yield "deep", model(graph), (2, 1)


@pytest.mark.parametrize(
    "data,expected", [pytest.param(data, expected, id=name) for name, data, expected in _vectors()]
)
def test_tensor_storage_and_numeric_counts_are_distinct(data, expected):
    report = inspect_onnx_bytes("model.onnx", data)
    assert (report.nan_inf_weight_count, report.tensor_issue_count) == expected
    assert report.numeric_coverage == ("INCOMPLETE" if expected[1] else "COMPLETE")
    assert all(f["location"] and f["count"] > 0 for f in report.tensor_findings)
    assert bool(report.tensor_findings) == any(expected)


def test_subgraph_continues_after_a_storage_error():
    data = next(data for name, data, _ in _vectors() if name == "continue_after_defect")
    report = inspect_onnx_bytes("policy.onnx", data)
    assert report.parameter_count == 4
    assert report.initializer_count == 2 and report.attribute_tensor_count == 1
    assert report.op_histogram == {"If": 1, "Constant": 1}
    assert any(
        "else_branch/Constant" in f["location"] and f["location"].endswith("/bad_number")
        for f in report.tensor_findings
    )
    drift, _ = _evaluate_onnx_drift(data, data, "base.onnx", "new.onnx")
    assert drift.drift_flagged and drift.candidate_tensor_issue_count == 2


def test_reference_limit_is_not_a_silent_skip():
    graph = node("Identity")
    for _ in range(12):
        graph = node("If", attribute("then_branch", 6, graph, 5))
    with pytest.raises(ValueError, match="nesting depth"):
        inspect_onnx_bytes("deep.onnx", model(graph))


def test_browser_matches_cpu_on_generated_wire_vectors():
    if not shutil.which("node"):
        pytest.skip("Node required for browser parity")
    import base64

    vectors = []
    for name, data, _ in _vectors():
        report = inspect_onnx_bytes(name, data)
        vectors.append([name, base64.b64encode(data).decode("ascii"), report.to_dict()])
    script = """
import {readFileSync} from "node:fs";
import assert from "node:assert/strict";
import {inspectOnnxBuffer,estimateOnnxEdgeBudgetBrowser} from "./landing-page/app/audit/mcap-browser-parser.ts";
for(const [name, encoded, r] of JSON.parse(readFileSync(0,'utf8'))) {
 const result=await inspectOnnxBuffer(name,Uint8Array.from(Buffer.from(encoded,'base64')).buffer);
 assert.equal(result.parameterCount,r.parameter_count,name);
 assert.equal(result.initializerCount,r.initializer_count,name);
 assert.equal(result.attributeTensorCount,r.attribute_tensor_count,name);
 assert.equal(result.tensorBytes,r.tensor_bytes,name);
 assert.equal(result.tensorIssueCount,r.tensor_issue_count,name);
 assert.equal(result.numericCoverage,r.numeric_coverage,name);
 assert.equal(result.nanInfWeightCount,r.nan_inf_weight_count,name);
 assert.deepEqual(result.tensorFindings,r.tensor_findings,name);
 assert.equal(result.weightsSha256,r.weights_sha256,name);
 assert.equal(estimateOnnxEdgeBudgetBrowser(result).integrityOk, !r.nan_inf_weight_count && !r.tensor_issue_count,name);
}
"""
    subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module", "-e", script],
        cwd=Path(__file__).resolve().parents[3],
        input=json.dumps(vectors),
        text=True,
        check=True,
    )


def test_checksum_and_shared_external_slices(tmp_path):
    shared = tmp_path / "weights.bin"
    contents = struct.pack("<5f", float("nan"), 1.0, 2.0, 3.0, float("inf"))
    shared.write_bytes(contents)
    checksum = hashlib.sha1(contents, usedforsecurity=False).hexdigest()
    graph = node("Identity")
    for name, offset in [("a", 4), ("b", 12)]:
        graph += field(5, external(name, shared.name, offset=offset, length=8, checksum=checksum))
    file = tmp_path / "shared.onnx"
    file.write_bytes(model(graph))
    abstract = inspect_onnx_bytes(file.name, file.read_bytes())
    assert abstract.numeric_coverage == "INCOMPLETE" and abstract.external_data_verified is None
    report = inspect_onnx_file(file)
    assert report.external_data_verified is True
    assert report.tensor_bytes == 16 and report.parameter_count == 4
    assert report.numeric_coverage == "COMPLETE"
    assert report.nan_inf_weight_count == 1 and report.tensor_findings[0]["location"].endswith("/b")
    shared.write_bytes(bytes(4) + contents[4:])
    invalid = inspect_onnx_file(file)
    assert invalid.external_data_verified is False and invalid.numeric_coverage == "INCOMPLETE"
    assert invalid.tensor_issue_count == 0 and invalid.nan_inf_weight_count == 0
    assert all(f["reason"] == "external_checksum_mismatch" for f in invalid.tensor_findings)


@pytest.mark.parametrize(
    "meta",
    [
        {"offset": "-1"},
        {"offset": "1.5"},
        {"offset": "junk"},
        {"offset": "1_0"},
        {"length": "0"},
        {"length": "12"},
        {"length": "1"},
        {"length": "bad"},
        {"checksum": "incorrect"},
    ],
)
def test_external_ranges_must_match_declared_storage(tmp_path, meta):
    (tmp_path / "weights.bin").write_bytes(bytes(8))
    file = tmp_path / "policy.onnx"
    file.write_bytes(model(node("Identity") + field(5, external("x", "weights.bin", **meta))))
    report = inspect_onnx_file(file)
    assert report.external_data_missing and report.external_data_verified is False
    assert report.numeric_coverage == "INCOMPLETE"
    assert not report.nan_inf_weight_count and not report.tensor_issue_count


def test_invalid_storage_blocks_budget_and_inspection(tmp_path, capsys):
    file = tmp_path / "short.onnx"
    file.write_bytes(model(node("Identity") + field(5, tensor(1, [3], bytes(9)))))
    assert run_cli(["inspect-onnx", str(file), "--fail-on", "any-issue", "--format", "text"]) == 2
    text = capsys.readouterr().out
    assert "INCOMPLETE" in text and "raw_length_mismatch" in text and "NaN/Inf: 0" in text
    assert run_cli(["check-onnx-budget", str(file), "--fail-on", "over-budget"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["tensor_issue_count"] == 1 and not report["integrity_ok"]
    assert not report["within_budget"]
    assert run_cli(["check-onnx-budget", str(file), "--hz", "0"]) == 2
    assert "Traceback" not in capsys.readouterr().err
    file.write_bytes(model(node("Identity") + field(5, tensor(1, [3], bytes(12)))))
    assert run_cli(["check-onnx-budget", str(file), "--hz", "30"]) == 0
    assert json.loads(capsys.readouterr().out)["budget_ms"] == 33.333


def _policy_graph(*, critic_first=False, dimension=2, action_name="action", weights=b""):
    def value(key, name, size):
        shape = field(1, field(1, 1)) + field(1, field(1 if isinstance(size, int) else 2, size))
        tensor_type = field(1, 1) + field(2, shape)
        return field(key, field(1, name) + field(2, field(1, tensor_type)))

    outputs = [value(12, action_name, dimension), value(12, "value", 1)]
    if critic_first:
        outputs.reverse()
    return model(value(11, "obs", 4) + b"".join(outputs) + weights)


@pytest.mark.parametrize("critic_first", [False, True])
def test_sim_check_policy_uses_named_actor_and_requires_known_shape(critic_first):
    from worldflux_cli.sim_check import check_sim_to_real_configs, parse_sim_artifact

    config = parse_sim_artifact("obs_dim: 4\naction_dim: 2", file_name="sim.yaml")
    for options, expected in (({}, True), ({"dimension": "N"}, False), ({"dimension": 1}, False),
                              ({"action_name": "unknown"}, False)):
        data = _policy_graph(critic_first=critic_first, **options)
        report = check_sim_to_real_configs(config, onnx_bytes=data)
        assert report["passed"] is expected
        if expected:
            assert report["onnx"]["output_name"] == "action" and report["onnx"]["output_shape"] == [1, 2]
        else:
            assert report["findings"][0]["code"] == "SR05"
    for raw, kind in ((b"short", "tensor_issue_count"), (struct.pack("<f", float("nan")), "nan_inf_weight_count")):
        report = check_sim_to_real_configs(config, onnx_bytes=_policy_graph(weights=field(5, tensor(1, [1], raw))))
        assert not report["passed"] and report["onnx"][kind] == 1
        assert report["onnx"]["tensor_findings"][0]["location"].endswith("/weights")


def test_sim_check_verifies_local_external_slices_and_protects_inputs(tmp_path, capsys):
    sim, policy, blob = tmp_path / "sim.yaml", tmp_path / "policy.onnx", tmp_path / "part.bin"
    sim.write_bytes(b"obs_dim: 4\naction_dim: 2")
    blob.write_bytes(struct.pack("<3f", float("nan"), 1, 2))
    policy.write_bytes(_policy_graph(weights=field(5, external("w", blob.name, offset=4, length=8))))
    argv = ["sim-check", str(sim), "--onnx", str(policy), "--json", "--fail-on-issues"]

    def check(expected):
        assert run_cli(argv) == expected
        return json.loads(capsys.readouterr().out)

    original = check(0)
    assert original["onnx"]["numeric_coverage"] == "COMPLETE"
    blob.write_bytes(struct.pack("<3f", float("nan"), 1, 3))
    other = check(0)
    assert original["evidence_sha256"] != other["evidence_sha256"]
    for path in policy, blob:
        raw = path.read_bytes()
        assert run_cli([*argv, "--out", str(path)]) == 2
        assert run_cli(["inspect-onnx", str(policy), "--json", str(path)]) == 2
        assert path.read_bytes() == raw
    blob.write_bytes(blob.read_bytes()[:-1])
    report = check(1)
    assert report["coverage_status"] == "INCOMPLETE"
    assert report["onnx"]["tensor_findings"][0]["reason"] == "external_range_mismatch"


def test_model_size_checked_before_reading(tmp_path, monkeypatch):
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(model(node("Identity")))
    monkeypatch.setattr("worldflux_cli.mcap_parser.MAX_RAW_INPUT_BYTES", 4)
    with pytest.raises(ValueError, match="safety limit"):
        inspect_onnx_file(model_file)


@pytest.mark.parametrize("extra", [[], ["--measure"]])
def test_budget_json_must_not_replace_model_or_external_weights(tmp_path, extra):
    policy = tmp_path / "policy.onnx"
    weights = tmp_path / "weights.bin"
    weights.write_bytes(struct.pack("<2f", 1, 2))
    policy.write_bytes(model(node("Identity") + field(5, external("w", weights.name))))
    for path in (policy, weights):
        original = path.read_bytes()
        args = ["check-onnx-budget", str(policy), "--json", str(path), *extra]
        assert run_cli(args) == 2
        assert path.read_bytes() == original


def _external_model(tmp_path, *refs):
    path = tmp_path / "policy.onnx"
    path.write_bytes(model(node("Identity") + b"".join(field(5, ref) for ref in refs)))
    return path


def test_external_directory_replaced_while_model_is_read(tmp_path, monkeypatch):
    from worldflux_cli import onnx_inspector as inspector

    root = tmp_path / "model"
    root.mkdir()
    model_path = _external_model(root, external("x", "weights.bin"))
    (root / "weights.bin").write_bytes(bytes(8))
    original = inspector.read_bounded_input_bytes

    def replace_root(path):
        data = original(path)
        root.rename(tmp_path / "old")
        root.mkdir()
        (root / "weights.bin").write_bytes(struct.pack("<2f", float("nan"), 1))
        return data

    monkeypatch.setattr(inspector, "read_bounded_input_bytes", replace_root)
    report = inspect_onnx_file(model_path)
    assert report.external_data_verified is False and report.nan_inf_weight_count == 0


def test_unreadable_tensor_path_and_hardlink_are_not_report_destinations(tmp_path):
    blob = tmp_path / "weights.bin"
    path = _external_model(tmp_path, external("x", blob.name, offset="invalid"))
    with pytest.raises(ValueError, match="external ONNX tensor"):
        inspect_onnx_file(path, report_path=blob)
    blob.write_bytes(bytes(8))
    alias = tmp_path / "alias"
    alias.hardlink_to(blob)
    path = _external_model(tmp_path, external("x", blob.name))
    with pytest.raises(ValueError, match="external ONNX tensor"):
        inspect_onnx_file(path, report_path=alias)


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("swap", ["parent", "leaf", "short"])
def test_external_tensor_swap_on_open(tmp_path, monkeypatch, fallback, swap):
    folder = tmp_path / "blobs"
    folder.mkdir()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    blob = folder / "weights.bin"
    blob.write_bytes(bytes(8))
    other = outside / blob.name
    other.write_bytes(struct.pack("<2f", float("nan"), 0))
    model_path = _external_model(tmp_path, external("x", "blobs/weights.bin"))
    original = os.open
    if not fallback and (original not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW")):
        pytest.skip("requires openat and O_NOFOLLOW")
    opened = []

    def swap_on_open(path, flags, *args, **kwargs):
        if Path(path).name == blob.name:
            if not fallback:
                assert kwargs["dir_fd"] is not None and flags & os.O_NOFOLLOW
                assert flags & os.O_NONBLOCK
            if swap == "parent":
                folder.rename(tmp_path / "old")
                folder.symlink_to(outside, target_is_directory=True)
            elif swap == "leaf":
                blob.unlink()
                blob.symlink_to(other)
            else:
                blob.write_bytes(b"short")
            opened.append(path)
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap_on_open)
    monkeypatch.setattr(os, "supports_dir_fd", set() if fallback else {swap_on_open})
    report = inspect_onnx_file(model_path)
    assert opened and report.nan_inf_weight_count == 0
    assert report.external_data_verified == (swap == "parent" and not fallback)


def test_external_checksum_cache_is_bound_to_opened_file(tmp_path, monkeypatch):
    blob = tmp_path / "weights.bin"
    blob.write_bytes(bytes(8))
    checksum = hashlib.sha1(bytes(8), usedforsecurity=False).hexdigest()
    replacement = tmp_path / "replacement"
    replacement.write_bytes(struct.pack("<2f", float("inf"), 0))
    path = _external_model(tmp_path, *(external(x, blob.name, checksum=checksum) for x in "ab"))
    original = os.fdopen
    seen = 0

    def replace_after_open(fd, *args, **kwargs):
        nonlocal seen
        if os.fstat(fd).st_size == 8:
            seen += 1
        return original(fd, *args, **kwargs)

    from worldflux_cli import onnx_inspector as inspector
    read_metadata = inspector._external_fields

    def replace_before_next_tensor(entries):
        if seen:
            replacement.replace(blob)
        return read_metadata(entries)

    monkeypatch.setattr(os, "fdopen", replace_after_open)
    monkeypatch.setattr(inspector, "_external_fields", replace_before_next_tensor)
    report = inspect_onnx_file(path)
    assert seen == 2 and report.external_data_verified is False
    assert report.nan_inf_weight_count == 0
    assert report.tensor_findings[0]["reason"] == "external_checksum_mismatch"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO")
def test_external_tensor_fifo_and_directory_are_not_opened_as_streams(tmp_path, monkeypatch):
    os.mkfifo(tmp_path / "fifo")
    (tmp_path / "folder").mkdir()
    model_path = _external_model(tmp_path, external("f", "fifo"), external("d", "folder"))
    original = os.open

    def checked(path, flags, *args, **kwargs):
        if Path(path).name == "fifo":
            assert flags & os.O_NONBLOCK
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", checked)
    monkeypatch.setattr(os, "supports_dir_fd", os.supports_dir_fd | {checked})
    report = inspect_onnx_file(model_path)
    assert report.external_data_verified is False
    assert [f["reason"] for f in report.tensor_findings] == ["external_file_unavailable"] * 2
