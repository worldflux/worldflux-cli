"""Standalone test configuration for the public worldflux-cli repository."""

from __future__ import annotations

from pathlib import Path
import pytest

_MONOREPO_ROOT = Path(__file__).resolve().parents[2]
_HAS_MONOREPO_ASSETS = (_MONOREPO_ROOT / "landing-page" / "app" / "audit" / "mcap-browser-parser.ts").is_file()

collect_ignore: list[str] = []
if not _HAS_MONOREPO_ASSETS:
    collect_ignore.extend([
        "test_action_execution.py",
        "test_adversarial_tri_round3.py",
        "test_adversarial_tri_round4.py",
        "test_adversarial_tri_round5.py",
        "test_ci_workflow_templates.py",
        "test_contact_explanations.py",
        "test_mcap_integrity.py",
    ])

_MONOREPO_ONLY_TESTS = frozenset({
    "test_recording_formats_and_browser_share_chunk_evidence",
    "test_triage_digest_matches_browser_with_static_joints_and_clock_reset",
    "test_browser_matches_cpu_on_generated_wire_vectors",
    "test_ros2_zstd_extended_cdr_non_kinematic_and_sarif_integrity",
    "test_sample_deliverable_html_cli_commands_execute_cleanly",
    "test_topic_coverage_kinematics_and_parquet_parity",
    "test_ci_gate_cli_symmetry_and_github_action_yml",
    "test_round2_p0_fixes_scaffolds_multiframe_zstd_parquet_and_verify_cmds",
    "test_pstack_round14_security_hardening",
    "test_pstack_round15_cli_browser_parity_fixes",
    "test_wflux_agent_manifest_json_and_skill_files",
    "test_action_yml_supports_offline_and_wheelhouse_dir",
})


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _HAS_MONOREPO_ASSETS:
        return
    skip_marker = pytest.mark.skip(
        reason="Requires sibling landing-page/ or safety-gate-action/ assets from full workspace."
    )
    for item in items:
        if item.name in _MONOREPO_ONLY_TESTS:
            item.add_marker(skip_marker)
