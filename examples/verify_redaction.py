"""Synthetic masking checks with a CPU-only, optional Presidio comparison.

All examples are fixed test strings. No production input files or language
models are used. Masked text and benign strings are evaluated separately.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

from worldflux_cli.redaction import scrub_text, strip_biometrics, telemetry_only


def sample(template: str, *tokens: str) -> tuple[str, str]:
    return template.format(*tokens), template.format(*(["[MASK]"] * len(tokens)))


MASKED = [
    sample("https://demo.example.net/op/{}?lang=ja", "alpha+2@example.net"),
    sample("https://demo.example.com/?email={}&site=a", "beta%40example%2eorg"),
    sample("mailto:{}?subject=run3", "test.user%40example.org"),
    sample("URL: https://user.example/owner/{}", "ops%2Bbranch%40example.net"),
    sample("https://example.net/lane?contact={}", "owner%2540example.net"),
    sample("page: https://example.com/?email={}&return=home", "tester%40example%2Enet"),
    sample("issue status={} / {}.", "δ@example.net", "2001:db8:1024:0:0:0:0:11"),
    sample("pair: <{}> <{}>", "lead@example.net", "aux@example.net"),
    sample("cc {}. Call {}!", "u@xn--e1afmkfd.example", "+1 202 555 0181 x. 22"),
    sample("office {} / signal {}.", "212/555/0108", "203.0.113.99"),
    sample("tel:{}?source=scan", "+12025550132;ext=0022"),
    sample("office {} or {} during shift.", "+1-202-555-0117;EXT=8", "(202) 555.0160 ext:0003"),
    sample("enquiries {} loaded.", "+44 7700 900222 extension. 114"),
    sample("routing {} by command", "+49 30 00000000"),
    sample("agent {} and volume {}", "201.555.0115", "::1"),
    sample("host [wearable], endpoint [{}]:5080", "2001:db8::a"),
    sample("http://{}:4056/index?q={}", "192.0.2.233", "x@example.org"),
    sample("link http://{}:4047/track", "198.51.100.237"),
    sample("remote {} via [{}]", "203.0.113.37", "::ffff:192.0.2.5"),
    sample("debug: {} {}", "000-00-0000", "4111 1111 1111 1111"),
    sample("channel {} to {}", "ops123@example.com", "202\u2009555\u20090122"),
    sample("contact={} confirmation={}.", "lead@example.com", "+1 202 555 0149"),
    sample("notify {}—{}", "robot+4@example.org", "ops+5@example.org"),
    sample("admin={}", "shifts@example.technology"),
    sample("alarm: {}", "support@example.org"),
    sample("spool {} / {}", "agent@demo.example.org", "ops@demo.example.org"),
]
SAFE = [
    "t=2026-12-31 12:13:14Z",
    "cache key=lane-a_17",
    "version 2.1.3.4 loaded",
    "calibration 0.1234 0.125",
    "macOS 15.6",
    "fatal code E4030 on topic /core/scan",
    "ERR-210-010",
    "fleet-2026/11/28-db",
    "pose 1.03452 m",
    "log_time 1783888855500111222",
    "gait A→B",
    "frame 1111111111111111",
    "slot:yellow-r1",
    ".sample-hz 125",
    "12:03:49.123456789",
    "accel 2.11e-7",
    "delta +1234.5673",
    "test: ab::f0",
    "epoch=1700000000123",
    "speed 3.72",
    "version v10.3.14.5",
    "view=eye_left",
    "timestep 0.01s",
    "PSNR 18.9",
    "stop=0.69",
    "location_quality=0.7",
    "duration 12.3 / 14.4 s",
    "ts=18446744073709551615",
    "no match domain@local",
    "rx sensor 123/456/789",
    "distance 101.10.3 m",
    "units m/sec",
    "Error: 11:22:33:44",
    "VERSION: 192.168.1.1",
    "URDF axis 0.2,-0.7,0.9",
    "node='inference/controller'",
    "camera_enabled=true",
]


def _reference():
    import spacy
    import tldextract
    from presidio_analyzer import predefined_recognizers as recognizers
    from presidio_anonymizer import AnonymizerEngine

    spacy.require_cpu()
    # Only the packaged suffix snapshot. The email recognizer otherwise
    # allows a remote update on its first lookup.
    tldextract.extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
    detectors = [
        getattr(recognizers, name)()
        for name in (
            "EmailRecognizer",
            "PhoneRecognizer",
            "UsSsnRecognizer",
            "IpRecognizer",
            "CreditCardRecognizer",
        )
    ]
    engine = AnonymizerEngine()

    def mask(text: str) -> str:
        matches = [
            hit
            for recognizer in detectors
            for hit in recognizer.analyze(text, entities=recognizer.supported_entities)
        ]
        return engine.anonymize(text=text, analyzer_results=matches).text

    return mask


def _strict_checks() -> int:
    core = {
        "timestamp_ns": 1798685500123456879,
        "action": [-0.0, 0.125, 2.0000000000003],
        "observation.state": [0.11, 0.123, -99.0],
    }
    marker = "SYNTHETIC_PRIVATE"
    cases = []
    for field in (
        "navigation",
        "contacts",
        "dynamics",
        "geometry",
        "interlock",
        "action_provenance",
        "sensor_state",
        "chunk_state",
    ):
        for value in (marker, {marker: 1234567890}, {"other": [marker, 1234567890]}, [marker], 999000111):
            cases.append({**core, field: value})
    for key in (
        "timestamp",
        "tick",
        "collision",
        "friction_mu",
        "frame_index",
        "requested_action",
        "executed_action",
    ):
        for value in (marker, [marker, 1, 2], {"privacy": marker}):
            cases.append({**core, key: value})
    for key in (
        f"observation.images.{marker}",
        f"custom_{marker}",
        "alias@example.org",
        f"actor-{marker}.operatorName",
    ):
        cases.append({**core, key: {marker: 1}})
    for index, row in enumerate(cases):
        categories: set[str] = set()
        cleaned, _ = strip_biometrics(row, categories)
        selected, _ = telemetry_only(cleaned)
        if selected != core or marker in str(categories):
            raise AssertionError(f"Unexpected telemetry-only fields or labels in case {index}")
    return len(cases)


def _normalize_masks(text: str) -> str:
    return re.sub(
        r"<(?:EMAIL_ADDRESS|PHONE_NUMBER|IP_ADDRESS|US_SSN|CREDIT_CARD)>|\[REDACTED_PII\]",
        "[MASK]",
        text,
    )


def _encoded_mail(method, cohort: str) -> dict:
    """Keep the blind cases and post-inspection regression cases separate."""
    path = Path(__file__).with_name(f"encoded-mail-{cohort}.json")
    groups = {k: {"total": 0, "exact": 0} for k in ("mask", "safe")}
    failures = []
    for case in json.loads(path.read_bytes()):
        group = groups["safe" if case["kind"] == "control" else "mask"]
        group["total"] += 1
        masked = method(case["source"])
        if _normalize_masks(masked) == _normalize_masks(case["expected"]):
            group["exact"] += 1
        else:
            failures.append(case["name"])
    return {"summary": groups, "mismatches": failures}


def _evaluate_text(method) -> dict:
    rows = []
    for original, expected in MASKED + [(x, x) for x in SAFE]:
        result = method(original)
        comparison = _normalize_masks(result)
        rows.append(
            {
                "source": original,
                "expected": expected,
                "group": "safe" if expected == original else "mask",
                "actual": result,
                "exact": comparison == expected,
            }
        )
    summary = {
        group: {
            "total": sum(row["group"] == group for row in rows),
            "exact": sum(row["group"] == group and row["exact"] for row in rows),
        }
        for group in ("mask", "safe")
    }
    return {
        "summary": summary,
        "rows": rows,
        "encoded_mail": {
            cohort: _encoded_mail(method, cohort) for cohort in ("holdout", "regressions")
        },
    }


def evaluate(reference: bool = False) -> dict:
    result = _evaluate_text(lambda text: scrub_text(text)[0])
    result["strict_rows"] = _strict_checks()
    if reference:
        result["presidio_subset"] = _evaluate_text(_reference())
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate("--presidio" in sys.argv), ensure_ascii=True, indent=2))
