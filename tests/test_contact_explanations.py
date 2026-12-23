"""Keep computed P02 proximity separate from the recorded contact field."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from worldflux_cli import audit_bytes


def from_rows(*rows):
    return audit_bytes("activity.jsonl", "\n".join(map(json.dumps,rows)).encode("utf-8"))


def fixes(report):
    return [json.loads(line) for line in report.hard_negatives_jsonl.splitlines()]


@pytest.mark.parametrize(
    ("case","flags","close"),
    [("human-first",0,39),("amr-first",0,49),("mutual-go",1,9),("mutual-yield",0,0),("resolved",0,39)],
)
def test_crossings_keep_digest_but_explain_the_contact_proxy(case,flags,close):
    sample=Path(__file__).resolve().parents[3]/"landing-page/public/samples/coexistence"/(case+".mcap")
    report=audit_bytes(sample.name,sample.read_bytes())
    prior=json.loads(sample.with_suffix(".json").read_bytes())
    assert report.report_sha256==prior["report_sha256"]
    assert report.unsafe_collision_count==flags+close
    p02=next(a for a in report.axioms if a.code=="P02")
    assert p02.detail.startswith(f"{flags} with the contact flag set, {close} flagged only")
    rows=fixes(report)
    assert sum(row["collision"] is True for row in rows)==flags
    assert sum(row["p02_hit"] for row in rows)==flags+close
    assert not any("P03" in r["violated_axioms"] for r in rows)


def test_proximity_is_not_exported_as_a_contact_measurement():
    result=from_rows({"tick":0,"clearance_m":.24997},
                     {"tick":1,"collision":False,"clearance_m":.2},
                     {"tick":2,"collision":True})
    a,b,c=fixes(result)
    assert (a["collision"],b["collision"],c["collision"])==(None,False,True)
    assert a["clearance_m"]==.24997 and c["clearance_m"] is None
    assert a["speed_mps"] is c["glare_active"] is None
    assert all(x["p02_hit"] for x in (a,b,c))
    assert "available in 2 of 3" in next(a for a in result.axioms if a.code=="P02").detail
    only=from_rows({"clearance_m":.2,"collision":False})
    ax=next(a for a in only.axioms if a.code=="P02")
    assert ax.signal=="minimum_clearance_m" and ax.measured_value=="0.2 m"
    assert ax.metric=="1 flagged sample"


def test_passed_speed_check_does_not_generate_false_failure_training_rows():
    evaluated=from_rows({"tick":0,"speed_mps":.1,"clearance_m":.82})
    missing=from_rows({"tick":0,"clearance_m":.82})
    assert next(a for a in evaluated.axioms if a.code=="P03").status=="PASS"
    assert next(a for a in missing.axioms if a.code=="P03").status=="NOT_EVALUATED"
    assert fixes(evaluated)==fixes(missing)==[]
    edge=from_rows({"tick":0,"clearance_m":.25})
    assert edge.unsafe_collision_count==0
    assert not fixes(edge)[0]["p02_hit"]
