"""Create a reproducible two-step lineage example from synthetic movements."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

from worldflux_cli.conversion import verify_conversion
from worldflux_cli.delivery import inspect_delivery, make_manifest


def save(path: Path, data: dict):
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf8", newline="\n"
    )
    return path


def build(root: Path):
    root.mkdir(parents=True, exist_ok=False)
    evidence = root / "evidence"
    evidence.mkdir()
    lot = "arm-017"
    rules = save(
        root / "conversion.json",
        {
            "schemaVersion": "wf-conversion-v1",
            "delivery_id": lot,
            "clock": "absolute",
            "time_atol_ns": 0,
            "action_atol": 0,
            "state_atol": 0,
        },
    )
    buyer = save(
        root / "buyer.json",
        {
            "schemaVersion": "wf-delivery-requirements-v1",
            "delivery_id": lot,
            "kind": "trajectory",
            "min_frames": 40,
            "min_episodes": 1,
            "action_dim": 1,
            "state_dim": 1,
        },
    )
    rows = [
        json.dumps(
            {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": i / 30,
                "action": [i / 90],
                "observation.state": [i / 90],
            }
        )
        + "\n"
        for i in range(40)
    ]
    original, split, final = (root / k for k in ("original", "split", "final"))
    for i, (folder, shards) in enumerate(
        ((original, [rows]), (split, [rows[:20], rows[20:]]), (final, [rows]))
    ):
        folder.mkdir()
        for j, shard in enumerate(shards):
            (folder / f"stage-{i}-{j}.jsonl").write_text(
                "".join(shard), encoding="utf8", newline="\n"
            )
        manifest = save(root / f"{i}-manifest.json", make_manifest(folder, lot))
        acceptance = inspect_delivery(folder, manifest, buyer)
        if acceptance["verdict"] != "ACCEPT":
            raise ValueError("Synthetic delivery failed inspection.")
        path = save(evidence / f"{i:03}-accept.json", acceptance)
        if i:
            result = verify_conversion(original if i == 1 else split, folder, rules, path)
            if result["verdict"] != "MATCH":
                raise ValueError("Synthetic conversion failed inspection.")
            save(evidence / f"{i:03}-conversion.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output.resolve())
