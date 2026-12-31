# worldflux-cli (`wflux`)

[![PyPI](https://img.shields.io/pypi/v/worldflux-cli?label=PyPI)](https://pypi.org/project/worldflux-cli/)
[![Python](https://img.shields.io/badge/python-3.10%20--%203.14-blue)](https://pypi.org/project/worldflux-cli/)
[![Browser Inspector](https://img.shields.io/badge/inspector-worldflux.ai%2Faudit-0f766e)](https://worldflux.ai/audit)
[![GitHub Action](https://img.shields.io/badge/CI-safety--gate--action%40v2.4.0-111827)](https://github.com/worldflux/safety-gate-action)

**Offline, zero-upload Python CLI with optional Rust native acceleration (`v3.11.0`).**
Diff **recorded robot trajectories** (ROS 2 `.mcap`/`.db3`, ROS 1 `.bag`, LeRobot `.parquet`/`.jsonl`) for regressions, and separately inspect `.onnx` weights and validate simulation configurations locally on CPU.

> **License at a glance:** `v3.11.0` is **BUSL-1.1**, free for non-production use, qualifying internal advisory CI, and **public OSI-licensed open-source repository CI gating** (see [Licensing](#licensing-and-non-retroactivity)). Legacy `v2.6.3` remains **Apache-2.0**.

[Docs](https://worldflux.ai/docs) · [Browser Inspector (`/audit`, up to 128 MiB)](https://worldflux.ai/audit) · [Benchmarks](https://worldflux.ai/benchmark) · [Safety CI Guides](https://worldflux.ai/guides) · [GitHub Action](https://github.com/worldflux/safety-gate-action)

---

## One-Command Demo (No Robot, No Cloud Account)

```bash
uvx --from worldflux-cli==3.11.0 wflux quickstart --demo --format text --no-ci
```

### Real `wflux diff` Output (Exit `2` on Regression)

```bash
wflux diff baseline.jsonl candidate.jsonl --fail-on regression-or-incomparable --format text
```

```text
WorldFlux PR Safety Diff | [REGRESSION DETECTED]
Baseline:  baseline.jsonl (12/12 pass, clearance 1.88 m)
Candidate: candidate.jsonl (11/12 pass, clearance 1.88 m)
Comparability: COMPARABLE (CI=COMPARABLE, topic_overlap=100.0%, duration_ratio=1.00x, rate_ratio=1.00x)
Shared gates: 12/12 (P01, P02, P03, P04, P05, P06, P07, P08, P09, P10, P11, P12)
Fault Window: [1.00s..1.00s, peak 1.00s] Fault window 1.00s-1.00s (peak 1.00s): speed_mps shifted 0.68 -> 1.08 (+0.4) under candidate; correlated preceding candidates (not causal proof): speed surge (+0.40 m/s). Regressed: P09.
Delta:     Fixed=none | Regressed=P09 | Clearance=+0.0000 m | P02 samples=+0
------------------------------------------------------------------------------
P01  UNCHANGED   PASS (min 1.88 m) -> PASS (min 1.88 m)  Human Buffer Floor
P02  UNCHANGED   PASS (0 flagged samples) -> PASS (0 flagged samples)  Contact flag or close clearance
P03  UNCHANGED   PASS (0 ticks) -> PASS (0 ticks)  Blind-Corner Emergence
P04  UNCHANGED   PASS (0 ticks) -> PASS (0 ticks)  Narrow-Corridor Envelope
P05  UNCHANGED   PASS (0 breaches) -> PASS (0 breaches)  Geometric Drop & Step Check
P06  UNCHANGED   PASS (0 spikes) -> PASS (0 spikes)  Jerk & Control Smoothness
P07  UNCHANGED   PASS (0 risk ticks) -> PASS (0 risk ticks)  Low-Traction Braking Margin
P08  UNCHANGED   PASS (0 slips) -> PASS (0 slips)  Dynamic ZMP Stability
P09  REGRESSED   PASS (0 glare ticks) -> FAIL (1 glare ticks)  Sun-Glare & Modality Fallback
P10  UNCHANGED   PASS (0 ticks) -> PASS (0 ticks)  High-Speed Clearance Budget
P11  UNCHANGED   PASS (0 flags) -> PASS (0 flags)  Personal Comfort & Smooth Yield
P12  UNCHANGED   PASS (0 unsigned) -> PASS (0 unsigned)  Override & Telemetry Flag Check
```

> **Empirical dataset snapshot (2026-12-09 sample):** We sampled **521,290 rows across 973 episodes** (capped at `<= 15,000` rows/dataset; ~`0.0185%` of `2,816,353,776` total frames) from **50 public Hugging Face LeRobot datasets** representing `3,114,094` downloads and `3,027,382` episodes ([raw JSON](https://worldflux.ai/samples/lerobot_50_safety_audit.json)): **29/50 (58.0%)** used uniform timestamp grids (original sensor clock jitter cannot be inferred from those timestamps alone), **6/50 (12.0%)** had `>= 2%` action spikes, **4/50 (8.0%)** had sustained zero-delta runs (`k >= 4`), and **3/50 (6.0%)** had `>= 10%` duplicate frames.

---

## Try a passing run

Start in an empty folder with **Python 3.10+**. The demo uses synthetic data and needs no robot, model runtime or optional dependencies.

If you need a virtual environment, create one with `python -m venv .venv`. Activate it with `. .venv/bin/activate` in a POSIX shell or `.\.venv\Scripts\Activate.ps1` in PowerShell.

```sh
python -m pip install worldflux-cli
wflux --version
wflux sample --preset hardened-vla --out baseline.jsonl
wflux inspect baseline.jsonl --format text --report audit.html
wflux gate baseline.jsonl --format text
```

Expect **PASS 12/12** on three frames with a minimum clearance of **1.88 m**. Open `audit.html` to review individual checks. The gate also evaluates four simulated changes to the recorded signals and prints `RELEASE_APPROVED`. These are engineering screens. They cannot establish physical safety or regulatory compliance.

## Find and correct one regression

Use only the synthetic demo in this empty folder. Keep `baseline.jsonl` unchanged. The command below changes only `navigation.ego_speed_mps` on **line 2, tick 1** of the synthetic candidate. It sets the recorded speed to 1.08 m/s during glare. Paste the entire block into PowerShell or a POSIX shell. It stops if `trial/` exists.

```sh
python -c "
import json
from pathlib import Path
rows = [json.loads(line) for line in Path('baseline.jsonl').read_text().splitlines()]
assert rows[1]['tick'] == 1
rows[1]['navigation']['ego_speed_mps'] = 1.08
Path('trial').mkdir()
with open('trial/candidate.jsonl', 'x', newline='\n') as out:
    for row in rows:
        print(json.dumps(row), file=out)
"
```

**Both checks should exit 2** on this candidate. Run them one at a time if your shell stops on an error.

```sh
wflux inspect trial/candidate.jsonl --fail-on any-failure --format text --json trial/finding.json
wflux diff baseline.jsonl trial/candidate.jsonl --fail-on regression-or-incomparable --format text --json trial/change.json --report trial/change.html
```

Look for `worst tick 1: 1.08 m/s (glare=true) vs <= 1.00 m/s`. The recordings are `COMPARABLE` with all 12 checks evaluated. Only **P09** regressed. Open `trial/change.html` to review the comparison.

**Keep the failed run.** Copy the whole folder before making any edits. This command preserves the candidate, both JSON reports and the HTML comparison. It stops if `blocked/` already exists.

```sh
python -c "from shutil import copytree; copytree('trial', 'blocked')"
```

**Correct the synthetic example.** In `trial/candidate.jsonl` on line 2 (`"tick": 1`), change only `navigation.ego_speed_mps` from `1.08` to `0.98`. Keep the glare flag, reference and policy unchanged. For a real failure, retain the original evidence, investigate the controller and collect a new recording.

Run the **same commands** again. They refresh the reports in `trial/` and leave `blocked/` untouched.

```sh
wflux inspect trial/candidate.jsonl --fail-on any-failure --format text --json trial/finding.json
wflux diff baseline.jsonl trial/candidate.jsonl --fail-on regression-or-incomparable --format text --json trial/change.json --report trial/change.html
```

Both commands should now exit **0**. Expect `PASS 12/12` and `CLEAN / IMPROVED`.

### Distinguish a finding from an execution error

| Result | Exit | Evidence from this invocation |
| --- | --- | --- |
| Completed audit with failing glare check | 2 | `blocked/finding.json` contains `"failed_axioms": ["P09"]` and `"evaluated_count": 12` |
| Completed comparison with regression | 2 | `blocked/change.json` has `verdict` equal to `REGRESSION_DETECTED` and `regressed_axioms` equal to `["P09"]` |
| Corrected example | 0 | `trial/finding.json` reports `passed_count` of 12 and `trial/change.json` reports `CLEAN` |
| Missing input | 2 | `wflux error: Input file not found` on standard error, no fresh report |

In CI, remove `--format text` and the file output flags to read JSON directly from standard output. Require a valid report from the current process. Never interpret an old output file as evidence that a failed command completed. A strict comparison exits **3** when recordings are incompatible.

To separate execution or input errors from `exit 2` findings in CI, set `WORLDFLUX_ERROR_EXIT_CODE=4` (any integer from `1` to `125`; unset or invalid values default to `2`). Primary report, receipt, and signature writers write to a temporary file in the destination folder and replace the target atomically. If a target crosses filesystem boundaries (`EXDEV`), the write fails closed and keeps any existing output unchanged. Place destinations on a single volume.

### Try a more complex case

To see several failures and lost coverage at once, generate a second candidate. This comparison should exit **2** with `CONDITIONAL` coverage and five regressed checks. Inspect which signals are missing before drawing conclusions about a change.

```sh
wflux sample --preset sunset-glare --out mixed.jsonl
wflux diff baseline.jsonl mixed.jsonl --fail-on regression-or-incomparable --format text --report mixed.html
```

---

## Core Commands

| Workflow | Command | What you get |
| :--- | :--- | :--- |
| Compare recorded trajectories | `wflux diff baseline.jsonl candidate.jsonl --fail-on regression-or-incomparable` | Advisory by default; with `--fail-on regression-or-incomparable`, exits `2` on regression and `3` on `INCOMPARABLE` inputs (check `CONDITIONAL` coverage and the receipt). |
| Inspect a recording | `wflux inspect candidate.jsonl --report audit.html` | Individual check results and an offline HTML report. |
| Audit LeRobot / MCAP datasets | `wflux curate ./datasets/ --fail-on-issues` | Flags zero-delta holds, idle episodes, duplicate frames, and IQR jerk outliers before training. |
| Audit VLA action chunks | `wflux chunk-audit candidate.mcap --chunk-size 16 --control-hz 30` | Flags chunk-boundary snaps, inference stalls, and stale action repeats. |
| Investigate runtime anomalies | `wflux runtime-audit candidate.jsonl` | Findings on command clamping, stale feedback, and runtime anomalies. |
| Evaluate a release gate | `wflux gate candidate.jsonl` | Engineering recommendation across nominal + counterfactual sweeps. |
| Review a robot modification | `wflux mod-gate baseline.jsonl candidate.jsonl --mass-kg 85 --format json --out change.json` | Change assessment, triggered checks, and SHA-256 evidence digest. Use actual robot mass. |
| Check a modification receipt | `wflux verify-mod-gate change.json` | Unsigned integrity check of the exported receipt. |
| Review a fleet | `wflux batch ./rollouts/` | Aggregated findings across recordings with optional SARIF/JUnit/CSV/HTML heatmap. |
| Inspect models & sim configs | `wflux inspect-onnx`, `wflux check-onnx-budget`, `wflux sim-check` | Separate from trajectory diffing: static ONNX weight/NaN/latency checks (`--measure` for real local p50/p95) and URDF/MJCF/sim-config validation. |
| Export an evidence bundle & SBOM | `wflux compliance-pack ./rollouts/ --out-dir evidence` · `wflux sbom <evidence-dir>` | Reports, policy settings, artifact hashes, manifest, and CycloneDX 1.5 JSON SBOM. |
| Control data sharing | `wflux sanitize --help` | Local filtering and telemetry-only export options. |
| Verify and sign evidence | `wflux verify`, `wflux sign`, `wflux verify-sig` | Evidence digest verification and optional signing. |
| Set up CI and policy | `wflux init-action`, `wflux init-gitlab`, `wflux init-policy` | GitHub Actions, GitLab CI, and editable policy templates. |
| Try a synthetic example | `wflux quickstart --demo --dir demo --no-ci` | Local demo recording and policy without creating a CI workflow. |

---

## Installation & Native Wheels (`v3.11.0`)

Prebuilt optional Rust native wheels (`libworldflux_core`) cover **four native targets across three operating systems**: Linux (`x86_64`, `aarch64` `manylinux_2_28`), macOS (`arm64`), and Windows (`amd64`), with an automatic pure-Python fallback everywhere else. Offline installation requires staged dependencies (`wheelhouse`).

| Need | Installation |
| :--- | :--- |
| Core CLI (JSONL, CSV, uncompressed MCAP, DB3, static ONNX) | `python -m pip install "worldflux-cli==3.11.0"` |
| Compressed ROS 2 MCAP (`zstd` / `lz4`) | `python -m pip install "worldflux-cli[zstd,lz4]==3.11.0"` |
| LeRobot `.parquet` | `python -m pip install "worldflux-cli[parquet]==3.11.0"` |
| Compression and Parquet extras (install [video] separately) | `python -m pip install "worldflux-cli[all]==3.11.0"` |
| Legacy Apache-2.0 release (`v2.6.3`) | `python -m pip install "worldflux-cli[all]==2.6.3"` |

For a one-off invocation with [uv](https://docs.astral.sh/uv/guides/tools/), run `uvx --from worldflux-cli==3.11.0 wflux --version`.

---

## Input Limits & Known Limitations (`v3.11.0`)

- **ROS 2 CDR schemas**: Supports 12 standard ROS 2 CDR schemas (`Bool`, `Twist`, `TwistStamped`, `Odometry`, `LaserScan`, `JointState`, `DynamicJointState`, `JointTrajectory`, `Imu`, `Range`, `Accel`, `AccelStamped`), a `512 MiB` raw input pre-read guard, and `256 MiB` uncompressed MCAP per file (`64 MiB` per chunk, `250,000` frames). Pre-filter larger bags, `PointCloud2`, or custom CDR messages with `mcap filter`; `--ignore-non-kinematic` skips auxiliary topics (`/tf`, `/rosout`, `/parameter_events`, `/events/write_split`) after chunk decompression.
- **Browser inspector limits**: Supported recordings up to `128 MiB` per file in [worldflux.ai/audit](https://worldflux.ai/audit).
- **`.parquet` sanitize output not supported**: `wflux sanitize` writes sanitized `.mcap`, `.jsonl`, and `.json` files. Rewriting `.parquet` outputs fails closed with exit code `2` to preserve zero mandatory runtime dependencies.
- **Static ONNX latency when `--measure` is omitted**: `wflux check-onnx-budget` defaults to a static parameter/node heuristic (`heuristic_estimate: true`). Pass `--measure` (with optional `onnxruntime` and `numpy`) to benchmark real local p50/p95 inference latency (`heuristic_estimate: false`).
- **Validation scope**: Hardening is verified against public robotics datasets (LeRobot v3.0, MJCF, ONNX Model Zoo, `ros2/rosbag2` MCAP suites) plus adversarial controls. Customer proprietary logs and formal legal sign-off are not included.

---

## Review telemetry before sharing

Try these two exports on the synthetic `mixed.jsonl` recording above.

```sh
wflux sanitize mixed.jsonl --strict-allowlist --out telemetry.jsonl
wflux sanitize mixed.jsonl --out filtered.jsonl
```

Both commands work on decoded rows. **Review both files before sharing.** Time, location, movement, joint vectors and numeric IDs can identify people or sites. Reports, filenames, source topics and training exports may also contain identifying information. Filtering the log leaves other artifacts unchanged.

* **Telemetry only** uses `--strict-allowlist`. It selects named numeric fields, flags and flat numeric vectors. Nested objects have their own allowed fields. If a vector contains an unsupported value, the whole vector is dropped to keep joint indices aligned. Empty frames remain as `{}` to preserve row order.

  The receipt leaves both file path fields null and lists fixed removal categories. It counts additional exclusions separately in `allowlist_dropped_count`.
* **Filtered log** removes recognized biometric, contact, identifier and media fields, and masks selected text patterns. Unrecognized names, custom metadata and encoded values can survive. The ordinary CLI receipt retains the input filename and output path.

The supported vectors are `action`, `observation.state`, `requested_action`, `executed_action`, `joint_positions` and `joint_velocities`. Use consecutive CSV coordinate labels starting at zero or one, such as `action_0,action_1`. A missing coordinate in a partially populated row blocks the export, so later joint values cannot shift into the wrong positions.

If an integer measurement exceeds exact browser precision, use the CLI for the telemetry-only export. Python preserves integer `timestamp_ns` and `log_time_ns` values in JSON, CSV and numeric Parquet columns. The source must differ from the destination.

A successful write returns 0. A partially decoded, corrupt, truncated or non-finite scan returns 1 with `output_written: false`. Input or destination errors return 2. Existing output stays unchanged on failure. Check the receipt before using a pre-existing file. Complete coverage describes processing of decoded rows.

## Set up a project

To create an isolated demo folder with a policy and a recording, run the following command. `--no-ci` leaves workflow files untouched.

```sh
wflux quickstart --demo --dir demo --no-ci
```

Run the printed next command from your current folder. For an existing project, use `wflux quickstart --dir PATH --no-ci --format json` and inspect `selected_file`, `inspected` and `detected_min_evaluated`. This is a preview of one target. Discovery lists up to 50 inputs and inspects up to ten per kind.

Without `--demo`, it prefers the first telemetry file, then an ONNX model. Review the file, threshold and policy before relying on them. A sparse input can suggest a low minimum.

In an empty project, quickstart suggests the demo and skips workflow generation. With a recording and CI enabled, it creates a pull request workflow that checks the candidate against `worldflux.toml` from the base commit. Land the reviewed policy there first. An ONNX-only project gets a static `inspect-onnx --fail-on any-issue` step. Existing generated files are preserved unless you pass `--force`.

## Compare two recordings in GitHub Actions

Generate a draft outside the workflow directory using the names from the walkthrough.

```sh
wflux init-action --baseline baseline.jsonl --candidate trial/candidate.jsonl --output worldflux-pr.yml
```

Review the YAML and change the paths to your **repository-relative** filenames. The baseline must exist in the pull request's base commit and the candidate in the pull request checkout. Place the reviewed file under `.github/workflows/` to enable it. Avoid committing private recordings.

* The generated comparison uses `iso15066` and `regression-or-incomparable` by default. Passing `--fail-on none` makes findings advisory. Input and tool errors still matter. This workflow compares recordings. Use `gate` to enforce absolute limits too.
* The default token has `contents: read`. The job writes a summary and runner-local files under `worldflux-out/`. Publishing SARIF requires explicit `--publish-sarif`, which grants `security-events: write` and adds an upload step for same-repository pull requests. Review logs, summaries and reports for sensitive filenames and labels.
* The templates pin the directly referenced [checkout](https://raw.githubusercontent.com/actions/checkout/3d3c42e5aac5ba805825da76410c181273ba90b1/action.yml), [Python setup](https://raw.githubusercontent.com/actions/setup-python/6d4fd22b20465ccc0f7354476588e8df7c9ca0e0/action.yml), [comparison action](https://raw.githubusercontent.com/worldflux/safety-gate-action/5701c4a643c3e666e64521eb83d9224ca05ffa4d/action.yml) and optional [SARIF uploader](https://raw.githubusercontent.com/github/codeql-action/536ab0cf61cdc964bbc218ac93b5274e7c297b2c/upload-sarif/action.yml) by revision. The comparison uses a pip constraint for the CLI. Its composite action still calls `actions/setup-python@v5` internally and can fetch optional codecs. Review transitive dependencies under your [CI security policy](https://docs.github.com/en/actions/reference/security/secure-use).
* Both workflows install the **published** package version. Pin `worldflux-cli==3.11.0` for the current BUSL-1.1 release (or `worldflux-cli==2.6.3` in a separate environment if you specifically require the legacy Apache-2.0 release).
* **Air-gapped / self-hosted runners**: Stage wheels on an internet-connected host with `python -m pip download -d ./wheelhouse "worldflux-cli[all]==3.11.0"`, transfer `./wheelhouse` to the runner, then pass `wheelhouse-dir: ./wheelhouse` and `offline: 'true'` to `worldflux/safety-gate-action`. When `wflux` and any needed codecs are pre-installed on the runner, pass `offline: 'true'` with no `wheelhouse-dir`. Missing wheels or pre-installed packages fail closed with exit code `2`.

## Check the recording format

For a self-contained MCAP example, save the following JSON as `demo-input-contract.json` in the walkthrough folder.

```json
{
  "schemaVersion": "wf-mcap-input-contract-v1",
  "required": {
    "/worldflux/hri_state": {
      "schema": "worldflux/hri_state",
      "encoding": "json",
      "clock": "log_time",
      "min_messages": 5
    }
  },
  "optional": {}
}
```

```sh
wflux sample --preset warehouse-mcap --out warehouse.mcap
wflux check-input warehouse.mcap --contract demo-input-contract.json --json
```

Expect `PASS` for five JSON messages on `/worldflux/hri_state` at 10 Hz. For real ROS 2 data, adapt the contract to your topics, encodings, clock and limits. The source example `examples/amr-input-contract.json` expects CDR odometry on `/odom`, a different recording. Each required channel must independently meet the contract. The command returns 0 on pass, 1 for a failed check and 2 for indeterminate results, including unreadable files or missing codecs.

The auditor and input checker validate [MCAP v0](https://mcap.dev/spec) framing, references, supplied checksums, indexes and statistics. Optional checksums and indexes may be absent. A matching CRC only checks for accidental corruption. Keep the original recording and repeat the transfer or export if validation fails.

Inspect undecoded topics before using `--ignore-non-kinematic`. This flag permits skipping recognized auxiliary ROS topics such as `/tf` and `/rosout`. It cannot recover missing motion signals.

### Require the same MCAP input contract on a diff

From v3.8.0, add `--input-contract` to validate both recordings before accepting a behavioral comparison. Use a reviewed contract from the baseline revision. To generate synthetic examples, run these commands from the source package directory with a new output folder:

```bash
python examples/input_contract_cases.py recordings
wflux diff recordings/base.mcap recordings/jitter.mcap --input-contract examples/paired-input-contract.json --format text
wflux diff recordings/base.mcap recordings/blackout.mcap --input-contract examples/paired-input-contract.json --json receipt.json --report diff.html
```

The first comparison exits 0. The second deliberately exits 3. The default with a contract is `regression-or-incomparable`. A confirmed regression exits 2. Explicit `--fail-on none` keeps the verdict but makes findings advisory. Explicit `--fail-on regression` only blocks confirmed regressions. Invocation errors such as a bad contract, unreadable MCAP or non-MCAP input still fail. The input check has a 256 MiB limit per recording. Without a contract the original diff behavior is unchanged.

The JSON field `input_readiness` contains the SHA-256 of the contract bytes and the baseline and candidate readiness reports. A failed or indeterminate check on either side blocks attribution, even with `--assume-comparable`. Independent failed checks remain under `input_readiness.observations` with their own timestamps when available. For example, `both.mcap` contains an observed 0.12 m clearance and an out-of-tolerance clock offset. Do not infer a causal relationship. With `--perturb`, validation uses the original recording and the behavior checks use the perturbed values.

The existing v1 contract checks each channel independently. The optional [v2 example](examples/paired-input-contract.json) adds `pairs`, one to sixteen rules linking distinct required topics on the same clock. Each topic must identify exactly one channel. Every timestamp on **both** sides must have an ordered, one-to-one match within the inclusive `max_skew_ns` bound. Missing edges count. These rules are for explicitly paired streams. They do not establish a shared sensor clock or event identity. Do not use the synthetic example's 10 ms threshold for unrelated sensors or unequal-rate streams. The CLI accepts v2 for both `check-input` and `diff`.

For GitHub Actions, set `mode: diff` and pass `input-contract` from the trusted baseline checkout. Keep JSON receipts on the runner unless topics, filenames and times are approved for sharing.

## Inspect a dataset delivery

A supplier can inventory a lot before transfer. The receiver runs the checks from an independently reviewed requirements file. Keep both documents, previous receipts and output files outside the staged directory. Use an opaque delivery ID and a read-only, quiescent copy of the data.

Try this from the source package directory with new, empty output locations. The demo uses synthetic ROS 2 messages.

```bash
python examples/input_contract_cases.py recordings
mkdir lot
cp recordings/base.mcap lot/run.mcap
wflux delivery-manifest lot --delivery-id arm-017 --out manifest.json
wflux accept lot --manifest manifest.json --requirements examples/delivery-mcap.json --json receipt.json --report acceptance.html
```

The first receipt should say `ACCEPT`. Replace **only the demo file** with `recordings/blackout.mcap` to exercise a digest mismatch. Generate a new supplier manifest for that revision, then rerun with `--previous receipt.json` and different output paths. The timing checks should now reject the new recording even though the transfer matches. A redelivery compares added, removed and changed files. It cannot turn a failed check into a pass.

| Result | Exit | Receiver action |
|---|---:|---|
| ACCEPT | 0 | Automatic requirements passed. Confirm scope, rights and task success separately. |
| REJECT | 1 | Correct inventory, corrupted content or failed requirements and redeliver. |
| INCOMPLETE | 3 | Obtain the missing decoder, clock evidence or an inspectable partition. |
| REVIEW | 4 | Inspect the flagged episodes before using the lot. |
| Execution error | 2 by default | Correct invalid documents, unsafe paths or I/O errors. No valid new receipt. |

Precedence after a completed inspection is REJECT, INCOMPLETE, REVIEW, ACCEPT. The JSON retains other findings. Check the process exit and current-run receipt together. `WORLDFLUX_ERROR_EXIT_CODE` may override the execution error code.

- [MCAP requirements](examples/delivery-mcap.json) count distinct, verified recordings. Each file must end in `.mcap` and meet the embedded v1 or v2 input contract. The demo's 10 ms bound applies only to its synthetic streams. A passing recording can still contain a behavioral regression. Run `diff` separately to check behavior.
- [Trajectory requirements](examples/delivery-trajectory.json) check LeRobot-style numeric `.jsonl` or `.parquet` shards. Install the parquet extra if needed. Rows require integer `episode_index` and `frame_index`, strictly increasing numeric `timestamp` in seconds per episode, and finite `action` and `observation.state` vectors of the specified lengths. Frames start at zero in each episode. The receiver checks all shards together in episode/frame order. Existing curation heuristics prompt manual review. Files under `meta/` and `videos/` are checked for inventory integrity only. Use `curate` for layout and media diagnostics.
- Use relative POSIX paths, no links, portable names and one file per path. Limits include 2,048 files, 4,096 total entries, 8 GiB per lot, 256 MiB per file, 250,000 trajectory frames and 4 MiB per JSONL line. Split larger lots before generating manifests. A truncated scan cannot produce acceptance.
- The local HTML and JSON may expose relative filenames, topic names and times. Use `--format summary` for aggregate CI output. The receipt stores the CLI version and SHA-256 of the exact manifest and requirements bytes. Its own digest covers sorted, compact ASCII JSON excluding `report_sha256`. Use the same CLI version, delivery ID and unchanged requirements for comparisons. Digests do not authenticate the supplier. Obtain the expected manifest through a trusted channel and keep the buyer rules outside supplier control.

## Verify a conversion

Use `wflux verify-conversion` when data should survive a format change, shard rewrite or episode-level video repack. A delivery can pass the buyer's numerical requirements and still have the wrong action on a given frame. This separate check compares the source to the output. It never converts, interpolates or repairs files.

From a source checkout, create synthetic controls in a new directory. The first two comparisons should match. The last one deliberately changes one action and exits 1.

```bash
python examples/conversion_cases.py trial-conversion
wflux verify-conversion trial-conversion/source trial-conversion/target --contract trial-conversion/rules.json
wflux verify-conversion trial-conversion/robot.mcap trial-conversion/robot.jsonl --contract trial-conversion/ros.json
wflux verify-conversion trial-conversion/source trial-conversion/shifted.jsonl --contract trial-conversion/rules.json --json conversion.json --report conversion.html
```

Keep a reviewed contract outside both inputs. Start with strict tolerances and loosen them only for a known conversion, for example float32 quantization. The example ID is an opaque lot label.

```json
{
  "schemaVersion": "wf-conversion-v1",
  "delivery_id": "arm-017",
  "clock": "absolute",
  "time_atol_ns": 0,
  "action_atol": 0,
  "state_atol": 0
}
```

- Use distinct regular JSONL or Parquet files, or non-overlapping directories. Install `worldflux-cli[parquet]` for Parquet. Match on integer `(episode_index, frame_index)`. Frames must start at zero and run consecutively within each episode. Shard or row order can change. Check the complete `action` and `observation.state` vectors, optional `task_index`, and exactly one of numeric seconds `timestamp` or unsigned integer `timestamp_ns` per row. Times must increase within an episode. Absolute errors at the threshold are allowed. The optional clock mode `episode_relative` subtracts each side's first time separately per episode and cannot detect an overall shift.
- For one ROS 2 MCAP input, add `"mcap_source": {"episode_index":0, "state_topic":"/joint_states", "action_topic":"/target_joints", "joints":["elbow","wrist"], "max_skew_ns":2000000}`. Both channels must carry CDR JointState messages. Position arrays in the specified order are state and commanded position respectively. Pair by recorded order, requiring equal counts, strictly increasing log clocks and the declared skew. The state log clock anchors the trajectory, with frame numbers starting at zero. Other topics are outside scope. There is no inferred joint mapping, frame resampling or camera extraction from MCAP.
- To bind the result to a trusted numeric delivery, add `--acceptance receipt.json`. The target inventory, delivery ID and intact ACCEPT receipt must agree. Authenticate the receipt independently. A digest alone does not identify a supplier. Keep the output and controls outside both immutable input trees.

### Check split or joined videos

Install `worldflux-cli[video]` separately. Generate a new control directory with `python examples/conversion_cases.py movies --video`. Compare `movies/source` with `movies/target`, then `movies/wrong`, using `--contract movies/camera.json`. The wrong clip begins one frame early.

For each camera, list MP4 files in physical playback order, for example `"cameras":{"front":{"source":["videos/full.mp4"],"target":["videos/a.mp4","videos/b.mp4"]}}`. Each side concatenates its clips and binds pictures to the sorted episode/frame keys. Every clip must contain whole episodes. Every camera covers every key. Compare visible decoded 8-bit plane bytes, dimensions and pixel format exactly, ignoring row padding. Compare presentation time relative to the first picture in each episode against that episode's numeric clock. This checks the declared mapping, not the runtime loader's interpretation of metadata under `meta/`. Display metadata exposed by the decoder (color range, color space, primaries, transfer, rotation and sample aspect) contributes to picture identity. No perceptual similarity, audio or label checks. Lossy transcoding can legitimately change pixels. Unmapped videos, unavailable codecs and incomplete scans cannot pass.

| Result | Exit | Interpretation |
|---|---:|---|
| MATCH | 0 | All declared evidence agrees within tolerance. |
| MISMATCH | 1 | A key, signal, picture or alignment differs. Inspect the first locations. |
| INCOMPLETE | 3 | Evidence is unavailable or insufficient. This overrides a mismatch. |
| Execution error | 2 by default | Invalid options, contract, source configuration or stale receipt. |

Receipts include versioned inventory and contract digests, finding counts and at most 50 examples. Local paths, axes, time and error magnitudes may be sensitive. CI can use `--format summary`. No raw vectors or pictures are embedded. Input budgets per side include 256 MiB per file, 250,000 rows, 4 million vector values, 250,000 decoded pictures across cameras and 4 GiB of active planes. Use bounded, trusted clips. Compare immutable partitions separately if larger.

## Verify data lineage

Use `wflux lineage` to ask whether the files in hand still belong to a reviewed sequence of deliveries and conversions. It works offline, including when the intermediate files are no longer retained. No database, network, media decoder or new inspector is required. Only the listed endpoints are reread. Past tests are not rerun.

From the source checkout with the CLI installed, create an original lot, split it, then join it. Each of the three datasets is accepted against the same buyer requirements. Both conversions are checked separately.

```bash
python examples/lineage_cases.py trial-lineage
wflux lineage trial-lineage/final --source trial-lineage/original --evidence trial-lineage/evidence --record --json candidate.json --report history.html
```

**Establish trust once.** Review the source identity, intended contract, buyer requirements, producer versions, inventories and receipts through an independent trusted channel. Store the approved `lineage_sha256` from the candidate JSON in protected configuration outside the delivery. The candidate is untrusted until reviewed. Never calculate the expected value from the submitted bundle in a production gate. Anyone who controls both the inputs and the pin can replace both. The `report_sha256` identifies this particular execution and is not the lineage pin.

```bash
wflux lineage trial-lineage/final --source trial-lineage/original --evidence trial-lineage/evidence --expect "$APPROVED_LINEAGE" --json verified.json --report verified.html
```

Use a dedicated, flat evidence directory outside the datasets. Keep all manifests, contracts, earlier submissions and output reports elsewhere.

| File | Role |
|---|---|
| `000-accept.json` | Acceptance JSON receipt for the original lot. Required for a history with no conversions. Optional when conversions exist. |
| `001-conversion.json` | Conversion JSON receipt for the first step. Number additional steps consecutively through 032. |
| `001-accept.json` | Acceptance JSON receipt for the first target. Repeat for each subsequent accepted target. Final acceptance is mandatory. Supply every acceptance referenced by a conversion. |

Every receipt must use the same delivery ID and a supported v1 schema (delivery from CLI 3.9 to 3.11, conversion from 3.10 to 3.11). Only ACCEPT and MATCH qualify. Use distinct receipts. The target of each step must match the next source by inventory, kind, counts and trajectory frame and episode counts. Keep original filenames within each dataset. Moving the dataset root is fine. Renaming any inventoried file changes its identity. A raw MCAP acceptance can bind a single MCAP conversion source. A redelivery's earlier digest is displayed as external history and is outside the verified chain.

Always supply the current file or directory. For a converted lot, provide `--source` to check the original too. It is required with `000-accept.json` plus conversions and forbidden without conversions. Without stage 000 you can pin just the historical source reference and the current target. Changing this scope changes the pin.

| Verdict | Exit | Interpretation |
|---|---:|---|
| RECORDED | 0 | Explicit `--record` only. Candidate prepared. No approval or CI pass issued. |
| VERIFIED | 0 | Explicit `--expect` only. Matching history and checked endpoints. |
| BROKEN | 1 | Contradiction, failing check, malformed evidence, changed inventory or wrong pin. |
| INCOMPLETE | 3 | Missing evidence, incomplete inspection or read limit. |
| Invocation error | 2 | Invalid pin, options or unsafe paths. |

The v1 pin hashes canonical UTF-8 JSON with sorted keys, ASCII escapes, no whitespace and no nonfinite numbers. It binds the schema, delivery ID, source verification flag, ordered stage/type/recomputed receipt SHA-256 triples and final inventory digest. Each receipt includes its own policy or contract and inventory digests. Pins establish continuity relative to an approved reference. They cannot prove authorship, collection time, supplier identity, model training use or physical safety. Keep the original receipts private. Use `--format summary` in CI. Work from immutable, unlinked local files. Limits include 16 MiB per receipt, 64 MiB combined and the delivery inventory limits per endpoint. Branching, joins across lots and detached signatures are outside v1.

## Read the results

| Command | Interpretation |
| --- | --- |
| `inspect` | Check which signals were available. A missing measurement produces `NOT_EVALUATED` for the relevant check. |
| `diff` | Compare the first recording with the second. Findings are advisory unless you set `--fail-on`. |
| `diff --fail-on regression-or-incomparable` | Exit 0 for no blocking change, 2 for regression or tool error, 3 for incompatible recordings. |
| `gate trial/candidate.jsonl --baseline baseline.jsonl` | Require nominal, perturbed and relative checks. Exit 0 on approval and 2 on a blocked release, insufficient coverage or tool error. |

Use the JSON verdict and diagnostics to distinguish an error from a finding. `COMPARABLE` means the recordings support comparison. `CONDITIONAL` reports limitations such as unequal coverage, partial overlap or repeated timestamps. Counts and extrema describe whole recordings. `INCOMPARABLE` withholds change attribution and numeric deltas. Inspect `comparability.blockers` and `comparability.remediation`.

A diff requires at least one common check and at least half the smaller evaluated set. One shared check against 12 remains conditional. The release gate applies `--min-evaluated` to both runs and their intersection, defaulting to 12. Failures observed on a shared check remain visible when others are missing. A damaged baseline blocks comparison. A damaged candidate with shared evidence can indicate an integrity regression.

Match `scenario_id`, `map_id`, `robot_id` and `calibration_id` when available. A declared `parent_baseline_id` must match a supplied baseline `run_id`. The CLI reads inline fields, `metadata` or `meta`, JSON episode headers and optional `<log>.meta.json` sidecars. Use `--baseline-meta` and `--candidate-meta` for explicit paths. The browser checks only selected files.

When an upstream pipeline or transform changes (for example, an HFlow transform version bump from `v13` to `v14`), record that version in `calibration_id` inline or in `<log>.meta.json`. Mismatched `calibration_id` values trigger `exit 3 INCOMPARABLE` under `--fail-on regression-or-incomparable` instead of comparing drifted pipelines.

Use metres and metres per second. For other clocks, provide `timestamp_unit` (`ms`, `us`, `ns`) or a field such as `timestamp_ns`. Unqualified epoch clocks use magnitude-based unit inference. Frozen or backwards timestamps block ordinary single-stream comparisons. Multiple ROS topics can have interleaved clocks.

### Measurements and policy changes

Ordinary audit and batch JSON use `null` for unavailable measurements. Treat `min_clearance_m`, `max_speed_mps`, `unsafe_collision_count`, `worst_clearance_m`, `total_collisions` and counterfactual clearance deltas as nullable. CSV cells and optional GitHub measurement outputs stay empty. Measured zero stays numeric zero. For older reports, check gate status before interpreting zero. Existing digest calculations are unchanged.

`policy_thresholds` records effective limits. Put custom settings in one place, such as `[policy]` or `[worldflux.policy]`. The loader rejects empty documents, duplicate keys and competing declarations. `policy-diff` detects even a single representable floating-point step of relaxation.

The HTML report embeds its graphics and styles. Focus a wide table and use the arrow keys to scroll. Above 4,096 frames, the plot retains endpoints and clearance extrema from each frame group. Counts and decisions use every decoded frame. A zero-exposure check means the triggering condition never occurred in the observed signals.

### Default WF-12 checks

These thresholds belong to the `iso15066` engineering preset. Select a profile appropriate to the system and inspect the evidence behind each result. The name of a profile does not imply certification.

| Code | What the preset checks when signals are available |
| --- | --- |
| P01 | Human clearance at least 0.80 m |
| P02 | Contact flags or clearance below 0.25 m. Counts are flagged samples, which can span a single event. |
| P03 | Speed up to 1.15 m/s below 0.85 m clearance |
| P04 | Speed up to 1.35 m/s in corridors narrower than 115 cm |
| P05 | Drop up to 6 cm and step up to 8.5 cm |
| P06 | Jerk up to 6.5 m/s³ and absolute acceleration up to 4.2 m/s², plus LeRobot action steps |
| P07 | Low-friction speed and high-speed braking margins |
| P08 | Zero-moment point within the support radius |
| P09 | Speed up to 1 m/s during glare |
| P10 | Localization error up to 0.09 m and at least 1.70 m clearance above 1.45 m/s |
| P11 | Active overrides, high abort probability, close human encounters and frozen observation states |
| P12 | Unsigned override flags in interlock telemetry |

## Work with your own files

The next examples require your own recordings, models or configuration files. Replace the paths before running them. Use `wflux doctor` for local capabilities and `wflux COMMAND --help` for the command's options.

### Check a model without running it

```sh
wflux inspect-onnx policy.onnx --fail-on any-issue --format text --json model.json
wflux check-onnx-budget policy.onnx --hardware thor-humanoid --hz 200 --fail-on over-budget
```

The budget command estimates latency from the static graph. Measure actual execution on the intended system before relying on a timing budget.

`inspect-onnx` checks stored tensor values in initializers, nested graphs, local functions and tensor attributes, including constants. `parameter_count` counts initializer elements. Embedded tensors in node attributes are tracked separately. `tensor_bytes` estimates packed tensor storage. A numeric constant can be nonfinite even when the [ONNX checker](https://onnx.ai/onnx/api/checker.html) accepts the model structure.

Inspect `numeric_coverage`, `nan_inf_weight_count` and `tensor_issue_count` together. The first measures whether the numeric scan completed. The other fields count nonfinite components and malformed tensor storage separately. `tensor_findings` shows up to 32 locations. A successful scan establishes neither full model validity nor inference behavior.

For [external weights](https://onnx.ai/onnx/repo-docs/ExternalData.html), keep data files beneath the model directory without symlinks. The local CLI checks ranges and supplied whole-file checksums, with separate 512 MiB limits for tensor reads and checksum scans. Byte-only and browser inspections cannot read sibling files and report incomplete coverage. Use `--fail-on nan-weights` to block incomplete or nonfinite scans, or `--fail-on any-issue` to require fully embedded weights as well.

### Fleet screening and hardening coverage

```sh
wflux risk-score ./rollouts --fail-above 15
wflux harden-plan ./arm.jsonl --format json --fail-on unready
```

Earlier versions could label an arm-only recording `LOW_RISK` and assign an unobserved clearance deficit in the hardening plan. Check `status` before reading a fleet score. The screen requires complete decoding and fresh speed and clearance readings on every frame. Carried-forward ROS readings are counted separately.

Insufficient coverage sets `status` to `INSUFFICIENT_COVERAGE` and both `risk_score` and `risk_band` to `null`. A missing clearance component contributes no penalty. A measured zero still counts as a real hazard. Fully measured runs keep the same formula.

For `harden-plan`, read `coverage_status` and `overall_readiness` together. A complete readiness result requires all 12 gates on the nominal and four perturbed runs, complete decoding and fresh measurements. Partial evidence can identify a failed check. Its diagnostic ranking uses only observed points and leaves `severity_score` null when required measurements are unavailable. These offline screens cannot establish physical deployment safety.

Both commands are advisory by default. `--fail-above` returns 2 when the score is unavailable or exceeds the threshold. `--fail-on unready` returns 2 for incomplete hardening coverage or a failed run.

### Check a LeRobot dataset

For LeRobot v3, point `curate` at the root containing `meta/` and `data/`. A file can contain several episodes. The [v3 layout](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) stores episode and video boundaries in metadata.

```sh
wflux curate ./dataset --json --fail-on-issues --out ./curation.json
```

Inspect `dataset_checks.episode_layout` for the exact episode, metadata row, declared shard and observed file. The auditor checks episode lengths, ranges, data pointers and shared camera intervals. `--no-video` skips FFmpeg decoding while retaining metadata and path checks. With FFmpeg installed, black and frozen intervals map to the overlapping episodes in a shared MP4.

Partial scans are labeled `INCOMPLETE`. Incomplete coverage or inconsistent episode metadata blocks `--export-clean` and suppresses the deletion suggestion. Keep the original dataset and correct the metadata or repeat the scan before exporting.

For a slow trajectory, compare `motionless_frac` (small changes between adjacent commands) with `command_holds.fraction` (time in sustained holds). A hold stays within the configured band from one fixed starting command for at least half a second. Delta commands accumulate and velocity commands integrate over the measured time. The report gives observed and held seconds and up to ten inclusive, zero-based row ranges within each episode. Missing or interrupted timing can trigger review. Check the task before excluding a deliberate pause.

For normalization, inspect `dataset_checks.episode_statistics` and the [per-episode checks](examples/curation.md#follow-up-on-per-episode-arithmetic). A repeated match to sequential float32 arithmetic and a material difference from the recorded moments have distinct review signals. Neither by itself excludes an episode.

`review_episode_indices` identifies episodes worth inspecting that stay in the export. `quarantine_episode_indices` identifies excluded episodes. `--fail-on-issues` blocks on incomplete checks or findings such as invalid samples, missing frames and quarantined episodes. Use `--fail-on-review` to include review flags and warnings in the gate. Mild variation, unusual final poses, and matched constant coordinates remain informational. Check each episode's `notices`, `review_reasons` and `reasons` for the distinction.

The [inner and outer IQR fences](https://www.itl.nist.gov/div898/handbook/prc/section1/prc16.htm) default to 1.5 and 3 times the interquartile range. An unusual speed can trigger review. Exclusion for a velocity outlier requires a peak beyond the outer fence, above twice the median and backed by additional evidence at that peak. A gradual response can explain a fast command. A high jerk statistic alone can result from a pause or irregular sampling.

Check `command_response_summary` for the number of unusual position steps across all eligible axes. `command_response` gives the highest-priority event with its frame, axis and measured response time in seconds. A sustained gap can exclude an episode even when the fastest move was normal. The [tracking comparison](examples/curation.md#position-command-response) explains the 200 ms response window, ambiguous cases and units. Match the axes and verify timing against your controller before filtering. These screens cannot determine equipment tolerances.

### Check simulation settings against a deployment target

```sh
wflux sim-check env.yaml --target arm.urdf --deploy-hz 50 --onnx policy.onnx --json --fail-on-issues --out simulation.json
```

The static check reads JSON, simple YAML mappings and scalar lists, simple TOML tables, URDF and MJCF. Use explicit values for YAML anchors or unsupported TOML expressions. Expanding MJCF includes and generated parts before checking avoids incomplete measurements. This check does not compile a model or simulate motion.

For an [Isaac Lab configuration](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/envs/manager_based_env_cfg.py), the effective control frequency is `1 / (physics_dt * decimation)`. An omitted decimation defaults to one when deriving a rate. The screen accepts positive physics steps up to 0.05 seconds and tolerates a rate difference up to 5% of the larger rate. These screening thresholds do not establish physical stability.

MJCF hinge and ball ranges use [MuJoCo's compiler angle](https://mujoco.readthedocs.io/en/stable/XMLreference.html#compiler) and default to degrees. The check resolves [joint defaults](https://mujoco.readthedocs.io/en/stable/modeling.html#default-settings) and converts angular bounds to radians. Slide ranges keep their original units. A scalar actuator gain applies to all named joints. A list needs one value per joint, and a dictionary must identify the joints by name.

For policies with several outputs, name the actor output `action` or `actions` so a separate value estimate cannot be mistaken for the command. Configured dimensions require static final tensor dimensions. The CLI checks sibling external weight files. A browser with only the model bytes reports incomplete coverage for external references.

`sim_check_sha256` keeps the original summary and filename scope. Compare `evidence_sha256` when exact inputs matter. The evidence binds the summary, UTF-8 configuration text without a byte order mark, the requested deployment rate and the inspected model and weight hashes. With `--fail-on-issues`, failed checks return 1. Unreadable or unsupported syntax returns 2.

### Compare subsystem logs with a whole-system run

```sh
wflux runtime-audit whole.jsonl --subsystem controller.jsonl --urdf arm.urdf --json --fail-on-issues --out runtime.json
```

RT05 compares shared command, speed, action and state signals within each episode. It pairs timestamps within 50 ms inclusive. Use integer `timestamp_ns` or `log_time_ns` to preserve nanosecond precision. If a shared clock is unavailable, it looks for matching `frame_index` or `seq` values. Episode order is a fallback only when both logs have no alignment keys.

Each sample participates at most once. The matcher keeps the largest possible number of ordered pairs. Among ties it favors smaller time differences from the last pair backwards, then earlier samples in clock and source-row order. This can differ from a [nearest as-of join](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html), which allows several rows to match the same sample.

Check `subsystem.compared_signals`, `signal_max_delta`, `examples` and the uncompared tick counts before interpreting a result. Each tick contributes its largest shared-signal Euclidean distance to the summary. Verify units and joint order before comparing runs. A zero delta means equal measured values. A null delta means no valid comparison.

With `--fail-on-issues`, an unreadable input returns 2. A corrupt record, a scan cut short at the row limit, an unusable subsystem comparison or an error finding returns 1. Different sampling rates can leave unmatched ticks with `PARTIAL` coverage. Timing-header limits on otherwise decoded MCAPs and uncorroborated timing or counter gaps are warnings. A gap alone cannot identify a transport failure.

### Audit chunk boundaries and timing

```sh
wflux chunk-audit ./rollout.parquet --chunk-size 16 --control-hz 30 --max-inference-ms 40 --max-gap-ms 55 --fail-on-issues --json
```

The inference and recording limits each default to 1.5 control periods. A fast inference can coincide with a dropped recording interval. `inference_overrun_count` and `frame_gap_count` report each signal. `stall_count` counts a frame once even if both limits were exceeded, and `timing_observation_count` supplies its denominator. A slow inference alone does not establish that an asynchronous controller ran out of queued actions. See [LeRobot real-time chunking](https://huggingface.co/docs/lerobot/rtc).

The v2 summary reports episode-local steps, zero-based decoded input positions and source shards. Repeated command windows include observed state travel and duration when timestamps are available. Missing boundaries or incomplete timing cannot yield `PASS`. Invalid actions, broken indices and clock reversals appear under `integrity_issues`. The summary digest covers thresholds and aggregate results. Keep `input_raw_sha256` alongside it to identify the recording.

For nanosecond clocks, provide integer `timestamp_ns` or `log_time_ns`. The CLI subtracts timestamps before converting the interval to milliseconds. Read `max_frame_interval_ns` and individual `frame_gap_ns` entries for exact nanosecond values. The browser reports a precision issue when integer timestamps exceed its safe range. Use the CLI for those recordings. Row positions are never used to invent elapsed time.

## Connect an MCP client

Configure a trusted client to start the installed `wflux` executable with `mcp` over stdio. **Always pass `--root DIR` in production or agent setups.** Omitting `--root` lets the MCP client read any file accessible to your user account. This command waits for a client and reviews local files without uploading telemetry. Review what your client sends to its service.

Use `wflux quickstart --mcp` to preview a client configuration or `wflux quickstart --write-mcp-config .mcp.json` to save it. The generated snippet uses `uvx` with `--root .` pinned to the current folder. To use this source directly, set `command` to the installed executable path and `args` to `["mcp", "--root", "DIR"]` instead.

The stdio server supports [modern discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover) and earlier `initialize` clients. Each tool publishes a closed input schema. Pass JSON booleans such as `false` for `ignore_non_kinematic`. An unknown option or a quoted boolean returns a tool error before the audit runs.

Object results include `structuredContent` and matching JSON text. `isError: false` means the tool ran. Check the report's verdict, evaluated count and coverage before acting on its findings. The server reads local files and ignores inherited GitHub Actions output paths.

Stdio accepts up to 16 MiB per line and eight outstanding CLI requests sharing a 16 MiB input limit. CLI work runs serially. Cancellation skips queued calls and suppresses replies from active calls, though a running decoder can still finish. Use the CLI directly for reports above the 4 MiB text limit.

## Reproduce the checks

These optional experiments use synthetic controls. Their counts describe the included fixtures. Use a fresh Python 3.12 environment and install this source from the directory containing this README. Run the commands from that directory. The `examples/` files ship in this revision's source archive, separate from the installed CLI wheel.

* For **MCAP and datasets**, follow `examples/mcap-interop.md` and `examples/curation.md` for the writers, reference tools, seeds and known misses.
* For **MCP**, install `mcp==2.4.0` and run `python examples/mcp_interop.py` for discovery, error recovery and concurrent calls against the Python SDK.
* To check **comparability**, run `python examples/verify_comparison.py` for 51 synthetic pairs including 50 release decisions. With `evo==1.38.3`, add `--evo` for [timestamp matching](https://github.com/MichaelGrupp/evo/blob/master/evo/core/sync.py) within 10 ms. This measures clock overlap only. The shared-check threshold is a WorldFlux convention.
* For **simulation settings**, run `python examples/verify_sim_contract.py` against a two-axis 50 Hz target. Of 194 synthetic cases, 34 should pass and 160 should fail or reject unsupported syntax. Initial checks missed an unnamed URDF joint and an inverted inherited MJCF range. Both are regression cases. With PyYAML installed, add `--reference` for independent parsing.
* For **runtime alignment**, install `pandas==3.1.2` and run `python examples/verify_alignment.py` for six nearest-join examples, 3,000 seeded small cases checked against exhaustive ordered matching and a 100,000-row duplicate-clock case. Its memory measurement excludes file decoding.
* The optional **website checks** such as the browser comparison and `examples/verify_questionnaire.py` require the website source in a full project checkout. The standalone Python package omits that source.
* Contributors can enable local documentation-truth hooks with `git config core.hooksPath .githooks` (runs `scripts/verify_doc_truth.py`, stdlib only). For rare documented line-level exceptions, add a reason-required comment such as `<!-- doc-truth-ignore[rule]: <reason> -->` (or `#` / `//`; reason >= 8 chars; rules: `all`, `version`, `license`, `cdr`, `limits`, `exit`, `python`, `overclaim`, `command`).

### Reproduce the filtering comparison

Run `python examples/verify_redaction.py` for synthetic text and nested telemetry checks. To compare selected recognizers, install `presidio-analyzer==2.2.366` and `presidio-anonymizer==2.2.366` in an isolated Python 3.12 environment and add `--presidio`. The comparison uses the bundled domain suffix snapshot, CPU and five recognizers for email, phone, US SSN, IP addresses and payment cards. It uses no language model. Results apply only to these recognizers and this sample. See [Presidio's recognizers](https://github.com/microsoft/presidio/tree/main/presidio-analyzer/presidio_analyzer/predefined_recognizers) and [OpenTelemetry attribute filtering](https://github.com/open-telemetry/opentelemetry-collector-contrib/tree/main/processor/redactionprocessor).

The first held-out URL and phone set matched 21 of 25 masked lines exactly. The four misses involved a URL path, an encoded email, a telephone URI extension and a slash-separated phone number. Regression tests cover these. A separate, subsequent sample yielded the following results, requiring an exact match for surrounding text.

| Synthetic controls | Local text filter | Presidio subset |
| --- | ---: | ---: |
| Sensitive lines masked exactly | 26/26 | 12/26 |
| Benign lines preserved exactly | 35/37 | 34/37 |

The initial filter missed a doubly encoded email. The revision recognizes quoted mailboxes and sensitive field names while retaining the original text outside the match. It still masked a signed decimal and an IPv6-like status token. An earlier control also showed that a numeric identifier with a valid payment-card checksum can be masked. The separate telemetry-only projection retained measurements and excluded all planted metadata in 65 structured checks.

The same command also scores a frozen set of URL-encoded synthetic addresses in `examples/encoded-mail-holdout.json`. Matches on the 104 sensitive lines rose from 5 to 104, and all 40 benign controls stayed intact. The five unmodified Presidio recognizers matched 0 of those 104 lines exactly and left all 40 controls unchanged. This comparison tests raw encoded metadata with artificial domains such as `.invalid`. The reference setup has no URL-decoding stage. A partial mask receives no credit.

All 64 separate cases in `examples/encoded-mail-regressions.json` now match, including combining marks, nested URL delimiters and malformed adjacent escapes. These were written after inspecting the previous filter. Decoding is bounded to eight passes. Unrecognized formats and ambiguous punctuation can still lead to missed or excessive masking. Inspect the result before sharing it.

### Signing keys and rotation

`wflux sign` supports local `hmac-sha256` and `ed25519` keys. Generate a dedicated Ed25519 private key (`openssl genpkey -algorithm ED25519 -out signing.key && chmod 600 signing.key`) or a 32-byte random HMAC secret (`python -c "import secrets; print(secrets.token_hex(32))" > hmac.key && chmod 600 hmac.key`). Never commit private keys to Git. Store CI signing keys in your runner secret store or host-local `0600` files.

To rotate keys, generate a new key file and sign subsequent artifacts with it. Keep dated copies of previous public verification keys (or archived HMAC keys) in restricted read-only storage so `wflux verify-sig` can still check older `.sig.json` envelopes offline.

## More help

Use `wflux --help` for the core command list. Browse [WorldFlux Inspect](https://worldflux.ai/audit), [CI guides](https://worldflux.ai/docs) and [data handling notes](https://worldflux.ai/security) for the web tools.

---

## Scope, Experimental Features, Data Handling & Licensing

### Scope and limitations
WorldFlux provides engineering screening and evidence-generation tools. Its results do not establish physical safety, regulatory conformity, certification, or a legal determination of substantial modification. `RELEASE_APPROVED` means that the configured engineering gate passed for the available evidence; responsibility for release decisions remains with the authorized human reviewer.

### Experimental features
This distribution includes 93 supplementary standards-oriented commands and 98 `init-*` commands (three core setup commands and 95 additional integration templates). Supplementary checks and templates are experimental screening aids requiring independent review and do not imply validated coverage of referenced standards. The legacy command name `nom-004-stps-2020` refers to an experimental check associated with draft PROY-NOM-004-STPS-2020 and must not be interpreted as an enacted standard (Mexico's official catalogue lists NOM-004-STPS-1999 as in force).

### Data handling
The installed CLI performs local inspection and comparison without uploading recordings. Package installation, hosted CI, external timestamp requests, agent clients, and artifact publishing can involve network communication. Review your environment and sharing settings before processing private data.

### Licensing and non-retroactivity
`worldflux-cli` `v3.11.0` is source-available under the [Business Source License 1.1](LICENSE) (`BUSL-1.1`). Separate internal packages in the private repository (`worldflux-sdk` and DataFactory tooling) use separate evaluation terms (`LICENSE-SDK-EVALUATION.txt`).

- **Free use**: Non-production use, qualifying internal evaluation / advisory-only CI/CD, and **CI/CD checks and merge gates on publicly accessible open-source repositories distributed under an OSI-approved license** (excluding hosted/managed third-party services).
- **Commercial license required**: Private-repository production CI/CD merge gating and commercial third-party/hosted audit services require a separate commercial license.
- **Change Date**: `2030-12-27` (`Apache-2.0`, subject to the earlier conversion provision in `LICENSE`).
- **Legacy Apache-2.0**: Versions `v2.6.0` through `v2.6.3` remain permanently under `Apache-2.0`.

### Commercial Licensing & Pilot
- **Free (`$0`)**: Local evaluation, research, qualifying advisory CI, and public OSI-licensed OSS repo CI gates.
- **Optional Design Partner Pilot (`$5,000` / 2 weeks)**: Agreed historical failure reproduction, false-positive review, CI integration (Schedule A terms; creditable to annual license within 90 days).
- **Team Production CI (`$990/mo` or `$10,000/yr`)**: Private-repo production CI merge gating, offline signed license file, email/Slack support.
- **Enterprise Fleet (`$50,000+/yr`)**: Multi-team air-gapped staged bundle, custom physics axioms, SLA.

See [worldflux.ai/#pricing](https://worldflux.ai/#pricing) or contact `yoshi@worldflux.ai`.
