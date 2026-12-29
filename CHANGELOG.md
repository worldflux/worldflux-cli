# Changelog

## 3.11.0 (2026-12-28)

- Link issued delivery and conversion receipts with `wflux lineage`. Recheck current files, optionally the original, and verify a separately approved digest.
- Trace the first broken step in deterministic JSON and offline HTML. GitHub summaries expose only aggregate results.

## 3.10.0 (2026-12-28)

- Check keyed LeRobot-style JSONL and Parquet conversions, or a pair of ROS 2 JointState topics against a numeric export. Optional PyAV checks compare decoded MP4 planes and frame timing across repacks.
- Link inspection to a target delivery receipt. Publish bounded evidence in HTML, JSON and CI summaries.

## 3.9.0 (2026-12-28)

- Create a portable file manifest with `wflux delivery-manifest`. Inspect a delivered MCAP or numeric trajectory lot against separate buyer requirements with `wflux accept`.
- Distinguish rejection, incomplete checks and human review. Export an offline HTML decision and deterministic JSON evidence, including optional changes from the previous submission.

## 3.8.0 (2026-12-28)

- `wflux diff --input-contract` checks both MCAP recordings with the same contract. The default with this option blocks regressions (exit 2) and incomparable inputs (exit 3). Jobs without the option retain their previous behavior.
- An optional v2 contract requires complete ordered timing matches for explicitly paired streams. The v1 contract still evaluates channels independently.
- Diff receipts distinguish single-recording findings from confirmed regressions and include the contract digest and each input's status. Includes a generator for 13 synthetic ROS 2 recordings.

## 3.4.0 (2026-12-28)

- **Seek-first `wflux summary` command (`cli.py` + optional Rust `worldflux_core` ABI v2)**: Zero-decompression MCAP v0 Footer/Summary/Header inspector that reads only the Summary section (or streams record headers seeking past opaque Chunk/Attachment payloads) without loading multi-GB recordings into RAM. Strictly validates magic, Header, Footer, summary bounds, and record lengths; keeps Statistics and ChunkIndex chunk counts independent; reports unknown `message_count` as `null` (`message_count_source: "unavailable"`, `completeness: "partial"`) instead of `0`; preserves timestamp `0` (`start_time_ns: 0`); and separates `statistics_channel_count` from listed `channel_count`.
- **Optional zero-dependency Rust native core (`rust/worldflux_core`, ABI v2)**: Panic-unwind release profile (`panic = "unwind"`) so `catch_unwind` is effective across C ABI boundaries; explicit `wf_abi_version()` handshake and `native_status()` diagnostics; length- and alignment-safe `wf_audit_kinematics_f64` (with scaled L2 norm, subtraction overflow tracking, and non-finite stale-run breaking); strict error propagation (`NativeInvalidInputError` / `NativeInternalError`, never silently falling back from Rust input rejection to Python success). PyPI distributes universal pure-Python wheels with transparent fallback; build `rust/worldflux_core` locally for optional native acceleration.
- **Unformattable-exception crash-shield fix (`F10`)**: `_safe_exc_str` prevents secondary exceptions inside `_format_cli_error` / `_emit_shielded_error` when `str(exc)` itself raises (e.g. `ValueError(10**5000)` hitting Python's int-to-str digit limit).
- **CI native + fallback dual verification**: Both `worldflux-cli` CI and `worldflux-data` publish workflow build and test `rust/worldflux_core` (release), run `WORLDFLUX_REQUIRE_NATIVE=1` tests, and run `WORLDFLUX_DISABLE_NATIVE=1` fallback tests.

## 3.3.0 (2026-12-28)

- **Performance optimizations (bit-for-bit SHA-256 parity preserved)**: Replaced the per-element Python `math.isfinite` generator in `onnx_inspector.py` with a C-speed `bytes.count(0x7F/0xFF)` IEEE-754 exponent fast-reject scanner (2.38× faster on `densenet-9.onnx`), added bounded `@lru_cache(4096)` on `redaction.py` (`sensitive_category`, short `scrub_text`) and short UTF-8 CDR string decoding in `mcap_parser.py`, added pure-numeric vector fast-paths in `redaction.py` / `mcap_parser.py` / `evaluator.py` (1.58×–1.69× faster on real manipulation MCAPs), and added a fast `--version` / `-V` short-circuit (1.52× faster cold start).
- **Global zero-crash shield & 93-case chaos/fuzz suite (`tests/test_zero_crash_chaos.py`)**: `cli.py` cleanly shields `BrokenPipeError` (exit 0), `KeyboardInterrupt` (rc=130), `MemoryError`, `RecursionError`, `UnicodeError`, and unexpected exceptions with zero raw tracebacks (emitting structured JSON on stdout for unexpected crashes under `--format json`, including `RecursionError`/`UnicodeError` subclasses of `RuntimeError`/`ValueError`). Chaos suite verifies zero tracebacks AND semantic non-PASS oracles across empty, 1-byte, invalid UTF-8, random, truncated, fake-magic, deeply-nested, NaN/Inf, missing, directory, and conflicting inputs.
- **Browser Web Audit UI resilience & non-blocking workers (`landing-page/app/audit/`)**: Added `AuditErrorBoundary` (`audit-error-boundary.tsx`), Dedicated Web Worker (`audit-parser.worker.ts`) wired across Single, Diff, and sequential Batch modes (with Transferable copy, clean `AbortError` cancel settlement, live elapsed timer, Cancel button, and automatic in-thread fallback), tightened `countNonFiniteInValue`, and synced FAQ version text.

## 3.2.0 (2026-12-28)

- **MuJoCo `<default>` actuator & `childclass` inheritance (`sim-check`)**: Resolved inherited defaults across all standard MuJoCo actuator tags (`general`, `motor`, `position`, `velocity`, `intvelocity`, `damper`, `cylinder`, `muscle`, `adhesion`) with `general → tag → element` precedence and affine `gainprm`/`biasprm` extraction, removing `SR00 default.actuator` rejections on real `mujoco_menagerie` models (`spot`, `kinova_gen3`, `stretch_3`, etc.) while keeping missing/duplicate default classes and `<include>`/`<attach>`/`<replicate>` fail-closed.
- **ONNX roofline MACs/bandwidth/dtype latency estimator (`check-onnx-budget`)**: Added pure-Python forward shape & MACs estimation (`estimated_macs`, `quantized_op_count`, `dominant_weight_dtype`) covering `Conv`, `QLinearConv`, `ConvInteger`, `ConvTranspose`, `MaxPool`, `AveragePool`, `Global*Pool`, `Concat`, `DepthToSpace`, `Gemm`, `MatMul`, `MatMulInteger`, `QLinearMatMul`, `Flatten`, and shape-preserving ops, replacing the param-count-only heuristic with a `roofline-macs-v2` compute + bandwidth + launch-overhead model.
- **`control_msgs/msg/DynamicJointState` CDR decoder + expanded standard ROS 2 / Foxglove non-kinematic catalog (Python + Browser TS 1:1)**: Added LE/BE bounds-checked `DynamicJointState` decoding across both `mcap_parser.py` (including `runtime-audit` and `chunk-audit`) and `mcap-browser-parser.ts`, and expanded opt-in `--ignore-non-kinematic` coverage for standard ROS 2 auxiliary telemetry and Foxglove metadata schemas while keeping `std_msgs/msg/Bool` (interlocks) and `sensor_msgs/msg/PointCloud2` strict/fail-closed.
- **Universal `--format {json,text}` & truthful CLI error hints**: Added `--format {json,text}` alongside `--json` on `check-input`, `chunk-audit`, `curate`, `runtime-audit`, and `sim-check` (rejecting conflicting `--json --format text`), and fixed `_format_cli_error` so unsupported output extensions (`.parquet`), skipped symlinks, and already-installed `pyarrow` errors never emit misleading install-Parquet hints.

## 3.1.0 (2026-12-27)

- **Degree-unit calibration for `P06` / `P11` & jerk (Python + Browser TS 1:1)**: Automatically scales degree-scale joint/servo recordings (`p90 |action| > 15.0` and `median |action| > 2π`, e.g., SO100/SO101) to radians inside LeRobot kinematic checks, verified against public radian and normalized `[-1, 1]` suites (ALOHA, UR5, xArm, DROID), alongside canonical end-effector discrete gripper detection (6/7/8-DoF trailing dim and 14-DoF dims 6, 13 only; never excluding non-trailing arm joints) and median-of-all-transitions spike thresholds (using the 0.75 rad floor directly on short <5-transition clips). Eliminates false `P06` spikes on normal degree-unit teleop motion and keeps true spikes (even on stationary or trailing joints) and sustained stale freezes (`>= 4` consecutive stale transitions / 5 frames, matching `state_pairs >= 4`) caught.
- **`.mcap` output sanitization + `--ignore-non-kinematic`**: `wflux sanitize` now writes spec-compliant, CRC32-verified MCAP v0 files (with summary Statistics and atomic temp-file replacement) alongside `.jsonl` and `.json`, while keeping `.parquet` outputs rejected (`exit 2`).
- **ROS 2 CDR expansion (7 → 10 kinematic schemas + routine bag metadata, Python + Browser TS 1:1)**: Added little-endian and big-endian CDR decoders for `sensor_msgs/msg/Range` (REP-117 semantics), `geometry_msgs/msg/Accel`, and `geometry_msgs/msg/AccelStamped`, plus opt-in non-kinematic skipping for `rcl_interfaces/msg/ParameterEvent` and `rosbag2_interfaces/msg/WriteSplitEvent`.
- **Live ONNX Runtime latency benchmarking (`wflux check-onnx-budget --measure`)**: Optional `--measure` / `--measure-runs` mode measures local p50/p95/mean inference latency (`heuristic_estimate: false`) using `onnxruntime` + `numpy`, failing closed when dependencies are missing or weights contain NaN/Inf/incomplete coverage.

## 3.0.1 (2026-12-27)

- Hardened ROS 2 MCAP parsing with exact `timestamp_ns` grouping and strictly causal 100 ms zero-order hold (no post-ZOH 50 ms re-bucketing), full arrival-order invariance across simultaneous `LaserScan`, `Odometry`, and `Twist` topics, logical-AND `lidar_healthy` merging, deterministic `(abs(v), v)` tie-breaking, coupled pose/speed source selection, and a strict non-finite total order (`NaN > +Inf > -Inf > finite`).
- Added MCAP v0 compatibility for valid summary-only 0-message Schema and Channel records emitted by `ros2 bag record -a`, while preserving strict SHA-256 definition conflict, undeclared schema, and Statistics integrity checks.
- Fixed multi-episode Parquet clock aggregation (`TimelineSample.episode`) and aligned `Clock.start`/`Clock.end` and `assess_comparability()` time windows with `_timeline_sec_series()`, resolving distorted sample rates and `INCOMPARABLE` self-diffs on multi-episode recordings (including trailing single-frame episodes) while continuing to catch intra-episode backwards clocks.
- Added strict auxiliary ROS 2 CDR validation, per-channel recording-order clock regression tracking across MCAP/DB3/ROS 1 BAG, isolated `action` / `JointState` frame handling with `chunk-audit` `meta/info.json` auto-FPS detection, and zero-start timestamp parity across decoders (`runtime_audit.py` now catches zero-frozen headers).
- Replaced regex YAML parsing in `sim-check` with an explicit cursor-based scanner supporting quoted values, escape sequences, flow arrays, inline comments, gain key-set parity, and `joints` vs `action_dim` conflict checks.
- Hardened file ingestion with TOCTOU-free single-fd / stepwise `dir_fd` + `O_NOFOLLOW` bounded reads, bounded `worldflux_curate` MCP summaries (`<= 8,192` characters), `meta/info.json` overwrite protection, and canonical `controlHzSource` / `metadataSha256` digest binding in `chunk-audit`.
- Verified across four live suites (including 21 fresh unseen public robotics files and 11 adversarial controls), 10 rounds of hostile code review (`PASS`: 0 BLOCKER / 0 HIGH / 0 MEDIUM / 1 LOW float32 precision note), and explicitly documented current known limitations in `README.md`.

## 3.0.0

- Changed the license for this release to Business Source License 1.1 (`BUSL-1.1`), with a Change Date of 2030-12-27 and a Change License of Apache-2.0.
- Added an Additional Use Grant for limited internal evaluation and advisory-only CI/CD.
- Preserved all rights previously granted under Apache-2.0 for versions 2.6.0 through 2.6.3.
- Updated package metadata, generated license identifiers and licensing documentation.
- Clarified the scope of engineering verdicts and experimental standards-oriented commands.
- Preserved existing CLI commands, evaluation behavior and evidence formats.

## 2.6.3 (2026-12-23)

- Eliminated all remaining unbounded `.read_bytes()` calls across `compliance_packs.py` (94 paths) and `cli.py` (including signing keys capped at `1 MiB`, RFC 3161 DER tokens capped at `16 MiB`, and directory/config loaders using `read_bounded_input_bytes(..., max_bytes=...)`).
- Replaced hardcoded `"2.6.0"` version literals in `reporter.py` (SARIF driver version) and `mutation_bench.py` with dynamic `__version__`, and moved `__version__` to the top of `__init__.py` to prevent circular imports.
- Added boundary tests (`0B`, at-limit, limit+1, explicit `max_bytes`, missing file) and source guards enforcing zero direct `.read_bytes()` calls in `cli.py` and `compliance_packs.py`.
- Note: Historical PyPI descriptions on older releases (including yanked `2.6.0`) are superseded by `https://worldflux.ai` and `worldflux-cli` `>=2.6.3`.

## 2.6.2 (2026-12-23)

- Added the `512 MiB` pre-read raw input size guard (`read_bounded_input_bytes()`) across primary CLI and evaluator telemetry read paths (`stat().st_size` check ahead of the `256 MiB` / `64 MiB` MCAP decoder quotas).
- Separated unsupported-schema / `PointCloud2` CLI error hints from `--ignore-non-kinematic` with a copy-pasteable `mcap filter -y` command, and tightened CRC32 integrity error matching.
- Defaulted `build_mcp_config_snippet()` to `--root .` and unified `serve_mcp_stdio()` stderr warnings whenever `allowed_root is None`.
- Replaced the truncated `LICENSE` file with the full 177-line Apache License 2.0 text so GitHub detects `Apache-2.0`.
- Clarified coexistence positioning alongside Alloy Robotics, Hebbian HFlow, `lerobot-doctor`, Foxglove, Lichtblick, Rerun, Kepler, `ros2_medkit`, and PlotJuggler.

## 2.6.1 (2026-12-22)

- Atomic diff file exports via `_atomic_write_text()` (`NamedTemporaryFile` + `flush` + `os.fsync` + `os.replace`, directory refusal, Windows `PermissionError` retry, actionable `EXDEV` message, and temp-file cleanup) across `wflux diff` outputs (`--sarif`, `--junit`, `--export-fixes`, `--export-repro`, `--json`, `--report`).
- Hardened `build_minimal_repro_slice()` with a strict allowlisted sample schema (`_REPRO_SAMPLE_KEYS` + scalar type validation), recognized-pattern topic redaction (`_sanitize_repro_topic()`), and `scrub_text()` filtering on localization explanations.
- Added actionable `mcap filter` / `--ignore-non-kinematic` guidance to MCAP `64 MiB` / `256 MiB` quota errors and extra-specific codec install hints (`worldflux-cli[zstd]`, `[lz4]`, `[parquet]`, `[all]`).
- Chunk audit v2 checks recording gaps independently of measured inference, counts simultaneous overruns once and retains the source row for boundary spikes and stale commands. CSV and Parquet ingestion preserve timing and chunk metadata.
- Inspect standard ONNX subgraphs, functions and constants. Separate malformed tensor storage from nonfinite values, report incomplete numeric coverage, and verify external slices and supplied checksums with bounded reads.
- Separate review-only statistical outliers and matched constant coordinates from quarantine. Report named joint offsets, frozen command or state channels, sampling jitter, feature widths and normalization drift. Use `curate --fail-on-review` for the stricter gate.
- Check LeRobot v3 shard references, ranges and shared video intervals. Incomplete checks or inconsistent layout metadata prevent clean exports and deletion suggestions.
- Added MCP 2026-07-28 discovery alongside earlier clients, typed tool inputs, structured JSON results, and bounded stdio handling with cancellation support.
- Validate MCAP structure, declared checksums, repeated definitions, message indexes and summary counts before scoring. `check-input` now releases decoded frame objects as it counts them.
- Corrected the MCAP v0 Data End record and profile in JSON demos. The [indexed warehouse recording](https://worldflux.ai/samples/warehouse_shift_04.mcap) retains all 20 original messages. Use the [archived recording](https://worldflux.ai/samples/legacy/warehouse_shift_04.mcap) to reproduce receipts made with the earlier file.

## 2.6.0 (2026-12-20)

- Added field-validated LeRobot dataset checks (`LR01-LR08`), runtime telemetry checks (`RT00-RT05` via `wflux runtime-audit`), and `SS TR 130` pre-screening support.
- Added `wflux check-input` to validate per-channel MCAP recording contracts before downstream audits, plus native LZ4 MCAP decompression parity.
- Fixed multi-topic MCAP gap/sequence analysis so missing drops are caught per channel and valid non-zero sequence origins no longer trigger false alarms.
- Disclosed curation coverage boundaries explicitly and separated P02 contact flags from proximity gaps below 0.25 m without altering legacy canonical audit digests.
- Training examples now include `frame_index_in_audit` and `p02_hit` with decoded contact flags (`null` when missing); low speed inside blind-corner regions no longer adds spurious P03 violations.
- Hardened `wflux mod-gate` silent-failure screening to require observed speed, clearance, and action values (excluding carried-forward ROS kinematics) and complete timestamps for acceleration/jerk checks. Existing `worldflux.substantial_modification.v1` receipts continue to verify cleanly.

## 2.4.0 (2026-12-09)

- Added Regulation (EU) 2023/1230 Substantial Modification Gate (`wflux mod-gate`), 10-year technical file digest verification (`wflux verify-mod-gate`), and 48h client deliverable pack (`wflux client-deliverable`).
- Hardened MCAP v0 CDR binary decoding (`Twist`, `TwistStamped`, `Odometry`, `LaserScan`, `JointState`), streaming `zstd`/`lz4`/`zlib` decompression limits, Fail-Closed handling on empty/undecoded inputs, algorithm-pinned HMAC/Ed25519 signature verification (`--algorithm`), and 1:1 browser `/audit` SHA-256 parity.

## 2.3.0 (2026-12-08)

- Unified 92 regulatory telemetry pre-screening packs (`TELEMETRY_PRECHECK_PASS` / `FAIL`, pre-screening Scope Notice) and 98 zero-egress CI/runtime scaffolds across `wflux`.

## 2.2.0 (2026-12-08)

- Added `wflux ss-624`, `wflux init-choco`, `wflux gso-iso-10218`, `wflux init-scoop`, `wflux bis-is-16818`, `wflux init-winget`, and `wflux nom-004-stps-2020`.

## 2.1.2 (2026-12-08)

- Fixed PyPI metadata to include the standard OSI `Apache Software License` classifier (`License-Expression: Apache-2.0`) alongside `GitHub` (`https://github.com/worldflux`) and `Documentation` (`https://worldflux.ai/docs`) project URLs.
- Added 3-minute offline quickstart recipes for **Hugging Face LeRobot** (`SO-100` / `ALOHA` `.jsonl`) and **ROS 2 Nav2** (`.mcap`) safety regression gating.
- Documented alignment with **ISO/IEC TS 22440**, **ANSI/RIA R15.08**, and **Regulation (EU) 2023/1230** (enforced January 20, 2027).

## 1.28.0 (2026-12-07)

- Added `worldflux ansi-r1508-pack <input> --out ./ANSI_R1508_PACK.md` mapping P01-P12 safety verification directly to **ANSI/A3 R15.08-1 & R15.08-2 Industrial Mobile Robot (IMR) Clauses 5.3, 5.5, 5.6, and 6.2** (`TELEMETRY_PRECHECK_PASS`, `74` doctor capabilities).
- Added `worldflux init-concourse --profile <profile>` scaffolding Concourse CI `concourse-worldflux-pipeline.yml` running `ansi-r1508-pack` and `audit-gate` on Linux containers.

## 1.27.0 (2026-12-07)

- Added `worldflux iso42001-aims <input> --out ./ISO42001_AIMS_PACK.md` mapping P01-P12 safety verification directly to **ISO/IEC 42001:2023 AI Management System (AIMS) Annex A Controls (`A.6.2.6`, `A.7.4`, `A.8.2`, `A.9.3`)** (`TELEMETRY_PRECHECK_PASS`, `72` doctor capabilities).
- Added `worldflux init-semaphore --profile <profile>` scaffolding Semaphore CI `.semaphore/semaphore.yml` (`version: v1.0`) running `iso42001-aims` and `audit-gate` with artifact push.

## 1.26.0 (2026-12-07)

- Added `worldflux cmmc-l2-pack <input> --out ./CMMC_L2_ASSESSMENT.md` mapping P01-P12 safety verification directly to **DoD CMMC 2.0 Level 2 / NIST SP 800-171 (`AC.L2-3.1.22`, `CM.L2-3.4.3`, `SC.L2-3.13.11`, `SI.L2-3.14.6`)** (`TELEMETRY_PRECHECK_PASS`, `70` doctor capabilities).
- Added `worldflux init-teamcity --profile <profile>` scaffolding JetBrains TeamCity Kotlin DSL `.teamcity/settings.kts` running `cmmc-l2-pack` and `audit-gate` offline.

## 1.25.0 (2026-12-07)

- Added `worldflux eu-cra-pack <input> --out ./EU_CRA_ANNEX_I_PACK.md` mapping P01-P12 safety verification directly to **Regulation (EU) 2024/2847 (EU Cyber Resilience Act) Annex I Part I & II** (`TELEMETRY_PRECHECK_PASS`, `68` doctor capabilities).
- Added `worldflux init-drone --profile <profile>` scaffolding `.drone.yml` (Docker container-native pipeline running `eu-cra-pack` and `audit-gate`).

## 1.24.0 (2026-12-07)

- Added `worldflux iec62443-pack <input> --out ./IEC62443_SL3_PACK.md` mapping P01-P12 safety verification directly to **IEC 62443-4-2 (SL-3) OT Security Controls CR 1.2, CR 3.4, CR 4.1, and CR 7.1** (`TELEMETRY_PRECHECK_PASS`, `66` doctor capabilities).
- Added `worldflux init-tekton --profile <profile>` scaffolding `worldflux-tekton-task.yaml` (`tekton.dev/v1` non-root Task running `iec62443-pack` and `audit-gate`).

## 1.23.0 (2026-12-07)

- Added `worldflux eu-machinery-pack <input> --out ./EU_MACHINERY_2023_1230_PACK.md` mapping P01-P12 safety verification directly to **Regulation (EU) 2023/1230 Annex III EHSRs 1.1.9, 1.2.1, 1.3.7, and 1.5.16** (`TELEMETRY_PRECHECK_PASS`, **`64` doctor capabilities milestone**).
- Added `worldflux init-cloudbuild --profile <profile>` scaffolding `cloudbuild.worldflux.yaml` (Google Cloud Build private-pool pipeline running `eu-machinery-pack` and `audit-gate`).

## 1.22.0 (2026-12-07)

- Added `worldflux iso13482-pack <input> --out ./ISO3691_13482_PACK.md` mapping P01-P12 safety verification directly to **ISO 3691-4 / ISO 13482 Clauses 4.4, 4.6, 5.2, and 6.1** (`TELEMETRY_PRECHECK_PASS`, `62` doctor capabilities).
- Added `worldflux init-codebuild --profile <profile>` scaffolding `buildspec.worldflux.yml` (`version: 0.2` AWS CodeBuild private-VPC buildspec running `iso13482-pack` and `audit-gate`).

## 1.21.0 (2026-12-07)

- Added `worldflux iso26262-asil <input> --out ./ISO26262_ASIL_PACK.md` mapping P01-P12 safety verification directly to **ISO 26262-6:2018 Clauses 6, 9, 10, and 11** (`TELEMETRY_PRECHECK_PASS`, **`60` doctor capabilities milestone**).
- Added `worldflux init-bitbucket --profile <profile>` scaffolding `bitbucket-pipelines.yml` running `iso26262-asil` and `audit-gate` with `ISO26262_ASIL_PACK.md` + `worldflux-junit.xml` artifact archival.

## 1.20.0 (2026-12-07)

- Added `worldflux do178c-dal <input> --out ./DO178C_VERIFICATION_PACK.md` mapping P01-P12 safety verification directly to **RTCA DO-178C / ED-12C Tables A-3, A-4, A-7, and A-8** (`TELEMETRY_PRECHECK_PASS`, `58` doctor capabilities).
- Added `worldflux init-bazel --profile <profile>` scaffolding `BUILD.worldflux.bazel` (`sh_test` rule `worldflux_do178c_safety_gate` for `bazel test //safety:worldflux_do178c_safety_gate`).

## 1.19.0 (2026-12-07)

- Added `worldflux fedramp-oscal <input> --out ./FEDRAMP_OSCAL_ASSESSMENT.md` mapping P01-P12 safety verification directly to **FedRAMP / NIST SP 800-53 Rev. 5 (`CM-3`, `SA-11`, `SC-7`, `SI-7`)** in OSCAL 1.1.2 format (`56` doctor capabilities).
- Added `worldflux init-nix --profile <profile>` scaffolding `flake.nix` (hermetic Nix Flake safety runner executing `fedramp-oscal` and `audit-gate`).

## 1.18.0 (2026-12-07)

- Added `worldflux iec61508-sil <input> --out ./IEC61508_SIL_DOSSIER.md` mapping P01-P12 safety verification directly to **IEC 61508-3 / ISO 13849-1 Clauses 7.4, 7.5, 7.7, and 7.8** (`TELEMETRY_PRECHECK_PASS`, `54` doctor capabilities).
- Added `worldflux init-dagger --profile <profile>` scaffolding `worldflux_dagger.py` (reproducible Dagger Python SDK non-root container gate running `iec61508-sil` and `audit-gate`).

## 1.17.0 (2026-12-07)

- Added `worldflux sotif-pack <input> --out ./ISO21448_SOTIF_PACK.md` mapping P01-P12 safety verification directly to **ISO 21448:2022 (SOTIF) Clauses 7, 10, 11, and 12** (`52` doctor capabilities).
- Added `worldflux init-flux --profile <profile>` scaffolding `flux-worldflux-kustomization.yaml` (`kustomize.toolkit.fluxcd.io/v1` Kustomization + non-root `batch/v1` pre-reconcile Job running `sotif-pack` and `audit-gate`).

## 1.16.0 (2026-12-07)

- Added `worldflux fda-pccp-pack <input> --out ./FDA_PCCP_DOSSIER.md` mapping P01-P12 safety verification and HIPAA Safe Harbor biometric stripping to **FDA Predetermined Change Control Plan (PCCP) Sections 1–4** (`50` doctor capabilities).
- Added `worldflux init-argocd --profile <profile>` scaffolding `argocd-worldflux-app.yaml` (`argoproj.io/v1alpha1`, automated prune/selfHeal GitOps).

## 1.15.0 (2026-12-07)

- Added `worldflux iso27001-annex-a <input> --out ./ISO27001_ANNEX_A.md` mapping P01-P12 safety gates and PII stripping directly to **ISO/IEC 27001:2022 Annex A (`A.8.25`, `A.8.29`, `A.8.11`, `A.8.15`)**.
- Added `worldflux init-terraform --profile <profile>` scaffolding a hardened non-root `kubernetes_job_v1` HCL file (`worldflux_gate.tf`).

## 1.14.0 (2026-12-07)

- Added `worldflux soc2-evidence <input> --out ./SOC2_EVIDENCE.md` mapping P01-P12 safety gates and PII stripping directly to **AICPA SOC 2 Type II Trust Services Criteria (`CC6.1`, `CC7.2`, `CC8.1`, `P4.1`)**.
- Added `worldflux init-helm --out-dir ./charts/worldflux-gate --profile <profile>` scaffolding a hardened Helm v2 chart (`Chart.yaml`, `values.yaml`, `templates/job.yaml`).

## 1.13.0 (2026-12-07)

- Added `worldflux nist-rmf-map <input> --out ./NIST_AI_RMF_PROFILE.md` mapping P01-P12 safety gates and SHA-256 verification receipts directly to **NIST AI RMF 1.0 (`GOVERN`, `MAP`, `MEASURE`, `MANAGE`)**.
- Added `worldflux init-k8s-job --profile <profile>` scaffolding a hardened Kubernetes `batch/v1` `Job` manifest (`runAsNonRoot: true`, `readOnlyRootFilesystem: true`, `drop: ["ALL"]`).

## 1.12.0 (2026-12-07)

- Added `worldflux iso10218-check <input> --out ./ISO10218_CHECKLIST.md` mapping P01-P12 safety gates directly to **ISO 10218-1:2025 / ISO/TS 15066 Clauses 5.5.4 (SSM), 5.5.5 (PFL), 5.7, and 5.4 / 5.10** with cryptographic SHA-256 receipts.
- Added `worldflux init-docker --profile <profile>` scaffolding a non-root (`USER 10001:10001`), zero-egress `Dockerfile.worldflux` container image for air-gapped robotics CI runners.

## 1.11.0 (2026-12-07)

- Added `worldflux ul4600-case <input> --out ./UL4600_SAFETY_CASE.md` mapping P01-P12 safety gates and biometric PII stripping to **ANSI/UL 4600** Goal Structuring Notation claims `C1–C4` and Safety Performance Indicators (SPIs).
- Added `worldflux init-azure --profile <profile>` scaffolding `azure-pipelines.yml` wired with `audit-gate`, `risk-score`, `ul4600-case`, `compliance-pack`, `sbom`, `attest`, and Azure `PublishTestResults@2` / `PublishBuildArtifacts@1`.

## 1.10.0 (2026-12-07)

- Added `worldflux eu-ai-act-pack <input> --out ./ANNEX_IV_DOSSIER.md` mapping P01-P12 safety gates, biometric PII stripping, and SHA-256 traceability directly to **EU AI Act Annex IV Articles 9, 10, 12, and 15**.
- Added `worldflux init-circleci --profile <profile>` scaffolding `.circleci/config.yml` with `audit-gate`, `risk-score`, `eu-ai-act-pack`, `compliance-pack`, `sbom`, `attest`, and CircleCI `store_test_results` / `store_artifacts`.

## 1.9.0 (2026-12-07)

- Added `worldflux risk-score <inputs...> --fail-above 15` computing a deterministic `0.0–100.0` Actuarial Fleet Safety Risk Score (`LOW_RISK`, `MODERATE_RISK`, `HIGH_RISK`, `CRITICAL_RISK`) for insurance underwriting and release gating.
- Added `worldflux init-jenkins --profile <profile>` scaffolding a declarative Enterprise `Jenkinsfile` wired with `audit-gate`, `risk-score`, `compliance-pack`, `sbom`, `attest`, and JUnit XML reporting.

## 1.8.0 (2026-12-07)

- Added `worldflux cert-card <input> --out ./SAFETY_CARD.md` emitting YAML front-matter Hugging Face / GitHub Safety Model Cards stamped with P01-P12 receipts and `worldflux verify` reproduction commands.
- Added `worldflux init-buildkite --profile <profile>` scaffolding `.buildkite/pipeline.yml` wired with `audit-gate`, `compliance-pack`, `sbom`, and `attest`.

## 1.7.0 (2026-12-07)

- Added `worldflux verify-attest <statement_json> <bundle_dir>` offline verifier checking in-toto v1.0 SHA-256 subjects and canonical `bundle_sha256` integrity (exits `2` on any tampered artifact).
- Added `worldflux init-precommit --profile <profile>` scaffolding `.pre-commit-config.yaml` with local git hooks for `worldflux policy-diff` and `worldflux audit`.

## 1.6.0 (2026-12-07)

- Added `worldflux attest <bundle_dir> --out ./worldflux.intoto.jsonl` emitting an **in-toto v1.0 / SLSA provenance** statement with verified SHA-256 subjects ready for Sigstore / cosign signing.
- Added `worldflux benchmark-compare <baseline.onnx> <candidate.onnx> --hardware thor-humanoid --hz 200 --fail-on slower` catching edge control-loop ONNX latency regressions offline before OTA fleet release.

## 1.5.0 (2026-12-07)

- Added `worldflux summary-md <inputs...>` generating an executive Fleet Release Summary Markdown report with P01-P12 failure histogram and cryptographic `worldflux verify` reproduction links.
- Added `worldflux check-onnx-budget <model.onnx> --hardware thor-humanoid|orin-agx|orin-nano|l4-cloud|x86-cpu --hz 200 --fail-on over-budget` for offline real-time edge control-loop latency gating.

## 1.4.0 (2026-12-07)

- Added `worldflux sbom <bundle_dir> --out ./worldflux-sbom.cdx.json` generating verifiable **CycloneDX 1.5** JSON SBOMs (`Apache-2.0`, zero transitive dependencies) from any `compliance-pack` bundle with SHA-256 tamper verification.
- Added `worldflux audit-gate <candidate> [--baseline ...] [--policy-base ... --policy-cand ...]` single-command Enterprise Release Gate combining P01-P12 rollout audit, PR regression diff, counterfactual sweep telemetry, and `worldflux.toml` relaxation guard.

## 1.3.0 (2026-12-07)

- Added `worldflux harden-plan <input>` sweeping nominal + all 4 counterfactual regimes (`blind-corner`, `wet-floor`, `sun-glare`, `stale-lag`) to rank VLA hard-negative training priorities (`PRODUCTION_READY` vs `NEEDS_HARD_NEGATIVE_TRAINING`), clearance deficits, and exact re-verification commands.
- Added `worldflux sarif-summary <sarif_json> --fail-on error|warning` to aggregate SARIF 2.1.0 severity counts (`error`, `warning`, `note`) offline in CI pipelines.

## 1.2.0 (2026-12-07)

- Added `worldflux pr-comment <baseline> <candidate>` rendering a clean GitHub/GitLab PR review Markdown comment with score deltas, clearance change, fixed/regressed gates, and `worldflux verify` command.
- Added `worldflux policy-diff <baseline.toml> <candidate.toml> --fail-on relaxed` to catch stealth safety threshold loosening across `worldflux.toml` PRs before merge.

## 1.1.0 (2026-12-07)

- Added RFC-4180 **Fleet CSV Export** via `worldflux export-csv <inputs...> --out ./fleet.csv`, `--csv` flag on `worldflux batch`, and automatic `fleet_summary.csv` inclusion inside `worldflux compliance-pack` (7 signed compliance artifacts + `manifest.json`).

## 1.0.0 (2026-12-07)

- **1.0.0 Production/Stable Release** (`Apache-2.0`, zero runtime dependencies across `audit`, `diff`, `batch`, `compliance-pack`, `verify-pack`, `watch`, `badge`, `verify`, `sanitize`, `inspect-onnx`, `init-action`, `init-gitlab`, `init-policy`, `explain`, `sample`, `doctor`).
- Added `worldflux init-gitlab --output .gitlab-ci.yml` to scaffold zero-config GitLab CI pipelines exporting compliance bundles + JUnit XML.
- Added `worldflux explain [P01..P12]` offline inspector detailing exact thresholds, ISO/ANSI/EU AI Act/UL 4600 mappings, and remediation fixes for all 12 gates.

## 0.9.0 (2026-12-07)

- Added `worldflux verify-pack <bundle_dir>` offline tamper-detection command verifying every artifact's byte size and SHA-256 checksum plus canonical `bundle_sha256` against `manifest.json` (exits `2` on any missing or modified file).

## 0.8.0 (2026-12-07)

- Added `worldflux compliance-pack <inputs...> --out-dir ./compliance_bundle` exporting a regulator-ready SHA-256 manifest bundle containing `fleet_heatmap.html`, `worldflux.sarif`, `worldflux-junit.xml`, `worldflux.toml`, `safety_badge.svg`, `hard_negatives.jsonl`, and `manifest.json` mapped to ISO/TS 15066, ANSI/RIA R15.06/R15.08, EU AI Act Annex III, and UL 4600.

## 0.7.0 (2026-12-07)

- Added `worldflux badge <input> --out ./worldflux-safety.svg` to emit a self-contained P01–P12 SVG compliance badge for model cards and READMEs.
- Added `worldflux verify <input> --receipt <sha256|wf1.token|receipt.json>` to cryptographically verify deterministic parity across local CLI and browser `#receipt=wf1...` URLs (exits `2` on mismatch).

## 0.6.0 (2026-12-07)

- Added `worldflux watch <dir> [--once] [--interval 2.0]` zero-dependency directory spool watcher to continuously audit newly dropped `.mcap`, `.jsonl`, and `.json` robot logs in warehouse edge servers and HIL test rigs.

## 0.5.0 (2026-12-07)

- Added `worldflux sanitize <input> --out <clean.jsonl|.json>` offline GDPR/BIPA/EU-AI-Act scrubber removing all `face_mesh`, `iris_scan`, `voiceprint`, `fingerprint`, `biometric_id`, `raw_face_crop`, `pii`, `ssn`, and `email` keys with a deterministic output SHA-256 receipt.

## 0.4.0 (2026-12-07)

- Added native **JUnit XML** output (`--junit ./worldflux-junit.xml`) to `audit`, `test`, and `batch` for zero-config GitLab CI, Jenkins, Buildkite, and Azure DevOps test reporting.
- Added `worldflux init-policy --profile {iso15066,warehouse-amr,hospital-sidewalk} --out ./worldflux.toml` to scaffold version-controlled threshold files directly from CLI.

## 0.3.0 (2026-12-07)

- Added `worldflux batch <dirs/files...>` subcommand for fleet-wide multi-shift auditing, producing a monochrome **Fleet Compliance Heatmap** HTML report (`--report`), combined `--export-fixes` `.jsonl`, and exit gating (`--fail-on any-failure`).
- Added native **SARIF 2.1.0** export (`--sarif`) for GitHub Code Scanning / Security tab integration in both `audit` and `batch`.
- Added configurable **Safety Policy Profiles** (`--profile {iso15066,warehouse-amr,hospital-sidewalk}`) and custom `.toml` thresholds (`--policy ./worldflux.toml`) while preserving 100% SHA-256 bit-parity on the default `iso15066` profile.

## 0.2.0 (2026-12-07)

- Added `worldflux diff <baseline> <candidate>` subcommand & `diff_reports()` Python API to compare baseline vs. PR candidate robot rollouts/MCAPs side by side across all **P01–P12** gates.
- Surfaces `FIXED`, `REGRESSED`, and `UNCHANGED` transitions, minimum pedestrian clearance delta, collision delta, `--fail-on regression` CI gate (exit code `2`), `--github-summary` Markdown output, and dual-curve monochrome standalone PR Diff HTML reports (`--report`).

## 0.1.0 (2026-12-07)

- Initial open-core Apache-2.0 release of `worldflux-cli` (`worldflux` & `worldflux-cli` entrypoints).
- Pure-Python stdlib binary **MCAP v0** (`zlib` and uncompressed chunks), **LeRobot `.jsonl`**, and **`.json` episode** parser with zero external runtime dependencies.
- Pure-Python stdlib **`.onnx` Protobuf wire-format inspector** (`worldflux inspect-onnx` and auto-routing in `worldflux audit *.onnx`).
- **Counterfactual "What-If" perturbation engine** (`--perturb blind-corner,wet-floor,sun-glare,stale-lag`) with nominal-vs-counterfactual overlay in HTML reports and JSON/text diffs.
- Automatic recursive biometric & PII field stripping (`face_mesh`, `iris_scan`, `voiceprint`, `fingerprint`, `biometric_id`, `raw_face_crop`, `pii`, `ssn`, `email`) prior to scoring.
- Deterministic **P01–P12** human-robot physical safety gate evaluator matching `https://worldflux.ai/audit`.
- Hard-negative `.jsonl` exporter (`--export-fixes`), monochrome standalone HTML trajectory report (`--report`), `--format {json,text}`, CI exit codes (`--fail-on`), GitHub Step Summary output (`--github-summary`), `sample` (incl. binary `warehouse-mcap`), `init-action`, and `doctor` subcommands.
