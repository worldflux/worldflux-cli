# LeRobot curation checks

[Run the experiment](verify_curation.py) or inspect the [recorded counts and seeds](curation-results.json). It uses synthetic data from two writers. [Kinema 0.2.1](https://pypi.org/project/kinema/0.2.1/) creates 12-episode recordings with three data shards. An independent PyArrow writer creates eight episodes with two shards, multiple row groups, control variants, metadata errors and mixed faults.

## Reproduce

Use an isolated Python 3.12 environment. Start in the package directory containing `pyproject.toml` and `examples/`, either in the checkout or an unpacked source archive of this revision.

```sh
python -m pip install -e . "kinema==0.2.1" "pyarrow==27.0.0" "numpy==2.5.5"
python examples/verify_curation.py --cohort 0 > cohort-0.json
python examples/verify_curation.py --cohort 1 > cohort-1.json
```

The runner creates local test directories and uses the real `curate` parser and command handler. The 10 seeds per cohort are consecutive draws from the same pseudorandom generator, initialized with the identifier of the first frozen implementation. The original implementation can be replayed by running this script in an environment with the `b768dd6` package installed. Neither a GPU nor a video decoder is needed.

Each cohort contains 130 benign controls and 330 injected cases. A control should receive `PASS` and keep all episodes. For an injection, the report must identify the named evidence in the runner's `TARGETS` table. This includes warnings where the signal calls for human interpretation. A nonzero exit without the target evidence receives no credit. A mixed case requires all seven expected signals. The deployment fixture tests a 30-frame episode against a 32-step policy. Other cases use the 16-step default.

| Revision and cohort | Benign blocks | Benign reviews | Target evidence found |
| --- | ---: | ---: | ---: |
| b768dd6, first unseen seeds | 28/130 | 1/130 | 320/330 |
| e13a2e8, same seeds after correction | 0/130 | 0/130 | 320/330 |
| e13a2e8, new seeds after freezing the correction | 0/130 | 0/130 | 320/330 |

All 28 initial blocks treated noisy changes in the direction of a continuous gripper as repeated switches. The correction measures completed travel between opposite endpoint bands and reports smaller repeatable excursions for review. It also distinguishes one sustained endpoint hold from repeated visits suggestive of clipping. The new cohort retained all expected evidence for all ten mixed cases.

**Historical miss.** Each original run missed all ten `f32-naive-episode-stats` cases. The [follow-up](#follow-up-on-per-episode-arithmetic) detects a pattern consistent with a particular reduction order. It cannot identify a converter. In `constant-dim-f32-stats` only the constant state dimension is scored.

These tests cover correlated variants of the same generators. The numbers describe these fixtures alone. Camera placeholders test references and ranges with `--no-video`. Separate software FFmpeg tests in [test_lerobot_layout.py](../tests/test_lerobot_layout.py) exercise actual shared-video decoding.

## Follow-up on per-episode arithmetic

The v3 reader checks the stored `count`, `min`, `max`, `mean` and `std` for `action` and `observation.state` in `meta/episodes/chunk-*/file-*.parquet`. For example, `stats/action/mean` is a numeric vector. No media decoding is involved. Run `wflux curate dataset --no-video --json`, then inspect `dataset_checks.episode_statistics` and the LR02 findings.

The follow-up repeated both cohorts above with their original seeds, writers, targets and decision rules, including the updated slow-motion check. These are reruns of known cases. They do not estimate accuracy on unseen datasets.

| Rerun | Kinema targets | Independent PyArrow targets | Benign blocks | Benign reviews |
| --- | ---: | ---: | ---: | ---: |
| Cohort 0 | 150/150 | 180/180 | 0/130 | 0/130 |
| Cohort 1 | 150/150 | 180/180 | 0/130 | 0/130 |

All ten previously missed cases in each cohort now produced `float32_provenance`. The check compares a stable sum and centered population standard deviation with a second calculation that rounds each input, arithmetic operation and running sum to float32 in frame order. This requires complete, ordered rows, matching counts, shapes and extrema, and at least 16 samples. Constant coordinates do not vote. For a feature to contribute evidence, both stored moments must match the sequential calculation on every varying coordinate.

At least four episode-coordinate pairs across at least two episodes must also differ from both ordinary final rounding and a stable calculation on float32 inputs by at least two float32 steps, beyond the double-precision noise floor. Review `absolute_error` alongside `minimum_float32_steps`. Many representable steps near zero can still be a small absolute difference. Correct float32 software can produce this pattern. The result cannot prove the identity of a converter or establish material data damage.

A separate `episode_moment_drift` warning compares stored and measured values using the existing global threshold, the larger of `1e-5 × max(1, |min|, |max|)` and `0.05 × population std`. It accommodates ordinary casts and pairs rounded to the same decimal precision. Neither warning alone quarantines episodes or blocks `--fail-on-issues`. Use `--fail-on-review` to include them in a gate.

Missing optional statistics produce `NOT_SUPPLIED`. Partial, misaligned or inconsistent statistics suppress attribution. Inspect `skipped` and the layout status. The reader selects only the ten statistics columns above, with limits of 250,000 metadata rows, 4,096 physical columns per table, 1,024 elements per vector, 2 million expanded values, a 32 MiB statistics budget and 8 million frame values for the comparison. Unsupported nested representations or exceeded limits make the layout check incomplete and prevent a clean export.

### Independent writer

The [third writer](verify_episode_stats.py) computes reductions using NumPy cumulative sums. It writes smooth seven-axis trajectories, variable episode lengths, multiple compressed data and metadata shards, fixed-size lists and reordered episode metadata. Run from the package directory with the CLI, NumPy and PyArrow installed.

```sh
python examples/verify_episode_stats.py --seed-base 24112
python examples/verify_episode_stats.py --seed-base 90517
```

Each six-seed run matched 72/72 expected decisions. Each had 36 sequential arithmetic warnings, six separate moment-drift warnings, 30 passing controls and no quarantines. The first draw exposed slow trajectories that the original adjacent-step test had excluded. The second used new seeds after the implementation and expected outcomes were fixed. Both draws use the same generator and should be interpreted together.

## Position command response

The [PushT environment](https://github.com/huggingface/gym-pusht/blob/main/README.md) uses target positions. A command can jump before a position sensor catches up. Checking only the peak and its next two rows can discard responsive motion at high sample rates and miss a later failure on another axis.

The screen assumes the command and state coordinates use the same axes, units and ordering. It examines large steps on each continuous position axis. A step must exceed 0.25 recorded units and eight times the median moving step on that axis. With fewer than eight moving steps, the median uses all valid steps. There must be at least eight valid steps. This convention can miss small faults, velocity commands or recordings with many similar jumps.

- Follow the step until the next large command on that axis or 500 ms. Require contiguous feedback, valid times and at least three observations for a definite result.
- A tracked step reaches 25% displacement within 200 ms and 75% within the window while closing the gap. For quick updates in the same direction the final step and overall move must both have evidence of response.
- A maintained step with less than 25% response and over 75% of the step still missing for at least 200 ms can trigger `untracked_command_step`. The gap must persist both before and after correcting for the pre-step bias. Inspect the measured response, including any later recovery.
- Uncertain responses stay in the review queue. An episode beyond the remaining eight-million transition-axis budget gets a separate review flag. The budget covers the entire input. A missing action breaks continuity and blocks clean export. An episode with no actions has no motion decision.

Timing and positions are heuristics for screening recordings. [ROS 2 trajectory tolerances](https://control.ros.org/jazzy/doc/ros2_controllers/joint_trajectory_controller/doc/userdoc.html) depend on the configured controller. None of the following screens is a ROS controller or a deployment test.

### Comparators and new draws

Run the [independent writer](verify_tracking.py) with Python 3.12, NumPy 2.5.5, SciPy 1.16.2 and this CLI installed. It generates 12 response patterns at 10, 20, 30, 50 and 100 Hz, with 12 draws per pattern and rate. Each run contains 300 responsive, 240 unresponsive and 180 ambiguous cases. A missing observation, a truncated recording or a withdrawn target should lead to review. The unit of comparison is the episode decision, independent of dataset-level warnings.

```sh
python examples/verify_tracking.py --seed 802301
python examples/verify_tracking.py --seed 802301 --prior-step same --jitter
python examples/verify_tracking.py --seed 802301 --prior-step other --jitter
```

The development draw began at seed 711403. The old test excluded 178 of 300 responsive cases in the first run. A preliminary elapsed-time correction passed that run but let 236 of 240 unresponsive cases through in **each** run with a larger earlier movement. Scanning each axis recovered the later steps. Grouping confirmed updates reduced unnecessary reviews from 183 to six across the three runs.

The table uses new seeds after the decision logic was committed in `124f16a2`. All four comparators use a fixed error band of 0.25 in the generated units. The lag method estimates a delay of up to 150 ms using [cross-correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.correlate.html) on successive differences. These are reference implementations in the same script. They are not scores for external products.

| Screen | Responsive excluded / 900 | Responsive reviewed | Unresponsive excluded / 720 | Ambiguous reviewed / 540 |
| --- | ---: | ---: | ---: | ---: |
| Immediate error | 720 | 0 | 720 | 300 |
| Estimated lag | 600 | 0 | 720 | 300 |
| 200 ms error | 323 | 0 | 720 | 300 |
| 400 ms error | 15 | 0 | 720 | 300 |
| All-axis response | 0 | 2 | 720 | 540 |

The two reviews were the same damped response at 10 Hz with the two different preceding movements and timing jitter. At 20–100 Hz all responsive cases passed. The reviewer saw anonymized counts and preferred the 400 ms comparison in the first round, then the corrected response check. The trials share trajectories across rates and perturbations. Treat these as correlated regression cases. Use independent machine-specific recordings before automating exclusions.

### Public numeric records

These checks used the numeric files in `data/` and `meta/` from the linked revisions. They did not download or decode videos. In a temporary copy only, remove `video_path` and entries with `dtype: video` from `features` in `meta/info.json`. Leave the Parquet files unchanged. Run `wflux curate COPY --no-video --json`. The resulting verdict describes only the numeric view. A copy missing declared videos still fails the original layout check.

| Source revision | Episodes | Frames | Compared episode coordinates | Quarantined | Episodes for review |
| --- | ---: | ---: | ---: | ---: | ---: |
| [PushT](https://huggingface.co/datasets/lerobot/pusht/tree/7628202a2180972f291ba1bc6723834921e72c19) | 206 | 25,650 | 824 | 0 | 33 |
| [Simulated cube transfer](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human/tree/6a43d500f101255823a9d2b9dc244eeb01a2cd31) | 50 | 20,000 | 1,400 | 0 | 0 |
| [Static coffee](https://huggingface.co/datasets/lerobot/aloha_static_coffee/tree/b144896feb1f37398a862927b22cd3abdf005a6b) | 50 | 55,000 | 1,400 | 0 | 0 |
| [Mobile wash pan](https://huggingface.co/datasets/lerobot/aloha_mobile_wash_pan/tree/2d7d8593d81eeec29f5785f21e0a8c92bc78bcc0) | 50 | 55,000 | 1,400 | 0 | 0 |
| [Mobile cabinet](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet/tree/7a752b39f7e69de7e38aee485a6bab07528a061a) | 85 | 127,500 | 2,380 | 0 | 0 |

All five numeric views matched sequential float32 moments with no material moment drift. They still generated dataset-level arithmetic reviews. The four ALOHA views also reported partial gripper cycles. None of those four contained a step large enough to exercise the response check. The records do not label tracking failures, so the counts cannot establish accuracy.

The previous implementation quarantined 85 PushT episodes. In episode 159, frame 65, the command on axis 0 changed by 135 units. Recorded displacement reached 25% after 100 ms and 75% after 200 ms. The episode stayed in review for a separate jerk finding. On the single PushT Parquet file, the CLI and offline browser agreed on all 206 episode decisions and the curation digest. Single-file receipts differ from metadata-aware directory receipts.
