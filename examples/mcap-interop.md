# Reproduce the MCAP recording checks

This experiment asks one question. Can a tool read every valid control and reject files whose declared structure or checksums disagree with their contents? All generated data stays in a temporary directory. No telemetry, networks or robot hardware are required to run the experiment once the tools are installed.

## Run

Use a fresh Python 3.12 environment and install the [MCAP CLI](https://mcap.dev/guides/cli) v0.4.0 for your platform. Start in the package directory containing `pyproject.toml` and `examples/`, either in the checkout or an unpacked source archive of this revision.

```sh
python -m pip install -e ".[zstd,lz4]" "mcap==1.7.0" "rosbags==0.11.11"
python examples/mcap_interop.py > mcap-results.json
```

Pass `--mcap PATH` if the executable isn't on your search path. The optional `--browser` check requires the full project checkout with the website at `../../landing-page` and Node 22.13+. The Python source archive omits the website.

The optional `--sdk` check calls [`worldflux.inspect_mcap`](../../../docs/sdk/README.md) on the same files. It requires the separately licensed SDK from this checkout and Python 3.11 or newer. Install the SDK in the same environment with `python -m pip install -e ../..` from the CLI package directory if you are licensed to use it. The compression dependencies above cover both readers. This inventory counts opaque channels without interpreting ROS 2 CDR.

For the independent collection of known-good files, obtain the [upstream conformance data at revision 549a592](https://github.com/foxglove/mcap/tree/549a592c16a0c4f5672bc659da9a57eb812c8480/tests/conformance/data) with Git LFS. Point `--conformance` at the local `tests/conformance/data` directory. The runner rejects placeholder pointers. It checks the recording structure and expected message counts for the six upstream file families, including empty, schemaless and extended records. These fixtures include intentionally opaque payloads, so this part exercises channel inspection only.

```sh
npm --prefix ../../landing-page ci
python examples/mcap_interop.py --browser --conformance /path/to/mcap/tests/conformance/data > mcap-results.json
```

The JSON records tool versions, expected outcomes and individual diagnostics. A nonzero exit means a required WorldFlux check disagreed with expectations or the experiment could not run. Reference tool scores never determine the exit code.

## Cases and scoring

The first set starts with six recordings from the upstream Python writer. The other 20 files introduce framing, reference, field-length and checksum defects. The second set uses [Rosbags](https://ternaris.gitlab.io/rosbags/api/rosbags.rosbag2.html) to generate interleaved ROS 2 Twist messages and the Rust MCAP CLI to rechunk them. Eight valid files cover plain, LZ4 and Zstd data with optional checksums. The remaining 36 cases include truncation at record boundaries, damaged compressed chunks, repeat and index mismatches, nanosecond timestamp changes and combined faults. Index tests disable outer CRCs so a checksum alone cannot reveal the changes.

Cases prefixed `valid_` must be accepted. Count-returning readers must report all four messages in each initial control or all 40 in each second-set control. Other cases must be rejected. For [MCAP doctor](https://mcap.dev/guides/cli), exit 1 counts as rejection. For the [Python readers](https://mcap.dev/docs/python/mcap-apidoc/mcap.reader), any exception counts as rejection. Both Python paths enable CRC validation. The non-seeking reader consumes the stream in file order. A WorldFlux rejection requires an input error. An unrelated exception does not earn credit.

### Local reference run

| Probe | Initial 26 | Independent writers 44 |
| --- | ---: | ---: |
| MCAP doctor 0.4.0 | 21 | 34 |
| MCAP Python 1.7.0 seeking reader | 21 | 20 |
| MCAP Python 1.7.0 non-seeking reader | 17 | 23 |
| WorldFlux audit and channel inspection, each | 26 | 44 |
| Browser audit and channel inspection in Node, each | 26 | 44 |
| SDK inventory with the optional decoders | 26 | 44 |

The two channel inspectors and SDK inventory also returned the expected message counts on all 416 upstream files at the linked revision. Only an `InteractionContractError` earns rejection credit for the SDK. A missing decoder or file cannot score as a correct rejection.

The cases are curated and correlated. They measure agreement on this particular set of [MCAP v0](https://mcap.dev/spec) checks. General-purpose readers can legitimately skip parts of a recording when reading messages. The WorldFlux probes share validation code within each runtime. These results establish neither general superiority nor performance, safety certification or coverage of arbitrary message schemas. The WorldFlux results above apply to this source revision with the integrity checks, not the previously released 2.6.0 wheel.
