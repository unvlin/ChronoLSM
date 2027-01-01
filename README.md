# ChronoLSM

Bi-temporal MVCC and incremental LSM-BM25 for agent memory retrieval.

## Quick start

Use Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
make test
```

The core verification suite uses the standard library and includes independent correctness audits. See [reproduction notes](docs/reproduction.md) for benchmarks, external dependencies and data.

## Repository layout

- `chrono_lsm/`: core storage and snapshot engines.
- `tests/`: unit, regression and independent audit tests.
- `bench/`: workload generators, comparison studies, native rebalance code and experiment analysis.
- `baselines/`: minimal upstream BM25 code used in regression tests.
- `scripts/verify.sh`: local correctness verification entry point.

The source release includes experiment drivers; paper-associated measurement records are linked below. Unpublished manuscripts and external datasets are maintained separately. Some historical regeneration scripts require additional archived records.

## License

MIT for project-owned source. See [third-party baseline notices](baselines/README.md) for upstream terms.

## Supplementary materials and verification

- [Experiment supplement (PDF)](supplementary/supplement.pdf)
- [Figure 2 and 3 reproduction archive](supplementary/figure-reproduction.zip) with plotting scripts, frozen aggregate records, fonts/licenses, and rebuild instructions.

Local verification of this source distribution passed all 73 core and independent audit tests, and 61 additional async/native, deletion and GC regression tests on macOS arm64 (Python 3.12). The `chrono_lsm/snapshot_engine.py` SHA-256 matches the source hash documented in the manuscript supplement. The released R20/R21 query-level records were independently recomputed to verify the reported ranking drift and oracle agreement.

[Measurement archive](supplementary/measurements/README.md) includes query-level numerical evidence, matched-kernel measurements, and per-operation GC/stress records. External LoCoMo text and entity labels are omitted, and host/path metadata is removed where applicable. Further historical studies may require additional archived inputs; acquire external datasets independently.
