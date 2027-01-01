# Reproduction

```bash
make test
make test-native  # requires a C++ compiler
```

From the repository root, the commands below launch full benchmark runs, not help screens. The SQLite workload does not require the external LoCoMo dataset, but needs SQLite with FTS5 enabled. The R20 runner requires the upstream LoCoMo-10 file at `data/locomo10.json` and also executes the synthetic scale and revision studies. Both can be time-consuming. Their outputs are written into their respective `bench/` directories.

```bash
python bench/bench_vs_sqlite_fts5.py
# After acquiring the external LoCoMo-10 file:
python bench/r20_20270101_provenance/run_r20_fig2_provenance.py
python bench/r21_20270101_audit_closure/run_r21_closure.py
```

For a quick, hardware-independent check of the paper's ranking numbers, use the [measurement archive](../supplementary/measurements/README.md#quick-check).

The benchmark tree includes the paired workload, online mixed workload, asynchronous/native rebalance, long stress, deletion, posting GC and query provenance drivers. Native studies require a C++ compiler and use their per-study build instructions. Python model evaluation additionally requires the dependencies and API endpoint indicated by the relevant driver.

LoCoMo and LongMemEval are external datasets. Acquire them from the respective upstream projects under their terms, place the inputs under `data/` and supply the appropriate paths. Optional MIGRO-backed evaluation requires a checkout at `baselines/MIGRO` using the revision in the [baseline notice](../baselines/README.md). The default model endpoint is localhost; configure the API endpoint for your own service.

Selected paper-associated original measurement records are in [the measurement archive](../supplementary/measurements/README.md); generated manuscript tables are maintained separately. The historical artifact verifier and analysis scripts can validate or regenerate tables when the corresponding records and generated tables are present. Generated outputs are ignored by Git.

With a compatible C++ compiler installed, run `make test-native` to exercise async and native rebalance, deletion safety, tombstone GC and posting GC regression suites (R9–R16).
