# Measurement archive

This directory contains numerical records from the paper-associated experimental archive. Verify downloaded files with `shasum -a 256 -c SHA256SUMS.txt` from this directory. `MANIFEST.json` records the released and original archive SHA-256 digests. Files marked `metadata_redacted` have local host/path metadata or third-party query text/entity labels removed; timing, numerical scores, ranked IDs, hashes and experimental conditions are preserved. The original data package is retained by the authors.

- `R20_Figure2`, `R21_Attribution`: query-level rankings, scores, drift outcomes and summaries. Original external LoCoMo question text and entity labels are omitted; obtain the dataset independently.
- `R12_MatchedKernel`: paired matched-kernel results.
- `R15_Deletion_GC`, `R16_Deletion_GC`: original stress, operation-level, churn and summary records across ARM64 and x86_64.

Duplicate uncompressed query files and redundant generated LaTeX tables are omitted.
