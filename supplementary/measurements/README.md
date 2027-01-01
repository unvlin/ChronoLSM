# Measurement archive

This directory contains numerical records from the paper-associated experimental archive. Verify downloaded files with `sha256sum -c SHA256SUMS.txt` (Linux) or `shasum -a 256 -c SHA256SUMS.txt` (macOS) from this directory. `MANIFEST.json` records the released and original archive SHA-256 digests. Files marked `metadata_redacted` have local host/path metadata or third-party query text/entity labels removed; timing, numerical scores, ranked IDs, hashes and experimental conditions are preserved. The original data package is retained by the authors.

- `R20_Figure2`, `R21_Attribution`: query-level rankings, scores, drift outcomes and summaries. Original external LoCoMo question text and entity labels are omitted; obtain the dataset independently.
- `R12_MatchedKernel`: paired matched-kernel results.
- `R15_Deletion_GC`, `R16_Deletion_GC`: original stress, operation-level, churn and summary records across ARM64 and x86_64.

Duplicate uncompressed query files and redundant generated LaTeX tables are omitted.

## Quick check

Run from this directory using the Python standard library to confirm key R20/R21 numerical claims. The R20 global drift compares the global-stat ranking before and after later writes. The R21 strict single-tenant condition compares the future-stat ranking against the historical oracle.

```bash
python - <<'PYCODE'
import gzip
import json

def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

r20 = read_rows("R20_Figure2/r20_locomo_drift_per_query.jsonl.gz")
r21 = read_rows("R21_Attribution/r21_locomo_strict_attribution_per_query.jsonl.gz")
print("Global drift:", sum(r["v1_before_ids"] != r["v1_after_ids"] for r in r20), len(r20))
print("Strict tenant drift:", sum(r["oracle_ids"] != r["same_tenant_strict_after_ids"] for r in r21), len(r21))
print("Exact oracle matches:", sum(r["v2_ids"] == r["oracle_ids"] for r in r21), len(r21))
PYCODE
```

Expected counts: 111/250, 186/250 and 250/250, respectively. This check uses released rankings; regenerating the rankings from documents requires separately acquired LoCoMo input.
