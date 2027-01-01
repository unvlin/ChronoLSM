#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONHASHSEED=0
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
for audit in tests/independent_audits/r2_regressions.py tests/independent_audits/r3_audit.py tests/independent_audits/r4_audit_v2.py tests/independent_audits/r6_extra.py tests/independent_audits/r6_audit.py; do
    python3 -B "$audit" "$PWD"
done
echo "Core and independent verification suites passed."
