#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONHASHSEED=0
for suite in bench/r{9,10,11,12,13,14,15,16}_*/test_*.py; do
    echo "=== $suite ==="
    python3 -B "$suite"
done
