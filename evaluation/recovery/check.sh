#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
shasum -a 256 -c reports/v2/joint/SHA256SUMS
shasum -a 256 -c reports/v3/SHA256SUMS
.venv/bin/python -u evaluation/recovery/audit.py > reports/recovery/audit.log
.venv/bin/python -u evaluation/recovery/inference.py > reports/recovery/inference.log
a=$(awk -F, 'NR==2 {print $1}' reports/v3/validation.csv)
b=$(awk -F, 'NR==3 {print $1}' reports/v3/validation.csv)
.venv/bin/python ml/v3/infer.py "$a" "$b" > reports/recovery/cli-replay.csv
.venv/bin/python - <<'PYCODE'
import csv
from collections import Counter

with open("reports/recovery/cli-replay.csv") as stream:
    counts = Counter(row["path"] for row in csv.DictReader(stream))
assert len(counts) == 2 and set(counts.values()) == {33}, counts
print("v3 CLI: one header, 33 rows per image")
PYCODE
