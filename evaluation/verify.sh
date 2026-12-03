#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
shasum -a 256 -c reports/evaluation/results.sha256
# Keep the training environment intact.
coco=$(mktemp -d)
trap 'rm -rf "$coco"' EXIT
uv pip install --python .venv/bin/python --target "$coco" --no-deps pycocotools==2.0.11
PYTHONPATH="$coco" .venv/bin/python evaluation/report.py
shasum -a 256 -c reports/evaluation/results.sha256
