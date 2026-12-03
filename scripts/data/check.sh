#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
(cd datasets/raw && shasum -a 256 -c SHA256SUMS)
test "$(git -C datasets/kvasir-source rev-parse HEAD)" = 553601dc316fef82f39c952e28f60aaad66039e2
shasum -a 256 -c scripts/data/SHA256SUMS.inputs
if [ "${1:-}" = "--rebuild" ]; then
    for script in index_frames external partition freeze; do
        .venv/bin/python "scripts/data/$script.py"
    done
fi
.venv/bin/python scripts/data/freeze.py --verify
(cd datasets/derived && shasum -a 256 -c SHA256SUMS)
