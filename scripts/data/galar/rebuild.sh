#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
py=.venv/bin/python
if [ -z "${GALARP7ZIP:-}" ] && ! command -v 7zz >/dev/null 2>&1; then
    test "$(uname -s)" = Darwin || { echo "Install 7zz or set GALARP7ZIP" >&2; exit 1; }
    tool_dir=$(mktemp -d)
    trap 'rm -rf "$tool_dir"' EXIT
    curl -fLsS --retry 3 https://www.7-zip.org/a/7z2501-mac.tar.xz -o "$tool_dir/package.tar.xz"
    (cd "$tool_dir" && echo '26aa75bc262bb10bf0805617b95569c3035c2c590a99f7db55c7e9607b2685e0  package.tar.xz' | shasum -a 256 -c -)
    tar xf "$tool_dir/package.tar.xz" -C "$tool_dir"
    export GALARP7ZIP="$tool_dir/7zz"
fi
"$py" scripts/data/galar/prepare.py
"$py" scripts/data/galar/full_catalog.py
"$py" scripts/data/galar/fetch.py 44724816
"$py" scripts/data/galar/images.py
"$py" scripts/data/galar/review.py
"$py" scripts/data/galar/verify.py
