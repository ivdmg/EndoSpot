#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
export GALAR_OUTPUT=datasets/galar/main
attempt=1
while :; do
    printf '\nAttempt %s at %s\n' "$attempt" "$(date -Iseconds)"
    run_log=$(mktemp -t endospot-galar)
    .venv/bin/python -u scripts/data/galar/range_extract.py >"$run_log" 2>&1 &
    worker=$!
    printf 'Worker %s, live log %s\n' "$worker" "$run_log"
    if wait "$worker"; then
        cat "$run_log"
        unlink "$run_log"
        exit 0
    fi
    cat "$run_log"
    if [ "$attempt" -ge 3 ] || ! tail -1 "$run_log" | grep -q '^RuntimeError: Range failed:'; then
        unlink "$run_log"
        exit 1
    fi
    unlink "$run_log"
    sleep "$((attempt * 120))"
    attempt=$((attempt + 1))
done
