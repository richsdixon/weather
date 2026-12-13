#!/bin/bash
set -euo pipefail

REPO_DIR="$HOME/git/weather"
GUST_DIR="$REPO_DIR/gusts"

cd "$GUST_DIR"
if timeout --signal=TERM --kill-after=60s 90m "$REPO_DIR/richard/bin/python" gusts.py; then
    :
else
    status=$?
    if [ "$status" -eq 124 ]; then
        echo "ERROR: gusts.py exceeded its 90-minute deadline; stopping this run." >&2
    else
        echo "ERROR: gusts.py exited with status $status." >&2
    fi
    exit "$status"
fi

