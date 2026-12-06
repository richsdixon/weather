#!/bin/bash
set -euo pipefail

REPO_DIR="$HOME/git/weather"
GUST_DIR="$REPO_DIR/gusts"

cd "$GUST_DIR"
"$REPO_DIR/richard/bin/python" gusts.py

cd "$REPO_DIR"
git add -- gusts/gust_summary_2x2.png
if ! git diff --cached --quiet -- gusts/gust_summary_2x2.png; then
    git commit -m "Update ECMWF gust forecast" --only -- gusts/gust_summary_2x2.png
fi
git push
