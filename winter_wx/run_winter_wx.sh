#!/bin/bash
set -euo pipefail
cd /home/richd/git/weather
exec >> /tmp/winter_wx_cron.log 2>&1

PYTHON=/home/richd/git/weather/richard/bin/python
META_URL=https://ensemble-api.open-meteo.com/data/ecmwf_ifs025_ensemble/static/meta.json
CHART_HTML=/home/richd/git/weather/winter_wx/interactive.html
META_FILE=$(mktemp)
trap 'rm -f "$META_FILE"' EXIT

printf '[%s] Checking ECMWF IFS025 ensemble metadata\n' "$(date -u +%FT%TZ)"
curl --fail --silent --show-error --retry 3 --retry-delay 2 "$META_URL" -o "$META_FILE"
RUN_INFO=$("$PYTHON" - "$META_FILE" <<'PY'
import json
import sys
from datetime import datetime, timezone

with open(sys.argv[1], encoding="utf-8") as metadata_file:
    metadata = json.load(metadata_file)
run_time = datetime.fromtimestamp(metadata["last_run_initialisation_time"], timezone.utc)
print(
    f"{int(run_time.timestamp())}\t"
    f"{run_time:%Y-%m-%dT%H:%M:%SZ}\t"
    f"{run_time:%a %d %b %HZ}"
)
PY
)
IFS=$'\t' read -r RUN_TIMESTAMP_EPOCH RUN_TIMESTAMP_ISO RUN_LABEL <<< "$RUN_INFO"

if [ -f "$CHART_HTML" ]; then
    if grep -Fq "<meta name=\"ecmwf-run-initialisation\" content=\"$RUN_TIMESTAMP_ISO\">" "$CHART_HTML" \
        || grep -Fq "initialised $RUN_LABEL" "$CHART_HTML"; then
        printf '[%s] Run %s already appears in the chart; skipping forecast generation.\n' "$(date -u +%FT%TZ)" "$RUN_TIMESTAMP_ISO"
        exit 0
    fi
fi

printf '[%s] New ECMWF IFS025 ensemble run %s found; generating charts.\n' "$(date -u +%FT%TZ)" "$RUN_TIMESTAMP_ISO"
export MPLCONFIGDIR=/tmp/matplotlib-winter-wx
"$PYTHON" winter_wx/winter_wx.py
git add -- winter_wx/interactive.html winter_wx/winter_wx_ensemble_bins.png
if ! git diff --cached --quiet -- winter_wx/interactive.html winter_wx/winter_wx_ensemble_bins.png; then
    git commit -m "Update London winter forecast chart" -- winter_wx/interactive.html winter_wx/winter_wx_ensemble_bins.png
    git push origin main
fi
