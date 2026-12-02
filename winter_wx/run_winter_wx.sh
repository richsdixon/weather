#!/bin/bash
set -euo pipefail
cd /home/richd/git/weather
export MPLCONFIGDIR=/tmp/matplotlib-winter-wx
PYTHON=/home/richd/git/weather/richard/bin/python
"$PYTHON" winter_wx/winter_wx.py >> /tmp/winter_wx_cron.log 2>&1
git add -- winter_wx/interactive.html winter_wx/winter_wx_ensemble_bins.png
if ! git diff --cached --quiet -- winter_wx/interactive.html winter_wx/winter_wx_ensemble_bins.png; then
    git commit -m "Update London winter forecast chart" -- winter_wx/interactive.html winter_wx/winter_wx_ensemble_bins.png
    git push origin main
fi
