#!/bin/bash
set -e

cd /home/richd/git/weather/photo_weather
PYTHON=/home/richd/git/weather/richard/bin/python

"$PYTHON" deal_photo_weather.py --location deal
"$PYTHON" deal_photo_weather.py --location london
"$PYTHON" deal_photo_weather.py --location knutsford

git add -- deal_photo_weather.html central_london_photo_weather.html knutsford_photo_weather.html
if ! git diff --cached --quiet -- deal_photo_weather.html central_london_photo_weather.html knutsford_photo_weather.html; then
    git commit -m "Update photographic weather charts" -- deal_photo_weather.html central_london_photo_weather.html knutsford_photo_weather.html
    git push origin main
fi
