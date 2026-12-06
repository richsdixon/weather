#!/bin/bash
set -e

cd /home/richd/git/weather/photo_weather
PYTHON=/home/richd/git/weather/richard/bin/python

exec "$PYTHON" photo_weather_update.py "$@"
