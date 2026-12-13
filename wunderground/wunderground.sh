#!/bin/bash
set -e # Exit immediately if a command fails

cd /home/richd/git/weather/wunderground

# Run Python script
/home/richd/git/weather/richard/bin/python wunderground.py

# Force-stage wunderground.html (bypasses potential gitignore rules)
git add -f wunderground.html

# Commit changes (if any)
git commit -m "Automated update" || echo "No changes to commit"

# Push explicitly to origin and your primary branch (e.g., main)
git push origin main