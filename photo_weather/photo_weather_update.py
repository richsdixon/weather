#!/usr/bin/env python3
"""Refresh and publish photographic weather charts only when forecast data changes."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from deal_photo_weather import (
    ENSEMBLE_RUN_URL,
    GOLDEN_HOUR_RUN_URL,
    LOCATIONS,
    fetch_marine_data,
    fetch_wind_direction,
    get_json,
)

PROJECT_DIR = Path(__file__).resolve().parent
STATE_FILE = PROJECT_DIR / ".last_forecast_signature.json"
CHARTS = (
    "deal_photo_weather.html",
    "pevensey_bay_photo_weather.html",
    "central_london_photo_weather.html",
    "knutsford_photo_weather.html",
)
MODELS = {
    "ECMWF IFS 0.25 ensemble": ENSEMBLE_RUN_URL,
    "ECMWF IFS 0.25 Golden Hour ensemble": GOLDEN_HOUR_RUN_URL,
}


def digest(value: object) -> str:
    content = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def current_signature() -> dict[str, object]:
    signature: dict[str, object] = {
        "uk_date": datetime.now(ZoneInfo("Europe/London")).date().isoformat(),
        "locations": {
            key: {"latitude": location.latitude, "longitude": location.longitude}
            for key, location in LOCATIONS.items()
        },
        "ensemble_runs": {},
    }
    runs: dict[str, object] = {}
    for name, url in MODELS.items():
        data = get_json(url, {})
        reference_time = data.get("reference_time")
        if not reference_time:
            raise RuntimeError(f"Open-Meteo did not return reference_time for {name}")
        runs[name] = {
            "reference_time": reference_time,
            "created_at": data.get("created_at"),
        }
    signature["ensemble_runs"] = runs

    for key, location in LOCATIONS.items():
        if not location.include_marine:
            continue
        marine_times, wave_heights, sea_levels, marine_lat, marine_lon = fetch_marine_data(location)
        if not marine_times:
            raise RuntimeError(f"Open-Meteo returned no {location.name} marine forecast times")
        signature[f"{key}_marine"] = {
            "grid": [marine_lat, marine_lon],
            "data_sha256": digest([marine_times, wave_heights, sea_levels]),
        }

        wind_times, wind_directions, wind_lat, wind_lon = fetch_wind_direction(location)
        if not wind_times:
            raise RuntimeError(f"Open-Meteo returned no {location.name} wind-direction forecast times")
        signature[f"{key}_wind_direction"] = {
            "grid": [wind_lat, wind_lon],
            "data_sha256": digest([wind_times, wind_directions]),
        }
    return signature


def load_previous_signature() -> dict[str, object] | None:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read previous freshness state {STATE_FILE}: {exc}") from exc


def save_signature(signature: dict[str, object]) -> None:
    temporary = STATE_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(signature, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(STATE_FILE)


def run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=PROJECT_DIR, text=True, check=check)


def update_charts(signature: dict[str, object]) -> None:
    for location in LOCATIONS:
        print(f"Generating {location} chart...", flush=True)
        run([sys.executable, "deal_photo_weather.py", "--location", location])

    run(["git", "add", "--", *CHARTS])
    changed = run(["git", "diff", "--cached", "--quiet", "--", *CHARTS], check=False)
    if changed.returncode not in (0, 1):
        raise RuntimeError(f"git diff failed with exit code {changed.returncode}")
    if changed.returncode == 1:
        run(["git", "commit", "-m", "Update photographic weather charts", "--", *CHARTS])
        run(["git", "push", "origin", "main"])
        print("Updated charts committed and pushed.", flush=True)
    else:
        print("The forecast signature changed; generated charts have no file differences.", flush=True)

    # Store the signature only after all three charts and any push succeed.
    # If anything fails, the next hourly check retries the update.
    save_signature(signature)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Regenerate all location charts regardless of data changes")
    args = parser.parse_args()

    signature = current_signature()
    previous = load_previous_signature()
    if not args.force and previous == signature:
        print("No new forecast data; charts are current.", flush=True)
        return 0

    if previous is None:
        print("No previous forecast signature; creating all location charts.", flush=True)
    elif args.force:
        print("Forced chart refresh requested.", flush=True)
    else:
        print("New forecast data detected; updating all location charts.", flush=True)
        old_runs = previous.get("ensemble_runs", {})
        new_runs = signature.get("ensemble_runs", {})
        for name, values in new_runs.items():
            old = old_runs.get(name, {}) if isinstance(old_runs, dict) else {}
            if isinstance(values, dict) and values != old:
                print(f"{name}: {values.get('reference_time')} (previous: {old.get('reference_time', 'none')})")

    update_charts(signature)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
