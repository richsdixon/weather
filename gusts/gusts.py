import os
import json
import base64
import hashlib
import time
# Silence tqdm progress bars and URL streaming globally
os.environ["TQDM_DISABLE"] = "1"

import shutil
import subprocess
import logging
import zipfile
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import xarray as xr
import cfgrib
from netCDF4 import Dataset as NetCDFDataset, num2date

# Disable internal ECMWF / multiurl verbosity
logging.getLogger("ecmwf.opendata").setLevel(logging.ERROR)
logging.getLogger("multiurl").setLevel(logging.ERROR)

from ecmwf.opendata import Client

# Force non-interactive Matplotlib backend for GitHub Actions runner
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib import colors
from matplotlib.collections import LineCollection

# Map feature extraction dependencies
import cartopy.feature as cfeature
from shapely.geometry import LineString, MultiLineString, Polygon, MultiPolygon
from shapely import contains_xy
from cartopy.io import shapereader

# --- CONFIGURATION & PATHS ---
CROP_LAT_NORTH = 62.5
CROP_LAT_SOUTH = 37.5
CROP_LON_WEST = -12.5
CROP_LON_EAST = 20.0
FOOTPRINT_LAT_NORTH = 62.5
FOOTPRINT_LAT_SOUTH = 37.5
FOOTPRINT_LON_WEST = -12.5
FOOTPRINT_LON_EAST = 20.0
FOOTPRINT_THRESHOLD_MPH = 50.0
FOOTPRINT_BOUNDS_MPH = list(range(50, 106, 5))
FOOTPRINT_COLOUR_ANCHORS = [
    "#d7eef5", "#97cfe6", "#64b2d8", "#539d5b", "#92c23e",
    "#e9da2b", "#ee9525", "#e15524", "#b71e27", "#701247",
]
GUST_THRESHOLD = 20  # m/s

PLOT_LAT_NORTH = CROP_LAT_NORTH
PLOT_LAT_SOUTH = CROP_LAT_SOUTH
PLOT_LON_WEST = CROP_LON_WEST
PLOT_LON_EAST = CROP_LON_EAST
FIGTREE_REGULAR = Path("/home/richd/.local/share/fonts/Figtree-Regular.ttf")
FIGTREE_SEMIBOLD = Path("/home/richd/.local/share/fonts/Figtree-SemiBold.ttf")
font_manager.fontManager.addfont(str(FIGTREE_REGULAR))
font_manager.fontManager.addfont(str(FIGTREE_SEMIBOLD))
font_name = font_manager.FontProperties(fname=str(FIGTREE_REGULAR)).get_name()
title_font = font_manager.FontProperties(fname=str(FIGTREE_SEMIBOLD))

SOURCE_FILE = Path("pg.grib2")
LSM_FILE = Path("lsm.grib2")
PERTURBED_FILES = []
CONTROL_FILES = []
OUTPUT_FILE = Path("gust_summary_2x2.png")
RUN_STATE_FILE = Path(".last_ecmwf_gust_runs.json")
INTERACTIVE_HTML = Path("gust_max_member.html")
INTERACTIVE_MAP = Path("gust_max_member_map.png")
MEMBER_PLOT_DIR = Path("gust_member_plots")
HISTORY_FOOTPRINT_DIR = Path("history_footprints")
HISTORY_IMAGE_STYLE = "custom-rainbow-50-105-5mph-v1-lsm-alpha-0.075"
HISTORY_ARCHIVE = Path("history/hist_footprints.nc")
HISTORY_HTML = Path("SSI_vs_History.html")
HISTORY_MAP = Path("SSI_vs_History_UK_rank50_vs_forecast_rank1.png")
HISTORY_TEMPLATE = Path("SSI_vs_History.html")
HISTORY_THRESHOLD = 25.0  # m/s
HISTORICAL_GUST_LSM_ALPHA = 0.075
POPULATION_FILE = Path("population/population_2025_025.nc")
POPULATION_YEAR = 2025
POPULATION_INDEX_TARGET = 1000.0
HISTORY_AREAS = ["All", "Ireland", "UK", "France", "Belgium", "Netherlands", "Sweden", "Denmark", "Germany"]

# Probe only the final forecast step for each cycle. Client.latest uses HEAD
# requests, so unchanged or incomplete cycles do not trigger forecast downloads.
def create_client():
    for attempt in range(3):
        try:
            return Client(source="azure")
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status not in (502, 503, 504) or attempt == 2:
                raise
            delay = 10 * (attempt + 1)
            print(
                f"Azure token service returned HTTP {status}; retrying in {delay}s...",
                flush=True,
            )
            time.sleep(delay)

client = create_client()
now_utc = datetime.now(timezone.utc)
print(f"Checking ECMWF ensemble availability at {now_utc:%Y-%m-%d %H:%M UTC}...", flush=True)

try:
    run_state = json.loads(RUN_STATE_FILE.read_text()) if RUN_STATE_FILE.exists() else {}
except (OSError, json.JSONDecodeError):
    run_state = {}

cycle_checks = [
    ("00_12", 0, "10fg", 168),
    ("00_12", 12, "10fg", 168),
    ("06_18", 6, "10fg3", 144),
    ("06_18", 18, "10fg3", 144),
]
new_runs = []
for family, cycle_hour, marker_param, final_step in cycle_checks:
    try:
        available_run = client.latest(
            stream="enfo",
            type="pf",
            time=cycle_hour,
            param=marker_param,
            step=final_step
        )
    except ValueError:
        continue

    run_id = available_run.strftime("%Y%m%d%H")
    last_run_id = run_state.get(family, "")
    needs_interactive = (
        family == "00_12"
        and run_id == last_run_id
        and run_state.get("interactive_00_12") != run_id
    )
    if run_id > last_run_id or needs_interactive:
        new_runs.append((available_run, family, run_id))

if not new_runs:
    print("No new complete ECMWF ensemble run found; skipping forecast download.", flush=True)
    raise SystemExit(0)

# Process the newest changed cycle. If another family is also new, the hourly
# check will pick it up on the next invocation.
target_run, run_family, run_id = max(new_runs, key=lambda item: item[0])
target_date = target_run.strftime("%Y%m%d")
target_time = target_run.hour
run_label = f"{target_time:02d}Z"
FORECAST_HOURS = 168 if run_family == "00_12" else 144
OUTPUT_FILE = Path(
    "gust_summary_2x2.png" if run_family == "00_12"
    else "gust_summary_0618_2x2.png"
)
print(
    f"New complete {run_label} run {target_date}; preparing {FORECAST_HOURS}-hour chart.",
    flush=True
)

# --- MAP VECTOR LAYERS ---
def extract_line_coords(feature_name, category="cultural", scale="50m"):
    """Extract line coordinate arrays for Matplotlib LineCollection."""
    feature = cfeature.NaturalEarthFeature(category, feature_name, scale)
    lines = []
    
    for geom in feature.geometries():
        if isinstance(geom, LineString):
            lines.append(np.array(geom.coords))
        elif isinstance(geom, MultiLineString):
            for line in geom.geoms:
                lines.append(np.array(line.coords))
        elif isinstance(geom, Polygon):
            lines.append(np.array(geom.exterior.coords))
        elif isinstance(geom, MultiPolygon):
            for poly in geom.geoms:
                lines.append(np.array(poly.exterior.coords))
                
    return lines

coastlines = extract_line_coords("coastline", category="physical", scale="50m")
borders = extract_line_coords("admin_0_boundary_lines_land", category="cultural", scale="50m")

# --- HELPER FUNCTIONS ---
def crop_region(dataset, north=CROP_LAT_NORTH, south=CROP_LAT_SOUTH,
                west=CROP_LON_WEST, east=CROP_LON_EAST):
    dataset = dataset.assign_coords(
        longitude=((dataset.longitude + 180) % 360) - 180
    ).sortby("longitude").sortby("latitude", ascending=False)
    
    cropped = dataset.sel(
        latitude=slice(north, south),
        longitude=slice(west, east)
    )
    if cropped.sizes["latitude"] == 0 or cropped.sizes["longitude"] == 0:
        raise ValueError("The selected crop contains no grid points.")
    return cropped

def make_scale(low, high, step, colour_map):
    bounds = np.append(np.arange(low, high, step), high)
    cmap = plt.get_cmap(colour_map, len(bounds) - 1).copy()
    cmap.set_bad((0, 0, 0, 0))
    norm = colors.BoundaryNorm(bounds, ncolors=cmap.N, clip=True)
    return bounds, cmap, norm

def make_footprint_scale():
    """Build the shared custom-rainbow scale for historical and forecast maps."""
    continuous = colors.LinearSegmentedColormap.from_list(
        "gust_prob", FOOTPRINT_COLOUR_ANCHORS, N=256
    )
    cmap = continuous.resampled(len(FOOTPRINT_BOUNDS_MPH) - 1).copy()
    cmap.set_bad((0, 0, 0, 0))
    norm = colors.BoundaryNorm(FOOTPRINT_BOUNDS_MPH, cmap.N, clip=True)
    return cmap, norm

def cleanup_temporary_files():
    """Remove partial downloaded steps and existing grib files."""
    for pattern in ("step_*.tmp",):
        for p in Path(".").glob(pattern):
            try:
                p.unlink()
            except Exception:
                pass
    for p in (Path("archive") / "forecast_data").rglob("*.part"):
        try:
            p.unlink()
        except Exception:
            pass
    if SOURCE_FILE.exists():
        SOURCE_FILE.unlink()
    if LSM_FILE.exists():
        LSM_FILE.unlink()

def publish_output():
    """Commit and push the generated chart from the repository root."""
    repo_root = Path(__file__).resolve().parent.parent
    relative_output = OUTPUT_FILE.resolve().relative_to(repo_root)
    publish_paths = [relative_output]
    if run_family == "00_12":
        script_dir = Path(__file__).resolve().parent
        publish_paths.extend([
            (script_dir / POPULATION_FILE).relative_to(repo_root),
            (script_dir / INTERACTIVE_HTML).relative_to(repo_root),
            (script_dir / INTERACTIVE_MAP).relative_to(repo_root),
            (script_dir / MEMBER_PLOT_DIR).relative_to(repo_root),
            (script_dir / HISTORY_FOOTPRINT_DIR).relative_to(repo_root),
            (script_dir / HISTORY_HTML).relative_to(repo_root),
            (script_dir / HISTORY_MAP).relative_to(repo_root),
        ])
    publish_path_args = [str(path) for path in publish_paths]

    subprocess.run(
        ["git", "add", "--", *publish_path_args],
        cwd=repo_root,
        check=True
    )
    diff = subprocess.run(
        ["git", "diff", "--cached", "--quiet", "--", *publish_path_args],
        cwd=repo_root,
        check=False
    )
    if diff.returncode == 1:
        subprocess.run(
            [
                "git", "commit", "-m", "Update ECMWF gust forecast",
                "--only", "--", *publish_path_args
            ],
            cwd=repo_root,
            check=True
        )
    elif diff.returncode != 0:
        raise subprocess.CalledProcessError(diff.returncode, diff.args)

    subprocess.run(["git", "push"], cwd=repo_root, check=True)

def archive_output():
    """Keep a local copy named for the forecast cycle."""
    script_dir = Path(__file__).resolve().parent
    archive_dir = script_dir / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_file = archive_dir / f"gust_{run_id[2:8]}_{run_id[8:10]}.png"
    shutil.copy2(script_dir / OUTPUT_FILE, archive_file)
    print(f"Archived local chart to {archive_file}", flush=True)

def save_control_field(control_gust_max):
    """Keep a compact local copy of the control member's regional gust field."""
    script_dir = Path(__file__).resolve().parent
    archive_dir = script_dir / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_file = archive_dir / "gust_control_latest.npz"
    np.savez_compressed(
        archive_file,
        run_id=run_id,
        latitude=control_gust_max.latitude.values,
        longitude=control_gust_max.longitude.values,
        gust_m_s=control_gust_max.values,
    )
    print(f"Saved local control-member data to {archive_file}", flush=True)

def save_map_image(
    field, title, destination, cmap, norm, bounds, dpi=150, extent=None,
    colorbar_label="Maximum gust (mph)", tick_labels=None,
):
    """Render one gust map and return the map axes bounds in image pixels."""
    field = field.transpose("latitude", "longitude")
    with plt.rc_context({"font.family": font_name, "font.size": 11}):
        fig = plt.figure(figsize=(7.5, 6), dpi=dpi)
        ax = fig.add_axes([0.04, 0.13, 0.92, 0.80])
        ax.pcolormesh(
            field.longitude.values,
            field.latitude.values,
            np.ma.masked_invalid(field.values),
            shading="auto",
            cmap=cmap,
            norm=norm,
            rasterized=True,
        )
        if coastlines:
            ax.add_collection(LineCollection(coastlines, colors="black", linewidths=0.65, zorder=3))
        if borders:
            ax.add_collection(LineCollection(borders, colors="black", linewidths=0.6, zorder=4))
        if extent is None:
            extent = (PLOT_LON_WEST, PLOT_LON_EAST, PLOT_LAT_SOUTH, PLOT_LAT_NORTH)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")
        ax.set_anchor("N")
        ax.set_title(title, fontsize=13, pad=8, fontproperties=title_font)
        ax.set_xticks([])
        ax.set_yticks([])

        cax = fig.add_axes([0.13, 0.055, 0.74, 0.025])
        cbar = fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cmap),
            cax=cax,
            orientation="horizontal",
            boundaries=bounds,
            ticks=bounds,
            spacing="proportional",
            drawedges=True,
            format="%g",
        )
        cbar.set_label(colorbar_label, fontsize=11, labelpad=7)
        if tick_labels is not None:
            cbar.ax.set_xticklabels(tick_labels)

        fig.canvas.draw()
        bbox = ax.get_window_extent()
        canvas_width, canvas_height = fig.canvas.get_width_height()
        map_box = {
            "left": float(bbox.x0),
            "top": float(canvas_height - bbox.y1),
            "width": float(bbox.width),
            "height": float(bbox.height),
            "canvas_width": int(canvas_width),
            "canvas_height": int(canvas_height),
        }
        fig.savefig(destination, dpi=dpi, facecolor="white")
        plt.close(fig)
    return map_box

def create_interactive_member_chart(absolute_max_gust, gust_mph):
    """Create a clickable maximum-gust map with local member PNG lookups."""
    if run_family != "00_12":
        return

    member_numbers = np.asarray(gust_mph.number.values, dtype=int)
    if len(member_numbers) != 50 or 0 in member_numbers:
        raise ValueError(
            "The interactive chart expects exactly 50 perturbed members; "
            f"received member numbers {member_numbers.tolist()}."
        )

    script_dir = Path(__file__).resolve().parent
    member_plot_dir = script_dir / MEMBER_PLOT_DIR
    member_plot_dir.mkdir(parents=True, exist_ok=True)
    footprint_cmap, footprint_norm = make_footprint_scale()
    footprint_bounds = FOOTPRINT_BOUNDS_MPH
    footprint_extent = (
        FOOTPRINT_LON_WEST, FOOTPRINT_LON_EAST,
        FOOTPRINT_LAT_SOUTH, FOOTPRINT_LAT_NORTH,
    )

    for member_number in member_numbers:
        member_field = gust_mph.sel(number=int(member_number)).where(
            gust_mph.sel(number=int(member_number)) >= FOOTPRINT_THRESHOLD_MPH
        )
        member_label = f"Perturbed member {member_number}"
        save_map_image(
            member_field,
            f"{member_label} | Peak gust over {FORECAST_HOURS} hours",
            member_plot_dir / f"member_{member_number:02d}.png",
            footprint_cmap,
            footprint_norm,
            footprint_bounds,
            dpi=150,
            extent=footprint_extent,
        )

    absolute_max_gust = absolute_max_gust.transpose("latitude", "longitude")
    base_map = absolute_max_gust.where(absolute_max_gust >= FOOTPRINT_THRESHOLD_MPH)
    map_box = save_map_image(
        base_map,
        "Absolute maximum gust across 50 perturbed members",
        script_dir / INTERACTIVE_MAP,
        footprint_cmap,
        footprint_norm,
        footprint_bounds,
        dpi=150,
        extent=footprint_extent,
    )

    values = gust_mph.transpose("number", "latitude", "longitude").values
    valid = np.isfinite(values)
    winner_index = np.argmax(np.where(valid, values, -np.inf), axis=0)
    has_data = valid.any(axis=0)
    winner_numbers = member_numbers[winner_index].astype(np.uint8)
    winner_numbers[~has_data] = 255
    winner_numbers[
        absolute_max_gust.values < FOOTPRINT_THRESHOLD_MPH
    ] = 255
    winner_map_b64 = base64.b64encode(winner_numbers.tobytes(order="C")).decode("ascii")
    max_gust_values = np.nan_to_num(
        absolute_max_gust.values.astype(float), nan=-1.0
    ).tolist()

    latitudes_json = json.dumps(absolute_max_gust.latitude.values.tolist())
    max_gusts_json = json.dumps(max_gust_values, separators=(",", ":"))
    longitudes_json = json.dumps(absolute_max_gust.longitude.values.tolist())
    map_box_json = json.dumps(map_box, separators=(",", ":"))
    winner_map_json = json.dumps(winner_map_b64)
    html_template = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ECMWF gust maximum member selector</title>
  <style>
    :root { color-scheme: light; font-family: Figtree, Arial, sans-serif; }
    body { margin: 0; padding: 24px; color: #18212b; background: #f3f5f7; }
    h1 { margin: 0 0 8px; font-size: 1.6rem; }
    .intro { margin: 0 0 18px; }
    main { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 18px; align-items: start; }
    section { background: white; padding: 14px; border-radius: 8px; box-shadow: 0 1px 5px #0002; }
    h2 { margin: 0 0 8px; font-size: 1.1rem; }
    .plot { width: 100%; height: auto; display: block; cursor: crosshair; }
    #member-image { cursor: default; }
    #selection { min-height: 1.5em; }
    .member-map-wrapper { position: relative; }
    #location-marker {
      position: absolute; display: none; box-sizing: border-box;
      transform: translate(-50%, -50%); border: 2px solid #ed2024;
      background: rgba(237, 32, 36, 0.12); pointer-events: none;
    }
  </style>
</head>
<body>
  <h1>ECMWF ensemble peak gusts</h1>
  <p class="intro">Forecast run: __RUN_LABEL__ | Click a point on the left to show the perturbed member with the highest peak gust there.</p>
  <main>
    <section>
      <h2>Absolute maximum gust across 50 perturbed members</h2>
      <img id="selector-map" class="plot" src="__BASE_MAP__" alt="Clickable absolute maximum gust map">
    </section>
    <section>
      <h2 id="selection">Click a coloured point on the left map.</h2>
      <div id="member-map-wrapper" class="member-map-wrapper">
        <img id="member-image" class="plot" alt="Selected ensemble member peak gust map" hidden>
        <div id="location-marker" aria-hidden="true"></div>
      </div>
    </section>
  </main>
  <script>
    const latitudes = __LATITUDES__;
    const longitudes = __LONGITUDES__;
    const mapBox = __MAP_BOX__;
    const winnerBytes = Uint8Array.from(atob(__WINNER_MAP__), c => c.charCodeAt(0));
    const maximumGusts = __MAX_GUSTS__;
    const selector = document.getElementById('selector-map');
    const memberImage = document.getElementById('member-image');
    const selection = document.getElementById('selection');
    const locationMarker = document.getElementById('location-marker');
    const north = __NORTH__;
    const south = __SOUTH__;
    const west = __WEST__;
    const east = __EAST__;

    function nearestIndex(values, target) {
      let bestIndex = 0;
      let bestDistance = Infinity;
      for (let i = 0; i < values.length; i++) {
        const distance = Math.abs(values[i] - target);
        if (distance < bestDistance) {
          bestDistance = distance;
          bestIndex = i;
        }
      }
      return bestIndex;
    }

    function showLocationMarker(row, col) {
      const longitudeStep = Math.abs(longitudes[1] - longitudes[0]);
      const latitudeStep = Math.abs(latitudes[0] - latitudes[1]);
      const x = mapBox.left + (longitudes[col] - west) / (east - west) * mapBox.width;
      const y = mapBox.top + (north - latitudes[row]) / (north - south) * mapBox.height;
      locationMarker.style.left = `${x / mapBox.canvas_width * 100}%`;
      locationMarker.style.top = `${y / mapBox.canvas_height * 100}%`;
      locationMarker.style.width = `${mapBox.width * longitudeStep / (east - west) / mapBox.canvas_width * 100}%`;
      locationMarker.style.height = `${mapBox.height * latitudeStep / (north - south) / mapBox.canvas_height * 100}%`;
      locationMarker.style.display = 'block';
    }

    selector.addEventListener('click', event => {
      if (!selector.complete) return;
      const rect = selector.getBoundingClientRect();
      const px = (event.clientX - rect.left) * selector.naturalWidth / rect.width;
      const py = (event.clientY - rect.top) * selector.naturalHeight / rect.height;
      if (px < mapBox.left || px > mapBox.left + mapBox.width ||
          py < mapBox.top || py > mapBox.top + mapBox.height) return;

      const lon = west + (px - mapBox.left) / mapBox.width * (east - west);
      const lat = north - (py - mapBox.top) / mapBox.height * (north - south);
      const row = nearestIndex(latitudes, lat);
      const col = nearestIndex(longitudes, lon);
      const member = winnerBytes[row * longitudes.length + col];
      if (member === 255) {
        selection.textContent = 'Click a coloured point on the left map.';
        memberImage.hidden = true;
        locationMarker.style.display = 'none';
        return;
      }

      const latitudeText = latitudes[row].toFixed(2).replace(/\.?0+$/, '');
      const longitudeText = Math.abs(longitudes[col]).toFixed(2).replace(/\.?0+$/, '');
      const longitudeHemisphere = longitudes[col] < 0 ? 'W' : 'E';
      const gustMph = Math.round(maximumGusts[row][col]);
      selection.textContent = `${latitudeText}N, ${longitudeText}${longitudeHemisphere}: Member ${member}, Gust ${gustMph} mph`;
      memberImage.src = `gust_member_plots/member_${String(member).padStart(2, '0')}.png`;
      memberImage.hidden = false;
      showLocationMarker(row, col);
    });
  </script>
</body>
</html>
'''
    replacements = {
        "__RUN_LABEL__": f"{run_label} {target_date}Z, next {FORECAST_HOURS} hours",
        "__BASE_MAP__": INTERACTIVE_MAP.name,
        "__LATITUDES__": latitudes_json,
        "__LONGITUDES__": longitudes_json,
        "__MAP_BOX__": map_box_json,
        "__WINNER_MAP__": winner_map_json,
        "__MAX_GUSTS__": max_gusts_json,
        "__NORTH__": str(FOOTPRINT_LAT_NORTH),
        "__SOUTH__": str(FOOTPRINT_LAT_SOUTH),
        "__WEST__": str(FOOTPRINT_LON_WEST),
        "__EAST__": str(FOOTPRINT_LON_EAST),
    }
    html = html_template
    for placeholder, value in replacements.items():
        html = html.replace(placeholder, value)
    (script_dir / INTERACTIVE_HTML).write_text(html, encoding="utf-8")
    print(
        f"Interactive selector saved to {script_dir / INTERACTIVE_HTML} "
        f"with {len(member_numbers)} perturbed-member maps at 150 dpi.",
        flush=True,
    )

def _history_record_hash(central_time, latitudes, longitudes, footprint):
    """Hash the decoded central time, full grid coordinates, and all values."""
    digest = hashlib.sha256()
    digest.update(central_time.encode("ascii"))
    for values in (latitudes, longitudes, footprint):
        array = np.ascontiguousarray(values)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(array.tobytes())
    return digest.digest()

def _score_population_weighted_field(field, masks, population):
    """Sum population-weighted gust-excess cubed over each region."""
    population = np.asarray(population, dtype=np.float64)
    if population.shape != field.shape:
        raise ValueError("Population grid and gust field have different shapes.")
    excess = np.maximum(field - HISTORY_THRESHOLD, 0.0) ** 3
    weighted = excess * population
    return {
        area: float(np.nansum(weighted[mask], dtype=np.float64))
        for area, mask in masks.items()
    }

def _history_keep_indices(scores_by_area, dates):
    """Return the top 50 event indexes per area after adjacent-day filtering."""
    keep_by_area = {}
    for area, scores in scores_by_area.items():
        strongest_by_date = {}
        for date, score in zip(dates, scores):
            strongest_by_date[date] = max(strongest_by_date.get(date, -np.inf), score)
        ordered_dates = sorted(strongest_by_date)
        suppressed = set()
        for date_a, date_b in zip(ordered_dates, ordered_dates[1:]):
            delta = (
                datetime.strptime(date_b, "%Y-%m-%d")
                - datetime.strptime(date_a, "%Y-%m-%d")
            ).days
            if delta != 1:
                continue
            value_a, value_b = strongest_by_date[date_a], strongest_by_date[date_b]
            high, low = max(value_a, value_b), min(value_a, value_b)
            if high == 0 or low >= high * 0.8:
                suppressed.add(date_b if value_a >= value_b else date_a)
        ranked = [
            index for index, date in enumerate(dates)
            if date not in suppressed
        ]
        ranked.sort(key=lambda index: scores[index], reverse=True)
        keep_by_area[area] = ranked[:50]
    return keep_by_area

def save_footprint_image(field_m_s, latitudes, longitudes, title, destination):
    """Render one sea-inclusive footprint map using the ensemble map style."""
    footprint_cmap, footprint_norm = make_footprint_scale()
    footprint_mph = np.where(
        field_m_s / 0.44704 >= FOOTPRINT_THRESHOLD_MPH,
        field_m_s / 0.44704,
        np.nan,
    )
    field = xr.DataArray(
        footprint_mph,
        dims=("latitude", "longitude"),
        coords={"latitude": latitudes, "longitude": longitudes},
    )
    return save_map_image(
        field, title, destination, footprint_cmap, footprint_norm,
        FOOTPRINT_BOUNDS_MPH, dpi=150,
        extent=(FOOTPRINT_LON_WEST, FOOTPRINT_LON_EAST,
                FOOTPRINT_LAT_SOUTH, FOOTPRINT_LAT_NORTH),
    )

def _history_region_masks(longitudes, latitudes, land):
    lon_grid, lat_grid = np.meshgrid(longitudes, latitudes)
    masks = {"All": land.copy()}
    countries = {
        "Ireland": "Ireland", "UK": "United Kingdom", "France": "France",
        "Belgium": "Belgium", "Netherlands": "Netherlands", "Sweden": "Sweden",
        "Denmark": "Denmark", "Germany": "Germany",
    }
    country_geometries = {}
    shp_path = shapereader.natural_earth(
        resolution="10m", category="cultural", name="admin_0_countries"
    )
    for record in shapereader.Reader(shp_path).records():
        name = record.attributes.get("ADMIN")
        if name in countries.values():
            country_geometries[name] = record.geometry
    missing = set(countries.values()) - set(country_geometries)
    if missing:
        raise ValueError(f"Natural Earth country polygons missing: {sorted(missing)}")
    for label, country in countries.items():
        masks[label] = land & contains_xy(
            country_geometries[country], lon_grid, lat_grid
        )
    return masks, country_geometries["United Kingdom"]

def create_history_comparison(gust_max, land_mask, lsm_fraction, population_grid):
    """Rebuild the standalone SSI/history HTML and UK rank-comparison map."""
    if not HISTORY_ARCHIVE.is_file():
        raise FileNotFoundError(f"Historical footprint archive not found: {HISTORY_ARCHIVE}")

    forecast = gust_max.transpose("number", "latitude", "longitude").load()
    footprint_latitudes = np.asarray(forecast.latitude.values, dtype=np.float64)
    footprint_longitudes = np.asarray(forecast.longitude.values, dtype=np.float64)
    land = np.asarray(
        land_mask.transpose("latitude", "longitude").values, dtype=bool
    )
    grid_reference = gust_max.isel(number=0, drop=True)
    _, aligned_lsm_fraction = xr.align(
        grid_reference, lsm_fraction, join="exact"
    )
    _, aligned_population = xr.align(
        grid_reference, population_grid, join="exact"
    )
    lsm_values = np.asarray(
        aligned_lsm_fraction.transpose("latitude", "longitude").values,
        dtype=np.float32,
    )
    population_values = np.asarray(
        aligned_population.transpose("latitude", "longitude").values,
        dtype=np.float64,
    )
    if not np.isfinite(population_values).all() or np.any(population_values < 0):
        raise ValueError("Population grid contains invalid or negative values.")
    historical_adjustment = 1.0 - HISTORICAL_GUST_LSM_ALPHA * lsm_values
    if land.shape != (len(footprint_latitudes), len(footprint_longitudes)):
        raise ValueError("Land mask and forecast grid have different shapes.")
    score_lat_index = np.flatnonzero(
        (footprint_latitudes >= CROP_LAT_SOUTH)
        & (footprint_latitudes <= CROP_LAT_NORTH)
    )
    score_lon_index = np.flatnonzero(
        (footprint_longitudes >= CROP_LON_WEST)
        & (footprint_longitudes <= CROP_LON_EAST)
    )
    score_latitudes = footprint_latitudes[score_lat_index]
    score_longitudes = footprint_longitudes[score_lon_index]
    score_land = land[np.ix_(score_lat_index, score_lon_index)]
    population_score = population_values[
        np.ix_(score_lat_index, score_lon_index)
    ]
    masks, uk_geometry = _history_region_masks(
        score_longitudes, score_latitudes, score_land
    )
    forecast_values = np.asarray(forecast.values, dtype=np.float32)
    forecast_score_values = forecast_values[:, score_lat_index][:, :, score_lon_index]
    expected_score_lats = np.arange(CROP_LAT_NORTH, CROP_LAT_SOUTH - 0.001, -0.25)
    expected_score_lons = np.arange(CROP_LON_WEST, CROP_LON_EAST + 0.001, 0.25)
    if not np.array_equal(score_latitudes, expected_score_lats) or not np.array_equal(
        score_longitudes, expected_score_lons
    ):
        raise ValueError("Forecast grid does not include the SSI comparison domain.")
    history_lat_index = None
    history_lon_index = None

    historical_scores = {area: [] for area in HISTORY_AREAS}
    historical_dates, historical_ids, historical_image_names = [], [], []
    top_uk = []
    seen = set()
    input_count = 0
    with zipfile.ZipFile(HISTORY_ARCHIVE) as archive:
        names = sorted(name for name in archive.namelist() if name.lower().endswith(".nc"))
        for name in names:
            input_count += 1
            raw = archive.read(name)
            with NetCDFDataset("history-footprint.nc", memory=raw) as ds:
                hist_lat = np.asarray(ds.variables["latitude"][:], dtype=np.float64)
                hist_lon = np.asarray(ds.variables["longitude"][:], dtype=np.float64)
                footprint = np.ma.asarray(ds.variables["footprint"][0]).filled(np.nan)
                time_var = ds.variables["footprint_central_time"]
                date_value = num2date(
                    time_var[0], time_var.units,
                    calendar=getattr(time_var, "calendar", "standard"),
                    only_use_cftime_datetimes=False,
                )
                central_time = date_value.isoformat(timespec="seconds")
                track_id = int(np.asarray(ds.variables["track_id"][:]).reshape(-1)[0])
                key = _history_record_hash(central_time, hist_lat, hist_lon, footprint)
                if key in seen:
                    continue
                seen.add(key)

                # Match the history coordinates to the expanded gust-map grid.
                normalized_lon = ((hist_lon + 180) % 360) - 180
                hist_lat_order = np.argsort(hist_lat)[::-1]
                hist_lon_order = np.argsort(normalized_lon)
                ordered_lat = hist_lat[hist_lat_order]
                ordered_lon = normalized_lon[hist_lon_order]
                if history_lat_index is None:
                    history_lat_index = np.flatnonzero(
                        (ordered_lat >= FOOTPRINT_LAT_SOUTH)
                        & (ordered_lat <= FOOTPRINT_LAT_NORTH)
                    )
                    history_lon_index = np.flatnonzero(
                        (ordered_lon >= FOOTPRINT_LON_WEST)
                        & (ordered_lon <= FOOTPRINT_LON_EAST)
                    )
                if not np.array_equal(ordered_lat[history_lat_index], footprint_latitudes) or not np.array_equal(
                    ordered_lon[history_lon_index], footprint_longitudes
                ):
                    raise ValueError(f"Historical grid does not align with forecast grid: {name}")
                field_wide = np.asarray(
                    footprint[np.ix_(hist_lat_order[history_lat_index], hist_lon_order[history_lon_index])],
                    dtype=np.float32,
                )
                field_wide *= historical_adjustment
                field_score = field_wide[np.ix_(score_lat_index, score_lon_index)]
                scores = _score_population_weighted_field(
                    field_score, masks, population_score
                )
                for area in HISTORY_AREAS:
                    historical_scores[area].append(scores[area])
                date_text = date_value.strftime("%Y-%m-%d")
                historical_dates.append(date_text)
                historical_ids.append(track_id)
                image_name = (
                    f"history_{date_text.replace('-', '')}_track{track_id}_"
                    f"{key.hex()[:8]}.png"
                )
                historical_image_names.append(image_name)
                top_uk.append((scores["UK"], date_text, track_id, field_score.copy()))
                if len(top_uk) > 50:
                    top_uk.sort(key=lambda row: row[0], reverse=True)
                    top_uk.pop()

    if len(seen) == 0:
        raise ValueError("No historical footprint records were read.")
    removed = input_count - len(seen)
    print(
        f"Read {input_count} historical footprints; retained {len(seen)} unique, "
        f"removed {removed} exact duplicates.", flush=True
    )

    forecast_scores = {area: [] for area in HISTORY_AREAS}
    member_numbers = np.asarray(forecast.number.values, dtype=int)
    for member_index in range(len(member_numbers)):
        scores = _score_population_weighted_field(
            forecast_score_values[member_index], masks, population_score
        )
        for area in HISTORY_AREAS:
            forecast_scores[area].append(scores[area])

    historical_eur_max = max(historical_scores["All"])
    if not np.isfinite(historical_eur_max) or historical_eur_max <= 0:
        raise ValueError("Cannot normalize population-weighted scores: no positive EUR history index.")
    population_score_factor = POPULATION_INDEX_TARGET / historical_eur_max
    for area in HISTORY_AREAS:
        historical_scores[area] = [
            score * population_score_factor for score in historical_scores[area]
        ]
        forecast_scores[area] = [
            score * population_score_factor for score in forecast_scores[area]
        ]
    top_uk = [
        (score * population_score_factor, date, track_id, field)
        for score, date, track_id, field in top_uk
    ]
    top_history_by_area = _history_keep_indices(historical_scores, historical_dates)
    history_map_indexes = set().union(*top_history_by_area.values())
    script_dir = Path(__file__).resolve().parent
    history_image_dir = script_dir / HISTORY_FOOTPRINT_DIR
    history_image_dir.mkdir(parents=True, exist_ok=True)
    style_marker = history_image_dir / ".map-style"
    image_style_matches = (
        style_marker.is_file()
        and style_marker.read_text(encoding="utf-8").strip() == HISTORY_IMAGE_STYLE
    )
    missing_image_indexes = {
        index for index in history_map_indexes
        if (
            not image_style_matches
            or not (history_image_dir / historical_image_names[index]).is_file()
        )
    }
    if missing_image_indexes:
        print(
            f"Precompiling {len(missing_image_indexes)} historical footprint maps "
            "for the top 50 of each area.", flush=True
        )
        second_seen = set()
        unique_index = 0
        with zipfile.ZipFile(HISTORY_ARCHIVE) as archive:
            names = sorted(
                name for name in archive.namelist()
                if name.lower().endswith(".nc")
            )
            for name in names:
                raw = archive.read(name)
                with NetCDFDataset("history-footprint.nc", memory=raw) as ds:
                    hist_lat = np.asarray(ds.variables["latitude"][:], dtype=np.float64)
                    hist_lon = np.asarray(ds.variables["longitude"][:], dtype=np.float64)
                    footprint = np.ma.asarray(
                        ds.variables["footprint"][0]
                    ).filled(np.nan)
                    time_var = ds.variables["footprint_central_time"]
                    date_value = num2date(
                        time_var[0], time_var.units,
                        calendar=getattr(time_var, "calendar", "standard"),
                        only_use_cftime_datetimes=False,
                    )
                    central_time = date_value.isoformat(timespec="seconds")
                    track_id = int(
                        np.asarray(ds.variables["track_id"][:]).reshape(-1)[0]
                    )
                    key = _history_record_hash(
                        central_time, hist_lat, hist_lon, footprint
                    )
                    if key in second_seen:
                        continue
                    second_seen.add(key)
                    if unique_index in missing_image_indexes:
                        normalized_lon = ((hist_lon + 180) % 360) - 180
                        hist_lat_order = np.argsort(hist_lat)[::-1]
                        hist_lon_order = np.argsort(normalized_lon)
                        map_field = np.asarray(
                            footprint[np.ix_(
                                hist_lat_order[history_lat_index],
                                hist_lon_order[history_lon_index],
                            )],
                            dtype=np.float32,
                        )
                        map_field *= historical_adjustment
                        date_text = date_value.strftime("%Y-%m-%d")
                        image_name = historical_image_names[unique_index]
                        save_footprint_image(
                            map_field, footprint_latitudes, footprint_longitudes,
                            f"Historical gust footprint · {date_text} · track {track_id}",
                            history_image_dir / image_name,
                        )
                    unique_index += 1
        print("Historical hover maps are ready.", flush=True)
    required_image_names = {
        historical_image_names[index] for index in history_map_indexes
    }
    for stale_image in history_image_dir.glob("history_*.png"):
        if stale_image.name not in required_image_names:
            stale_image.unlink()
    style_marker.write_text(HISTORY_IMAGE_STYLE + "\n", encoding="utf-8")

    method = (
        "Population-weighted SSI: sum(population per 0.25° cell × "
        "max(gust − 25 m/s, 0)^3) over land cells. Historical gusts are first "
        f"adjusted by fg10 × (1 − {HISTORICAL_GUST_LSM_ALPHA} × lsm); forecast "
        f"gusts are unchanged. Fixed {POPULATION_YEAR} GHS-WUP-POP R2025A "
        "population counts are used. One shared factor scales the strongest "
        f"historical EUR event to {POPULATION_INDEX_TARGET:g}. Forecast members use the "
        "maximum over 168 hours; historical Hodges footprints are 72-hour "
        "event maxima. Exact duplicate grids with the same central time were "
        f"collapsed ({removed} copies removed). Same-date track IDs remain "
        "separate; full-domain footprints and 72-hour windows may overlap."
    )
    data = {
        "history": historical_scores,
        "forecast": forecast_scores,
        "dates": historical_dates,
        "members": member_numbers.tolist(),
        "memberPeaks": member_peak_details,
        "run": f"{run_label} {target_date[:4]}-{target_date[4:6]}-{target_date[6:8]}",
        "threshold": HISTORY_THRESHOLD,
        "events": len(seen),
        "countries": HISTORY_AREAS,
        "method": method,
        "trackIds": historical_ids,
        "historyImages": historical_image_names,
        "historyImageStyle": HISTORY_IMAGE_STYLE,
        "populationYear": POPULATION_YEAR,
        "populationIndexTarget": POPULATION_INDEX_TARGET,
    }
    template = (script_dir / HISTORY_TEMPLATE).read_text(encoding="utf-8")
    marker = "const D="
    start = template.index(marker) + len(marker)
    _, end_offset = json.JSONDecoder().raw_decode(template[start:])
    end = start + end_offset
    html = template[:start] + json.dumps(data, separators=(",", ":")) + template[end:]
    (script_dir / HISTORY_HTML).write_text(html, encoding="utf-8")

    # Keep the map consistent with the historical UK rank-50 / forecast UK rank-1 view.
    top_uk.sort(key=lambda row: row[0], reverse=True)
    hist_score, hist_date, hist_id, hist_field = top_uk[min(49, len(top_uk) - 1)]
    uk_forecast_scores = forecast_scores["UK"]
    best_index = int(np.argmax(uk_forecast_scores))
    best_member = int(member_numbers[best_index])
    best_score = float(uk_forecast_scores[best_index])
    land_values = np.where(score_land, forecast_score_values[best_index], np.nan)
    history_values = np.where(score_land, hist_field, np.nan)
    colour_max = max(45.0, float(np.nanmax([land_values, history_values])))
    uk_boundary = uk_geometry.boundary
    boundary_lines = [uk_boundary] if isinstance(uk_boundary, LineString) else list(uk_boundary.geoms)
    with plt.rc_context({"font.family": font_name, "font.size": 11}):
        fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.045, right=0.985, top=0.82, bottom=0.19, wspace=0.14)
        xx, yy = np.meshgrid(score_longitudes, score_latitudes)
        for ax, values, title, subtitle in [
            (axes[0], history_values, f"Historical event · {hist_date}",
             f"UK historical index rank 50 / {len(seen):,} · track {hist_id} · index {hist_score:,.1f}"),
            (axes[1], land_values, f"ECMWF ensemble · member {best_member}",
             f"Highest forecast index for UK · index {best_score:,.1f} · {run_label} {target_date} · 168 h"),
        ]:
            mesh = ax.pcolormesh(xx, yy, values, shading="auto", cmap="viridis", vmin=0, vmax=colour_max)
            ax.contour(xx, yy, values, levels=[HISTORY_THRESHOLD], colors="white", linewidths=1.1)
            for line in boundary_lines:
                coords = np.asarray(line.coords)
                ax.plot(coords[:, 0], coords[:, 1], color="#f05b2a", linewidth=1.15, zorder=5)
            ax.set_xlim(-12.5, 4.2)
            ax.set_ylim(49.0, 61.5)
            ax.set_aspect("equal")
            ax.grid(True, color="#82909a", alpha=0.35, linewidth=0.5)
            ax.set_title(title, loc="left", fontsize=17, fontproperties=title_font, pad=28)
            ax.text(0, 1.015, subtitle, transform=ax.transAxes, color="#50606d", fontsize=10.5)
        axes[0].set_ylabel("Latitude")
        axes[0].set_xlabel("Longitude")
        axes[1].set_xlabel("Longitude")
        fig.suptitle(
            "UK land gust footprints: historical rank 50 vs forecast rank 1",
            x=0.045, y=0.97, ha="left", fontsize=20, fontproperties=title_font,
        )
        cbar = fig.colorbar(mesh, ax=axes, orientation="horizontal", fraction=0.055, pad=0.075, ticks=np.arange(0, colour_max + 0.1, 5))
        cbar.set_label("Maximum 10 m wind gust over land (m/s)")
        fig.text(
            0.5, 0.025,
            "Land points only, same 0.25° grid and shared gust colour scale. Historical footprint: max over its 72 h event window; forecast: max over 168 h. White contour = 25 m/s threshold; UK outline in orange. Index = population × max(gust − 25 m/s, 0)^3, summed over cells and scaled to a historical EUR maximum of 1000.",
            ha="center", color="#50606d", fontsize=9.5,
        )
        fig.savefig(script_dir / HISTORY_MAP, dpi=180, facecolor="white")
        plt.close(fig)
    print(f"Updated {HISTORY_HTML} and {HISTORY_MAP} from the local history archive.", flush=True)

# --- 1. DATA RETRIEVAL WITH FALLBACK ---
# Use the previously working Azure source and batch each compatible forecast
# stretch into one retrieve call.

def fetch_ensemble_run(date, time, label):
    """Download and retain the forecast stretches for pf and cf separately."""
    global PERTURBED_FILES, CONTROL_FILES
    print(f"Preparing {label} run (time={time}, date={date})...", flush=True)

    data_root = Path("archive") / "forecast_data"
    data_dir = data_root / f"{date}_{time:02d}"
    data_root.mkdir(parents=True, exist_ok=True)
    # Keep only the current run's source data so hourly cycles do not grow the
    # local archive indefinitely. Reprocessing this same run preserves its files.
    for previous_data in data_root.iterdir():
        if previous_data == data_dir:
            continue
        if previous_data.is_dir():
            shutil.rmtree(previous_data)
        else:
            previous_data.unlink()
    data_dir.mkdir(parents=True, exist_ok=True)
    forecast_stretches = [
        ("t003_t090", "10fg", list(range(3, 91, 3))),
        ("t093_t144", "10fg3", list(range(93, 145, 3))),
    ]
    if run_family == "00_12":
        forecast_stretches.append(
            ("t150_t168", "10fg", list(range(150, 169, 6)))
        )

    def download_stretch(member_type, stretch):
        name, param, steps = stretch
        data_label = "control" if member_type == "cf" else "pf"
        final_file = data_dir / f"{data_label}_{name}_{param}.grib2"
        partial_file = Path(str(final_file) + ".part")
        if final_file.exists() and final_file.stat().st_size > 0:
            print(f"  Reusing saved {member_type} file {final_file.name}", flush=True)
            return final_file
        print(
            f"  Downloading {member_type} {param} t+{steps[0]:03d}h to "
            f"t+{steps[-1]:03d}h...",
            flush=True,
        )
        client.retrieve(
            date=date,
            time=time,
            stream="oper" if member_type == "cf" else "enfo",
            type="fc" if member_type == "cf" else "pf",
            param=param,
            step=steps,
            target=str(partial_file),
        )
        partial_file.replace(final_file)
        print(f"  Saved {final_file}", flush=True)
        return final_file

    # The prior all-stretches file contains the perturbed members only. Reuse
    # it when present; otherwise retrieve each perturbed stretch separately.
    combined_pf = data_dir / "forecast_all_stretches.grib2"
    if combined_pf.exists() and combined_pf.stat().st_size > 0:
        PERTURBED_FILES = [combined_pf]
        print(f"Reusing preserved perturbed-member data {combined_pf}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=len(forecast_stretches)) as executor:
            PERTURBED_FILES = list(executor.map(
                lambda stretch: download_stretch("pf", stretch), forecast_stretches
            ))

    # Since IFS Cycle 50r1, the ENS control is the high-resolution forecast
    # published as stream=oper/type=fc. The 06/18 HRES cycles end at T+90.
    control_stretches = (
        forecast_stretches if run_family == "00_12" else forecast_stretches[:1]
    )
    with ThreadPoolExecutor(max_workers=len(control_stretches)) as executor:
        CONTROL_FILES = list(executor.map(
            lambda stretch: download_stretch("cf", stretch), control_stretches
        ))

    print(f"Downloading land-sea mask for {label} run...", flush=True)
    client.retrieve(
        date=date,
        time=time,
        stream="enfo",
        type="pf",
        param="lsm",
        step=[0],
        target=str(LSM_FILE)
    )
    print("Land-sea mask downloaded successfully.", flush=True)

# The availability check only selects runs with their final chart step present.
try:
    fetch_ensemble_run(target_date, target_time, run_label)
except Exception:
    cleanup_temporary_files()
    raise

# --- 2. LAND-SEA MASK PROCESSING ---
with xr.open_dataset(
    LSM_FILE, engine="cfgrib", backend_kwargs={"indexpath": ""}
) as dataset:
    lsm = crop_region(
        dataset, FOOTPRINT_LAT_NORTH, FOOTPRINT_LAT_SOUTH,
        FOOTPRINT_LON_WEST, FOOTPRINT_LON_EAST,
    ).load()

lsm_fraction = lsm["lsm"].isel({
    dim: 0 for dim in lsm["lsm"].dims if dim not in ("latitude", "longitude")
}, drop=True).astype("float32")
land_mask = (lsm_fraction >= 0.5).astype("int8")
land_mask.attrs = {"long_name": "Binary land mask", "units": "1"}
print("Land-sea mask ready.", flush=True)

# --- 3. DIRECT DATA PROCESSING ---
print("Processing GRIB dataset with xarray...", flush=True)
period_maxes = []
member_peak_details = {}
for forecast_file in PERTURBED_FILES:
  for dataset in cfgrib.open_datasets(
      forecast_file, backend_kwargs={"indexpath": ""}
    ):
      gust_variables = [
          name for name in dataset.data_vars
          if "fg10" in name.lower() or "10fg" in name.lower()
      ]
      if gust_variables:
          cropped = crop_region(
              dataset, FOOTPRINT_LAT_NORTH, FOOTPRINT_LAT_SOUTH,
              FOOTPRINT_LON_WEST, FOOTPRINT_LON_EAST,
          )
          for variable in gust_variables:
              gust_period = cropped[variable]
              # Retain each member's regional peak and the interval end time.
              loaded = gust_period.load()
              for member in loaded.number.values:
                  field = loaded.sel(number=member)
                  spatial = field.max(dim=("latitude", "longitude"))
                  flat = np.asarray(spatial.values).reshape(-1)
                  peak_index = int(np.nanargmax(flat))
                  peak_mph = float(flat[peak_index] / 0.44704)
                  valid_times = np.asarray(field.valid_time.values).reshape(-1)
                  stamp = np.datetime_as_string(valid_times[peak_index], unit="s")
                  stamp_text = datetime.fromisoformat(stamp).strftime("%a %d %b %HZ")
                  previous = member_peak_details.get(str(int(member)))
                  if previous is None or peak_mph > previous["mph"]:
                      member_peak_details[str(int(member))] = {"mph": peak_mph, "time": stamp_text}
              if "step" in gust_period.dims:
                  gust_period = loaded.max(dim="step", keep_attrs=True)
              period_maxes.append(gust_period.load().rename("fg10"))
      dataset.close()
if not period_maxes:
    raise ValueError("No 10 m gust fields found in the downloaded GRIB data.")

# Each parameter/step group has a different interval encoding, so combine its
# maximum first, then take the maximum across all available periods.
gust_max = xr.concat(period_maxes, dim="forecast_period").max(
    dim="forecast_period", keep_attrs=True
).rename("fg10")

# Keep the control member's derived field locally for future use. It is
# downloaded and reduced separately, so it cannot enter the 50-member charts.
control_period_maxes = []
for control_file in CONTROL_FILES:
    for dataset in cfgrib.open_datasets(
        control_file, backend_kwargs={"indexpath": ""}
    ):
        gust_variables = [
            name for name in dataset.data_vars
            if "fg10" in name.lower() or "10fg" in name.lower()
        ]
        if gust_variables:
            cropped = crop_region(
                dataset, FOOTPRINT_LAT_NORTH, FOOTPRINT_LAT_SOUTH,
                FOOTPRINT_LON_WEST, FOOTPRINT_LON_EAST,
            )
            for variable in gust_variables:
                control_period = cropped[variable]
                if "step" in control_period.dims:
                    control_period = control_period.max(dim="step", keep_attrs=True)
                control_period_maxes.append(control_period.load().rename("fg10"))
        dataset.close()

if not control_period_maxes:
    raise ValueError("No control-member gust fields found in the downloaded GRIB data.")
control_gust_max = xr.concat(
    control_period_maxes, dim="forecast_period"
).max(dim="forecast_period", keep_attrs=True).rename("fg10")
if "number" in control_gust_max.dims:
    if control_gust_max.sizes["number"] != 1:
        raise ValueError("Expected exactly one control member in control GRIB data.")
    control_gust_max = control_gust_max.isel(number=0, drop=True)
save_control_field(control_gust_max)

# Current probabilities, maxima, and interactive maps always use members 1–50.
member_numbers = np.asarray(gust_max.number.values, dtype=int)
if len(member_numbers) != 50 or 0 in member_numbers:
    raise ValueError(
        f"Expected 50 perturbed members, found {member_numbers.tolist()}"
    )

summary_gust_max = gust_max.sel(
    latitude=slice(CROP_LAT_NORTH, CROP_LAT_SOUTH),
    longitude=slice(CROP_LON_WEST, CROP_LON_EAST),
)
summary_land_mask = land_mask.sel(
    latitude=slice(CROP_LAT_NORTH, CROP_LAT_SOUTH),
    longitude=slice(CROP_LON_WEST, CROP_LON_EAST),
)
gust_field, summary_land_mask = xr.align(
    summary_gust_max, summary_land_mask, join="exact"
)
summary_landgust = (gust_field * summary_land_mask).rename("landgust")
summary_landgust.attrs = gust_max.attrs.copy()
summary_landgust.attrs["long_name"] = "Maximum gust over land"

member_score = (
    (summary_landgust - GUST_THRESHOLD).where(summary_landgust > GUST_THRESHOLD, 0) ** 3
).sum(dim=["latitude", "longitude"]).rename("member_score")
print(
    f"Calculations complete for {summary_gust_max.sizes['number']} members on the "
    f"{summary_gust_max.sizes['latitude']}×{summary_gust_max.sizes['longitude']} "
    "summary grid.", flush=True
)

# --- 4. PLOTTING & VISUALIZATION ---
THRESHOLDS_MPH = [50, 70]
PROB_COLOUR_MAP = "jet"
PROB_COLOUR_STEP = 10
MAX_GUST_COLOUR_MAP = "jet"
MAX_GUST_MIN = 50
MAX_GUST_MAX = 130
MAX_GUST_STEP = 10
MEDIAN_GUST_COLOUR_MAP = "jet"
MEDIAN_GUST_MIN = 40
MEDIAN_GUST_MAX = 100
MEDIAN_GUST_STEP = 5

gust_mph = gust_max / 0.44704
summary_gust_mph = summary_gust_max / 0.44704
thresholds = xr.DataArray(
    THRESHOLDS_MPH,
    dims="threshold_mph",
    coords={"threshold_mph": THRESHOLDS_MPH}
)

valid_members = summary_gust_mph.count(dim="number")
gust_probability = (
    100 * (summary_gust_mph > thresholds).sum(dim="number")
    / valid_members.where(valid_members > 0)
).rename("gust_probability")

absolute_max_gust = summary_gust_mph.max(dim="number", skipna=True)
median_max_gust = summary_gust_mph.median(dim="number", skipna=True)
interactive_absolute_max_gust = gust_mph.max(dim="number", skipna=True)

prob_bounds, prob_cmap, prob_norm = make_scale(0, 100, PROB_COLOUR_STEP, PROB_COLOUR_MAP)
max_bounds, max_cmap, max_norm = make_scale(MAX_GUST_MIN, MAX_GUST_MAX, MAX_GUST_STEP, MAX_GUST_COLOUR_MAP)
median_bounds, median_cmap, median_norm = make_scale(MEDIAN_GUST_MIN, MEDIAN_GUST_MAX, MEDIAN_GUST_STEP, MEDIAN_GUST_COLOUR_MAP)

if run_family == "00_12":
    if not POPULATION_FILE.is_file():
        raise FileNotFoundError(f"Fixed population grid not found: {POPULATION_FILE}")
    with xr.open_dataset(POPULATION_FILE) as population_dataset:
        population_grid = population_dataset["population"].load()
    if int(population_grid.attrs.get("epoch_year", 0)) != POPULATION_YEAR:
        raise ValueError("Population file year does not match configured population year.")
    print(f"Loaded fixed {POPULATION_YEAR} population grid.", flush=True)
    create_interactive_member_chart(
        interactive_absolute_max_gust, gust_mph
    )
    create_history_comparison(gust_max, land_mask, lsm_fraction, population_grid)

forecast_time = gust_max["time"].dt.strftime("%d/%m/%y %HZ").item()

panels = [
    (gust_probability.sel(threshold_mph=THRESHOLDS_MPH[0]).where(gust_probability.sel(threshold_mph=THRESHOLDS_MPH[0]) > 0),
     f"Maximum gust > {THRESHOLDS_MPH[0]} mph", prob_cmap, prob_norm),
    (gust_probability.sel(threshold_mph=THRESHOLDS_MPH[1]).where(gust_probability.sel(threshold_mph=THRESHOLDS_MPH[1]) > 0),
     f"Maximum gust > {THRESHOLDS_MPH[1]} mph", prob_cmap, prob_norm),
    (absolute_max_gust.where(absolute_max_gust >= MAX_GUST_MIN),
     "Absolute maximum gust across members", max_cmap, max_norm),
    (median_max_gust.where(median_max_gust >= MEDIAN_GUST_MIN),
     "Median maximum gust across members", median_cmap, median_norm)
]

with plt.rc_context({"font.family": font_name, "font.size": 11}):
    fig_probability, axes_probability = plt.subplots(2, 2, figsize=(15, 12))
    fig_probability.subplots_adjust(left=0.03, right=0.87, bottom=0.11, top=0.92, wspace=0.08, hspace=0.08)

    for ax, (field, title, cmap, norm) in zip(axes_probability.flat, panels):
        field = field.transpose("latitude", "longitude")
        ax.pcolormesh(
            field.longitude.values,
            field.latitude.values,
            np.ma.masked_invalid(field.values),
            shading="auto",
            cmap=cmap,
            norm=norm,
            rasterized=True
        )
        if coastlines:
            ax.add_collection(LineCollection(coastlines, colors="black", linewidths=0.65, zorder=3))
        if borders:
            ax.add_collection(LineCollection(borders, colors="black", linewidths=0.6, zorder=4))
            
        ax.set_xlim(PLOT_LON_WEST, PLOT_LON_EAST)
        ax.set_ylim(PLOT_LAT_SOUTH, PLOT_LAT_NORTH)
        ax.set_aspect("equal")
        ax.set_anchor("N")
        ax.set_title(title, fontsize=13, pad=8, fontproperties=title_font)
        ax.set_xticks([])
        ax.set_yticks([])

    fig_probability.suptitle(
        f"Next {FORECAST_HOURS} Hours: ECMWF Ensemble Gusts | Forecast Time: {forecast_time}",
        fontsize=16, y=0.985, fontproperties=title_font
    )
    fig_probability.text(
        0.5, 0.945,
        "1-hour gust maxima sampled at 3-hourly outputs through T+90 (gaps)",
        ha="center", fontsize=10
    )

    position = axes_probability[0, 1].get_position()
    cax = fig_probability.add_axes([0.90, position.y0, 0.018, position.height])
    cbar = fig_probability.colorbar(
        plt.cm.ScalarMappable(norm=prob_norm, cmap=prob_cmap),
        cax=cax, boundaries=prob_bounds, ticks=prob_bounds,
        spacing="proportional", drawedges=True, format="%g"
    )
    cbar.set_label("Chance (%)", fontsize=12, labelpad=12)

    for column, cmap, norm, bounds, label in [
        (0, max_cmap, max_norm, max_bounds, "Absolute maximum gust (mph)"),
        (1, median_cmap, median_norm, median_bounds, "Median maximum gust (mph)")
    ]:
        position = axes_probability[1, column].get_position()
        cax = fig_probability.add_axes([position.x0, position.y0 - 0.045, position.width, 0.018])
        cbar = fig_probability.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cmap),
            cax=cax, orientation="horizontal", boundaries=bounds, ticks=bounds,
            spacing="proportional", drawedges=True, format="%g"
        )
        cbar.set_label(label, fontsize=11, labelpad=7)
        cbar.ax.tick_params(labelsize=10)

    fig_probability.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig_probability)
    print(f"Summary figure saved to {OUTPUT_FILE}", flush=True)
    archive_output()

# --- 5. CLEANUP TEMPORARY FILES ---
print("Cleaning up temporary GRIB files...", flush=True)
cleanup_temporary_files()
print("Pushing generated chart to GitHub...", flush=True)
publish_output()
run_state[run_family] = run_id
if run_family == "00_12":
    run_state["interactive_00_12"] = run_id
RUN_STATE_FILE.write_text(json.dumps(run_state, indent=2) + "\n")
print("Processing complete.", flush=True)
