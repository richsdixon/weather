import os
import json
import base64
import time
# Silence tqdm progress bars and URL streaming globally
os.environ["TQDM_DISABLE"] = "1"

import shutil
import subprocess
import logging
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import xarray as xr
import cfgrib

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

# --- CONFIGURATION & PATHS ---
CROP_LAT_NORTH = 62.5
CROP_LAT_SOUTH = 37.5
CROP_LON_WEST = -12.5
CROP_LON_EAST = 20.0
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
def crop_region(dataset):
    dataset = dataset.assign_coords(
        longitude=((dataset.longitude + 180) % 360) - 180
    ).sortby("longitude").sortby("latitude", ascending=False)
    
    cropped = dataset.sel(
        latitude=slice(CROP_LAT_NORTH, CROP_LAT_SOUTH),
        longitude=slice(CROP_LON_WEST, CROP_LON_EAST)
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
            (script_dir / INTERACTIVE_HTML).relative_to(repo_root),
            (script_dir / INTERACTIVE_MAP).relative_to(repo_root),
            (script_dir / MEMBER_PLOT_DIR).relative_to(repo_root),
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

def save_map_image(field, title, destination, cmap, norm, bounds, dpi=150):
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
        ax.set_xlim(PLOT_LON_WEST, PLOT_LON_EAST)
        ax.set_ylim(PLOT_LAT_SOUTH, PLOT_LAT_NORTH)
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
        cbar.set_label("Maximum gust (mph)", fontsize=11, labelpad=7)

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

def create_interactive_member_chart(absolute_max_gust, gust_mph, max_cmap, max_norm, max_bounds):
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

    for member_number in member_numbers:
        member_field = gust_mph.sel(number=int(member_number)).where(
            gust_mph.sel(number=int(member_number)) >= MAX_GUST_MIN
        )
        member_label = f"Perturbed member {member_number}"
        save_map_image(
            member_field,
            f"{member_label} | Peak gust over {FORECAST_HOURS} hours",
            member_plot_dir / f"member_{member_number:02d}.png",
            max_cmap,
            max_norm,
            max_bounds,
            dpi=150,
        )

    absolute_max_gust = absolute_max_gust.transpose("latitude", "longitude")
    base_map = absolute_max_gust.where(absolute_max_gust >= MAX_GUST_MIN)
    map_box = save_map_image(
        base_map,
        "Absolute maximum gust across 50 perturbed members",
        script_dir / INTERACTIVE_MAP,
        max_cmap,
        max_norm,
        max_bounds,
        dpi=150,
    )

    values = gust_mph.transpose("number", "latitude", "longitude").values
    valid = np.isfinite(values)
    winner_index = np.argmax(np.where(valid, values, -np.inf), axis=0)
    has_data = valid.any(axis=0)
    winner_numbers = member_numbers[winner_index].astype(np.uint8)
    winner_numbers[~has_data] = 255
    winner_numbers[
        absolute_max_gust.values < MAX_GUST_MIN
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
        "__NORTH__": str(CROP_LAT_NORTH),
        "__SOUTH__": str(CROP_LAT_SOUTH),
        "__WEST__": str(CROP_LON_WEST),
        "__EAST__": str(CROP_LON_EAST),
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
    lsm = crop_region(dataset).load()

lsm["lsm"] = (lsm["lsm"] >= 0.5).astype("int8")
lsm["lsm"].attrs = {"long_name": "Binary land mask", "units": "1"}
land_mask = lsm["lsm"].isel({
    dim: 0 for dim in lsm["lsm"].dims if dim not in ("latitude", "longitude")
}, drop=True)
print("Land-sea mask ready.", flush=True)

# --- 3. DIRECT DATA PROCESSING ---
print("Processing GRIB dataset with xarray...", flush=True)
period_maxes = []
for forecast_file in PERTURBED_FILES:
  for dataset in cfgrib.open_datasets(
      forecast_file, backend_kwargs={"indexpath": ""}
    ):
      gust_variables = [
          name for name in dataset.data_vars
          if "fg10" in name.lower() or "10fg" in name.lower()
      ]
      if gust_variables:
          cropped = crop_region(dataset)
          for variable in gust_variables:
              gust_period = cropped[variable]
              if "step" in gust_period.dims:
                  gust_period = gust_period.max(dim="step", keep_attrs=True)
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
            cropped = crop_region(dataset)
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

gust_field, land_mask = xr.align(gust_max, land_mask, join="exact")
landgust = (gust_field * land_mask).rename("landgust")
landgust.attrs = gust_max.attrs.copy()
landgust.attrs["long_name"] = "Maximum gust over land"

member_score = (
    (landgust - GUST_THRESHOLD).where(landgust > GUST_THRESHOLD, 0) ** 3
).sum(dim=["latitude", "longitude"]).rename("member_score")

print(f"Calculations complete for {landgust.sizes['number']} members.", flush=True)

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
thresholds = xr.DataArray(
    THRESHOLDS_MPH,
    dims="threshold_mph",
    coords={"threshold_mph": THRESHOLDS_MPH}
)

valid_members = gust_mph.count(dim="number")
gust_probability = (
    100 * (gust_mph > thresholds).sum(dim="number")
    / valid_members.where(valid_members > 0)
).rename("gust_probability")

absolute_max_gust = gust_mph.max(dim="number", skipna=True)
median_max_gust = gust_mph.median(dim="number", skipna=True)

prob_bounds, prob_cmap, prob_norm = make_scale(0, 100, PROB_COLOUR_STEP, PROB_COLOUR_MAP)
max_bounds, max_cmap, max_norm = make_scale(MAX_GUST_MIN, MAX_GUST_MAX, MAX_GUST_STEP, MAX_GUST_COLOUR_MAP)
median_bounds, median_cmap, median_norm = make_scale(MEDIAN_GUST_MIN, MEDIAN_GUST_MAX, MEDIAN_GUST_STEP, MEDIAN_GUST_COLOUR_MAP)

if run_family == "00_12":
    create_interactive_member_chart(
        absolute_max_gust, gust_mph, max_cmap, max_norm, max_bounds
    )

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
