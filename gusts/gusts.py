import os
import json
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
OUTPUT_FILE = Path("gust_summary_2x2.png")
RUN_STATE_FILE = Path(".last_ecmwf_gust_runs.json")

# Probe only the final forecast step for each cycle. Client.latest uses HEAD
# requests, so unchanged or incomplete cycles do not trigger forecast downloads.
client = Client(source="azure")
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
    if run_id > run_state.get(family, ""):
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
    for pattern in ("step_*.tmp", "stretch_*.tmp"):
        for p in Path(".").glob(pattern):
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

    subprocess.run(
        ["git", "add", "--", str(relative_output)],
        cwd=repo_root,
        check=True
    )
    diff = subprocess.run(
        ["git", "diff", "--cached", "--quiet", "--", str(relative_output)],
        cwd=repo_root,
        check=False
    )
    if diff.returncode == 1:
        subprocess.run(
            [
                "git", "commit", "-m", "Update ECMWF gust forecast",
                "--only", "--", str(relative_output)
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

# --- 1. DATA RETRIEVAL WITH FALLBACK ---
# Use the previously working Azure source and batch each compatible forecast
# stretch into one retrieve call.

def fetch_ensemble_run(date, time, label):
    """Attempt to download all forecast steps for a specific date and time."""
    print(f"Attempting download for {label} run (time={time}, date={date})...", flush=True)

    def download_forecast_stretch(stretch):
        name, param, steps = stretch
        temp_file = f"stretch_{name}_{param}.tmp"
        client.retrieve(
            date=date,
            time=time,
            stream="enfo",
            type="pf",
            param=param,
            step=steps,
            target=temp_file
        )
        print(
            f"  [{label}] Downloaded {param} steps t+{steps[0]:03d}h to "
            f"t+{steps[-1]:03d}h from Azure",
            flush=True
        )
        return temp_file

    # ECMWF's published gust intervals vary with lead time. The 10fg fields
    # through T+90 are only 1-hour maxima at 3-hour output times; 10fg3 then
    # provides 3-hour maxima through T+144, followed by 6-hour 10fg maxima.
    forecast_stretches = [
        ("t003_t090", "10fg", list(range(3, 91, 3))),
        ("t093_t144", "10fg3", list(range(93, 145, 3))),
    ]
    if run_family == "00_12":
        forecast_stretches.append(
            ("t150_t168", "10fg", list(range(150, 169, 6)))
        )

    with ThreadPoolExecutor(max_workers=len(forecast_stretches)) as executor:
        temp_files = list(executor.map(download_forecast_stretch, forecast_stretches))

    print(f"Concatenating forecast stretches into {SOURCE_FILE}...", flush=True)
    with open(SOURCE_FILE, "wb") as outfile:
        for temp_file in temp_files:
            if os.path.exists(temp_file):
                with open(temp_file, "rb") as infile:
                    outfile.write(infile.read())
                os.remove(temp_file)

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
for dataset in cfgrib.open_datasets(
    SOURCE_FILE, backend_kwargs={"indexpath": ""}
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
RUN_STATE_FILE.write_text(json.dumps(run_state, indent=2) + "\n")
print("Processing complete.", flush=True)
