import base64
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ENSEMBLE_META_URL = "https://api.open-meteo.com/data/ecmwf_ifs025_ensemble/static/meta.json"
LOCATION_NAME = "London"
job_run_time = datetime.now(timezone.utc)

HOURLY_VARS = [
    "temperature_2m",
    "dew_point_2m",
    "snowfall",
    "temperature_850hPa",
    "geopotential_height_500hPa",
    "geopotential_height_1000hPa",
]

# Configure automatic retries for transient 502/503/504 or 429 responses
session = requests.Session()
retries = Retry(
    total=5,
    backoff_factor=1.5,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
)
session.mount("https://", HTTPAdapter(max_retries=retries))

base_params = {
    "latitude": 51.5072,        # Central London
    "longitude": -0.1276,
    "models": "ecmwf_ifs025",
    "timezone": "UTC",
    "hourly": HOURLY_VARS,
}

# 1. Fetch Ensemble (control + 50 perturbed members, 15-day horizon)
ens_params = {**base_params, "forecast_days": 15}
ens_resp = session.get(ENSEMBLE_URL, params=ens_params, timeout=30)
ens_resp.raise_for_status()
ens_hourly = ens_resp.json()["hourly"]
ens_meta_resp = session.get(ENSEMBLE_META_URL, timeout=30)
ens_meta_resp.raise_for_status()
run_initialisation = datetime.fromtimestamp(
    ens_meta_resp.json()["last_run_initialisation_time"], tz=timezone.utc
)

# 2. Fetch Main Deterministic Forecast (10-day horizon for ecmwf_ifs025)
det_params = {**base_params, "forecast_days": 10}
det_resp = session.get(FORECAST_URL, params=det_params, timeout=30)
det_resp.raise_for_status()
det_hourly = det_resp.json()["hourly"]


def build_combined_df(ens_dict: dict, det_dict: dict, var_name: str) -> pd.DataFrame:
    """
    Combines the deterministic run ('deterministic'), ensemble control ('control'),
    and perturbed members ('member_01'..'member_50') on a unified UTC DatetimeIndex.
    """
    ens_times = pd.to_datetime(ens_dict["time"], utc=True)
    det_times = pd.to_datetime(det_dict["time"], utc=True)

    cols = {}
    if var_name in ens_dict:
        cols["control"] = ens_dict[var_name]

    pattern = re.compile(rf"^{re.escape(var_name)}_member(\d+)$")
    for key, values in ens_dict.items():
        match = pattern.match(key)
        if match:
            idx = int(match.group(1))
            cols[f"member_{idx:02d}"] = values

    df_ens = pd.DataFrame(cols, index=ens_times).reindex(sorted(cols.keys()), axis=1)

    ordered_cols = ["control"] + [c for c in df_ens.columns if c != "control"]
    df_ens = df_ens[ordered_cols].astype(float)

    s_det = pd.Series(det_dict[var_name], index=det_times, name="deterministic", dtype=float)

    # Days 11-15 will cleanly show NaN in 'deterministic' while keeping all 51 ensemble columns
    return pd.concat([s_det, df_ens], axis=1)


t2m = build_combined_df(ens_hourly, det_hourly, "temperature_2m")
td2m = build_combined_df(ens_hourly, det_hourly, "dew_point_2m")
snow = build_combined_df(ens_hourly, det_hourly, "snowfall")
t850 = build_combined_df(ens_hourly, det_hourly, "temperature_850hPa")
z500 = build_combined_df(ens_hourly, det_hourly, "geopotential_height_500hPa")
z1000 = build_combined_df(ens_hourly, det_hourly, "geopotential_height_1000hPa")

# 1000-500 hPa thickness in decameters across deterministic, control, and all 50 members
thickness_dam = (z500 - z1000) / 10.0

member_cols = ["control"] + [f"member_{i:02d}" for i in range(1, 51)]

comparison = pd.DataFrame(
    {
        "t2m_det": t2m["deterministic"],
        "t2m_ctrl": t2m["control"],
        "t2m_ens_mean": t2m[member_cols].mean(axis=1),
        "t850_det": t850["deterministic"],
        "t850_ctrl": t850["control"],
        "t850_ens_mean": t850[member_cols].mean(axis=1),
        "thk_dam_det": thickness_dam["deterministic"],
        "thk_dam_ctrl": thickness_dam["control"],
        "thk_dam_ens_mean": thickness_dam[member_cols].mean(axis=1),
        "snow_det": snow["deterministic"],
        "snow_ctrl": snow["control"],
        "snow_ens_mean": snow[member_cols].mean(axis=1),
    }
)

print(comparison.head(10))


# Five-bin ensemble probabilities for each forecast timestep.
oak_colors = {
    "oakmidblue": (14 / 255, 134 / 255, 200 / 255),
    "oaklightblue": (55 / 255, 195 / 255, 238 / 255),
    "oaklightgreen": (143 / 255, 191 / 255, 73 / 255),
    "oakmidgreen": (72 / 255, 159 / 255, 70 / 255),
}
low_to_high_colors = [
    oak_colors["oakmidgreen"],
    oak_colors["oaklightgreen"],
    (0.88, 0.89, 0.90),
    oak_colors["oaklightblue"],
    oak_colors["oakmidblue"],
]

FONT_REGULAR = "/home/richd/.local/share/fonts/Figtree-Regular.ttf"
FONT_BOLD = "/home/richd/.local/share/fonts/Figtree-Bold.ttf"
TITLE_FONT_SIZE = 15
AXIS_TITLE_FONT_SIZE = 11
TICK_FONT_SIZE = 9
SUBTITLE_FONT_SIZE = 9

bin_specs = [
    ("T2m (°C)", t2m, [0, 5, 10, 15]),
    ("T850 (°C)", t850, [-10, -5, 0, 5]),
    ("Thickness (dam)", thickness_dam, [522, 528, 534, 540]),
    ("Snowfall (cm/h)", snow, [0, 0.5, 1, 2.5]),
]

forecast_start = pd.Timestamp(run_initialisation)
times = t2m.index[t2m.index >= forecast_start]
bin_percentages = {}

fig, axes = plt.subplots(
    len(bin_specs), 1, figsize=(15, 14), sharex=True
)
fig.subplots_adjust(left=0.105, right=0.985, bottom=0.15, top=0.95, hspace=0.08)
day_boundaries = pd.date_range(
    times[0].normalize(), times[-1].normalize(), freq="D", tz=times.tz
)

for chart_idx, (ax, (title, data, thresholds)) in enumerate(zip(axes, bin_specs)):
    data = data.loc[times]
    edges = [-float("inf"), *thresholds, float("inf")]
    labels = [
        f"≤{thresholds[0]}",
        *[f"{low}–{high}" for low, high in zip(thresholds[:-1], thresholds[1:])],
        f">{thresholds[-1]}",
    ]
    is_snowfall = chart_idx == len(bin_specs) - 1
    colors = low_to_high_colors if is_snowfall else low_to_high_colors[::-1]
    binned = data[member_cols].apply(
        lambda row: pd.cut(row, bins=edges, labels=range(5), include_lowest=True)
        .value_counts(sort=False)
        .reindex(range(5), fill_value=0)
        .to_numpy()
        * (100 / len(member_cols)),
        axis=1,
    )
    bin_percentages[title] = binned
    bottoms = pd.Series(0.0, index=data.index)
    bin_order = range(4, -1, -1) if is_snowfall else range(5)
    for bin_idx in bin_order:
        color = colors[bin_idx]
        values = binned.apply(lambda row: row[bin_idx])
        tops = bottoms + values
        ax.fill_between(times, bottoms, tops, color=color, linewidth=0)
        bottoms = tops
    for day in day_boundaries:
        ax.axvline(day, color="#555555", linewidth=0.55, alpha=0.4, zorder=2)

    ax.set_ylim(0, 100)
    ax.set_ylabel("Ensemble (%)", fontsize=AXIS_TITLE_FONT_SIZE,
                  fontproperties=FontProperties(fname=FONT_REGULAR))
    legend = ax.legend(
        handles=[
            Line2D([], [], linestyle="None", label=title),
            *[
            plt.Rectangle((0, 0), 1, 1, color=color, label=label)
            for label, color in zip(labels, colors)
            ],
        ],
        loc="upper right",
        bbox_to_anchor=(0.995, 0.99),
        ncol=6,
        frameon=True,
        facecolor="white",
        framealpha=0.5,
        edgecolor="black",
        handlelength=1.5,
        handleheight=0.9,
        handletextpad=0.4,
        columnspacing=0.9,
        borderpad=0.35,
        fontsize=SUBTITLE_FONT_SIZE + 1,
        prop=FontProperties(fname=FONT_REGULAR, size=SUBTITLE_FONT_SIZE + 1),
    )
    legend.get_texts()[0].set_fontproperties(
        FontProperties(fname=FONT_BOLD, size=SUBTITLE_FONT_SIZE + 3)
    )
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=TICK_FONT_SIZE)

fig.suptitle(
    f"{LOCATION_NAME} — ECMWF IFS ensemble initialised {run_initialisation:%a %d %b %HZ}",
    x=0.105,
    ha="left",
    fontsize=TITLE_FONT_SIZE,
    fontproperties=FontProperties(fname=FONT_BOLD),
)
fig.text(
    0.985,
    0.985,
    f"Job run {job_run_time:%a %d %b %H:%MZ}",
    ha="right",
    va="top",
    fontsize=SUBTITLE_FONT_SIZE + 1,
    fontproperties=FontProperties(fname=FONT_REGULAR),
)
axes[-1].set_xlabel("Forecast time (UTC)", fontsize=AXIS_TITLE_FONT_SIZE,
                    fontproperties=FontProperties(fname=FONT_REGULAR))
axes[-1].set_xlim(times[0], times[-1])
axes[-1].xaxis.set_major_locator(mdates.HourLocator(byhour=[12], tz=times.tz))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b", tz=times.tz))
axes[-1].tick_params(axis="x", which="major", labelsize=TICK_FONT_SIZE, pad=24)
for label in axes[-1].get_xticklabels():
    label.set_fontproperties(FontProperties(fname=FONT_BOLD, size=TICK_FONT_SIZE + 1))

# Put 00/12-hour labels on a separate row above the date labels.
time_axis = axes[-1].twiny()
time_axis.set_xlim(axes[-1].get_xlim())
time_axis.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12], tz=times.tz))
time_axis.xaxis.set_major_formatter(mdates.DateFormatter("%HZ", tz=times.tz))
time_axis.xaxis.set_ticks_position("bottom")
time_axis.xaxis.set_label_position("bottom")
time_axis.spines["bottom"].set_position(("outward", 0))
time_axis.tick_params(axis="x", which="major", labelsize=TICK_FONT_SIZE - 1,
                      pad=2, labeltop=False, labelbottom=True)
time_axis.spines["top"].set_visible(False)
for label in time_axis.get_xticklabels():
    label.set_fontproperties(FontProperties(fname=FONT_REGULAR, size=TICK_FONT_SIZE - 1))

output_path = Path(__file__).with_name("winter_wx_ensemble_bins.png")
fig.savefig(output_path, dpi=180, bbox_inches="tight")
plt.close(fig)
print(f"Saved ensemble bin chart to {output_path}")


# Interactive version for GitHub Pages.
plotly_low_to_high = ["#489F46", "#8FBF49", "#E0E3E6", "#37C3EE", "#0E86C8"]
interactive_fig = make_subplots(
    rows=len(bin_specs),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.025,
)
for chart_idx, (title, _, thresholds) in enumerate(bin_specs):
    labels = [
        f"≤{thresholds[0]}",
        *[f"{low}–{high}" for low, high in zip(thresholds[:-1], thresholds[1:])],
        f">{thresholds[-1]}",
    ]
    is_snowfall = chart_idx == len(bin_specs) - 1
    colors = plotly_low_to_high if is_snowfall else plotly_low_to_high[::-1]
    binned = bin_percentages[title]
    bin_order = range(4, -1, -1) if is_snowfall else range(5)
    for bin_idx in bin_order:
        label, color = labels[bin_idx], colors[bin_idx]
        values = binned.apply(lambda row: row[bin_idx])
        interactive_fig.add_trace(
            go.Scatter(
                x=times,
                y=values,
                mode="lines",
                line={"color": color, "width": 0.5},
                fillcolor=color,
                stackgroup=f"bin-{chart_idx}",
                name=label,
                showlegend=False,
                hovertemplate=f"{label}  %{{y:.0f}}%<extra></extra>",
            ),
            row=chart_idx + 1,
            col=1,
        )
    for day in day_boundaries:
        interactive_fig.add_vline(
            x=day,
            line_color="rgba(0, 0, 0, 0.18)",
            line_width=1,
            row=chart_idx + 1,
            col=1,
        )
    axis_name = "yaxis" if chart_idx == 0 else f"yaxis{chart_idx + 1}"
    y_domain = getattr(interactive_fig.layout, axis_name).domain
    scale_text = "&nbsp;".join(
        f'<span style="color:{color}">■</span> {label}'
        for label, color in zip(labels, colors)
    )
    interactive_fig.add_annotation(
        x=0.995,
        y=y_domain[1] - 0.01,
        xref="paper",
        yref="paper",
        xanchor="right",
        yanchor="top",
        text=f"<b>{title}</b>&nbsp;&nbsp;{scale_text}",
        showarrow=False,
        bgcolor="rgba(255,255,255,0.5)",
        bordercolor="black",
        borderwidth=1,
        borderpad=5,
        font={"family": "Figtree, sans-serif", "size": 13, "color": "black"},
    )
    interactive_fig.update_yaxes(
        title_text="Ensemble (%)",
        range=[0, 100],
        dtick=20,
        row=chart_idx + 1,
        col=1,
    )

day_starts = pd.date_range(times[0].normalize(), times[-1].normalize(), freq="D", tz=times.tz)
day_tick_times = []
day_tick_labels = []
for day in day_starts:
    interval_start = max(day, times[0])
    interval_end = min(day + pd.Timedelta(days=1), times[-1])
    day_tick_times.append(interval_start + (interval_end - interval_start) / 2)
    day_tick_labels.append(day.strftime("%a %d"))
interactive_fig.update_xaxes(
    range=[times[0], times[-1]],
    tickmode="array",
    tickvals=day_tick_times,
    ticktext=day_tick_labels,
    hoverformat="%a %d %HZ",
    tickangle=0,
    tickfont={"family": "Figtree, sans-serif", "size": 13, "weight": "bold"},
)
interactive_fig.update_layout(
    height=1050,
    margin={"l": 75, "r": 30, "t": 100, "b": 80},
    hovermode="x unified",
    hoverlabel={"font": {"family": "Figtree, sans-serif", "size": 11}, "namelength": -1},
    font={"family": "Figtree, sans-serif", "size": 12},
    paper_bgcolor="white",
    plot_bgcolor="white",
)
interactive_fig.add_annotation(
    x=0.01,
    y=1.06,
    xref="paper",
    yref="paper",
    xanchor="left",
    yanchor="top",
    text=f"<b>{LOCATION_NAME} — ECMWF IFS ensemble initialised {run_initialisation:%a %d %b %HZ}</b>",
    showarrow=False,
    font={"family": "Figtree, sans-serif", "size": 18, "color": "black"},
)
interactive_fig.add_annotation(
    x=0.99,
    y=1.06,
    xref="paper",
    yref="paper",
    xanchor="right",
    yanchor="top",
    text=f"Job run {job_run_time:%a %d %b %H:%MZ}",
    showarrow=False,
    font={"family": "Figtree, sans-serif", "size": 11, "color": "black"},
)
interactive_path = Path(__file__).with_name("interactive.html")
interactive_fig.write_html(
    interactive_path,
    include_plotlyjs="cdn",
    full_html=True,
    config={"responsive": True, "displaylogo": False},
)
font_css = "<style>"
for font_path, font_weight in ((FONT_REGULAR, 400), (FONT_BOLD, 700)):
    font_data = base64.b64encode(Path(font_path).read_bytes()).decode("ascii")
    font_css += (
        "@font-face{font-family:'Figtree';"
        f"src:url(data:font/ttf;base64,{font_data}) format('truetype');"
        f"font-weight:{font_weight};font-style:normal;font-display:swap;}}"
    )
font_css += "</style>"
html = interactive_path.read_text()
run_metadata = (
    f'<meta name="ecmwf-run-initialisation" '
    f'content="{run_initialisation:%Y-%m-%dT%H:%M:%SZ}">'
)
interactive_path.write_text(
    html.replace("</head>", f"{run_metadata}{font_css}</head>", 1)
)
print(f"Saved interactive chart to {interactive_path}")
