"""Build the on-demand, browser-based location winter forecast page.

Run this small generator to write interactive_location.html beside this file.
Forecast requests happen in the browser only after a user selects a geocoded
location and presses the chart button; this script itself does not fetch weather.
"""

from base64 import b64encode
from pathlib import Path


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "interactive_location.html"
FONT_REGULAR = Path("/home/richd/.local/share/fonts/Figtree-Regular.ttf")
FONT_BOLD = Path("/home/richd/.local/share/fonts/Figtree-Bold.ttf")

HTML = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Winter ensemble forecast by location</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    @FONT_CSS@
    :root { color-scheme: light; font-family: Figtree, sans-serif; }
    body { margin: 0; color: #171717; background: #fff; }
    main { max-width: 1280px; margin: 0 auto; padding: 16px 26px 26px; }
    h1 { margin: 0 0 4px; font-size: 1.3rem; }
    .intro { margin: 0 0 12px; color: #444; }
    #control-panel { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; }
    .location-picker { position: relative; flex: 1 1 420px; max-width: 650px; }
    .search { display: flex; gap: 8px; align-items: center; }
    input { box-sizing: border-box; width: min(460px, 100%); padding: 11px 12px;
      border: 1px solid #777; border-radius: 4px; font: inherit; }
    button { padding: 11px 16px; color: #fff; background: #176b91; border: 0;
      border-radius: 4px; font: inherit; font-weight: 700; cursor: pointer; }
    button:disabled { opacity: .55; cursor: wait; }
    #status { min-height: 1.3em; margin: 5px 0 0; color: #444; }
    #suggestions { position: absolute; z-index: 20; top: calc(100% + 4px); left: 0; right: 0;
      display: grid; gap: 4px; max-height: 230px; overflow-y: auto; margin: 0;
      padding: 4px; background: #fff; border-radius: 4px; box-shadow: 0 3px 12px #0003; }
    #suggestions:empty { display: none; }
    .suggestion { padding: 9px 11px; text-align: left; color: #171717;
      background: #f5f7f8; border: 1px solid #d5dadd; font-weight: 400; }
    .suggestion[aria-pressed="true"] { border-color: #176b91; background: #e8f4f8; }
    #selected { flex: 1 1 260px; margin: 0; font-weight: 700; }
    #load-button { flex: 0 0 auto; }
    #run-toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin: 12px 0 0; min-height: 28px; }
    #run-title { font-size: 1rem; }
    #forecast-model { margin-left: auto; padding: 6px 9px; border: 1px solid #777;
      border-radius: 4px; background: white; font: inherit; }
    #chart-toggles { display: flex; flex-wrap: wrap; align-items: center; gap: 7px 16px; margin: 8px 0 0; }
    #chart-toggles label { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; }
    #chart-toggles input { width: auto; padding: 0; border: 0; accent-color: #176b91; }
    [hidden] { display: none !important; }
    #chart { width: 100%; min-height: 800px; }
    .note { margin-top: 8px; color: #555; font-size: .88rem; }
    @media (max-width: 700px) {
      main { padding: 14px 12px; }
      .location-picker { flex-basis: 100%; max-width: none; }
      #selected { flex-basis: 100%; }
      #chart { min-height: 650px; }
    }
  </style>
</head>
<body>
<main>
  <h1>Winter ensemble forecast by location</h1>
  <p class="intro">Search for a place, choose the matching result, then load its ensemble chart.</p>
  <div id="control-panel">
    <div class="location-picker">
      <form id="search-form" autocomplete="off">
        <div class="search">
          <input id="location-query" type="search" placeholder="Town, city or postcode" aria-label="Search location" required>
          <button id="search-button" type="submit">Search</button>
        </div>
      </form>
      <div id="suggestions" role="listbox" aria-label="Matching locations"></div>
    </div>
    <p id="selected" aria-live="polite">Choose a location from the search results.</p>
    <button id="load-button" type="button" disabled>Reload Forecast</button>
  </div>
  <p id="status" role="status" aria-live="polite"></p>
  <div id="run-toolbar" hidden>
    <strong id="run-title"></strong>
    <label for="forecast-model">Forecast model</label>
    <select id="forecast-model" aria-label="Forecast model">
      <option value="ecmwf_ifs025">ECMWF IFS</option>
      <option value="ecmwf_aifs025_ensemble">ECMWF AIFS</option>
      <option value="ncep_gefs05">GFS Ensemble 0.5°</option>
    </select>
  </div>
  <div id="chart-toggles" hidden aria-label="Charts to display">
    <strong>Show charts:</strong>
    <label><input type="checkbox" data-panel="temperature_2m" checked> T2m</label>
    <label><input type="checkbox" data-panel="temperature_850hPa" checked> T850</label>
    <label><input type="checkbox" data-panel="thickness_dam" checked> Thickness</label>
    <label><input type="checkbox" data-panel="snow_depth" checked> Snow depth</label>
    <label><input type="checkbox" data-panel="wind_direction" checked> Wind direction</label>
  </div>
  <div id="chart" aria-label="Ensemble forecast chart"></div>
  <p class="note">Forecast data are requested only after you select a location and load its chart. Wind sectors use meteorological direction: East 45–135°, North 315–45°, South 135–225°, and West 225–315°; calm is below 4 mph. Snow depth is shown in centimetres of lying snow.</p>
</main>
<script>
(() => {
  const ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble";
  const MODELS = {
    ecmwf_ifs025: {label: "ECMWF IFS", days: 15, metadata: "https://ensemble-api.open-meteo.com/data/ecmwf_ifs025_ensemble/static/meta.json"},
    ecmwf_aifs025_ensemble: {label: "ECMWF AIFS", days: 15, metadata: "https://ensemble-api.open-meteo.com/data/ecmwf_aifs025_ensemble/static/meta.json"},
    ncep_gefs05: {label: "GFS Ensemble 0.5°", days: 15, metadata: "https://ensemble-api.open-meteo.com/data/ncep_gefs05/static/meta.json"}
  };
  const VARIABLES = ["temperature_2m", "snow_depth", "wind_speed_10m", "wind_direction_10m",
    "temperature_850hPa", "geopotential_height_500hPa", "geopotential_height_1000hPa"];
  const COLOR_LOW_TO_HIGH = ["#489F46", "#8FBF49", "#E0E3E6", "#37C3EE", "#0E86C8"];
  const WIND_COLORS = ["#0E86C8", "#37C3EE", "#E0E3E6", "#8FBF49", "#489F46"];
  const PANELS = [
    {title: "T2m (°C)", variable: "temperature_2m", cuts: [0, 5, 10, 15]},
    {title: "T850 (°C)", variable: "temperature_850hPa", cuts: [-10, -5, 0, 5]},
    {title: "Thickness (dam)", variable: "thickness_dam", cuts: [522, 528, 534, 540]},
    {title: "Snow depth (cm)", variable: "snow_depth", cuts: [0, 2.5, 5, 10], labels: ["0", "0–2.5", "2.5–5", "5–10", ">10"]},
    {title: "Wind direction", variable: "wind_direction", labels: ["East", "North", "Calm", "South", "West"], colors: WIND_COLORS}
  ];
  let selectedLocation = null;
  let searchTimer = null;
  const input = document.getElementById("location-query");
  const suggestions = document.getElementById("suggestions");
  const selected = document.getElementById("selected");
  const status = document.getElementById("status");
  const loadButton = document.getElementById("load-button");
  const modelSelect = document.getElementById("forecast-model");
  const runToolbar = document.getElementById("run-toolbar");
  const runTitle = document.getElementById("run-title");
  const chartToggles = document.getElementById("chart-toggles");
  let loadedChartData = null;

  function locationLabel(place) {
    return [place.name, place.admin1, place.country].filter((part, index, parts) => part && parts.indexOf(part) === index).join(", ");
  }

  async function searchLocations(query) {
    if (query.trim().length < 2) return;
    status.textContent = "Searching locations…";
    const url = new URL("https://geocoding-api.open-meteo.com/v1/search");
    url.search = new URLSearchParams({name: query.trim(), count: "8", language: "en", format: "json"});
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`Location search failed (${response.status}).`);
      const data = await response.json();
      suggestions.replaceChildren();
      selectedLocation = null;
      loadButton.disabled = true;
      if (!data.results?.length) {
        suggestions.replaceChildren();
        status.textContent = "No matching locations found. Try adding a region or country.";
        return;
      }
      for (const place of data.results) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "suggestion";
        button.setAttribute("role", "option");
        button.setAttribute("aria-pressed", "false");
        button.textContent = `${locationLabel(place)} (${Number(place.latitude).toFixed(3)}, ${Number(place.longitude).toFixed(3)})`;
        button.addEventListener("click", () => {
          selectedLocation = place;
          suggestions.replaceChildren();
          selected.textContent = `Selected: ${locationLabel(place)} — ${Number(place.latitude).toFixed(4)}, ${Number(place.longitude).toFixed(4)}`;
          loadButton.disabled = false;
          modelSelect.value = "ecmwf_ifs025";
          loadForecast("ecmwf_ifs025");
        });
        suggestions.append(button);
      }
      status.textContent = "Select the location you mean. No forecast has been requested yet.";
    } catch (error) {
      status.textContent = error.message;
    }
  }

  input.addEventListener("input", () => {
    clearTimeout(searchTimer);
    suggestions.replaceChildren();
    selectedLocation = null;
    loadButton.disabled = true;
    if (input.value.trim().length >= 2) searchTimer = setTimeout(() => searchLocations(input.value), 350);
  });
  document.getElementById("search-form").addEventListener("submit", event => {
    event.preventDefault();
    clearTimeout(searchTimer);
    searchLocations(input.value);
  });

  function binLabels(cuts) {
    return [`≤${cuts[0]}`, ...cuts.slice(1).map((upper, i) => `${cuts[i]}–${upper}`), `>${cuts[cuts.length - 1]}`];
  }
  function binIndex(value, cuts) {
    for (let i = 0; i < cuts.length; i++) if (value <= cuts[i]) return i;
    return 4;
  }
  function dataColumns(hourly, variable) {
    const columns = {};
    if (Array.isArray(hourly[variable])) columns.control = hourly[variable];
    const pattern = new RegExp(`^${variable}_member(?:_)?(\\d+)$`);
    for (const [key, values] of Object.entries(hourly)) {
      const match = key.match(pattern);
      if (match) columns[`member_${String(Number(match[1])).padStart(2, "0")}`] = values;
    }
    return columns;
  }
  function ensembleMembers(columns) {
    return Object.keys(columns).filter(key => key.startsWith("member_"))
      .sort((a, b) => Number(a.slice(7)) - Number(b.slice(7)))
      .concat(columns.control ? ["control"] : []);
  }
  function thicknessColumns(hourly) {
    const z500 = dataColumns(hourly, "geopotential_height_500hPa");
    const z1000 = dataColumns(hourly, "geopotential_height_1000hPa");
    const names = [...new Set([...Object.keys(z500), ...Object.keys(z1000)])];
    return Object.fromEntries(names.map(name => [name, (z500[name] || z1000[name]).map((value, i) => {
      const lower = z500[name]?.[i];
      const upper = z1000[name]?.[i];
      return lower == null || upper == null ? null : (lower - upper) / 10;
    })]));
  }
  function getBins(columns, cuts, count) {
    const members = ensembleMembers(columns);
    if (!members.length) return Array(count).fill(null);
    return Array.from({length: count}, (_, timeIndex) => {
      const bins = [0, 0, 0, 0, 0];
      for (const member of members) {
        const rawValue = columns[member][timeIndex];
        if (rawValue === null || rawValue === undefined || rawValue === "") continue;
        const value = Number(rawValue);
        if (Number.isFinite(value)) bins[binIndex(value, cuts)] += 1;
      }
      const total = bins.reduce((sum, value) => sum + value, 0);
      return total ? bins.map(value => value * 100 / total) : null;
    });
  }
  function snowDepthColumns(hourly) {
    const metres = dataColumns(hourly, "snow_depth");
    return Object.fromEntries(Object.entries(metres).map(([member, values]) => [member,
      values.map(value => value == null ? null : Number(value) * 100)]));
  }
  function getWindBins(hourly, count) {
    const speed = dataColumns(hourly, "wind_speed_10m");
    const direction = dataColumns(hourly, "wind_direction_10m");
    const members = ensembleMembers(speed).filter(member => Array.isArray(direction[member]));
    if (!members.length) return Array(count).fill(null);
    const calmThresholdKmh = 4 * 1.609344;
    return Array.from({length: count}, (_, timeIndex) => {
      const bins = [0, 0, 0, 0, 0];
      for (const member of members) {
        const speedValue = speed[member][timeIndex];
        const directionValue = direction[member][timeIndex];
        if (speedValue == null || directionValue == null) continue;
        const speedKmh = Number(speedValue);
        const degrees = ((Number(directionValue) % 360) + 360) % 360;
        if (!Number.isFinite(speedKmh) || !Number.isFinite(degrees)) continue;
        if (speedKmh < calmThresholdKmh) bins[2] += 1;
        else if (degrees >= 45 && degrees < 135) bins[0] += 1;
        else if (degrees >= 315 || degrees < 45) bins[1] += 1;
        else if (degrees >= 135 && degrees < 225) bins[3] += 1;
        else bins[4] += 1;
      }
      const total = bins.reduce((sum, value) => sum + value, 0);
      return total ? bins.map(value => value * 100 / total) : null;
    });
  }
  function formatTime(value) {
    const date = new Date(value);
    return new Intl.DateTimeFormat("en-GB", {weekday: "short", day: "2-digit", month: "short", hour: "2-digit", hourCycle: "h23", timeZone: "UTC"}).format(date).replace(",", "") + "Z";
  }
  function drawChart(hourly, place, initTime, modelId) {
    const activePanels = PANELS.filter(panel => {
      const input = chartToggles.querySelector(`[data-panel="${panel.variable}"]`);
      return input?.checked;
    });
    chartToggles.hidden = false;
    if (!activePanels.length) {
      Plotly.purge("chart");
      status.textContent = "No charts selected.";
      return;
    }
    const times = hourly.time;
    if (!Array.isArray(times) || !times.length) throw new Error("The ensemble response contained no forecast times.");
    const start = Date.parse(initTime);
    const indexes = times.map((time, i) => Date.parse(time) >= start ? i : -1).filter(i => i >= 0);
    if (!indexes.length) throw new Error("No forecast timesteps were found at or after the latest model initialization.");
    const x = indexes.map(i => new Date(times[i] + (times[i].endsWith("Z") ? "" : "Z")));
    const thickness = thicknessColumns(hourly);
    const traces = [];
    const annotations = [];
    const shapes = [];
    const tickvals = [];
    const ticktext = [];
    const first = new Date(x[0]);
    const last = new Date(x[x.length - 1]);
    const cursor = new Date(Date.UTC(first.getUTCFullYear(), first.getUTCMonth(), first.getUTCDate()));
    while (cursor <= last) {
      const day = new Date(cursor);
      const within = x.filter(time => time >= day && time < new Date(day.getTime() + 86400000));
      if (within.length) {
        tickvals.push(new Date((within[0].getTime() + within[within.length - 1].getTime()) / 2));
        ticktext.push(new Intl.DateTimeFormat("en-GB", {weekday: "short", day: "2-digit", timeZone: "UTC"}).format(day));
      }
      if (day >= first && day <= last) shapes.push({type: "line", xref: "x", yref: "paper", x0: day, x1: day, y0: 0, y1: 1, line: {color: "rgba(0,0,0,.18)", width: 1}});
      const midday = new Date(day.getTime() + 12 * 3600000);
      if (midday >= first && midday <= last) shapes.push({type: "line", xref: "x", yref: "paper", x0: midday, x1: midday, y0: 0, y1: 1, line: {color: "rgba(0,0,0,.24)", width: 1, dash: "dash"}});
      cursor.setUTCDate(cursor.getUTCDate() + 1);
    }

    const panelGap = 0.015;
    const panelTopLimit = 0.98;
    const panelBottomLimit = 0.02;
    const panelHeight = (panelTopLimit - panelBottomLimit - panelGap * (activePanels.length - 1)) / activePanels.length;
    activePanels.forEach((panel, panelIndex) => {
      const columns = panel.variable === "thickness_dam" ? thickness
        : panel.variable === "snow_depth" ? snowDepthColumns(hourly)
        : panel.variable === "wind_direction" ? null : dataColumns(hourly, panel.variable);
      const allBins = panel.variable === "wind_direction" ? getWindBins(hourly, times.length)
        : getBins(columns, panel.cuts, times.length);
      const labels = panel.labels || binLabels(panel.cuts);
      const hasData = indexes.some(i => allBins[i] !== null);
      if (!hasData) {
        const panelTop = panelTopLimit - panelIndex * (panelHeight + panelGap);
        const yCenter = panelTop - panelHeight / 2;
        annotations.push({x: 0.5, y: yCenter, xref: "paper", yref: "paper", xanchor: "center", yanchor: "middle",
          text: `${panel.title} is not available from the ${MODELS[modelId].label} ensemble API`,
          showarrow: false, font: {family: "Figtree, sans-serif", size: 14, color: "#555"}});
      }
      const isSnowDepth = panel.variable === "snow_depth";
      const colors = panel.colors || (isSnowDepth ? COLOR_LOW_TO_HIGH : [...COLOR_LOW_TO_HIGH].reverse());
      const stackOrder = isSnowDepth ? [4, 3, 2, 1, 0] : [0, 1, 2, 3, 4];
      for (const bin of hasData ? stackOrder : []) {
        traces.push({x, y: indexes.map(i => allBins[i] === null ? null : allBins[i][bin]), type: "scatter", mode: "lines",
          line: {color: colors[bin], width: 0.4}, fillcolor: colors[bin], stackgroup: `panel-${panelIndex}`,
          name: labels[bin], showlegend: false,
          hovertemplate: `${labels[bin]}  %{y:.0f}%<extra></extra>`, xaxis: panelIndex ? `x${panelIndex + 1}` : "x",
          yaxis: panelIndex ? `y${panelIndex + 1}` : "y", connectgaps: false});
      }
      const yDomainTop = panelTopLimit - panelIndex * (panelHeight + panelGap);
      annotations.push({x: 0.995, y: yDomainTop - 0.005, xref: "paper", yref: "paper", xanchor: "right", yanchor: "top",
        text: `<b>${panel.title}</b>&nbsp;&nbsp;` + labels.map((label, i) => `<span style="color:${colors[i]}">■</span> ${label}`).join("&nbsp;"),
        showarrow: false, bgcolor: "rgba(255,255,255,.78)", bordercolor: "black", borderwidth: 1, borderpad: 4,
        font: {family: "Figtree, sans-serif", size: 12, color: "#111"}});
    });
    const layout = {
      height: Math.max(680, activePanels.length * 210 + 100), margin: {l: 75, r: 24, t: 48, b: 76}, paper_bgcolor: "white", plot_bgcolor: "white",
      font: {family: "Figtree, sans-serif", size: 12}, hovermode: "x unified",
      hoverlabel: {font: {family: "Figtree, sans-serif", size: 11}, namelength: -1},
      grid: {rows: activePanels.length, columns: 1, pattern: "independent"}, annotations, shapes,
      showlegend: false
    };
    activePanels.forEach((_, i) => {
      const axis = i ? `yaxis${i + 1}` : "yaxis";
      const panelTop = panelTopLimit - i * (panelHeight + panelGap);
      layout[axis] = {domain: [panelTop - panelHeight, panelTop], range: [0, 100], dtick: 20, title: {text: "Ensemble (%)"}, gridcolor: "#ddd"};
      const xaxis = i ? `xaxis${i + 1}` : "xaxis";
      layout[xaxis] = {anchor: i ? `y${i + 1}` : "y", matches: i ? "x" : undefined,
        showticklabels: i === activePanels.length - 1, tickmode: "array", tickvals, ticktext,
        tickangle: 0, tickfont: {family: "Figtree, sans-serif", size: 13, weight: "bold"},
        hoverformat: "%a %d %b %HZ", range: [x[0], x[x.length - 1]]};
    });
    const jobTime = new Date().toISOString().replace("T", " ").slice(0, 16) + "Z";
    layout.annotations.push({x: 0.01, y: 1.045, xref: "paper", yref: "paper", xanchor: "left", yanchor: "top",
      text: `<b>${locationLabel(place)} — ${MODELS[modelId].label} Forecast Initialised ${formatTime(initTime)}</b>`,
      showarrow: false, font: {family: "Figtree, sans-serif", size: 13, color: "#222"}});
    layout.annotations.push({x: 0.99, y: 1.045, xref: "paper", yref: "paper", xanchor: "right", yanchor: "top", text: `Chart requested ${jobTime}`, showarrow: false, font: {family: "Figtree, sans-serif", size: 11}});
    runTitle.textContent = `${locationLabel(place)} — ${MODELS[modelId].label} Forecast Initialised ${formatTime(initTime)}`;
    runToolbar.hidden = false;
    Plotly.newPlot("chart", traces, layout, {responsive: true, displaylogo: false});
    status.textContent = `Forecast loaded for ${locationLabel(place)} (${MODELS[modelId].label}).`;
  }

  async function loadForecast(modelId = modelSelect.value) {
    if (!selectedLocation) return;
    loadButton.disabled = true;
    modelSelect.disabled = true;
    const model = MODELS[modelId];
    status.textContent = `Fetching the ${model.label} ensemble forecast for this location…`;
    try {
      const params = new URLSearchParams({latitude: selectedLocation.latitude, longitude: selectedLocation.longitude,
        models: modelId, forecast_days: String(model.days), timezone: "UTC", timeformat: "iso8601", hourly: VARIABLES.join(",")});
      const response = await fetch(`${ENSEMBLE_URL}?${params}`);
      if (!response.ok) {
        let detail = "";
        try { detail = (await response.json()).reason || ""; } catch (_) {}
        throw new Error(detail || `Forecast request failed (${response.status}).`);
      }
      const data = await response.json();
      const metaResponse = await fetch(model.metadata);
      if (!metaResponse.ok) throw new Error(`Could not retrieve the ensemble model initialization time (${metaResponse.status}).`);
      const metadata = await metaResponse.json();
      const initTime = new Date(metadata.last_run_initialisation_time * 1000).toISOString();
      loadedChartData = {hourly: data.hourly, place: selectedLocation, initTime, modelId};
      drawChart(data.hourly, selectedLocation, initTime, modelId);
      modelSelect.value = modelId;
      status.textContent = `Forecast loaded for ${locationLabel(selectedLocation)} (${model.label}).`;
    } catch (error) {
      status.textContent = error.message;
    } finally {
      loadButton.disabled = false;
      modelSelect.disabled = false;
    }
  }
  loadButton.addEventListener("click", loadForecast);
  modelSelect.addEventListener("change", () => loadForecast(modelSelect.value));
  chartToggles.addEventListener("change", () => {
    if (loadedChartData) drawChart(loadedChartData.hourly, loadedChartData.place, loadedChartData.initTime, loadedChartData.modelId);
  });
})();
</script>
</body>
</html>
'''


def main() -> None:
    font_css = ""
    font_faces = []
    for font_path, weight in ((FONT_REGULAR, 400), (FONT_BOLD, 700)):
        if font_path.is_file():
            encoded = b64encode(font_path.read_bytes()).decode("ascii")
            font_faces.append(
                "@font-face{font-family:Figtree;"
                f"src:url(data:font/ttf;base64,{encoded}) format('truetype');"
                f"font-weight:{weight};font-style:normal;font-display:swap;}}"
            )
    if font_faces:
        font_css = "\n".join(font_faces)
    OUTPUT.write_text(HTML.replace("@FONT_CSS@", font_css), encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
