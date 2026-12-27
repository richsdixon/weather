(() => {
  const API = {
    geocoding: "https://geocoding-api.open-meteo.com/v1/search",
    ensemble: "https://ensemble-api.open-meteo.com/v1/ensemble",
    forecast: "https://api.open-meteo.com/v1/forecast",
    marine: "https://marine-api.open-meteo.com/v1/marine",
    marineRun: "https://ensemble-api.open-meteo.com/data_run/ecmwf_ifs025/latest.json"
  };
  const LIMITS = {windMph: 40, visibilityM: 1000, frostC: 0, snowCm: 0.1, rainMm: 4, lowCloud: 15, midHighMin: 25, midHighMax: 65};
  const MARINE_NEARBY_KM = 10;
  const CONDITIONS = [
    {key: "Wind", color: "#000000", variable: "wind_gusts_10m", test: v => v > LIMITS.windMph},
    {key: "Mist/Fog", color: "#808080", variable: "visibility", test: v => v < LIMITS.visibilityM},
    {key: "Frost", color: "#1E88E5", variable: "temperature_2m", test: v => v < LIMITS.frostC},
    {key: "Snowfall", color: "#00BCD4", variable: "snowfall", test: v => v > LIMITS.snowCm},
    {key: "Heavy rain", color: "#43A047", variable: "rain", test: v => v > LIMITS.rainMm},
    {key: "Golden Hour", color: "#D4A017", variable: "golden_hour", test: null}
  ];
  const EASTERLY = new Set(["NE", "ENE", "E", "ESE", "SE"]);
  const input = document.querySelector("#location-search");
  const suggestions = document.querySelector("#suggestions");
  const searchButton = document.querySelector("#search-button");
  const rangeSelect = document.querySelector("#forecast-range");
  const status = document.querySelector("#status");
  const chartTitle = document.querySelector("#chart-title");
  const generatedLabel = document.querySelector("#generated");
  const legend = document.querySelector("#chart-legend");
  const runTimes = document.querySelector("#run-times");
  const notes = document.querySelector("#notes");
  let searchTimer = null;
  let searchController = null;
  let activeLoad = 0;
  let chartState = null;

  async function getJson(base, params, signal) {
    const url = new URL(base);
    for (const [key, value] of Object.entries(params)) url.searchParams.set(key, value);
    const response = await fetch(url, {signal});
    if (!response.ok) throw new Error(`Open-Meteo request failed (${response.status})`);
    const payload = await response.json();
    if (payload.error) throw new Error(payload.reason || "Open-Meteo returned an error");
    return payload;
  }

  function labelFor(place) {
    return [place.name, place.admin1, place.country && place.country !== "United Kingdom" ? place.country : null]
      .filter((value, index, values) => value && values.indexOf(value) === index).join(", ");
  }

  function renderSuggestions(results) {
    suggestions.replaceChildren();
    if (!results.length) {
      const item = document.createElement("button");
      item.className = "suggestion";
      item.textContent = "No matching locations";
      item.disabled = true;
      suggestions.append(item);
      suggestions.classList.add("open");
      return;
    }
    for (const place of results) {
      const item = document.createElement("button");
      item.type = "button";
      item.className = "suggestion";
      item.setAttribute("role", "option");
      item.textContent = `${labelFor(place)} (${Number(place.latitude).toFixed(4)}, ${Number(place.longitude).toFixed(4)})`;
      item.addEventListener("click", () => loadPlace(place));
      suggestions.append(item);
    }
    suggestions.classList.add("open");
  }

  async function searchLocations(query, autoSelectFirst = false) {
    searchController?.abort();
    searchController = new AbortController();
    try {
      const data = await getJson(API.geocoding, {name: query, count: "8", language: "en", format: "json"}, searchController.signal);
      const results = data.results || [];
      if (autoSelectFirst && results.length) {
        loadPlace(results[0]);
        return;
      }
      renderSuggestions(results);
    } catch (error) {
      if (error.name !== "AbortError") status.textContent = `Location search failed: ${error.message}`;
    }
  }

  input.addEventListener("input", () => {
    const query = input.value.trim();
    clearTimeout(searchTimer);
    if (query.length < 2) {
      suggestions.classList.remove("open");
      return;
    }
    searchTimer = setTimeout(() => searchLocations(query), 250);
  });
  searchButton.addEventListener("click", () => {
    const query = input.value.trim();
    if (query.length >= 2) searchLocations(query);
  });
  input.addEventListener("keydown", event => {
    if (event.key === "Enter") {
      event.preventDefault();
      if (suggestions.querySelector(".suggestion:not(:disabled)")) {
        suggestions.querySelector(".suggestion:not(:disabled)").click();
      } else if (input.value.trim().length >= 2) searchLocations(input.value.trim());
    }
    if (event.key === "Escape") suggestions.classList.remove("open");
  });
  document.addEventListener("click", event => {
    if (!event.target.closest(".search-wrap")) suggestions.classList.remove("open");
  });

  const initialLocation = new URLSearchParams(window.location.search).get("location");
  if (initialLocation) {
    input.value = initialLocation;
    searchLocations(initialLocation, true);
  }

  function memberSeries(hourly, variable) {
    return Object.keys(hourly)
      .filter(key => key === variable || key.startsWith(`${variable}_member`))
      .map(key => hourly[key]).filter(Array.isArray);
  }

  function probabilities(series, count, test) {
    if (!series.length) return Array(count).fill(null);
    return Array.from({length: count}, (_, index) => {
      const values = series.map(row => row[index]).filter(value => value !== null && Number.isFinite(value));
      if (!values.length) return null;
      return 100 * values.filter(test).length / values.length;
    });
  }

  function pseudoUtc(value) {
    return Date.parse(`${value.slice(0, 16)}:00Z`);
  }

  function localParts(epoch, timezone) {
    const parts = new Intl.DateTimeFormat("en-GB", {
      timeZone: timezone, year: "numeric", month: "2-digit", day: "2-digit",
      hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23"
    }).formatToParts(new Date(epoch));
    return Object.fromEntries(parts.filter(part => part.type !== "literal").map(part => [part.type, part.value]));
  }

  function localIso(epoch, timezone) {
    const p = localParts(epoch, timezone);
    return `${p.year}-${p.month}-${p.day}T${p.hour}:${p.minute}:${p.second}`;
  }

  function weekdayLabel(value) {
    const date = new Date(`${value.slice(0, 10)}T${value.slice(11, 16)}:00Z`);
    const days = ["Su", "Mo", "Tu", "We", "Th", "Fr", "Sa"];
    return `${days[date.getUTCDay()]} ${value.slice(8, 10)}/${value.slice(11, 13)}`;
  }

  function percentile(sorted, probability) {
    if (!sorted.length) return null;
    const position = (sorted.length - 1) * probability;
    const lower = Math.floor(position);
    const upper = Math.min(lower + 1, sorted.length - 1);
    return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
  }

  function upperBound(sorted, value) {
    let low = 0, high = sorted.length;
    while (low < high) {
      const middle = (low + high) >>> 1;
      if (sorted[middle] <= value) low = middle + 1; else high = middle;
    }
    return low;
  }

  function nearestCompass(degrees) {
    if (degrees === null || !Number.isFinite(degrees)) return "Unavailable";
    const points = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];
    return points[Math.round(((degrees % 360) + 360) % 360 / 22.5) % 16];
  }

  function distanceKm(a, b, c, d) {
    const rad = x => x * Math.PI / 180;
    const p1 = rad(a), p2 = rad(c), dp = rad(c - a), dl = rad(d - b);
    const value = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
    return 6371.0088 * 2 * Math.asin(Math.sqrt(value));
  }

  function historicalModelValue(hourly, variable, index) {
    const suffixes = variable === "wave_height"
      ? ["_ecmwf_wam", "_ecmwf_wam025", "_marine_best_match"]
      : ["_meteofrance_currents", "_marine_best_match", "_ecmwf_wam025", "_ecmwf_wam"];
    for (const suffix of suffixes) {
      const values = hourly[`${variable}${suffix}`];
      if (Array.isArray(values) && values[index] !== null && Number.isFinite(values[index])) return values[index];
    }
    return null;
  }

  function dayKey(epoch, timezone) {
    const parts = localParts(epoch, timezone);
    return `${parts.year}-${parts.month}-${parts.day}`;
  }

  async function fetchMarineHistory(place, signal) {
    const today = new Date();
    const end = new Date(Date.UTC(today.getUTCFullYear(), today.getUTCMonth(), today.getUTCDate()) - 86400000);
    const start = new Date(end.getTime() - 410 * 86400000);
    const date = d => d.toISOString().slice(0, 10);
    const data = await getJson(API.marine, {
      latitude: place.latitude, longitude: place.longitude, timezone: "UTC",
      cell_selection: "sea", models: "ecmwf_wam,ecmwf_wam025,best_match,meteofrance_currents",
      hourly: "wave_height,sea_level_height_msl", start_date: date(start), end_date: date(end)
    }, signal);
    const hourly = data.hourly || {}, times = hourly.time || [], sums = [], byDay = new Map();
    let first = null, last = null;
    for (let i = 0; i < times.length; i++) {
      const wave = historicalModelValue(hourly, "wave_height", i);
      const sea = historicalModelValue(hourly, "sea_level_height_msl", i);
      if (wave === null || sea === null) continue;
      const sum = wave + sea;
      sums.push(sum);
      const epoch = Date.parse(`${times[i].slice(0, 16)}:00Z`);
      const key = dayKey(epoch, place.timezone || "Europe/London");
      byDay.set(key, Math.max(byDay.get(key) ?? -Infinity, sum));
      first ??= times[i];
      last = times[i];
    }
    sums.sort((a, b) => a - b);
    const dailyMaxima = [...byDay.values()].sort((a, b) => a - b);
    return {
      sums, p98: percentile(sums, 0.98), dailyMaxima,
      returnLevels: Object.fromEntries([5, 2].map(rate => [rate, percentile(dailyMaxima, 1 - rate / 365.2425)])),
      first: first ? first.slice(0, 10) : null, last: last ? last.slice(0, 10) : null
    };
  }

  function sunriseWindowProbabilities(times, cloudHourly, daily, timezone) {
    const members = Object.fromEntries(["cloud_cover_low", "cloud_cover_mid", "cloud_cover_high"].map(variable => [variable, memberSeries(cloudHourly, variable)]));
    const count = Math.min(...Object.values(members).map(rows => rows.length));
    const events = [...(daily.sunrise || []), ...(daily.sunset || [])].filter(Boolean).map(pseudoUtc);
    return times.map((time, timeIndex) => {
      const epoch = pseudoUtc(time);
      if (!events.some(event => epoch >= event - 3600000 && epoch < event + 3600000)) return null;
      let eligible = 0, met = 0;
      for (let member = 0; member < count; member++) {
        const low = members.cloud_cover_low[member][timeIndex];
        const mid = members.cloud_cover_mid[member][timeIndex];
        const high = members.cloud_cover_high[member][timeIndex];
        if (![low, mid, high].every(Number.isFinite)) continue;
        eligible++;
        if (low < LIMITS.lowCloud && mid >= LIMITS.midHighMin && mid <= LIMITS.midHighMax && high >= LIMITS.midHighMin && high <= LIMITS.midHighMax) met++;
      }
      return eligible ? 100 * met / eligible : null;
    });
  }

  function makeLegend(hasMarine) {
    legend.className = hasMarine ? "chart-legend chart-legend-deal" : "chart-legend";
    legend.replaceChildren();
    const items = CONDITIONS.map(item => ({group: item.key, color: item.color, label: item.key}));
    if (hasMarine) items.push({group: "Total water level", marine: true, label: "Sea level (blue for NE–SE wind) · sea + wave sum >98th percentile"});
    for (const item of items) {
      const button = document.createElement("button");
      button.className = "legend-item";
      button.type = "button";
      button.dataset.group = item.group;
      button.setAttribute("aria-pressed", "true");
      const swatch = document.createElement("span");
      swatch.className = item.marine ? "legend-marine-swatch" : "legend-swatch";
      if (item.color) swatch.style.background = item.color;
      const label = document.createElement("span");
      label.textContent = item.label;
      button.append(swatch, label);
      button.addEventListener("click", () => {
        if (!chartState) return;
        const visible = button.getAttribute("aria-pressed") !== "true";
        const indices = chartState.data.reduce((found, trace, index) => {
          if (trace.legendgroup === item.group) found.push(index);
          return found;
        }, []);
        Plotly.restyle(chartState, {visible: visible ? true : "legendonly"}, indices);
        button.setAttribute("aria-pressed", String(visible));
        button.classList.toggle("is-hidden", !visible);
      });
      legend.append(button);
    }
  }

  function addMarineFill(traces, times, sea, wave, total, p98) {
    const styles = [];
    for (let i = 0; i < times.length - 1; i++) {
      const values = [sea[i], sea[i + 1], wave[i], wave[i + 1], total[i], total[i + 1]];
      if (!values.every(Number.isFinite)) { styles.push(null); continue; }
      styles.push((total[i] > p98 || total[i + 1] > p98) ? "red" : "gray");
    }
    for (let start = 0; start < styles.length;) {
      const style = styles[start];
      if (!style) { start++; continue; }
      let end = start + 1;
      while (end < styles.length && styles[end] === style) end++;
      const xs = times.slice(start, end + 1), low = sea.slice(start, end + 1), high = total.slice(start, end + 1);
      traces.push({type: "scatter", x: [...xs, ...xs.slice().reverse()], y: [...high, ...low.slice().reverse()], mode: "lines", line: {width: 0, color: "rgba(0,0,0,0)"}, fill: "toself", fillcolor: style === "red" ? "rgba(215,25,28,.5)" : "rgba(128,128,128,.5)", name: "Wave height contribution", legendgroup: "Total water level", showlegend: false, yaxis: "y2", hoverinfo: "skip"});
      start = end;
    }
  }

  function addMarineLines(traces, times, sea, wave, total, directions, dailyMaxima) {
    const styles = [];
    for (let i = 0; i < times.length - 1; i++) {
      if (![sea[i], sea[i + 1], total[i], total[i + 1]].every(Number.isFinite)) { styles.push(null); continue; }
      const compass = [nearestCompass(directions[i]), nearestCompass(directions[i + 1])];
      const easterly = compass.some(point => EASTERLY.has(point));
      styles.push(easterly ? "blue" : "black");
    }
    for (let start = 0; start < styles.length;) {
      const style = styles[start];
      if (!style) { start++; continue; }
      let end = start + 1;
      while (end < styles.length && styles[end] === style) end++;
      const xs = times.slice(start, end + 1);
      const customdata = xs.map((_, offset) => {
        const i = start + offset, sum = total[i];
        const rank = dailyMaxima.length ? `${dailyMaxima.length - upperBound(dailyMaxima, sum) + 1}/${dailyMaxima.length}` : "Unavailable";
        return [nearestCompass(directions[i]), wave[i], sum, rank];
      });
      traces.push({type: "scatter", x: xs, y: sea.slice(start, end + 1), customdata, mode: "lines", name: "Sea-level component", legendgroup: "Total water level", yaxis: "y2", line: {color: style === "blue" ? "#1565c0" : "#111111", width: style === "blue" ? 5 : 2.5}, connectgaps: false, showlegend: false, hovertemplate: "%{x|%a %-d %b %H%M}<br>Sea level: %{y:.2f} m<br>Wave height: %{customdata[1]:.2f} m<br>Sea + wave: %{customdata[2]:.2f} m<br>Sea Rank: %{customdata[3]}<br>Wind from: %{customdata[0]}<extra></extra>"});
      start = end;
    }
  }

  function viewBounds(timezone, times) {
    const now = Date.now();
    const current = localParts(now, timezone);
    const sixHour = String(Math.floor(Number(current.hour) / 6) * 6).padStart(2, "0");
    let start = `${current.year}-${current.month}-${current.day}T${sixHour}:00:00`;
    if (start < times[0]) start = times[0];
    const seven = localIso(now + 168 * 3600000, timezone);
    const dayAnchor = new Date(Date.UTC(Number(current.year), Number(current.month) - 1, Number(current.day) + 3));
    const three = `${dayAnchor.toISOString().slice(0, 10)}T00:00:00`;
    return {start, end7: seven < times[times.length - 1] ? seven : times[times.length - 1], end3: three < times[times.length - 1] ? three : times[times.length - 1]};
  }

  async function loadPlace(place) {
    suggestions.classList.remove("open");
    input.value = labelFor(place);
    const requestId = ++activeLoad;
    const timezone = place.timezone || "Europe/London";
    const coords = {latitude: place.latitude, longitude: place.longitude, timezone};
    status.textContent = `Fetching the 7-day ECMWF ensemble for ${labelFor(place)}…`;
    chartTitle.textContent = `${labelFor(place)} Photographic Weather`;
    generatedLabel.textContent = "";
    runTimes.textContent = "";
    notes.textContent = "";
    try {
      const ensemblePromise = getJson(API.ensemble, {...coords, forecast_days: 8, models: "ecmwf_ifs025", hourly: "wind_gusts_10m,visibility,temperature_2m,snowfall,rain,cloud_cover_low,cloud_cover_mid,cloud_cover_high", wind_speed_unit: "mph", precipitation_unit: "mm"});
      const solarPromise = getJson(API.forecast, {...coords, forecast_days: 8, daily: "sunrise,sunset", hourly: "wind_direction_10m"});
      const runPromise = getJson(API.marineRun, {}).catch(() => null);
      const [ensemble, solar, runInfo] = await Promise.all([ensemblePromise, solarPromise, runPromise]);
      if (requestId !== activeLoad) return;
      const hourly = ensemble.hourly || {}, times = hourly.time || [];
      if (!times.length) throw new Error("ECMWF returned no forecast times for that place.");
      const grid = `${Number(ensemble.latitude).toFixed(4)}°, ${Number(ensemble.longitude).toFixed(4)}°`;
      const conditionValues = {};
      for (const condition of CONDITIONS.filter(item => item.variable)) conditionValues[condition.key] = probabilities(memberSeries(hourly, condition.variable), times.length, condition.test);
      conditionValues["Golden Hour"] = sunriseWindowProbabilities(times, hourly, solar.daily || {}, timezone);

      const forecast = solar.hourly || {};
      const directionByTime = new Map((forecast.time || []).map((time, index) => [time, forecast.wind_direction_10m?.[index] ?? null]));
      let marine = null;
      let marineNote = "";
      try {
        const marinePayload = await getJson(API.marine, {...coords, forecast_days: 8, hourly: "wave_height,sea_level_height_msl"});
        const mh = marinePayload.hourly || {}, marineTimes = mh.time || [];
        const waves = mh.wave_height || [], sea = mh.sea_level_height_msl || [];
        const distance = distanceKm(Number(place.latitude), Number(place.longitude), Number(marinePayload.latitude), Number(marinePayload.longitude));
        const paired = marineTimes.some((_, i) => Number.isFinite(waves[i]) && Number.isFinite(sea[i]));
        if (paired && distance <= MARINE_NEARBY_KM) {
          const histories = await fetchMarineHistory(place);
          marine = {times: marineTimes, waves, sea, totals: marineTimes.map((_, i) => Number.isFinite(waves[i]) && Number.isFinite(sea[i]) ? waves[i] + sea[i] : null), directions: marineTimes.map(time => directionByTime.get(time) ?? null), distance, grid: `${Number(marinePayload.latitude).toFixed(4)}°, ${Number(marinePayload.longitude).toFixed(4)}°`, ...histories};
        } else {
          marineNote = `Marine grid is ${distance.toFixed(1)} km away; the 10 km coastal limit was not met, so this chart has no sea or wave data.`;
        }
      } catch (error) {
        marineNote = `Marine data unavailable: ${error.message}`;
      }
      if (requestId !== activeLoad) return;
      drawChart(place, times, conditionValues, marine, grid, solar, runInfo, marineNote);
      status.textContent = marine ? `Forecast loaded for ${labelFor(place)}. Marine grid is ${marine.distance.toFixed(1)} km away.` : `Forecast loaded for ${labelFor(place)}.`;
    } catch (error) {
      if (requestId === activeLoad) status.textContent = `Could not load forecast: ${error.message}`;
    }
  }

  function drawChart(place, times, eventData, marine, ensembleGrid, solar, runInfo, marineNote) {
    const timezone = place.timezone || "Europe/London";
    const now = Date.now();
    generatedLabel.textContent = `Generated ${new Intl.DateTimeFormat("en-GB", {timeZone: timezone, weekday: "short", day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit", hourCycle: "h23"}).format(new Date(now))}`;
    const bounds = viewBounds(timezone, times);
    const ticks = times.filter(time => Number(time.slice(11, 13)) % 6 === 0);
    const traces = [];
    const returnLevels = marine ? marine.returnLevels : {};

    // Filled wave-height contribution is placed before the weather bars.
    if (marine && Number.isFinite(marine.p98)) addMarineFill(traces, marine.times, marine.sea, marine.waves, marine.totals, marine.p98);

    const forecastEpochs = times.map(pseudoUtc);
    const barWidth = 45 * 60 * 1000;
    for (let index = 0; index < times.length; index++) {
      const bars = CONDITIONS.map(condition => ({condition, value: eventData[condition.key]?.[index]}))
        .filter(item => item.value !== null && item.value !== undefined && Number.isFinite(item.value))
        .sort((a, b) => b.value - a.value);
      for (const {condition, value} of bars) {
        traces.push({type: "bar", x: [times[index]], y: [value], width: [barWidth], name: condition.key, legendgroup: condition.key, showlegend: false, marker: {color: condition.color, opacity: 0.78, line: {width: 0}}, hovertemplate: "%{x|%a %-d %b %H%M}<br>%{y:.0f}%<extra>${condition.key}</extra>"});
      }
    }
    if (marine) addMarineLines(traces, marine.times, marine.sea, marine.waves, marine.totals, marine.directions, marine.dailyMaxima);

    const returnColors = {5: "#D97706", 2: "#C62828"};
    const shapes = [], annotations = [];
    if (marine) {
      for (const rate of [5, 2]) {
        const level = returnLevels[rate];
        if (!Number.isFinite(level)) continue;
        shapes.push({type: "line", xref: "paper", x0: 0, x1: 1, yref: "y2", y0: level, y1: level, line: {color: returnColors[rate], width: 1.2, dash: "dash"}, layer: "above"});
        annotations.push({xref: "paper", x: 0.99, yref: "y2", y: level, xanchor: "right", yanchor: "bottom", text: `${rate}/year: ${level.toFixed(2)} m`, showarrow: false, font: {family: "Figtree", size: 10, color: returnColors[rate]}, bgcolor: "rgba(255,255,255,.82)", borderpad: 2});
      }
    }

    const layout = {
      autosize: true, barmode: "overlay", bargap: 0, hovermode: "closest", showlegend: false,
      margin: {b: 145, l: 55, r: marine ? 60 : 20, t: 12}, font: {family: "Figtree", size: 13, color: "#17212b"},
      xaxis: {type: "date", title: "Local date and time", tickmode: "array", tickvals: ticks, ticktext: ticks.map(weekdayLabel), tickangle: -90, range: [bounds.start, bounds.end7], automargin: true},
      yaxis: {title: "Weather % Chance", range: [0, 100], ticksuffix: "%", tick0: 0, dtick: 20, showgrid: true, layer: "above traces", zeroline: true},
      shapes, annotations, template: "plotly_white", paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)"
    };
    if (marine) {
      const values = [...marine.sea, ...marine.totals].filter(Number.isFinite);
      const maxLevel = Math.max(4.2, ...values.map(value => value + 0.2), ...Object.values(returnLevels).filter(Number.isFinite).map(value => value + 0.2));
      const minLevel = values.length ? Math.min(0, Math.floor(Math.min(...values)) - 0.2) : 0;
      layout.yaxis2 = {title: "Sea Height + Waves (m)", overlaying: "y", side: "right", range: [minLevel, maxLevel], tick0: 0, dtick: 1, showgrid: false, zeroline: false};
    }

    makeLegend(Boolean(marine));
    chartState = document.querySelector("#chart");
    Plotly.react(chartState, traces, layout, {responsive: true, displaylogo: false});
    rangeSelect.value = "7";
    rangeSelect.onchange = () => Plotly.relayout(chartState, {"xaxis.range": [bounds.start, rangeSelect.value === "3" ? bounds.end3 : bounds.end7]});

    const modelTime = runInfo?.reference_time ? `ECMWF IFS 0.25 ensemble: ${runInfo.reference_time} UTC.` : "ECMWF IFS 0.25 ensemble initialization time unavailable.";
    const coordinates = [`ECMWF ensemble grid: ${ensembleGrid}.`];
    if (marine) coordinates.push(`Marine grid: ${marine.grid}.`);
    runTimes.textContent = `Forecast initialization times (UTC) — ${modelTime}`;
    const historyText = marine
      ? `Historical sea + wave sums: ${marine.sums.length.toLocaleString()} hourly values from ${marine.first || "unavailable"} to ${marine.last || "unavailable"}; ${marine.dailyMaxima.length.toLocaleString()} local daily maxima for Sea Rank. Dashed lines show daily-maximum levels exceeded about 5/year (${Number.isFinite(returnLevels[5]) ? returnLevels[5].toFixed(2) : "unavailable"} m) and 2/year (${Number.isFinite(returnLevels[2]) ? returnLevels[2].toFixed(2) : "unavailable"} m).`
      : "";
    const marineText = marine
      ? `The ${labelFor(place)} marine plot combines sea_level_height_msl and wave_height. The semi-transparent wave fill turns red above the historical 98th percentile of hourly sea + wave sums (${Number.isFinite(marine.p98) ? marine.p98.toFixed(2) : "unavailable"} m). Hover Sea Rank compares each forecast sum with historical daily maxima; rank 1 is highest.`
      : marineNote;
    notes.textContent = [coordinates.join(" "), `Atmospheric probabilities use ECMWF IFS 0.25° ensemble members. Wind >${LIMITS.windMph} mph; Mist/Fog visibility <1 km; Frost temperature <0°C; snowfall >${LIMITS.snowCm} cm; heavy rain >${LIMITS.rainMm} mm/h. Golden Hour uses low cloud <${LIMITS.lowCloud}% and mid/high cloud ${LIMITS.midHighMin}–${LIMITS.midHighMax}% in two-hour windows around sunrise and sunset.`, historyText, marineText].filter(Boolean).join(" ");
  }
})();
