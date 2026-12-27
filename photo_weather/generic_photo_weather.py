#!/usr/bin/env python3
"""Build the self-contained browser location-search page generic_photo_weather.html."""
from __future__ import annotations

import base64
from pathlib import Path

from plotly.offline import get_plotlyjs

from deal_photo_weather import FONT_FILE, TITLE_FONT_FILE

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = PROJECT_DIR / "generic_photo_weather.html"


def main() -> None:
    plotly_js = get_plotlyjs()
    app_js = (PROJECT_DIR / "generic_photo_weather.js").read_text(encoding="utf-8")
    font_regular = base64.b64encode(FONT_FILE.read_bytes()).decode("ascii")
    font_black = base64.b64encode(TITLE_FONT_FILE.read_bytes()).decode("ascii")
    document = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Generic Photo Weather</title><style>
@font-face{font-family:Figtree;src:url(data:font/ttf;base64,__FONT_REGULAR__) format('truetype');font-style:normal;font-weight:600;font-display:swap}
@font-face{font-family:FigtreeBlack;src:url(data:font/ttf;base64,__FONT_BLACK__) format('truetype');font-style:normal;font-weight:900;font-display:swap}
*{box-sizing:border-box}body{margin:0;padding:8px;color:#17212b;font:600 13px Figtree,sans-serif;overflow-x:hidden}
.chart-header{display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);align-items:center;gap:8px;padding:0 8px;min-height:38px}
.search-wrap{position:relative;justify-self:start;width:min(100%,250px);z-index:5}.search-row{display:flex;gap:5px;align-items:center}
#location-search{width:100%;min-width:0;padding:6px 8px;border:1px solid #aeb9c2;border-radius:5px;color:#17212b;background:#fff;font:inherit;font-size:.82rem}
#search-button{padding:6px 9px;border:1px solid #aeb9c2;border-radius:5px;background:#f7f9fa;color:#17212b;font:inherit;cursor:pointer}
.suggestions{display:none;position:absolute;top:calc(100% + 3px);left:0;right:0;max-height:260px;overflow:auto;background:#fff;border:1px solid #b8c1c9;border-radius:5px;box-shadow:0 5px 18px #0002}
.suggestions.open{display:block}.suggestion{display:block;width:100%;padding:8px 10px;border:0;border-bottom:1px solid #e7ebee;background:#fff;text-align:left;color:#17212b;font:inherit;font-size:.82rem;cursor:pointer}.suggestion:hover,.suggestion:focus{background:#eef5fa}
.chart-title{margin:0;text-align:center;white-space:nowrap;font:900 clamp(.78rem,3vw,1.125rem)/1.15 FigtreeBlack,sans-serif}
.header-right{justify-self:end;display:flex;align-items:center;gap:8px}.generated-label{white-space:nowrap;color:#59636b;font-size:clamp(.55rem,1.8vw,.72rem)}
#forecast-range{font:inherit;font-size:.75rem;color:#17212b;background:#fff;border:1px solid #b8c1c9;border-radius:4px;padding:4px 6px}
#status{margin:3px 8px 0;min-height:1.4em;color:#52616c;font-size:.82rem}#chart{width:100%;min-height:360px}.chart-legend{display:flex;flex-wrap:wrap;justify-content:space-between;gap:4px 18px;width:100%;padding:0 8px;margin:-26px 0 14px;overflow-x:auto}
.chart-legend-deal{display:grid;grid-template-columns:repeat(4,minmax(0,1fr))}.chart-legend-deal .legend-item[data-group="Total water level"]{grid-column:span 2}
.legend-item{display:flex;align-items:center;gap:8px;min-width:0;padding:4px 0;border:0;background:transparent;color:#17212b;font:inherit;font-size:clamp(.68rem,2.1vw,.9rem);white-space:nowrap;cursor:pointer}.legend-item.is-hidden{opacity:.4;text-decoration:line-through}
.legend-swatch{display:inline-block;flex:0 0 12px;width:12px;height:12px;border-radius:1px}.legend-marine-swatch{display:inline-block;flex:0 0 20px;width:20px;height:12px;background:linear-gradient(to bottom,transparent 38%,#111 38% 54%,transparent 54%) 0 0/4px 12px no-repeat,linear-gradient(to bottom,transparent 38%,#1565c0 38% 54%,transparent 54%) 4px 0/5px 12px no-repeat,linear-gradient(to bottom,transparent 22%,rgba(215,25,28,.5) 22% 80%,transparent 80%) 9px 0/6px 12px no-repeat,linear-gradient(to bottom,transparent 22%,rgba(128,128,128,.5) 22% 80%,transparent 80%) 15px 0/5px 12px no-repeat}
#run-times,#notes{padding:0 8px;line-height:1.5;color:#43515c}#run-times{margin:.6rem 0;color:#17212b;font-size:.92rem}#notes{font-size:.84rem}
@media(max-width:700px){.chart-header{grid-template-columns:1fr auto;row-gap:5px}.search-wrap{grid-column:1;grid-row:1;width:min(100%,260px)}.chart-title{grid-column:1/-1;grid-row:2;justify-self:center}.header-right{grid-column:2;grid-row:1;gap:4px}.generated-label{font-size:.58rem}}
@media(max-width:420px){.chart-legend{gap:4px 10px}.legend-item{gap:5px}.chart-legend-deal{grid-template-columns:repeat(2,minmax(0,1fr))}.chart-legend-deal .legend-item[data-group="Total water level"]{grid-column:span 2}}
</style><script>__PLOTLY_JS__</script></head><body>
<header class="chart-header"><div class="search-wrap"><div class="search-row"><input id="location-search" type="search" autocomplete="off" placeholder="Search a town or postcode" aria-label="Search for a location"><button id="search-button" type="button">Search</button></div><div id="suggestions" class="suggestions" role="listbox"></div></div><h1 id="chart-title" class="chart-title">Photo Weather</h1><div class="header-right"><select id="forecast-range" aria-label="Forecast range"><option value="3">3 days (including today)</option><option value="7" selected>7 days</option></select><span id="generated" class="generated-label"></span></div></header>
<div id="status">Search for a location and choose a result to load its forecast.</div><div id="chart"></div><div id="chart-legend" class="chart-legend" aria-label="Photo weather legend"></div><p id="run-times"></p><p id="notes"></p>
<script>__APP_JS__</script></body></html>"""
    document = (
        document.replace("__PLOTLY_JS__", plotly_js)
        .replace("__APP_JS__", app_js)
        .replace("__FONT_REGULAR__", font_regular)
        .replace("__FONT_BLACK__", font_black)
    )
    OUTPUT_FILE.write_text(document, encoding="utf-8")
    print(f"Wrote {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
