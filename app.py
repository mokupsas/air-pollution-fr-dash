"""Prancūzijos miestų oro taršos švieslentė (Dash).

Paleidimas lokaliai:  ../.venv/bin/python app.py   →  http://localhost:8050
Serveryje (Render):   gunicorn app:server
Duomenys: data/fr_daily.csv (sugeneruota ../data/prepare_fr.py → ../data/clean_fr.py),
          data/forecasts.pkl.gz (precompute_forecasts.py), data/meta.json (../data/benchmark_parallel.py)
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from dash import ALL, Dash, Input, Output, ctx, dash_table, dcc, html, no_update
from plotly.subplots import make_subplots

import forecast as F

# ---------------------------------------------------------------- duomenys
HERE = os.path.dirname(os.path.abspath(__file__))
DF = pd.read_csv(os.path.join(HERE, "data", "fr_daily.csv"), parse_dates=["Date"])
DF = DF[DF["Date"] >= "2019-01-01"]
F.set_data(DF)
F.load_precomputed(os.path.join(HERE, "data", "forecasts.pkl.gz"))
_meta_path = os.path.join(HERE, "data", "meta.json")
META = json.load(open(_meta_path, encoding="utf-8")) if os.path.exists(_meta_path) else None

CITIES = sorted(DF["City"].unique())
DATA_END = DF["Date"].max()
YEARS = sorted(int(y) for y in DF["Year"].unique())
POLL = {"API": "API (bendras indeksas)", "pm25": "PM2.5", "pm10": "PM10", "no2": "NO₂",
        "o3": "O₃", "so2": "SO₂", "co": "CO"}
POLL_SHORT = {"API": "API", "pm25": "PM2.5", "pm10": "PM10", "no2": "NO₂", "o3": "O₃",
              "so2": "SO₂", "co": "CO"}
WEATHER = {"temperature": "Temperatūra", "humidity": "Drėgmė", "pressure": "Slėgis",
           "wind-speed": "Vėjo greitis", "wind-gust": "Vėjo gūsiai", "dew": "Rasos taškas"}
MONTHS = ["Sau", "Vas", "Kov", "Bal", "Geg", "Bir", "Lie", "Rgp", "Rgs", "Spa", "Lap", "Gru"]
MONTHS_FULL = ["sausis", "vasaris", "kovas", "balandis", "gegužė", "birželis", "liepa",
               "rugpjūtis", "rugsėjis", "spalis", "lapkritis", "gruodis"]
WDAYS = ["Pr", "An", "Tr", "Kt", "Pn", "Št", "Sk"]
WDAYS_FULL = ["pirmadienis", "antradienis", "trečiadienis", "ketvirtadienis", "penktadienis",
              "šeštadienis", "sekmadienis"]
WDAYS_INS = [w[:-2] + "iais" for w in WDAYS_FULL]  # „ketvirtadieniais“
MONTHS_ACC = ["sausį", "vasarį", "kovą", "balandį", "gegužę", "birželį", "liepą", "rugpjūtį", "rugsėjį",
              "spalį", "lapkritį", "gruodį"]

# Miestų koordinatės (žemėlapiui)
CITY_XY = {
    "Amiens": (49.894, 2.296), "Besançon": (47.238, 6.024), "Bordeaux": (44.838, -0.579),
    "Caen": (49.183, -0.370), "Clermont-Ferrand": (45.778, 3.087), "Dijon": (47.322, 5.041),
    "Grenoble": (45.188, 5.724), "Lille": (50.629, 3.057), "Limoges": (45.834, 1.261),
    "Lyon": (45.764, 4.836), "Marseille": (43.296, 5.370), "Metz": (49.119, 6.176),
    "Montpellier": (43.611, 3.877), "Nancy": (48.692, 6.184), "Nantes": (47.218, -1.554),
    "Nice": (43.710, 7.262), "Nîmes": (43.837, 4.360), "Orléans": (47.903, 1.909),
    "Paris": (48.857, 2.352), "Perpignan": (42.699, 2.895), "Rennes": (48.117, -1.678),
    "Rouen": (49.443, 1.099), "Saint-Étienne": (45.440, 4.387), "Strasbourg": (48.573, 7.752),
    "Toulon": (43.124, 5.928), "Toulouse": (43.605, 1.444), "Tours": (47.394, 0.685),
}

# US EPA AQI kategorijos (WAQI reikšmės yra US EPA AQI sub-indeksai, ne koncentracijos).
# Spalvos – sušvelnintos oficialios EPA spalvos (ta pati atspalvių tvarka), kad būtų įskaitomos šviesiame fone.
AQI_EDGES = [50, 100, 150, 200, 300]
AQI_CATS = [
    ("Gera", "0–50", "#3BB273", "Oro kokybė gera, tinka bet kokia veikla lauke."),
    ("Vidutinė", "51–100", "#F2C14E", "Priimtina; labai jautriems žmonėms verta riboti ilgą intensyvų krūvį lauke."),
    ("Nesveika jautriems", "101–150", "#F28C38",
     "Vaikams, vyresniems ir sergantiems astma ar širdies ligomis verta mažinti intensyvų krūvį lauke."),
    ("Nesveika", "151–200", "#E5484D", "Visiems riboti ilgą ar intensyvų buvimą lauke."),
    ("Labai nesveika", "201–300", "#8E4EC6", "Vengti veiklos lauke."),
    ("Pavojinga", "301+", "#7E0023", "Likti patalpose."),
]
# tolydi skalė vidurkių šilumos žemėlapiams (AQI 0 → 200)
AQI_SCALE = [[0, "#3BB273"], [0.25, "#F2C14E"], [0.5, "#F28C38"], [0.75, "#E5484D"], [1, "#8E4EC6"]]
LOCKDOWN = ("03-17", "05-11")  # pirmasis COVID-19 karantinas Prancūzijoje 2020-03-17 – 2020-05-11

# ---------------------------------------------------------------- grafikų stilius
ACCENT = "#0055A4"   # pagrindinė (Prancūzijos vėliavos mėlyna): linijos, paryškinimai
BAR = "#A9C1E0"      # įprasti stulpeliai
HILITE = "#0055A4"   # paryškintas stulpelis (didžiausias / pasirinktas)
TEAL = "#0D9488"     # antra serija
MUTED = "#94A3B8"
MODEL_COL = {"model": ACCENT, "expost": TEAL, "uni": "#4F46E5", "naive": MUTED, "snaive": "#64748B"}
pio.templates["lt"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, system-ui, -apple-system, Segoe UI, sans-serif", size=13, color="#1F2937"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=["#0055A4", "#0D9488", "#4F46E5", "#5B9BD5", "#64748B", "#94A3B8", "#1F2937"],
    xaxis=dict(gridcolor="#E5E7EB", zeroline=False), yaxis=dict(gridcolor="#E5E7EB", zeroline=False),
    margin=dict(l=50, r=20, t=50, b=40), title=dict(font=dict(size=15), x=0.01),
    hoverlabel=dict(font_size=12), legend=dict(orientation="h", y=-0.15),
))
pio.templates.default = "plotly_white+lt"
GRAPH_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def graph(id_, height=380):
    return dcc.Graph(id=id_, config=GRAPH_CFG, style={"height": f"{height}px"})


def card(children, cls=""):
    return html.Div(children, className=f"card {cls}")


def empty_fig(msg):
    f = go.Figure()
    f.add_annotation(text=msg, showarrow=False, font=dict(size=14, color=MUTED), x=0.5, y=0.5,
                     xref="paper", yref="paper")
    f.update_xaxes(visible=False)
    f.update_yaxes(visible=False)
    return f


def table(df, cols, fmt_right=True):
    return dash_table.DataTable(
        data=df.to_dict("records"), columns=[{"name": cols.get(c, c), "id": c} for c in df.columns],
        style_cell={"fontFamily": "inherit", "padding": "6px 10px", "textAlign": "right" if fmt_right else "left",
                    "fontSize": 13},
        style_cell_conditional=[{"if": {"column_id": df.columns[0]}, "textAlign": "left"}],
        style_header={"fontWeight": "600", "backgroundColor": "#f1f5f9"}, style_as_list_view=True)


def subset(city, years):
    return DF[(DF["City"] == city) & DF["Year"].between(years[0], years[1])]


def fmt(x, d=1):
    return "–" if x is None or pd.isna(x) else f"{x:,.{d}f}".replace(",", " ")


def cat_idx(v):
    """AQI reikšmė(s) → kategorijos indeksas 0..5 (NaN lieka NaN)."""
    a = np.asarray(v, float)
    out = np.digitize(a, AQI_EDGES, right=True).astype(float)
    out[np.isnan(a)] = np.nan
    return out


def cat_of(v):
    return AQI_CATS[int(cat_idx([v])[0])]


def good_cities(years):
    """Miestai, kuriuose API patikimas (≥40 % PM2.5 duomenų) – kitaip API dirbtinai mažas."""
    d = DF[DF["Year"].between(years[0], years[1])]
    c = d.groupby("City")["pm25"].count()
    return list(c[c >= 0.4 * c.max()].index)


def city_means(poll, years):
    """Miestų vidurkiai; rodomi tik miestai su ≥40 % duomenų. API atveju tikrinamas PM2.5 kiekis,
    nes be PM2.5 (dažniausiai lemiančio API) API būtų dirbtinai mažas."""
    d = DF[DF["Year"].between(years[0], years[1])]
    g = d.groupby("City").agg(mean=(poll, "mean"), count=("pm25" if poll == "API" else poll, "count"))
    return g[g["count"] >= 0.4 * g["count"].max()]


def cat_shares(values):
    """Dienų dalis (%) kiekvienoje AQI kategorijoje."""
    c = pd.Series(cat_idx(values)).dropna().value_counts(normalize=True) * 100
    return c.reindex(range(6), fill_value=0.0)


def add_cat_bands(fig, ymax):
    for i, (name, _, col, _) in enumerate(AQI_CATS):
        lo = 0 if i == 0 else AQI_EDGES[i - 1]
        hi = AQI_EDGES[i] if i < len(AQI_EDGES) else 500
        if lo > ymax:
            break
        fig.add_hrect(y0=lo, y1=min(hi, ymax), fillcolor=col, opacity=0.08, line_width=0, layer="below")
        fig.add_annotation(x=1, xref="paper", y=(lo + min(hi, ymax)) / 2, text=name, showarrow=False,
                           xanchor="right", font=dict(size=10, color="#64748b"))


# ---------------------------------------------------------------- išdėstymas (Bento)
app = Dash(__name__, title="Oro tarša Prancūzijoje", suppress_callback_exceptions=True)
server = app.server

# Skyriai (navigacija): (raktas, pavadinimas)
SECTIONS = [
    ("season", "Sezoniškumas"),
    ("forecast", "7 d. prognozė"),
    ("cities", "Miestų palyginimas"),
    ("tourist", "Turistams"),
    ("weather", "Orai ir tarša"),
    ("overview", "Tendencijos"),
    ("covid", "COVID-19 karantinas"),
    ("insights", "Klausimai ir išvados"),
    ("method", "Duomenys ir metodika"),
]
SECTION_TITLE = dict(SECTIONS)


def less_more(x, fem=True):
    """Procentinis skirtumas žodžiais: 12 → „12 % mažesnė“, -5 → „5 % didesnė“."""
    w = ("mažesnė" if x >= 0 else "didesnė") if fem else ("mažesnis" if x >= 0 else "didesnis")
    return f"{fmt(abs(x), 0)} % {w}"


def tile_head(title, sub=None, extra=None):
    return html.Div(className="tile-head", children=[
        html.Div([html.Div(title, className="tile-title"), html.Div(sub, className="tile-sub") if sub else None]),
        extra])


topbar = html.Header(className="topbar", children=[
    html.Div(className="logo", children=[
        html.Span(className="flag"),
        html.Div([html.Div("Oro tarša Prancūzijoje", className="logo-t"),
                  html.Div(f"{len(CITIES)} miestai, {YEARS[0]}–{YEARS[-1]} m. ir 7 dienų prognozė",
                           className="logo-s")]),
    ]),
    html.Div(className="filters", children=[
        html.Div(className="flt flt-city", children=[
            html.Label("Miestas"), dcc.Dropdown(id="city", options=CITIES, value="Paris", clearable=False)]),
        html.Div(className="flt flt-poll", children=[
            html.Label("Teršalas"), dcc.Dropdown(id="poll", options=[{"label": v, "value": k} for k, v in POLL.items()],
                                                 value="API", clearable=False)]),
        html.Div(className="flt flt-years", children=[
            html.Label("Metai"),
            dcc.RangeSlider(id="years", min=YEARS[0], max=YEARS[-1], step=1, value=[YEARS[0], YEARS[-1]],
                            marks={y: f"’{str(y)[2:]}" for y in YEARS}, allowCross=False,
                            allow_direct_input=False)]),
        html.Div(id="coverage", className="cov-chip"),
    ]),
])

aqi_legend = html.Div(className="legend", children=[
    html.Span([html.Span(className="dot", style={"background": col}), name])
    for name, _, col, _ in AQI_CATS[:5]])

hero = html.Section(className="bento", children=[
    html.Div(className="tile t-map", children=[
        html.Div(id="map_head"),
        dcc.Graph(id="map", config={"displayModeBar": False, "scrollZoom": False}, className="map-graph",
                  style={"height": "440px"}),
        aqi_legend,
    ]),
    html.Div(id="now", className="tile t-now"),
    html.Div(id="clean", className="tile t-clean"),
    html.Div(className="tile t-month", children=[
        html.Div(id="month_head"),
        dcc.Graph(id="month_bar", config={"displayModeBar": False}, style={"height": "230px"})]),
    html.Div(id="week", className="tile t-week"),
])

nav = html.Nav(className="nav", children=[
    html.Button(lbl, id={"type": "nav", "index": k}, n_clicks=0, className="nav-tile")
    for k, lbl in SECTIONS])

app.layout = html.Div(className="page", children=[
    dcc.Store(id="section", data="season"),
    topbar,
    hero,
    nav,
    html.Section(className="tile t-section", children=[
        html.Div(id="sec_head", className="sec-head"),
        dcc.Loading(html.Div(id="content", className="content"), type="dot", color=ACCENT),
    ]),
])


# ---------------------------------------------------------------- bendri callback'ai
@app.callback(Output("coverage", "children"), Output("coverage", "className"),
              Input("city", "value"), Input("poll", "value"), Input("years", "value"))
def header(city, poll, years):
    d = subset(city, years)
    cov = d[poll].notna().mean() * 100 if len(d) else 0
    cls = "ok" if cov >= 80 else ("warn" if cov >= 40 else "bad")
    txt = f"{cov:.0f} % dienų su {POLL_SHORT[poll]}"
    if cov < 40:
        txt += " (nepatikima)"
    return txt, f"cov-chip {cls}"


@app.callback(Output("section", "data"), Input({"type": "nav", "index": ALL}, "n_clicks"),
              prevent_initial_call=True)
def choose_section(clicks):
    if not ctx.triggered_id or not any(clicks):
        return no_update
    return ctx.triggered_id["index"]


@app.callback(Output({"type": "nav", "index": ALL}, "className"), Input("section", "data"))
def nav_active(sec):
    return ["nav-tile active" if o["id"]["index"] == sec else "nav-tile" for o in ctx.outputs_list]


@app.callback(Output("city", "value"), Input("map", "clickData"), prevent_initial_call=True)
def map_click(click):
    try:
        return click["points"][0]["customdata"][0]
    except (TypeError, KeyError, IndexError):
        return no_update


# ---------------------------------------------------------------- Bento plytelės
def latest_values(poll):
    """Paskutinė kiekvieno miesto reikšmė per paskutines 3 duomenų dienas."""
    d = DF[DF["Date"] > DATA_END - pd.Timedelta(days=3)].dropna(subset=[poll]).sort_values("Date")
    return d.groupby("City").last()


def reliable_cities(poll):
    """Miestai, kurių paskutinių 2 metų duomenys patikimi (žr. city_means)."""
    return set(city_means(poll, [YEARS[-1] - 1, YEARS[-1]]).index)


@app.callback(Output("map", "figure"), Output("map_head", "children"),
              Input("city", "value"), Input("poll", "value"))
def map_tile(city, poll):
    lv = latest_values(poll)
    names = list(CITY_XY)
    vals = [lv[poll].get(c, np.nan) for c in names]
    cols = [cat_of(v)[2] if pd.notna(v) else "#CBD5E1" for v in vals]
    hov = [f"<b>{c}</b><br>{POLL_SHORT[poll]} {fmt(v, 0)}, {cat_of(v)[0].lower()}" if pd.notna(v) else f"<b>{c}</b><br>nėra duomenų"
           for c, v in zip(names, vals)]
    f = go.Figure()
    f.add_scattergeo(lat=[CITY_XY[c][0] for c in names], lon=[CITY_XY[c][1] for c in names], mode="markers",
                     marker=dict(size=14, color=cols, line=dict(color="white", width=2)),
                     customdata=[[c] for c in names], hovertext=hov, hoverinfo="text")
    v = lv[poll].get(city, np.nan)
    f.add_scattergeo(lat=[CITY_XY[city][0]], lon=[CITY_XY[city][1]], mode="markers+text",
                     marker=dict(size=26, color="rgba(0,0,0,0)", line=dict(color=ACCENT, width=3)),
                     text=[f"<b>  {city} {fmt(v, 0)}</b>"], textposition="middle right",
                     textfont=dict(color=ACCENT, size=13), customdata=[[city]], hoverinfo="skip")
    f.update_geos(projection_type="mercator", lonaxis_range=[-5.3, 9.9], lataxis_range=[41.2, 51.3],
                  showland=True, landcolor="#FFFFFF", showocean=True, oceancolor="#EEF3F9",
                  showcountries=True, countrycolor="#CBD5E1", showcoastlines=True, coastlinecolor="#B8C4D4",
                  showlakes=False, showframe=False, bgcolor="rgba(0,0,0,0)", resolution=50)
    f.update_layout(margin=dict(l=0, r=0, t=0, b=0), showlegend=False, dragmode=False,
                    hoverlabel=dict(bgcolor="white"))
    head = tile_head("Oro kokybė Prancūzijos miestuose",
                     f"{POLL_SHORT[poll]}, {DATA_END:%Y-%m-%d}. Spustelėjus miestą, jis pasirenkamas.")
    return f, head


@app.callback(Output("now", "children"), Output("clean", "children"),
              Input("city", "value"), Input("poll", "value"))
def now_tiles(city, poll):
    p = POLL_SHORT[poll]
    lv = latest_values(poll)
    if city in lv.index:
        v, dt = lv.loc[city, poll], lv.loc[city, "Date"]
        name, _, col, advice = cat_of(v)
        dom = POLL_SHORT.get(lv.loc[city, "API_main"], "") if poll == "API" else None
        now = [tile_head(f"{city}, naujausi duomenys", f"{dt:%Y-%m-%d}", html.Span(className="dot big", style={"background": col})),
               html.Div(className="big-num", children=[html.Span(fmt(v, 0)), html.Span(name, className="big-cat", style={"color": col})]),
               html.Div(className="tile-text", children=[
                   html.Div(f"Daugiausia lemia {dom}" if dom else p, className="tile-strong"), advice])]
    else:
        s = DF[DF["City"] == city].dropna(subset=[poll])
        last = f"paskutiniai duomenys {s['Date'].max():%Y-%m-%d}" if len(s) else "duomenų nėra"
        now = [tile_head(f"{city}, naujausi duomenys"),
               html.Div("–", className="big-num"), html.Div(f"Šiam miestui {p} reikšmės nėra ({last}).", className="tile-text")]

    ok = lv[lv.index.isin(reliable_cities(poll))].dropna(subset=[poll])
    if len(ok):
        best, worst = ok[poll].idxmin(), ok[poll].idxmax()
        bv = ok.loc[best, poll]
        name, _, col, _ = cat_of(bv)
        clean = [tile_head("Švariausias miestas", f"{p}, {DATA_END:%Y-%m-%d}", html.Span(className="dot big", style={"background": col})),
                 html.Div(className="big-num", children=[html.Span(fmt(bv, 0)), html.Span(best, className="big-cat")]),
                 html.Div(className="tile-text", children=[
                     html.Div(name, className="tile-strong", style={"color": col}),
                     f"Taršiausias tą dieną buvo {worst} ({fmt(ok.loc[worst, poll], 0)}). "
                     f"Lyginta {len(ok)} miestų, kuriuose pakanka duomenų."])]
    else:
        clean = [tile_head("Švariausias miestas"), html.Div("Nėra duomenų", className="tile-text")]
    return now, clean


@app.callback(Output("month_bar", "figure"), Output("month_head", "children"),
              Input("city", "value"), Input("poll", "value"), Input("years", "value"))
def month_tile(city, poll, years):
    d = subset(city, years)
    bym = d.groupby("Month")[poll].mean().reindex(range(1, 13))
    if bym.isna().all():
        return empty_fig("Nėra duomenų"), tile_head(f"{POLL_SHORT[poll]} pagal mėnesį")
    mx = bym.idxmax()
    f = go.Figure(go.Bar(x=list(range(12)), y=bym.values,
                         marker_color=[HILITE if m == mx else BAR for m in bym.index],
                         customdata=MONTHS_FULL, hovertemplate="%{customdata}: %{y:.0f}<extra></extra>"))
    f.update_layout(margin=dict(l=30, r=6, t=6, b=26), bargap=0.35, showlegend=False)
    f.update_xaxes(tickvals=list(range(12)), ticktext=[m[:3] for m in MONTHS], showgrid=False)
    head = tile_head(f"Blogiausias mėnuo: {MONTHS_FULL[mx - 1]} ({fmt(bym.max(), 0)})",
                     f"Vidutinis {POLL_SHORT[poll]} pagal mėnesį, {city}, {years[0]}–{years[1]} m.")
    return f, head


@app.callback(Output("week", "children"), Input("city", "value"), Input("poll", "value"))
def week_tile(city, poll):
    r = F.forecast(city, poll)
    head = tile_head("7 dienų prognozė", f"{city}, {POLL_SHORT[poll]}")
    if r is None:
        return [head, html.Div("Šiam miestui ir teršalui duomenų per mažai prognozei (reikia ≥400 dienų).",
                               className="tile-text")]
    fc, hist = r["forecast"], r["history"]
    prev = hist.dropna().iloc[-1]
    today = pd.Timestamp.today().normalize()
    rows = []
    for _, row in fc.iterrows():
        v = row["forecast"]
        name, _, col, _ = cat_of(v)
        arrow = "↑" if v > prev + 0.5 else ("↓" if v < prev - 0.5 else "→")
        state = "today" if row["date"] == today else ("past" if row["date"] < today else "")
        rows.append(html.Div(className=f"fc-row {state}", title=f"80 % intervalas: {fmt(row['lo'], 0)}–{fmt(row['hi'], 0)}", children=[
            html.Div([html.Span(WDAYS[row["date"].weekday()], className="fc-d"),
                      html.Span(f"{row['date']:%m-%d}", className="fc-date"),
                      html.Span("šiandien" if state == "today" else ("praėjo" if state == "past" else ""),
                                className="fc-tag")]),
            html.Span(className="dot", style={"background": col}),
            html.Span(fmt(v, 0), className="fc-v"),
            html.Span(arrow, className="fc-arrow")]))
        prev = v
    mt = mae_table(r)
    foot = html.Div(className="tile-text small", children=[
        f"Prognozė nuo {r['last']:%Y-%m-%d}. Backtesting per paskutines 365 d.: vidutinė paklaida (MAE) "
        f"{fmt(mt.loc[1, 'model'])} po 1 d. ir {fmt(mt.loc[7, 'model'])} po 7 d. Naivi prognozė „kaip šiandien“ "
        f"klysta atitinkamai {fmt(mt.loc[1, 'naive'])} ir {fmt(mt.loc[7, 'naive'])}."])
    return [head, html.Div(rows, className="fc-list"),
            dcc.Graph(figure=week_spark(hist, fc), config={"displayModeBar": False, "staticPlot": False},
                      className="fc-spark", style={"height": "170px"}),
            foot]


def week_spark(hist, fc):
    """Mini grafikas: paskutinės 30 d. faktinės reikšmės + 7 d. prognozė su 80 % intervalu."""
    h = hist.dropna().iloc[-21:]
    x_fc = [h.index[-1]] + list(fc["date"])
    f = go.Figure()
    f.add_scatter(x=list(fc["date"]) + list(fc["date"])[::-1], y=list(fc["hi"]) + list(fc["lo"])[::-1],
                  fill="toself", fillcolor="rgba(0,85,164,0.12)", line=dict(width=0), mode="lines", hoverinfo="skip")
    f.add_scatter(x=h.index, y=h.values, mode="lines", line=dict(color="#1F2937", width=1.6),
                  hovertemplate="%{x|%m-%d}: %{y:.0f}<extra>faktas</extra>")
    f.add_scatter(x=x_fc, y=[h.values[-1]] + list(fc["forecast"]), mode="lines+markers",
                  line=dict(color=ACCENT, width=2.2, dash="dot"),
                  marker=dict(size=[0] + [6] * len(fc), color=[ACCENT] + [cat_of(v)[2] for v in fc["forecast"]],
                              line=dict(color="white", width=1)),
                  hovertemplate="%{x|%m-%d}: %{y:.0f}<extra>prognozė</extra>")
    f.add_vline(x=h.index[-1], line=dict(color="#CBD5E1", width=1, dash="dash"))
    f.update_layout(margin=dict(l=26, r=4, t=4, b=20), showlegend=False, hovermode="closest")
    f.update_xaxes(showgrid=False, tickformat="%m-%d", nticks=4, tickfont=dict(size=10))
    f.update_yaxes(gridcolor="#EEF1F5", tickfont=dict(size=10), nticks=5, rangemode="tozero")
    return f


# ---------------------------------------------------------------- skyriaus antraštė: klausimas + atsakymas
def section_answer(sec, city, poll, years):
    p = POLL_SHORT[poll]
    d = subset(city, years)
    if sec in ("season", "overview", "weather", "cities") and d[poll].notna().sum() < 60:
        return f"{city}: per mažai {p} duomenų pasirinktais metais."
    if sec == "season":
        bym, byw = d.groupby("Month")[poll].mean(), d.groupby("Weekday")[poll].mean()
        return (f"{city} {p} didžiausias {MONTHS_ACC[bym.idxmax() - 1]} (vidutiniškai {fmt(bym.max(), 0)}), "
                f"mažiausias {MONTHS_ACC[bym.idxmin() - 1]} ({fmt(bym.min(), 0)}). Iš savaitės dienų blogiausias "
                f"{WDAYS_FULL[byw.idxmax()]} ({fmt(byw.max(), 0)}).")
    if sec == "cities":
        allc = city_means(poll, years).sort_values("mean", ascending=False)
        pos = f"{city} užima {list(allc.index).index(city) + 1} vietą iš {len(allc)} (1 = taršiausias)." \
            if city in allc.index else f"{city} nevertinamas, nes per mažai duomenų."
        return (f"{years[0]}–{years[1]} m. mažiausias vidutinis {p} buvo {allc.index[-1]} "
                f"({fmt(allc['mean'].iloc[-1], 0)}), didžiausias {allc.index[0]} ({fmt(allc['mean'].iloc[0], 0)}). {pos}")
    if sec == "tourist":
        da = d.dropna(subset=["API"])
        if len(da) < 300:
            return f"{city}: per mažai API duomenų."
        gm = da.groupby("Month")["API"].apply(lambda v: (v <= 50).mean() * 100)
        return (f"Daugiausia gerų oro dienų {city} būna {MONTHS_ACC[gm.idxmax() - 1]}: {fmt(gm.max(), 0)} % dienų "
                f"API ≤ 50. Mažiausiai {MONTHS_ACC[gm.idxmin() - 1]} ({fmt(gm.min(), 0)} %).")
    if sec == "weather":
        cors = {}
        for k, v in WEATHER.items():
            ok = d[[poll, k]].dropna()
            if len(ok) >= 60:
                cors[v] = ok[poll].corr(ok[k], method="spearman")
        if not cors:
            return "Per mažai duomenų."
        k = max(cors, key=lambda x: abs(cors[x]))
        return (f"Stipriausias ryšys su {p}: {k.lower()} (Spearman ρ = {cors[k]:+.2f}). "
                f"{'Kai jis didesnis, tarša paprastai didesnė' if cors[k] > 0 else 'Kai jis didesnis, tarša paprastai mažesnė'}. "
                "Koreliacija nereiškia priežastinio ryšio.")
    if sec == "overview":
        by = d.groupby("Year")[poll].agg(["mean", "count"])
        by = by[by["count"] >= 300]
        if len(by) < 2:
            return f"{city} {p} vidurkis {fmt(d[poll].mean(), 0)}."
        y0, y1 = by.index[0], by.index[-1]
        ch = (by.loc[y1, "mean"] / by.loc[y0, "mean"] - 1) * 100
        return (f"{y0} m. vidutinis {city} {p} buvo {fmt(by.loc[y0, 'mean'], 0)}, {y1} m. {fmt(by.loc[y1, 'mean'], 0)} "
                f"({ch:+.0f} %). Taršiausi metai {by['mean'].idxmax()}, švariausi {by['mean'].idxmin()} "
                "(tik metai su ≥300 dienų duomenų).")
    if sec == "forecast":
        r = F.forecast(city, poll)
        if r is None:
            return "Šiam miestui ir teršalui duomenų per mažai prognozei."
        mt = mae_table(r)
        g = (1 - mt["model"] / mt["naive"]) * 100
        gu = (1 - mt["model"] / mt["uni"]) * 100
        return (f"Backtesting per paskutines 365 d.: daugiamačio modelio MAE vidutiniškai {less_more(g.mean())} nei "
                f"naivios prognozės „kaip šiandien“ ir {less_more(gu.mean())} nei vienmačio modelio.")
    if sec == "covid":
        ct = covid_change(poll)
        if city not in ct.index or pd.isna(ct.loc[city, "chg19"]):
            return f"{city}: per mažai {p} duomenų 2019–2020 m. karantino laikotarpiu."
        v = ct.loc[city, "chg19"]
        return (f"Per 2020 m. karantiną {city} {p} buvo {less_more(-v, fem=False)} nei tuo pačiu 2019 m. laikotarpiu. "
                f"Visų miestų mediana: {ct['chg19'].median():+.0f} %.")
    if sec == "insights":
        return f"Atsakymai perskaičiuojami pagal viršuje pasirinktą miestą ({city}), teršalą ({p}) ir metus ({years[0]}–{years[1]})."
    return "Iš kur duomenys, kaip jie apdoroti ir kaip patikrinta prognozė."


@app.callback(Output("sec_head", "children"), Input("section", "data"), Input("city", "value"),
              Input("poll", "value"), Input("years", "value"))
def sec_head(sec, city, poll, years):
    return [html.H2(SECTION_TITLE[sec]), html.P(section_answer(sec, city, poll, years), className="answer")]


@app.callback(Output("content", "children"), Input("section", "data"))
def render_tab(tab):
    if tab == "overview":
        return [html.Div(id="kpis", className="kpis"),
                card(graph("ts", 420)),
                html.Div(className="grid2", children=[card(graph("yearly")), card(graph("cats_year"))]),
                html.Div(className="grid2", children=[
                    card(graph("dominant", 300)),
                    card([html.H3("Aprašomoji statistika pagal metus"), html.Div(id="desc_table")])])]
    if tab == "season":
        return [card(graph("calendar", 300)),
                card(graph("heat", 420)),
                html.Div(className="grid2", children=[card(graph("by_month")), card(graph("by_wday"))]),
                html.Div(className="grid2", children=[card(graph("box_month")), card(graph("year_month"))])]
    if tab == "cities":
        return [card(graph("rank", 560)),
                card([html.Label("Palyginti miestus", className="ctl-label"),
                      dcc.Dropdown(id="cmp_cities", options=CITIES, multi=True,
                                   value=["Paris", "Lyon", "Marseille"]),
                      graph("cmp_line", 420)])]
    if tab == "weather":
        return [html.Div(className="grid2", children=[
                    card(graph("corr")),
                    card([html.Label("Orų kintamasis", className="ctl-label"),
                          dcc.Dropdown(id="wvar", options=[{"label": v, "value": k} for k, v in WEATHER.items()],
                                       value="temperature", clearable=False),
                          graph("scatter", 340)])]),
                card(graph("season_weather", 400))]
    if tab == "forecast":
        return [html.Div(id="fc_note", className="note"),
                card(graph("fc", 420)),
                html.Div(className="grid2", children=[card(graph("bt_mae")), card(graph("bt_line"))]),
                card([html.H3("Backtesting metrikos (paskutiniai 365 d.)"),
                      html.Div(className="row-ctl", children=[
                          html.Span("Horizontas:", className="ctl-inline"),
                          dcc.RadioItems(id="bt_h", options=[{"label": "vid. 1–7 d.", "value": 0}] +
                                         [{"label": f"{h} d.", "value": h} for h in range(1, 8)],
                                         value=0, inline=True, className="radio")]),
                      html.Div(id="bt_table"),
                      html.P("MAE, RMSE ir MdAE pateikti AQI vienetais, MAPE, sMAPE ir MAAPE procentais. MASE < 1 "
                             "reiškia, kad modelis geresnis už naivią prognozę „kaip vakar“ mokymo duomenyse. "
                             "Ex-post naudoja faktinius ateities orus, todėl jo įvertis optimistinis.",
                             className="hint")]),
                html.Div(className="grid2", children=[card(graph("importance")), card(graph("components", 420))])]
    if tab == "tourist":
        return [html.Div(className="note", children=[
                    html.B("Turizmo informacijos centrui. "),
                    "Kada ir kur keliauti, kad oro kokybė būtų geriausia. Šiame skyriuje visada naudojamas bendras "
                    "indeksas API (US EPA AQI kategorijos), nepriklausomai nuo viršuje pasirinkto teršalo."]),
                card(graph("tour_city", 380)),
                card([html.Label("Kelionės mėnuo", className="ctl-label"),
                      dcc.Dropdown(id="tour_month", options=[{"label": m.capitalize(), "value": i + 1}
                                                             for i, m in enumerate(MONTHS_FULL)],
                                   value=(DATA_END.month % 12) + 1, clearable=False, style={"maxWidth": "260px"}),
                      graph("tour_rank", 620)]),
                card(graph("tour_heat", 640))]
    if tab == "covid":
        return [html.Div(className="note", children=[
                    "Pirmasis Prancūzijos karantinas truko nuo 2020-03-17 iki 2020-05-11. Lyginamas tas pats "
                    "kalendorinis laikotarpis 2020 m., 2019 m. (prieš pandemiją) ir 2021–2025 m. vidurkis. "
                    "Skirtumą lemia ir orai, todėl žemiau pateiktas orų palyginimas."]),
                card(graph("covid_line", 420)),
                html.Div(className="grid2", children=[card(graph("covid_summary", 380)),
                                                      card([html.H3("Orai karantino laikotarpiu"),
                                                            html.Div(id="covid_weather")])]),
                card(graph("covid_cities", 620))]
    if tab == "method":
        return [html.Div(id="method")]
    return [html.Div(id="insights")]


# ---------------------------------------------------------------- 1. Apžvalga
@app.callback(Output("kpis", "children"), Output("ts", "figure"), Output("yearly", "figure"),
              Output("cats_year", "figure"), Output("dominant", "figure"), Output("desc_table", "children"),
              Input("city", "value"), Input("poll", "value"), Input("years", "value"))
def overview(city, poll, years):
    d = subset(city, years)
    s = d.set_index("Date")[poll].dropna()
    if s.empty:
        e = empty_fig("Nėra duomenų")
        return [], e, e, e, e, None
    bym = d.groupby("Month")[poll].mean()
    byw = d.groupby("Weekday")[poll].mean()
    sh = cat_shares(s.values)
    kpis = [
        ("Vidurkis", fmt(s.mean(), 0), f"{POLL_SHORT[poll]}, {years[0]}–{years[1]}"),
        ("Didžiausia reikšmė", fmt(s.max(), 0), f"{s.idxmax():%Y-%m-%d}"),
        ("Taršiausias mėnuo", MONTHS_FULL[bym.idxmax() - 1].capitalize(), f"vidurkis {fmt(bym.max(), 0)}"),
        ("Taršiausia savaitės diena", WDAYS_FULL[byw.idxmax()].capitalize(), f"vidurkis {fmt(byw.max(), 0)}"),
        ("Geros oro kokybės dienos", f"{fmt(sh[0], 0)} %", f"nesveikų (>100): {fmt(sh[2:].sum(), 1)} %"),
    ]
    kpis = [html.Div(className="kpi", children=[html.Div(t, className="kpi-t"), html.Div(v, className="kpi-v"),
                                                 html.Div(sub, className="kpi-s")]) for t, v, sub in kpis]

    ts = go.Figure()
    ts.add_scatter(x=s.index, y=s.values, mode="lines", name="Dienos reikšmė",
                   line=dict(color="#C9D8EC", width=1))
    ts.add_scatter(x=s.index, y=s.rolling(30, min_periods=10).mean(), mode="lines",
                   name="30 d. slenkantis vidurkis", line=dict(color=ACCENT, width=2.5))
    ts.add_annotation(x=s.idxmax(), y=s.max(), text=f"Didžiausia: {s.max():.0f} ({s.idxmax():%Y-%m-%d})",
                      showarrow=True, arrowhead=0, ax=0, ay=-26, font=dict(size=11, color="#1F2937"))
    ts.update_layout(title=f"{POLL_SHORT[poll]} {city}: dienos reikšmės ir 30 d. vidurkis", hovermode="x unified")
    ts.update_xaxes(rangeslider=dict(visible=True, thickness=0.06),
                    rangeselector=dict(x=1, xanchor="right", y=1.02, yanchor="bottom", buttons=[dict(count=1, label="1 mėn", step="month", stepmode="backward"),
                                                dict(count=6, label="6 mėn", step="month", stepmode="backward"),
                                                dict(count=1, label="Šie metai", step="year", stepmode="todate"),
                                                dict(count=1, label="1 m", step="year", stepmode="backward"),
                                                dict(step="all", label="Visi")]))

    by_year = d.groupby("Year")[poll].mean()
    yr = go.Figure(go.Bar(x=by_year.index.astype(str), y=by_year.values, marker_color=ACCENT,
                          text=[fmt(v, 0) for v in by_year.values], textposition="outside"))
    yr.update_layout(title=f"Metinis {POLL_SHORT[poll]} vidurkis", yaxis_title=POLL_SHORT[poll])
    if len(by_year) and by_year.index.max() == DATA_END.year:
        yr.add_annotation(text=f"{DATA_END.year} m. duomenys iki {DATA_END:%m-%d}", x=1, y=1.08, xref="paper",
                          yref="paper", showarrow=False, font=dict(size=11, color=MUTED), xanchor="right")

    cy = d.dropna(subset=[poll]).groupby("Year")[poll].apply(lambda v: cat_shares(v.values)).unstack()
    cyf = go.Figure()
    for i, (name, rng, col, _) in enumerate(AQI_CATS):
        if i in cy.columns and cy[i].sum() > 0:
            cyf.add_bar(x=cy.index.astype(str), y=cy[i], name=f"{name} ({rng})", marker_color=col,
                        hovertemplate="%{x}: %{y:.1f} %<extra>" + name + "</extra>")
    cyf.update_layout(barmode="stack", title="Dienų dalis pagal AQI kategoriją, %",
                      yaxis=dict(range=[0, 100], ticksuffix=" %"), legend=dict(font=dict(size=11)))

    dom = (d["API_main"].value_counts(normalize=True) * 100).sort_values()
    dom = dom[dom >= 0.5]
    dom.index = [POLL_SHORT.get(i, i) for i in dom.index]
    pie = go.Figure(go.Bar(x=dom.values, y=dom.index, orientation="h", text=[f"{v:.0f} %" for v in dom.values],
                           textposition="outside", marker_color=[HILITE if v == dom.max() else BAR for v in dom.values],
                           hovertemplate="%{y}: %{x:.1f} %<extra></extra>"))
    pie.update_layout(title="Kuris teršalas lemia API, % dienų", xaxis=dict(ticksuffix=" %", range=[0, 110]),
                      margin=dict(l=60))

    desc = d.groupby("Year")[poll].describe().reset_index()
    desc = desc[desc["count"] > 0]
    desc["Year"] = desc["Year"].astype(str)
    desc["count"] = desc["count"].astype(int)
    desc = desc.round(1)
    tbl = table(desc, {"Year": "Metai", "count": "Dienų", "mean": "Vidurkis", "std": "Std", "min": "Min",
                       "25%": "Q1", "50%": "Mediana", "75%": "Q3", "max": "Max"})
    return kpis, ts, yr, cyf, pie, tbl


# ---------------------------------------------------------------- 2. Sezoniškumas
def calendar_fig(s, city, poll):
    """Kalendorinis šilumos žemėlapis (kaip kurso calplot): savaitė × savaitės diena, kiekvieni metai atskirai."""
    years = sorted(s.index.year.unique())
    fig = make_subplots(rows=len(years), cols=1, vertical_spacing=0.25 / max(len(years), 1),
                        subplot_titles=[str(y) for y in years])
    n = len(AQI_CATS)
    scale = []
    for i, (_, _, col, _) in enumerate(AQI_CATS):
        scale += [[i / n, col], [(i + 1) / n, col]]
    month_ticks = None
    for r, y in enumerate(years, start=1):
        days = pd.date_range(f"{y}-01-01", f"{y}-12-31", freq="D")
        v = s.reindex(days)
        off = days[0].weekday()
        week = (days.dayofyear - 1 + off) // 7
        z = np.full((7, 53), np.nan)
        val = np.full((7, 53), np.nan)
        txt = np.full((7, 53), "", dtype=object)
        z[days.weekday, week] = cat_idx(v.values)
        val[days.weekday, week] = v.values
        txt[days.weekday, week] = [f"{dd:%Y-%m-%d}" for dd in days]
        fig.add_trace(go.Heatmap(
            z=z, customdata=np.dstack([val, txt]), zmin=-0.5, zmax=n - 0.5, colorscale=scale,
            xgap=2, ygap=2, showscale=(r == 1),
            colorbar=dict(tickvals=list(range(n)), ticktext=[c[0] for c in AQI_CATS], len=1, y=0.5,
                          yanchor="middle", thickness=10, tickfont=dict(size=10)),
            hovertemplate="%{customdata[1]}: %{customdata[0]:.0f}<extra></extra>"), row=r, col=1)
        if month_ticks is None:
            ms = pd.date_range(f"{y}-01-01", periods=12, freq="MS")
            month_ticks = ((ms.dayofyear - 1 + off) // 7).tolist()
        fig.update_yaxes(tickvals=list(range(7)), ticktext=WDAYS, autorange="reversed", showgrid=False,
                         tickfont=dict(size=9), row=r, col=1)
        fig.update_xaxes(tickvals=month_ticks, ticktext=MONTHS, showgrid=False, tickfont=dict(size=10),
                         range=[-0.5, 52.5], row=r, col=1)
    fig.update_layout(title=f"Kiekvienos dienos {POLL_SHORT[poll]} kategorija, {city} "
                            f"(rodomi paskutiniai {len(years)} m.; ankstesnius pasirinkite slankikliu „Metai“)",
                      height=110 * len(years) + 90, margin=dict(t=70, b=20))
    fig.update_annotations(font_size=12, x=0, xanchor="left")
    return fig


@app.callback(Output("calendar", "figure"), Output("calendar", "style"),
              Output("heat", "figure"), Output("by_month", "figure"), Output("by_wday", "figure"),
              Output("box_month", "figure"), Output("year_month", "figure"),
              Input("city", "value"), Input("poll", "value"), Input("years", "value"))
def season(city, poll, years):
    d = subset(city, years)
    if d[poll].notna().sum() == 0:
        e = empty_fig("Nėra duomenų")
        return e, {"height": "300px"}, e, e, e, e, e
    s = d.set_index("Date")[poll]
    cal = calendar_fig(s[s.index.year >= max(years[0], years[1] - 1)], city, poll)
    cal_style = {"height": f"{cal.layout.height}px"}

    pv = d.pivot_table(index="Weekday", columns="Month", values=poll, aggfunc="mean").reindex(
        index=range(7), columns=range(1, 13))
    heat = go.Figure(go.Heatmap(z=pv.values, x=MONTHS, y=WDAYS, colorscale=AQI_SCALE, zmin=0, zmax=200,
                                text=np.round(pv.values, 1), texttemplate="%{text}", xgap=2, ygap=2,
                                hovertemplate="%{y}, %{x}: %{z:.1f}<extra></extra>",
                                colorbar=dict(title=POLL_SHORT[poll], thickness=10)))
    heat.update_layout(title=f"Vidutinis {POLL_SHORT[poll]} pagal mėnesį ir savaitės dieną")
    heat.update_yaxes(autorange="reversed")

    bym = d.groupby("Month")[poll].mean().reindex(range(1, 13))
    m = go.Figure(go.Bar(x=MONTHS, y=bym.values, text=[fmt(v, 0) for v in bym.values], textposition="outside",
                         marker_color=[HILITE if v == bym.max() else BAR for v in bym.values]))
    m.update_layout(title=f"Blogiausias mėnuo: {MONTHS_FULL[int(bym.idxmax()) - 1]}", yaxis_title=POLL_SHORT[poll])

    byw = d.groupby("Weekday")[poll].mean().reindex(range(7))
    w = go.Figure(go.Bar(x=WDAYS, y=byw.values, text=[fmt(v) for v in byw.values], textposition="outside",
                         marker_color=[HILITE if v == byw.max() else BAR for v in byw.values]))
    lo, hi = np.nanmin(byw.values), np.nanmax(byw.values)
    w.update_yaxes(range=[lo - (hi - lo) * 1.5, hi + (hi - lo) * 0.8] if hi > lo else None)
    w.update_layout(title=f"Blogiausia savaitės diena: {WDAYS_FULL[int(byw.idxmax())]}", yaxis_title=POLL_SHORT[poll])

    box = go.Figure()
    for i in range(1, 13):
        box.add_box(y=d.loc[d["Month"] == i, poll], name=MONTHS[i - 1], marker_color=ACCENT,
                    boxpoints=False, line_width=1.2)
    box.update_layout(title="Dienos reikšmių sklaida kiekvieną mėnesį", showlegend=False, yaxis_title=POLL_SHORT[poll])

    ym = d.pivot_table(index="Year", columns="Month", values=poll, aggfunc="mean").reindex(columns=range(1, 13))
    ymf = go.Figure(go.Heatmap(z=ym.values, x=MONTHS, y=ym.index.astype(str), colorscale=AQI_SCALE, zmin=0, zmax=200,
                               xgap=2, ygap=2, hovertemplate="%{y} %{x}: %{z:.0f}<extra></extra>",
                               colorbar=dict(title=POLL_SHORT[poll], thickness=10)))
    ymf.update_layout(title="Mėnesių vidurkiai pagal metus")
    ymf.update_yaxes(autorange="reversed", type="category")
    return cal, cal_style, heat, m, w, box, ymf


# ---------------------------------------------------------------- 3. Miestai
@app.callback(Output("rank", "figure"), Input("city", "value"), Input("poll", "value"), Input("years", "value"))
def rank(city, poll, years):
    g = city_means(poll, years).sort_values("mean")
    if g.empty:
        return empty_fig("Nėra duomenų")
    f = go.Figure(go.Bar(x=g["mean"], y=g.index, orientation="h", text=[fmt(v, 0) for v in g["mean"]],
                         textposition="outside",
                         marker_color=[HILITE if c == city else BAR for c in g.index]))
    f.update_layout(title=f"Vidutinis {POLL_SHORT[poll]} {years[0]}–{years[1]} m. "
                          f"(rodomi miestai, kuriuose yra ≥40 % {'PM2.5 ' if poll == 'API' else ''}duomenų)",
                    xaxis_title=POLL_SHORT[poll], margin=dict(l=120))
    return f


@app.callback(Output("cmp_line", "figure"), Input("cmp_cities", "value"), Input("poll", "value"),
              Input("years", "value"))
def compare(cities, poll, years):
    if not cities:
        return empty_fig("Pasirinkite bent vieną miestą")
    f = go.Figure()
    for c in cities:
        s = subset(c, years).set_index("Date")[poll].resample("MS").mean()
        f.add_scatter(x=s.index, y=s.values, mode="lines", name=c)
    f.update_layout(title=f"Mėnesiniai {POLL_SHORT[poll]} vidurkiai", hovermode="x unified",
                    yaxis_title=POLL_SHORT[poll])
    return f


# ---------------------------------------------------------------- 4. Orai
@app.callback(Output("corr", "figure"), Output("season_weather", "figure"),
              Input("city", "value"), Input("poll", "value"), Input("years", "value"))
def weather(city, poll, years):
    d = subset(city, years)
    rows = []
    for k, v in WEATHER.items():
        ok = d[[poll, k]].dropna()
        if len(ok) >= 60:
            rows.append((v, ok[poll].corr(ok[k], method="spearman")))
    if not rows:
        e = empty_fig("Nėra duomenų")
        return e, e
    rows.sort(key=lambda r: r[1])
    c = go.Figure(go.Bar(x=[r[1] for r in rows], y=[r[0] for r in rows], orientation="h",
                         marker_color=[HILITE if r[1] > 0 else BAR for r in rows],
                         text=[f"{r[1]:+.2f}" for r in rows], textposition="outside"))
    c.update_layout(title=f"Spearman koreliacija su {POLL_SHORT[poll]}", xaxis=dict(range=[-1, 1]),
                    margin=dict(l=110))

    bym = d.groupby("Month")[[poll, "temperature"]].mean().reindex(range(1, 13))
    sw = go.Figure()
    sw.add_bar(x=MONTHS, y=bym[poll], name=POLL_SHORT[poll], marker_color=ACCENT, opacity=0.85)
    sw.add_scatter(x=MONTHS, y=bym["temperature"], name="Temperatūra", yaxis="y2", mode="lines+markers",
                   line=dict(color=TEAL, width=3))
    sw.update_layout(title=f"{POLL_SHORT[poll]} ir temperatūra pagal mėnesį",
                     yaxis=dict(title=POLL_SHORT[poll]),
                     yaxis2=dict(title="Temperatūra", overlaying="y", side="right", showgrid=False))
    return c, sw


@app.callback(Output("scatter", "figure"), Input("city", "value"), Input("poll", "value"),
              Input("years", "value"), Input("wvar", "value"))
def scatter(city, poll, years, wvar):
    d = subset(city, years)[[poll, wvar]].dropna()
    if len(d) < 30:
        return empty_fig("Per mažai duomenų")
    f = go.Figure()
    f.add_scatter(x=d[wvar], y=d[poll], mode="markers", name="Dienos",
                  marker=dict(size=5, color=ACCENT, opacity=0.25))
    bins = pd.qcut(d[wvar], q=12, duplicates="drop")
    b = d.groupby(bins, observed=True).agg(x=(wvar, "median"), y=(poll, "median"))
    f.add_scatter(x=b["x"], y=b["y"], mode="lines+markers", name="Mediana pagal intervalus",
                  line=dict(color=HILITE, width=3))
    f.update_layout(title=f"{POLL_SHORT[poll]} ir {WEATHER[wvar].lower()}", xaxis_title=WEATHER[wvar],
                    yaxis_title=POLL_SHORT[poll], margin=dict(t=40))
    return f


# ---------------------------------------------------------------- 5. Prognozė
def mae_table(r):
    """MAE: eilutės – horizontas, stulpeliai – modeliai."""
    return r["metrics"].pivot(index="h", columns="model", values="MAE")


def decompose(s):
    """Adityvi dekompozicija (kaip Prophet komponentai kurso pavyzdyje): trendas + metinis + savaitinis."""
    s = s.asfreq("D").interpolate(limit=7)
    trend = s.rolling(365, center=True, min_periods=180).mean()
    det = s - trend
    doy = det.groupby(det.index.dayofyear).mean().reindex(range(1, 367))
    doy = pd.concat([doy.iloc[-15:], doy, doy.iloc[:15]]).rolling(31, center=True, min_periods=10).mean().iloc[15:-15]
    rest = det - doy.reindex(det.index.dayofyear).values
    week = rest.groupby(rest.index.weekday).mean().reindex(range(7))
    return trend, doy, week


@app.callback(Output("fc_note", "children"), Output("fc", "figure"),
              Output("bt_mae", "figure"), Output("bt_line", "figure"), Output("importance", "figure"),
              Output("components", "figure"),
              Input("city", "value"), Input("poll", "value"))
def forecast_tab(city, poll):
    r = F.forecast(city, poll)
    s_full = DF[DF["City"] == city].set_index("Date")[poll].dropna()
    comp = components_fig(s_full, poll) if len(s_full) > 730 else empty_fig("Per mažai duomenų dekompozicijai")
    if r is None:
        e = empty_fig("Per mažai duomenų prognozei")
        return "Šiam miestui ir teršalui duomenų per mažai (reikia ≥400 dienų).", e, e, e, e, comp
    hist, fc, bt = r["history"], r["forecast"], r["backtest"]
    mt = mae_table(r)
    gain = (1 - mt["model"] / mt["naive"]) * 100
    gain_u = (1 - mt["model"] / mt["uni"]) * 100
    note = [html.B("Modelis. "),
            "Kiekvienam horizontui (1–7 d.) apmokytas atskiras HistGradientBoosting modelis (ex-ante). "
            f"Požymiai: ankstesnės {POLL_SHORT[poll]} reikšmės ir slenkantys vidurkiai, kiti teršalai (PM2.5, PM10, "
            "NO₂, O₃), orai (temperatūra, drėgmė, slėgis, vėjas, rasos taškas) ir kalendorius. Visi jie žinomi "
            "prognozės dieną, todėl ateities orų prognozės nereikia. ",
            html.B("Backtesting. "),
            f"Apmokyta su duomenimis iki {r['split']:%Y-%m-%d}, patikrinta su paskutinėmis 365 d.; kiekviena diena "
            f"yra nauja prognozės pradžia. MAE vidutiniškai {less_more(gain.mean())} nei naivios prognozės "
            f"„kaip šiandien“ ir {less_more(gain_u.mean())} nei vienmačio modelio."]

    f = go.Figure()
    f.add_scatter(x=hist.index, y=hist.values, mode="lines", name="Faktinės reikšmės",
                  line=dict(color="#1F2937", width=2))
    f.add_scatter(x=list(fc["date"]) + list(fc["date"])[::-1], y=list(fc["hi"]) + list(fc["lo"])[::-1],
                  fill="toself", fillcolor="rgba(0,85,164,0.14)", line=dict(width=0), mode="lines",
                  name="80 % intervalas (iš backtesting paklaidų)", hoverinfo="skip")
    f.add_scatter(x=[hist.index[-1]] + list(fc["date"]), y=[hist.values[-1]] + list(fc["forecast"]),
                  mode="lines", name="Prognozė 7 d.", line=dict(color=ACCENT, width=3, dash="dot"),
                  hoverinfo="skip")
    f.add_scatter(x=fc["date"], y=fc["forecast"], mode="markers", name="Prognozės kategorija", showlegend=False,
                  marker=dict(size=12, color=[cat_of(v)[2] for v in fc["forecast"]], line=dict(color="#1F2937", width=1)),
                  customdata=[cat_of(v)[0] for v in fc["forecast"]],
                  hovertemplate="%{x|%Y-%m-%d}: %{y:.0f} (%{customdata})<extra>Prognozė</extra>")
    add_cat_bands(f, max(hist.max(), fc["hi"].max()) * 1.1)
    f.update_layout(title=f"{POLL_SHORT[poll]} prognozė 7 dienoms, {city} (fone AQI kategorijos)",
                    hovermode="x unified")

    m = go.Figure()
    for k, name in F.MODELS.items():
        m.add_scatter(x=mt.index, y=mt[k], mode="lines+markers", name=name,
                      line=dict(color=MODEL_COL[k], width=3 if k == "model" else 2,
                                dash="dash" if k == "expost" else None))
    m.update_layout(title="Paklaida (MAE) pagal prognozės horizontą", xaxis_title="Dienų į priekį",
                    yaxis_title="MAE", xaxis=dict(dtick=1), legend=dict(font=dict(size=11)))

    b = go.Figure()
    for h, col in [(1, ACCENT), (7, TEAL)]:
        g = bt[bt["h"] == h].sort_values("date")
        if h == 1:
            b.add_scatter(x=g["date"], y=g["actual"], mode="lines", name="Faktas", line=dict(color="#1F2937", width=1.5))
        b.add_scatter(x=g["date"], y=g["model"], mode="lines", name=f"Prognozė prieš {h} d.",
                      line=dict(color=col, width=1.5))
    b.update_layout(title="Backtesting: faktas ir prognozė", hovermode="x unified")

    imp = {h: {k: v for k, v in g.items() if pd.notna(v)} for h, g in r.get("importance", {}).items()}
    fi = go.Figure()
    for h, col in [(1, ACCENT), (7, TEAL)]:
        if h in imp:
            keys = list(F.GROUPS)
            fi.add_bar(y=[F.GROUPS[k] for k in keys], x=[imp[h].get(k, 0) for k in keys], orientation="h",
                       name=f"{h} d. į priekį", marker_color=col,
                       text=[f"{imp[h].get(k, 0):+.1f} %" for k in keys], textposition="outside")
    fi.update_layout(title="Požymių grupių svarba: kiek % padidėja MAE, sumaišius grupę", barmode="group",
                     margin=dict(l=170), xaxis_title="MAE padidėjimas, %")
    return note, f, m, b, fi, comp


def components_fig(s, poll):
    trend, doy, week = decompose(s)
    fig = make_subplots(rows=3, cols=1, vertical_spacing=0.13,
                        subplot_titles=["Trendas (365 d. centruotas vidurkis)", "Metinis sezoniškumas",
                                        "Savaitinis sezoniškumas"])
    fig.add_scatter(x=trend.index, y=trend.values, mode="lines", line=dict(color=ACCENT, width=2.5),
                    name="Trendas", row=1, col=1)
    x = pd.Timestamp("2020-01-01") + pd.to_timedelta(doy.index - 1, unit="D")
    fig.add_scatter(x=x, y=doy.values, mode="lines", line=dict(color=TEAL, width=2.5), name="Metinis",
                    row=2, col=1)
    fig.add_bar(x=WDAYS, y=week.values, marker_color=[HILITE if v == week.max() else BAR for v in week.values],
                name="Savaitinis", row=3, col=1)
    fig.update_xaxes(tickformat="%b", dtick="M1", row=2, col=1)
    fig.update_layout(title=f"{POLL_SHORT[poll]} komponentai (adityvi dekompozicija, visas laikotarpis)",
                      showlegend=False, margin=dict(t=80))
    fig.update_annotations(font_size=12)
    return fig


@app.callback(Output("bt_table", "children"), Input("city", "value"), Input("poll", "value"),
              Input("bt_h", "value"))
def bt_table(city, poll, h):
    r = F.forecast(city, poll)
    if r is None:
        return None
    mt = r["metrics"]
    g = mt if not h else mt[mt["h"] == h]
    t = g.groupby("model")[["MAE", "RMSE", "MdAE", "MASE", "MAPE", "sMAPE", "MAAPE"]].mean()
    t = t.reindex(list(F.MODELS)).round(2).reset_index()
    t["model"] = t["model"].map(F.MODELS)
    return table(t, {"model": "Modelis", "MAPE": "MAPE, %", "sMAPE": "sMAPE, %", "MAAPE": "MAAPE, %"})


# ---------------------------------------------------------------- 6. Turistui
@app.callback(Output("tour_city", "figure"), Output("tour_rank", "figure"),
              Output("tour_heat", "figure"),
              Input("city", "value"), Input("years", "value"), Input("tour_month", "value"))
def tourist(city, years, month):
    d = DF[DF["Year"].between(years[0], years[1])].dropna(subset=["API"])

    dc = d[d["City"] == city]
    cm = dc.groupby("Month")["API"].apply(lambda v: cat_shares(v.values)).unstack().reindex(range(1, 13))
    best = cm[0].idxmax() if len(cm.dropna()) else None
    fc = go.Figure()
    for i, (name, rng, col, _) in enumerate(AQI_CATS):
        if i in cm.columns and cm[i].sum() > 0:
            fc.add_bar(x=MONTHS, y=cm[i], name=name, marker_color=col,
                       hovertemplate="%{x}: %{y:.0f} %<extra>" + name + "</extra>")
    fc.update_layout(barmode="stack", yaxis=dict(range=[0, 100], ticksuffix=" %"),
                     title=f"{city}: dienų dalis pagal AQI kategoriją kiekvieną mėnesį"
                           + (f" (daugiausia gerų dienų: {MONTHS_FULL[best - 1]})" if best else ""))

    gc = good_cities(years)
    dm = d[(d["Month"] == month) & d["City"].isin(gc)]
    sh = dm.groupby("City")["API"].apply(lambda v: cat_shares(v.values)).unstack()
    sh = sh.sort_values([0, 1], ascending=True) if len(sh) else sh
    fr = go.Figure()
    for i, (name, rng, col, _) in enumerate(AQI_CATS):
        if i in sh.columns and sh[i].sum() > 0:
            fr.add_bar(y=sh.index, x=sh[i], name=name, orientation="h", marker_color=col,
                       hovertemplate="%{y}: %{x:.0f} %<extra>" + name + "</extra>")
    fr.update_layout(barmode="stack", xaxis=dict(range=[0, 100], ticksuffix=" %"), margin=dict(l=120),
                     title=f"Gerų oro dienų dalis {MONTHS_ACC[month - 1]}, viršuje švariausi miestai")
    fr.update_yaxes(ticktext=[f"<b>{c}</b>" if c == city else c for c in sh.index], tickvals=list(sh.index))

    hm = d[d["City"].isin(gc)].assign(good=lambda x: (x["API"] <= 50) * 100.0) \
        .pivot_table(index="City", columns="Month", values="good", aggfunc="mean").reindex(columns=range(1, 13))
    hm = hm.loc[hm.mean(axis=1).sort_values().index]
    fh = go.Figure(go.Heatmap(z=hm.values, x=MONTHS, y=hm.index, colorscale="RdYlGn", zmin=0, zmax=100,
                              text=np.round(hm.values).astype(int).astype(str), texttemplate="%{text}",
                              hovertemplate="%{y}, %{x}: %{z:.0f} % gerų dienų<extra></extra>",
                              colorbar=dict(title="Gerų dienų, %")))
    fh.update_layout(title="Gerų oro dienų (API ≤ 50) dalis pagal miestą ir mėnesį, %; viršuje švariausi",
                     margin=dict(l=120))
    return fc, fr, fh


# ---------------------------------------------------------------- 7. COVID-19
def period_mask(dates, year):
    a, b = (pd.Timestamp(f"{year}-{LOCKDOWN[0]}"), pd.Timestamp(f"{year}-{LOCKDOWN[1]}"))
    return (dates >= a) & (dates <= b)


def covid_change(poll):
    """Kiekvienam miestui: karantino laikotarpio vidurkis 2019, 2020, 2021–2025 ir pokytis %."""
    rows = []
    for c, g in DF.groupby("City"):
        v = {}
        for lab, yrs in [("2019", [2019]), ("2020", [2020]), ("base", range(2021, 2026))]:
            vals = pd.concat([g.loc[period_mask(g["Date"], y), poll] for y in yrs]).dropna()
            v[lab] = vals.mean() if len(vals) >= 25 * len(yrs) else np.nan
        rows.append({"City": c, **v})
    t = pd.DataFrame(rows).set_index("City")
    t["chg19"] = (t["2020"] / t["2019"] - 1) * 100
    t["chgb"] = (t["2020"] / t["base"] - 1) * 100
    return t


@app.callback(Output("covid_line", "figure"), Output("covid_summary", "figure"), Output("covid_weather", "children"),
              Output("covid_cities", "figure"), Input("city", "value"), Input("poll", "value"))
def covid(city, poll):
    g = DF[DF["City"] == city].set_index("Date")
    fl = go.Figure()
    styles = {2019: ("#94a3b8", "2019 (prieš pandemiją)"), 2020: (HILITE, "2020 (karantinas)")}
    for y in [2019, 2020]:
        s = g.loc[f"{y}-02-01":f"{y}-06-30", poll].rolling(7, min_periods=4, center=True).mean()
        x = s.index.map(lambda t: t.replace(year=2020))
        fl.add_scatter(x=x, y=s.values, mode="lines", name=styles[y][1], line=dict(color=styles[y][0], width=2.5))
    base = []
    for y in range(2021, 2026):
        s = g.loc[f"{y}-02-01":f"{y}-06-30", poll]
        base.append(pd.Series(s.values, index=s.index.map(lambda t: t.replace(year=2020))))
    if base:
        b = pd.concat(base, axis=1).mean(axis=1).sort_index().rolling(7, min_periods=4, center=True).mean()
        fl.add_scatter(x=b.index, y=b.values, mode="lines", name="2021–2025 vidurkis",
                       line=dict(color="#64748b", width=1.5, dash="dot"))
    fl.add_vrect(x0=f"2020-{LOCKDOWN[0]}", x1=f"2020-{LOCKDOWN[1]}", fillcolor="#E5E7EB", opacity=0.35,
                 line_width=0, annotation_text="Karantinas", annotation_position="top left")
    fl.update_layout(title=f"{POLL_SHORT[poll]} {city}: 2020 ir 2019 m. (7 d. slenkantis vidurkis)",
                     hovermode="x unified", xaxis=dict(tickformat="%b %d"))

    summ = []
    for p in ["no2", "pm25", "pm10", "o3"]:
        t = covid_change(p)
        summ.append((POLL_SHORT[p], t["chg19"].median(), t["chgb"].median(), t["chg19"].notna().sum()))
    fs = go.Figure()
    fs.add_bar(x=[s[0] for s in summ], y=[s[1] for s in summ], name="vs 2019", marker_color=ACCENT,
               text=[f"{s[1]:+.0f} %" for s in summ], textposition="outside")
    fs.add_bar(x=[s[0] for s in summ], y=[s[2] for s in summ], name="vs 2021–2025 vid.", marker_color=MUTED,
               text=[f"{s[2]:+.0f} %" for s in summ], textposition="outside")
    fs.update_layout(title="Pokytis karantino metu, visų miestų mediana, %", barmode="group",
                     yaxis=dict(ticksuffix=" %"))

    wrows = []
    for k in ["temperature", "wind-speed", "humidity", "pressure"]:
        v19 = g.loc[period_mask(g.index, 2019), k].mean()
        v20 = g.loc[period_mask(g.index, 2020), k].mean()
        wrows.append({"var": WEATHER[k], "y19": round(v19, 1), "y20": round(v20, 1), "d": round(v20 - v19, 1)})
    wt = table(pd.DataFrame(wrows), {"var": "Kintamasis", "y19": "2019", "y20": "2020", "d": "Skirtumas"})
    wt = [wt, html.P(f"{city}, {LOCKDOWN[0]}–{LOCKDOWN[1]} vidurkiai. Jei orai abiem metais panašūs, taršos "
                     "pokytį labiau lėmė sumažėjęs eismas ir veikla.", className="hint")]

    t = covid_change(poll).dropna(subset=["chg19"]).sort_values("chg19", ascending=False)
    fc = go.Figure(go.Bar(x=t["chg19"], y=t.index, orientation="h",
                          marker_color=[HILITE if c == city else (BAR if v < 0 else "#64748B")
                                        for c, v in zip(t.index, t["chg19"])],
                          text=[f"{v:+.0f} %" for v in t["chg19"]], textposition="outside"))
    fc.update_layout(title=f"{POLL_SHORT[poll]} pokytis karantino metu 2020 m., lyginant su 2019 m., pagal miestą",
                     xaxis=dict(ticksuffix=" %"), margin=dict(l=120))
    return fl, fs, wt, fc


# ---------------------------------------------------------------- 8. Klausimai ir išvados
def qa(n, q, a, sub=None):
    return html.Div(className="qa", children=[
        html.Div(str(n), className="qa-n"),
        html.Div([html.Div(q, className="qa-q"), html.Div(a, className="qa-a"),
                  html.Div(sub, className="qa-s") if sub else None]),
    ])


@app.callback(Output("insights", "children"), Input("city", "value"), Input("poll", "value"),
              Input("years", "value"))
def insights(city, poll, years):
    d = subset(city, years)
    p = POLL_SHORT[poll]
    if d[poll].notna().sum() < 60:
        return card(html.P("Per mažai duomenų išvadoms."))
    out = []
    bym = d.groupby("Month")[poll].mean()
    out.append(qa(1, f"Kuriais mėnesiais {city} {p} didžiausias ir mažiausias?",
                  f"Didžiausias {MONTHS_ACC[bym.idxmax() - 1]} (vidutiniškai {fmt(bym.max(), 0)}), mažiausias "
                  f"{MONTHS_ACC[bym.idxmin() - 1]} ({fmt(bym.min(), 0)}).",
                  f"Skirtumas {fmt((bym.max() / bym.min() - 1) * 100, 0)} %."))

    byw = d.groupby("Weekday")[poll].mean()
    wk, we = d.loc[d["Weekday"] < 5, poll].mean(), d.loc[d["Weekday"] >= 5, poll].mean()
    out.append(qa(2, f"Kuriomis savaitės dienomis {p} didžiausias?",
                  f"Didžiausias {WDAYS_INS[byw.idxmax()]} ({fmt(byw.max())}), mažiausias "
                  f"{WDAYS_INS[byw.idxmin()]} ({fmt(byw.min())}).",
                  f"Darbo dienų vidurkis {fmt(wk)}, savaitgalių {fmt(we)} ({(wk / we - 1) * 100:+.0f} %)."))

    pv = d.pivot_table(index="Weekday", columns="Month", values=poll, aggfunc="mean")
    st = pv.stack()
    (wd, mo) = st.idxmax()
    out.append(qa(3, "Koks mėnesio ir savaitės dienos derinys taršiausias?",
                  f"{MONTHS_FULL[mo - 1].capitalize()}, {WDAYS_FULL[wd]}: vidutiniškai {fmt(st.max(), 0)}.",
                  f"Švariausias derinys: {MONTHS_FULL[st.idxmin()[1] - 1]}, {WDAYS_FULL[st.idxmin()[0]]} "
                  f"({fmt(st.min(), 0)})."))

    by_year = d.groupby("Year")[poll].agg(["mean", "count"])
    full = by_year[by_year["count"] >= 300]
    if len(full) >= 2:
        y0, y1 = full.index[0], full.index[-1]
        ch = (full.loc[y1, "mean"] / full.loc[y0, "mean"] - 1) * 100
        out.append(qa(4, f"Ar {p} {city} mažėja per metus?",
                      f"{'Taip' if ch < 0 else 'Ne'}: {y0} m. vidurkis {fmt(full.loc[y0, 'mean'], 0)}, "
                      f"{y1} m. {fmt(full.loc[y1, 'mean'], 0)} ({ch:+.0f} %).",
                      f"Taršiausi metai {full['mean'].idxmax()}, švariausi {full['mean'].idxmin()} "
                      "(vertinami tik metai su ≥300 dienų duomenų)."))

    dom = d["API_main"].value_counts(normalize=True) * 100
    if len(dom):
        out.append(qa(5, f"Kuris teršalas dažniausiai lemia bendrą API {city}?",
                      f"{POLL_SHORT.get(dom.index[0], dom.index[0])}, {fmt(dom.iloc[0], 0)} % dienų.",
                      "Kiti: " + ", ".join(f"{POLL_SHORT.get(k, k)} {fmt(v, 0)} %" for k, v in dom.iloc[1:4].items() if v >= 0.5)))

    allc = city_means(poll, years).sort_values("mean", ascending=False)
    if city in allc.index:
        pos = list(allc.index).index(city) + 1
        out.append(qa(6, f"Kokią vietą {city} užima tarp Prancūzijos miestų pagal {p}?",
                      f"{pos} vieta iš {len(allc)} (1 = taršiausias).",
                      f"Taršiausias {allc.index[0]} ({fmt(allc['mean'].iloc[0], 0)}), švariausias "
                      f"{allc.index[-1]} ({fmt(allc['mean'].iloc[-1], 0)})."))

    cors = {}
    for k, v in WEATHER.items():
        ok = d[[poll, k]].dropna()
        if len(ok) >= 60:
            cors[v] = ok[poll].corr(ok[k], method="spearman")
    if cors:
        k = max(cors, key=lambda x: abs(cors[x]))
        out.append(qa(7, f"Kuris orų veiksnys labiausiai susijęs su {p}?",
                      f"{k} (Spearman ρ = {cors[k]:+.2f}): "
                      f"{'kai jis didesnis, tarša paprastai didesnė' if cors[k] > 0 else 'kai jis didesnis, tarša paprastai mažesnė'}."))

    s = d.set_index("Date")[poll].dropna()
    q90 = s.quantile(0.9)
    top = s[s >= q90]
    topm = top.groupby(top.index.month).size().sort_values(ascending=False)
    out.append(qa(8, "Kada dažniausiai pasitaiko pavojingiausios (10 % didžiausių) dienos?",
                  f"{MONTHS_FULL[topm.index[0] - 1].capitalize()}: {topm.iloc[0]} iš {len(top)} tokių dienų "
                  f"(riba ≥ {fmt(q90, 0)}).",
                  "Toliau: " + ", ".join(f"{MONTHS_FULL[m - 1]} {n}" for m, n in topm.iloc[1:3].items())))

    sh = cat_shares(s.values)
    out.append(qa(9, f"Kiek dienų {city} oro kokybė pagal {p} yra gera ir kiek nesveika?",
                  f"Gera (≤50) {fmt(sh[0], 0)} % dienų, vidutinė {fmt(sh[1], 0)} %, nesveika (>100) "
                  f"{fmt(sh[2:].sum(), 1)} %.",
                  "Pagal US EPA AQI kategorijas (WAQI reikšmės yra AQI sub-indeksai)."))

    da = d.dropna(subset=["API"])
    if len(da) > 300:
        gm = da.groupby("Month")["API"].apply(lambda v: (v <= 50).mean() * 100)
        out.append(qa(10, f"Kuriuo mėnesiu turistui geriausia aplankyti {city}?",
                      f"{MONTHS_FULL[gm.idxmax() - 1].capitalize()}: {fmt(gm.max(), 0)} % dienų oro kokybė gera "
                      f"(API ≤ 50).",
                      f"Blogiausias {MONTHS_FULL[gm.idxmin() - 1]} ({fmt(gm.min(), 0)} % gerų dienų)."))

    ct = covid_change(poll)
    if city in ct.index and pd.notna(ct.loc[city, "chg19"]):
        v = ct.loc[city]
        out.append(qa(11, f"Kaip pasikeitė {p} per 2020 m. COVID-19 karantiną?",
                      f"{'Sumažėjo' if v['chg19'] < 0 else 'Padidėjo'} {fmt(abs(v['chg19']), 0)} %, lyginant su tuo "
                      f"pačiu 2019 m. laikotarpiu ({fmt(v['2019'], 0)} → {fmt(v['2020'], 0)}).",
                      f"Visų miestų mediana: {ct['chg19'].median():+.0f} %. Laikotarpis {LOCKDOWN[0]}–{LOCKDOWN[1]}."))

    r = F.forecast(city, poll)
    if r is not None:
        mt, fc = mae_table(r), r["forecast"]
        g1 = (1 - mt.loc[1, "model"] / mt.loc[1, "naive"]) * 100
        g7 = (1 - mt.loc[7, "model"] / mt.loc[7, "naive"]) * 100
        u = (1 - mt["model"] / mt["uni"]).mean() * 100
        ep = (1 - mt["expost"] / mt["model"]).mean() * 100
        out.append(qa(12, "Ar daugiamatis modelis prognozuoja geriau nei naivus ir vienmatis?",
                      f"{'Taip' if g7 > 0 else 'Ne'}: backtesting MAE po 1 d. {less_more(g1)}, po 7 d. "
                      f"{less_more(g7)} nei „kaip šiandien“; vidutiniškai {less_more(u)} nei vienmačio.",
                      "Pranašumas prieš naivų didėja ilgėjant horizontui." if g7 > g1 else None))
        out.append(qa(13, "Kiek prognozę pagerintų tikslūs ateities orai (ex-post vs ex-ante)?",
                      f"Ex-post MAE vidutiniškai {less_more(ep)} nei ex-ante.",
                      "Ex-post naudoja faktinius ateities orus, todėl įvertis optimistinis; realiai (ex-ante) jų nežinome."))
        imp = {k: v for k, v in (r.get("importance", {}).get(1) or {}).items() if pd.notna(v)}
        if imp:
            k = max(imp, key=imp.get)
            out.append(qa(14, "Kurie kintamieji svarbiausi prognozei (1 d. į priekį)?",
                          f"{F.GROUPS[k]}: sumaišius šią grupę, MAE padidėja {fmt(imp[k], 0)} %.",
                          ", ".join(f"{F.GROUPS[g]} {v:+.0f} %" for g, v in sorted(imp.items(), key=lambda x: -x[1])
                                    if g != k)))
        worst = fc.loc[fc["forecast"].idxmax()]
        out.append(qa(15, "Kokia diena artimiausią savaitę prognozuojama taršiausia?",
                      f"{worst['date']:%Y-%m-%d} ({WDAYS_FULL[worst['date'].weekday()]}): prognozė "
                      f"{fmt(worst['forecast'], 0)}, kategorija „{cat_of(worst['forecast'])[0]}“ "
                      f"(80 % intervalas {fmt(worst['lo'], 0)}–{fmt(worst['hi'], 0)}).",
                      f"Prognozė sudaryta nuo paskutinės duomenų dienos {r['last']:%Y-%m-%d}."))

    return [html.Div(out, className="qa-list")]


# ---------------------------------------------------------------- 9. Duomenys ir metodika
@app.callback(Output("method", "children"), Input("years", "value"))
def method(years):
    blocks = []
    if META:
        k = [("Žaliavinių failų", f"{META['files']}", f"{fmt(META['size_mb'] / 1000, 2)} GB CSV"),
             ("Eilučių (visas pasaulis)", fmt(META["rows_total"], 0), f"{META['countries']} šalys, "
                                                                     f"{META['cities_world']} miestai"),
             ("Eilučių Prancūzijoje", fmt(META["rows_fr"], 0), f"{META['cities_fr']} miestai, prieš dublikatų šalinimą"),
             ("Švieslentės lentelė", fmt(len(DF), 0), "miestas × diena, platus formatas"),
             ("Lygiagretus apdorojimas", f"{META['speedup']:.1f}×", f"{META['cpu']} procesai; "
                                                                    f"{META['t_seq']} s → {META['t_par']} s")]
        blocks.append(html.Div(className="kpis", children=[
            html.Div(className="kpi", children=[html.Div(t, className="kpi-t"), html.Div(v, className="kpi-v"),
                                                 html.Div(s, className="kpi-s")]) for t, v, s in k]))
        pf = pd.DataFrame(META["per_file"])
        fb = make_subplots(specs=[[{"secondary_y": True}]])
        fb.add_bar(x=pf["file"].str.replace("waqi-", "").str.replace(".csv", ""), y=pf["mb"], name="Dydis, MB",
                   marker_color=ACCENT)
        fb.add_scatter(x=pf["file"].str.replace("waqi-", "").str.replace(".csv", ""), y=pf["fr"], name="FR eilučių",
                       mode="lines+markers", line=dict(color=TEAL, width=2.5), secondary_y=True)
        fb.update_layout(title="Žaliaviniai WAQI failai: dydis ir Prancūzijos eilučių skaičius")
        fb.update_yaxes(title_text="MB", secondary_y=False)
        fb.update_yaxes(title_text="FR eilutės", secondary_y=True, showgrid=False)
        sp = go.Figure(go.Bar(x=["Nuosekliai", f"Lygiagrečiai ({META['cpu']} proc.)"],
                              y=[META["t_seq"], META["t_par"]], marker_color=[MUTED, ACCENT],
                              text=[f"{META['t_seq']} s", f"{META['t_par']} s"], textposition="outside"))
        sp.update_layout(title=f"{META['files']} failų nuskaitymas ir filtravimas: pagreitis {META['speedup']:.2f}×",
                         yaxis_title="sekundės")
        blocks.append(html.Div(className="grid2", children=[card(dcc.Graph(figure=fb, config=GRAPH_CFG)),
                                                            card(dcc.Graph(figure=sp, config=GRAPH_CFG))]))

    steps = [
        ("Duomenų rinkimas", "WAQI COVID-19 duomenų platforma (aqicn.org): 28 ketvirčių failai 2019Q1–2025Q4 ir "
                             "einamųjų metų failas. Serveris dažnai nutraukia ryšį, todėl kiekvieno failo dydis "
                             "tikrinamas pagal Content-Length ir failas siunčiamas iš naujo, kol gaunamas pilnas."),
        ("Sujungimas ir filtravimas", "Visi failai nuskaitomi (nuosekliai ir lygiagrečiai, žr. matavimą aukščiau), "
                                      "paliekama Country = FR, šalinami dublikatai (Date, City, Specie); paliekamas "
                                      "naujausio failo įrašas."),
        ("Valymas ir pertvarkymas", "Imama stočių mediana; ilgas formatas → platus (miestas × diena); "
                                    "suvienodinti kintamųjų pavadinimai („wind speed“ → „wind-speed“); "
                                    "išmestas tuščias „precipitation“."),
        ("Indeksas", "API = MAX(PM10, PM2.5, NO₂, O₃, SO₂, CO) iš tą dieną turimų sub-indeksų; API_main yra "
                     "teršalas, lemiantis API. Reikšmės jau yra US EPA AQI skalėje, todėl maksimumas korektiškas."),
        ("Analizė", "Sezoniškumas (mėnuo, savaitės diena, kalendorius), tendencijos, miestų palyginimas, "
                    "Spearman koreliacijos su orais, COVID-19 karantino poveikis, AQI kategorijos."),
        ("Prognozė", "Tiesioginė (direct) 1–7 d. strategija: 7 HistGradientBoosting modeliai. Ex-ante naudoja tik "
                     "prognozės dieną žinomus X, ex-post faktinius ateities orus, vienmatis tik paties teršalo "
                     "istoriją; palyginimui naivios prognozės. Backtesting atliktas su paskutinėmis 365 d., "
                     "kiekviena diena yra nauja prognozės pradžia."),
        ("Švieslentė", "Python Dash + Plotly, prognozės apskaičiuotos iš anksto (lygiagrečiai), talpinama Render.com."),
    ]
    blocks.append(card([html.H3("Duomenų apdorojimo grandinė"),
                        html.Ol(className="steps", children=[html.Li([html.B(t + ". "), x]) for t, x in steps])]))

    cov = DF.groupby("City")[list(POLL_SHORT) + list(WEATHER)].apply(lambda g: g.notna().mean() * 100)
    cov = cov.rename(columns={**POLL_SHORT, **WEATHER})
    ch = go.Figure(go.Heatmap(z=cov.values, x=cov.columns, y=cov.index, colorscale="Blues", zmin=0, zmax=100,
                              text=np.round(cov.values).astype(int).astype(str), texttemplate="%{text}",
                              hovertemplate="%{y}, %{x}: %{z:.0f} % dienų<extra></extra>",
                              colorbar=dict(title="%")))
    ch.update_layout(title="Duomenų kokybė: dienų dalis su reikšme, % (miestas × kintamasis)", margin=dict(l=120))
    ch.update_yaxes(autorange="reversed")
    blocks.append(card(dcc.Graph(figure=ch, config=GRAPH_CFG, style={"height": "720px"})))

    cats = pd.DataFrame([{"Kategorija": n, "AQI": r, "Rekomendacija": a} for n, r, _, a in AQI_CATS])
    blocks.append(html.Div(className="grid2", children=[
        card([html.H3("US EPA AQI kategorijos"), table(cats, {}, fmt_right=False)]),
        card([html.H3("Prognozės paklaidų metrikos (kaip kurso 5 temoje)"),
              html.Ul(className="steps", children=[
                  html.Li([html.B("MAE, RMSE, MdAE"), ": vidutinė, kvadratinė ir medianinė absoliuti paklaida. "
                           "Jų skalė priklauso nuo duomenų, todėl jomis lyginami modeliai tame pačiame mieste."]),
                  html.Li([html.B("MASE"), ": MAE, padalinta iš naivios prognozės „kaip vakar“ MAE mokymo "
                           "duomenyse (Hyndman, 2006). Mažiau nei 1 reiškia, kad modelis geresnis už naivią."]),
                  html.Li([html.B("MAPE, sMAPE, MAAPE"), ": santykinės paklaidos procentais, tinka lyginti skirtingus "
                           "miestus ir horizontus. MAAPE = mean(arctan|e/y|) atspari mažoms faktinėms reikšmėms."]),
                  html.Li([html.B("Ex-ante ir ex-post"), ": ex-post naudoja tikras ateities X reikšmes (optimistinis "
                           "įvertis), ex-ante tik žinomas prognozės metu (artimesnis realybei)."]),
                  html.Li([html.B("Ribotumai"), ": AQI yra stočių mediana miestui; SO₂ ir CO matuojami tik dalyje "
                           "miestų; karantino analizė neatskiria orų įtakos priežastiniu būdu."]),
              ])])]))
    return blocks


if __name__ == "__main__":
    app.run(debug=False, port=int(os.environ.get("PORT", 8050)))
