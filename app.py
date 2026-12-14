"""Prancūzijos miestų oro taršos švieslentė (Dash).

Paleidimas lokaliai:  ../.venv/bin/python app.py   →  http://localhost:8050
Serveryje (Render):   gunicorn app:server
Duomenys: data/fr_daily.csv (sugeneruota ../data/prepare_fr.py → ../data/clean_fr.py),
          data/forecasts.pkl.gz (precompute_forecasts.py)
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from dash import ALL, Dash, Input, Output, ctx, dash_table, dcc, html, no_update

import forecast as F

# ---------------------------------------------------------------- duomenys
HERE = os.path.dirname(os.path.abspath(__file__))
DF = pd.read_csv(os.path.join(HERE, "data", "fr_daily.csv"), parse_dates=["Date"])
DF = DF[DF["Date"] >= "2019-01-01"]
F.set_data(DF)
F.load_precomputed(os.path.join(HERE, "data", "forecasts.pkl.gz"))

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
MONTHS_GEN = ["sausio", "vasario", "kovo", "balandžio", "gegužės", "birželio", "liepos", "rugpjūčio", "rugsėjo",
              "spalio", "lapkričio", "gruodžio"]
WDAYS_PL = [w[:-2] + "iai" for w in WDAYS_FULL]  # „ketvirtadieniai“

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
    ("Kenkia jautriems žmonėms", "101–150", "#F28C38",
     "Vaikams, vyresniems ir sergantiems astma ar širdies ligomis verta mažinti intensyvų krūvį lauke."),
    ("Kenksminga", "151–200", "#E5484D", "Visiems riboti ilgą ar intensyvų buvimą lauke."),
    ("Labai kenksminga", "201–300", "#8E4EC6", "Vengti veiklos lauke."),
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
MODEL_NAME = {"model": "Sukurtas modelis", "expost": "Sukurtas modelis, jei orai žinomi iš anksto",
              "uni": "Tik ankstesnės reikšmės", "naive": "Naivioji prognozė (paskutinė žinoma reikšmė)",
              "snaive": "Sezoninė naivioji prognozė (reikšmė prieš 7 d.)"}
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


def cities_compared(n):
    if n % 10 == 1 and n % 100 != 11:
        return f"Lygintas {n} miestas, kuriame pakanka duomenų."
    if 2 <= n % 10 <= 9 and not 12 <= n % 100 <= 19:
        return f"Lyginti {n} miestai, kuriuose pakanka duomenų."
    return f"Lyginta {n} miestų, kuriuose pakanka duomenų."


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


def year_trend(city, poll, years):
    """Metų vidurkiai: miesto ir Prancūzijos miestų medianos (metai su <100 dienų duomenų praleidžiami)."""
    d = DF[DF["Year"].between(years[0], years[1])]
    g = d.groupby(["City", "Year"])[poll].agg(["mean", "count"])
    g = g[g["count"] >= 100]["mean"].unstack()
    ok = [c for c in city_means(poll, years).index if c in g.index]
    own = g.loc[city] if city in g.index else pd.Series(dtype=float)
    return own.dropna(), g.loc[ok].median().dropna()


def trend_text(s, period=True):
    """„nuo 2019 m. iki 2026 m. sumažėjo 38 % (17 → 11)“ arba None."""
    if len(s) < 2:
        return None
    y0, y1, v0, v1 = s.index[0], s.index[-1], s.iloc[0], s.iloc[-1]
    ch = (v1 / v0 - 1) * 100
    word = "sumažėjo" if ch < 0 else "padidėjo"
    return (f"nuo {y0} m. iki {y1} m. " if period else "") + f"{word} {fmt(abs(ch), 0)} % ({fmt(v0, 0)} → {fmt(v1, 0)})"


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
    ("covid", "COVID-19 karantinas"),
    ("insights", "Klausimai ir išvados"),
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
                     f"{POLL_SHORT[poll]}, {DATA_END:%Y-%m-%d}")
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
                     f"Taršiausias miestas tą dieną buvo {worst} ({fmt(ok.loc[worst, poll], 0)}). "
                     + cities_compared(len(ok))])]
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
        f"Prognozė nuo {r['last']:%Y-%m-%d}. Patikrinus su paskutinėmis 365 d., prognozė vidutiniškai klysta "
        f"{fmt(mt.loc[1, 'model'])} vnt. kitai dienai ir {fmt(mt.loc[7, 'model'])} vnt. po savaitės. Naivioji prognozė "
        f"klysta atitinkamai {fmt(mt.loc[1, 'naive'])} ir {fmt(mt.loc[7, 'naive'])} vnt."])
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
    if sec in ("season", "cities") and d[poll].notna().sum() < 60:
        return f"{city}: per mažai {p} duomenų pasirinktais metais."
    if sec == "season":
        bym, byw = d.groupby("Month")[poll].mean(), d.groupby("Weekday")[poll].mean()
        return (f"{city} {p} didžiausias {MONTHS_ACC[bym.idxmax() - 1]} (vidutiniškai {fmt(bym.max(), 0)}), "
                f"mažiausias {MONTHS_ACC[bym.idxmin() - 1]} ({fmt(bym.min(), 0)}). Iš savaitės dienų blogiausias "
                f"{WDAYS_FULL[byw.idxmax()]} ({fmt(byw.max(), 0)})."
                + (f" Metų vidurkis {t}." if (t := trend_text(year_trend(city, poll, years)[0])) else ""))
    if sec == "cities":
        allc = city_means(poll, years).sort_values("mean", ascending=False)
        pos = f"{city} užima {list(allc.index).index(city) + 1} vietą iš {len(allc)} (1 = taršiausias)." \
            if city in allc.index else f"{city} nevertinamas, nes per mažai duomenų."
        return (f"{years[0]}–{years[1]} m. mažiausias vidutinis {p} buvo {allc.index[-1]} "
                f"({fmt(allc['mean'].iloc[-1], 0)}), didžiausias {allc.index[0]} ({fmt(allc['mean'].iloc[0], 0)}). {pos}")
    if sec == "tourist":
        da = d.dropna(subset=["API"])
        tour = (" Šiame skyriuje visada naudojamas bendras "
                "oro kokybės indeksas API, nepriklausomai nuo viršuje pasirinkto teršalo.")
        if len(da) < 300:
            return f"{city}: per mažai API duomenų." + tour
        gm = da.groupby("Month")["API"].apply(lambda v: (v <= 50).mean() * 100)
        return (f"Daugiausia gerų oro dienų {city} būna {MONTHS_ACC[gm.idxmax() - 1]}: {fmt(gm.max(), 0)} % dienų "
                f"API ≤ 50. Mažiausiai {MONTHS_ACC[gm.idxmin() - 1]} ({fmt(gm.min(), 0)} %)." + tour)
    if sec == "forecast":
        r = F.forecast(city, poll)
        if r is None:
            return "Šiam miestui ir teršalui duomenų per mažai prognozei."
        mt = mae_table(r)
        g = (1 - mt["model"] / mt["naive"]) * 100
        lm = lambda x: f"{fmt(abs(x), 0)} % {'mažiau' if x >= 0 else 'daugiau'}"
        return (f"Sukurtas modelis klysta {lm(g.loc[1])} nei naivioji prognozė (paskutinė žinoma reikšmė) kitai dienai ir "
                f"{lm(g.loc[7])} savaitei į priekį. Modelis atskirai prognozuoja kiekvieną iš 7 dienų pagal tai, "
                f"kas žinoma prognozės dieną: ankstesnes {POLL_SHORT[poll]} reikšmes, kitus teršalus, orus ir "
                f"savaitės dieną bei mėnesį. Patikrinta su paskutinėmis 365 dienomis (nuo {r['split']:%Y-%m-%d}), "
                f"kurių modelis mokydamasis nematė.")
    if sec == "covid":
        ct = covid_change(poll)
        info = (" Pirmasis Prancūzijos karantinas truko nuo 2020-03-17 iki 2020-05-11. Lyginamas tas pats "
                "kalendorinis laikotarpis 2020 m., 2019 m. (prieš pandemiją) ir 2021–2025 m. vidurkis. "
                "Skirtumą lemia ir orai, todėl žemiau pateiktas orų palyginimas.")
        if city not in ct.index or pd.isna(ct.loc[city, "chg19"]):
            return f"{city}: per mažai {p} duomenų 2019–2020 m. karantino laikotarpiu." + info
        v = ct.loc[city, "chg19"]
        return (f"Per 2020 m. karantiną {city} {p} buvo {less_more(-v, fem=False)} nei tuo pačiu 2019 m. laikotarpiu. "
                f"Visų miestų mediana: {ct['chg19'].median():+.0f} %." + info)
    if sec == "insights":
        return f"Atsakymai perskaičiuojami pagal viršuje pasirinktą miestą ({city}), teršalą ({p}) ir metus ({years[0]}–{years[1]})."
    return ""


@app.callback(Output("sec_head", "children"), Input("section", "data"), Input("city", "value"),
              Input("poll", "value"), Input("years", "value"))
def sec_head(sec, city, poll, years):
    return [html.H2(SECTION_TITLE[sec]), html.P(section_answer(sec, city, poll, years), className="answer")]


@app.callback(Output("content", "children"), Input("section", "data"))
def render_tab(tab):
    if tab == "season":
        return [card(graph("heat", 420)),
                html.Div(className="grid2", children=[card(graph("by_month")), card(graph("by_wday"))]),
                card(graph("box_month")),
                card(graph("trend", 400))]
    if tab == "cities":
        return [card(graph("rank", 560)),
                card([html.Label("Palyginti miestus", className="ctl-label"),
                      dcc.Dropdown(id="cmp_cities", options=CITIES, multi=True,
                                   value=["Paris", "Lyon", "Marseille"]),
                      graph("cmp_line", 420)])]
    if tab == "forecast":
        return [card(graph("fc", 420)),
                html.Div(className="grid2", children=[card(graph("bt_mae")), card(graph("bt_line"))]),
                card(graph("importance"))]
    if tab == "tourist":
        return [card(graph("tour_city", 380)),
                card([html.Label("Kelionės mėnuo", className="ctl-label"),
                      dcc.Dropdown(id="tour_month", options=[{"label": m.capitalize(), "value": i + 1}
                                                             for i, m in enumerate(MONTHS_FULL)],
                                   value=(DATA_END.month % 12) + 1, clearable=False, style={"maxWidth": "260px"}),
                      graph("tour_rank", 620)])]
    if tab == "covid":
        return [card(graph("covid_line", 420)),
                html.Div(className="grid2", children=[card(graph("covid_summary", 380)),
                                                      card([html.H3("Orai karantino laikotarpiu"),
                                                            html.Div(id="covid_weather")])]),
                card(graph("covid_cities", 620))]
    return [html.Div(id="insights")]


# ---------------------------------------------------------------- 2. Sezoniškumas
@app.callback(Output("heat", "figure"), Output("by_month", "figure"), Output("by_wday", "figure"),
              Output("box_month", "figure"), Output("trend", "figure"),
              Input("city", "value"), Input("poll", "value"), Input("years", "value"))
def season(city, poll, years):
    d = subset(city, years)
    if d[poll].notna().sum() == 0:
        e = empty_fig("Nėra duomenų")
        return e, e, e, e, e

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

    own, fr = year_trend(city, poll, years)
    tr = go.Figure()
    tr.add_scatter(x=fr.index, y=fr.values, name="Prancūzijos miestų mediana", mode="lines+markers",
                   line=dict(color=MUTED, dash="dash"), hovertemplate="%{x}: %{y:.1f}<extra></extra>")
    tr.add_scatter(x=own.index, y=own.values, name=city, mode="lines+markers+text", line=dict(color=ACCENT, width=3),
                   text=[fmt(v, 0) for v in own.values], textposition="top center",
                   hovertemplate="%{x}: %{y:.1f}<extra></extra>")
    t = trend_text(own)
    tr.update_layout(title=f"Oro gerėjimas: {city} {POLL_SHORT[poll]} metų vidurkis" + (f" {t}" if t else " (pasirinkite kelerius metus)"),
                     yaxis_title=POLL_SHORT[poll],
                     yaxis_range=[0, max(own.max() if len(own) else 0, fr.max() if len(fr) else 0) * 1.18 or None],
                     xaxis=dict(dtick=1, title=f"Metai ({DATA_END.year} m. – iki {DATA_END:%m-%d})"),
                     legend=dict(orientation="h", y=-0.25))

    return heat, m, w, box, tr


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


# ---------------------------------------------------------------- 5. Prognozė
def mae_table(r):
    """MAE: eilutės – horizontas, stulpeliai – modeliai."""
    return r["metrics"].pivot(index="h", columns="model", values="MAE")


@app.callback(Output("fc", "figure"),
              Output("bt_mae", "figure"), Output("bt_line", "figure"), Output("importance", "figure"),
              Input("city", "value"), Input("poll", "value"))
def forecast_tab(city, poll):
    r = F.forecast(city, poll)
    if r is None:
        e = empty_fig("Per mažai duomenų prognozei")
        return e, e, e, e
    hist, fc, bt = r["history"], r["forecast"], r["backtest"]
    mt = mae_table(r)

    f = go.Figure()
    f.add_scatter(x=hist.index, y=hist.values, mode="lines", name="Faktinės reikšmės",
                  line=dict(color="#1F2937", width=2))
    f.add_scatter(x=list(fc["date"]) + list(fc["date"])[::-1], y=list(fc["hi"]) + list(fc["lo"])[::-1],
                  fill="toself", fillcolor="rgba(0,85,164,0.14)", line=dict(width=0), mode="lines",
                  name="Tikėtinas svyravimas (80 %)", hoverinfo="skip")
    f.add_scatter(x=[hist.index[-1]] + list(fc["date"]), y=[hist.values[-1]] + list(fc["forecast"]),
                  mode="lines", name="Prognozė 7 d.", line=dict(color=ACCENT, width=3, dash="dot"),
                  hoverinfo="skip")
    f.add_scatter(x=fc["date"], y=fc["forecast"], mode="markers", name="Prognozė", showlegend=False,
                  marker=dict(size=12, color=[cat_of(v)[2] for v in fc["forecast"]], line=dict(color="#1F2937", width=1)),
                  customdata=[cat_of(v)[0] for v in fc["forecast"]],
                  hovertemplate="%{x|%Y-%m-%d}: %{y:.0f} (%{customdata})<extra>Prognozė</extra>")
    add_cat_bands(f, max(hist.max(), fc["hi"].max()) * 1.1)
    f.update_layout(title=f"{POLL_SHORT[poll]} prognozė 7 dienoms, {city} (fono spalva – oro kokybė)",
                    hovermode="x unified")

    m = go.Figure()
    for k, name in MODEL_NAME.items():
        m.add_scatter(x=mt.index, y=mt[k], mode="lines+markers", name=name,
                      line=dict(color=MODEL_COL[k], width=3 if k == "model" else 2,
                                dash="dash" if k == "expost" else None))
    m.update_layout(title="Kiek vidutiniškai klysta prognozė", xaxis_title="Kiek dienų į priekį prognozuojama",
                    yaxis_title="Vidutinė paklaida (vnt.)", xaxis=dict(dtick=1), legend=dict(font=dict(size=11)))

    b = go.Figure()
    for h, col in [(1, ACCENT), (7, TEAL)]:
        g = bt[bt["h"] == h].sort_values("date")
        if h == 1:
            b.add_scatter(x=g["date"], y=g["actual"], mode="lines", name="Tikra reikšmė", line=dict(color="#1F2937", width=1.5))
        b.add_scatter(x=g["date"], y=g["model"], mode="lines", name=f"Prognozė prieš {h} d.",
                      line=dict(color=col, width=1.5))
    b.update_layout(title="Patikrinimas: tikros reikšmės ir prognozė (paskutinės 365 d.)", hovermode="x unified")

    imp = {h: {k: v for k, v in g.items() if pd.notna(v)} for h, g in r.get("importance", {}).items()}
    fi = go.Figure()
    for h, col in [(1, ACCENT), (7, TEAL)]:
        if h in imp:
            keys = list(F.GROUPS)
            fi.add_bar(y=[F.GROUPS[k] for k in keys], x=[imp[h].get(k, 0) for k in keys], orientation="h",
                       name=f"{h} d. į priekį", marker_color=col,
                       text=[f"{imp[h].get(k, 0):+.1f} %" for k in keys], textposition="outside")
    fi.update_layout(title="Kurie duomenys svarbiausi prognozei", barmode="group",
                     margin=dict(l=170), xaxis_title="Kiek % daugiau modelis klystų be šių duomenų")
    return f, m, b, fi


# ---------------------------------------------------------------- 6. Turistui
@app.callback(Output("tour_city", "figure"), Output("tour_rank", "figure"),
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
                     title=f"{city}: kokia oro kokybė būna kiekvieną mėnesį (% dienų)"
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

    return fc, fr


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
                  f"{MONTHS_ACC[bym.idxmin() - 1]} ({fmt(bym.min(), 0)})."))

    byw = d.groupby("Weekday")[poll].mean()
    out.append(qa(2, f"Kuriomis savaitės dienomis {p} didžiausias?",
                  f"Didžiausias {WDAYS_INS[byw.idxmax()]} ({fmt(byw.max())}), mažiausias "
                  f"{WDAYS_INS[byw.idxmin()]} ({fmt(byw.min())})."))

    pv = d.pivot_table(index="Weekday", columns="Month", values=poll, aggfunc="mean")
    st = pv.stack()
    (wd, mo), (wd2, mo2) = st.idxmax(), st.idxmin()
    out.append(qa(3, "Koks mėnesio ir savaitės dienos derinys taršiausias?",
                  f"Taršiausi {MONTHS_GEN[mo - 1]} {WDAYS_PL[wd]} (vidutiniškai {fmt(st.max(), 0)}), švariausi "
                  f"{MONTHS_GEN[mo2 - 1]} {WDAYS_PL[wd2]} ({fmt(st.min(), 0)})."))

    allc = city_means(poll, years).sort_values("mean", ascending=False)
    if city in allc.index:
        pos = list(allc.index).index(city) + 1
        out.append(qa(4, f"Kokią vietą {city} užima tarp Prancūzijos miestų pagal {p}?",
                      f"Taršiausias iš {len(allc)} miestų (švariausias {allc.index[-1]})." if pos == 1 else
                      f"Švariausias iš {len(allc)} miestų (taršiausias {allc.index[0]})." if pos == len(allc) else
                      f"{pos} vieta iš {len(allc)}, skaičiuojant nuo taršiausio (taršiausias {allc.index[0]}, "
                      f"švariausias {allc.index[-1]})."))

    own, fr = year_trend(city, poll, years)
    t, tf = trend_text(own), trend_text(fr, period=False)
    if t:
        out.append(qa(5, f"Ar {city} {p} keičiasi per metus?",
                      f"{t[0].upper() + t[1:]}." + (f" Prancūzijos miestų mediana per tą laiką {tf}." if tf else "")))

    s = d.set_index("Date")[poll].dropna()
    q90 = s.quantile(0.9)
    top = s[s >= q90]
    topm = top.groupby(top.index.month).size().sort_values(ascending=False)
    out.append(qa(5, "Kuriuo mėnesiu dažniausiai būna taršiausios dienos?",
                  f"{MONTHS_ACC[topm.index[0] - 1].capitalize()}: {topm.iloc[0]} iš {len(top)} taršiausių dienų "
                  f"(tai 10 % dienų su didžiausiu {p})."))

    sh = cat_shares(s.values)
    out.append(qa(6, f"Kiek dienų {city} oro kokybė pagal {p} yra gera ir kiek kenksminga?",
                  f"Gera {fmt(sh[0], 0)} % dienų, vidutinė {fmt(sh[1], 0)} %, kenkia bent jautriems žmonėms "
                  f"{fmt(sh[2:].sum(), 1)} %."))

    da = d.dropna(subset=["API"])
    if len(da) > 300:
        gm = da.groupby("Month")["API"].apply(lambda v: (v <= 50).mean() * 100)
        out.append(qa(7, f"Kuriuo mėnesiu turistui geriausia aplankyti {city}?",
                      f"{MONTHS_ACC[gm.idxmax() - 1].capitalize()}: oro kokybė gera {fmt(gm.max(), 0)} % dienų, "
                      f"o {MONTHS_ACC[gm.idxmin() - 1]} tik {fmt(gm.min(), 0)} %."))

    ct = covid_change(poll)
    if city in ct.index and pd.notna(ct.loc[city, "chg19"]):
        v = ct.loc[city]
        out.append(qa(8, f"Kaip pasikeitė {p} per 2020 m. COVID-19 karantiną?",
                      f"{'Sumažėjo' if v['chg19'] < 0 else 'Padidėjo'} {fmt(abs(v['chg19']), 0)} %: tuo pačiu "
                      f"laikotarpiu 2019 m. buvo {fmt(v['2019'], 0)}, 2020 m. {fmt(v['2020'], 0)}."))

    r = F.forecast(city, poll)
    if r is not None:
        mt, fc = mae_table(r), r["forecast"]
        g1 = (1 - mt.loc[1, "model"] / mt.loc[1, "naive"]) * 100
        g7 = (1 - mt.loc[7, "model"] / mt.loc[7, "naive"]) * 100
        ep = (1 - mt["expost"] / mt["model"]).mean() * 100
        out.append(qa(9, "Ar sukurtas modelis prognozuoja geriau nei naivioji prognozė (paskutinė žinoma reikšmė)?",
                      f"{'Taip' if g7 > 0 else 'Ne'}: jo paklaida 1 dienai į priekį {less_more(g1)}, "
                      f"7 dienoms {less_more(g7)}."))
        out.append(qa(10, "Kiek tikslesnė būtų prognozė, jei iš anksto žinotume tikrus orus?",
                      f"Paklaida būtų vidutiniškai {less_more(ep)}, bet tikrų ateities orų nežinome, todėl "
                      f"prognozėje jų nenaudojame."))
        imp = {k: v for k, v in (r.get("importance", {}).get(1) or {}).items() if pd.notna(v)}
        if imp:
            k = max(imp, key=imp.get)
            plain = {"hist": f"ankstesnių dienų {p} reikšmės", "poll": "kiti teršalai", "weather": "orai",
                     "cal": "kalendorius"}
            rest = ", ".join(f"{plain[g]} ({v:+.0f} %)" for g, v in sorted(imp.items(), key=lambda x: -x[1]) if g != k)
            out.append(qa(11, "Kurie duomenys svarbiausi prognozei (1 d. į priekį)?",
                          f"Labiausiai – {plain[k]}: be šių duomenų modelis klystų {fmt(imp[k], 0)} % daugiau."
                          + (f" Toliau {rest}." if rest else "")))
        worst = fc.loc[fc["forecast"].idxmax()]
        out.append(qa(12, "Kokia diena artimiausią savaitę prognozuojama taršiausia?",
                      f"{worst['date']:%Y-%m-%d} ({WDAYS_FULL[worst['date'].weekday()]}): prognozuojama "
                      f"{fmt(worst['forecast'], 0)} (kategorija „{cat_of(worst['forecast'])[0].lower()}“)."))

    for i, q in enumerate(out, start=1):  # numeriai iš eilės, net jei kurio klausimo nėra
        q.children[0].children = str(i)
    return [html.Div(out, className="qa-list")]


if __name__ == "__main__":
    app.run(debug=False, port=int(os.environ.get("PORT", 8050)))
