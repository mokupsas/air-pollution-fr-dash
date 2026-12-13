"""Daugiamatė taršos prognozė 1–7 dienoms į priekį + backtesting.

Metodas (tiesioginė / direct multi-horizon strategija):
- kiekvienam horizontui h = 1..7 apmokomas atskiras HistGradientBoostingRegressor modelis;
- požymiai prognozės sudarymo dieną t: tikslinio rodiklio vėlavimai (lags) ir slenkantys vidurkiai,
  kiti teršalai, orų kintamieji (temperatūra, drėgmė, slėgis, vėjas, rasos taškas) ir
  prognozuojamos dienos kalendorius (mėnuo, savaitės diena, metų sezoniškumas);
- EX-ANTE (pagrindinis modelis): naudojami tik prognozės sudarymo dieną žinomi X – ateities orų
  nereikia, todėl paklaida atitinka realią situaciją;
- EX-POST (palyginimui, kaip kurso 5 temoje): papildomai naudojami FAKTINIAI prognozuojamos dienos
  orai – optimistinis įvertis („jei orus žinotume tiksliai“);
- VIENMATIS modelis (palyginimui): tas pats algoritmas, bet tik su tikslinio rodiklio istorija ir
  kalendoriumi – parodo, ką prideda kiti kintamieji;
- backtesting: modeliai apmokomi tik su duomenimis iki atidėtojo laikotarpio pradžios ir vertinami
  paskutinių BACKTEST_DAYS dienų prognozėmis (kiekviena diena – atskira prognozės pradžia, t. y.
  pakartotinis / rolling-origin backtesting su 7 d. langu);
- naivūs etalonai: „kaip šiandien“ ir „kaip prieš savaitę“;
- metrikos kaip kurso pavyzdyje (ASSIST_Air_Forecasting.Rmd): RMSE, MdAE, MASE, MAPE, sMAPE, MAAPE (+ MAE).
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZONS = range(1, 8)
BACKTEST_DAYS = 365
POLLUTANTS = ["pm25", "pm10", "no2", "o3"]
WEATHER = ["temperature", "humidity", "pressure", "wind-speed", "dew"]
MODELS = {"model": "Daugiamatis (ex-ante)", "expost": "Daugiamatis (ex-post)",
          "uni": "Vienmatis (tik istorija)", "naive": "Naivus: kaip šiandien",
          "snaive": "Naivus: kaip prieš savaitę"}
GROUPS = {"hist": "Paties rodiklio istorija", "poll": "Kiti teršalai", "weather": "Orai",
          "cal": "Kalendorius"}

_DF = None
_PRE = {}  # iš anksto apskaičiuotos prognozės: {(city, target): result}


def set_data(df: pd.DataFrame) -> None:
    global _DF
    _DF = df
    _forecast_cached.cache_clear()


def load_precomputed(path: str) -> int:
    """Įkelia precompute_forecasts.py sugeneruotą failą (jei yra). Grąžina įrašų skaičių."""
    import gzip
    import os
    import pickle
    global _PRE
    if os.path.exists(path):
        with gzip.open(path, "rb") as f:
            _PRE = pickle.load(f)
    return len(_PRE)


def _city_series(city: str, target: str) -> pd.DataFrame:
    d = _DF[_DF["City"] == city].set_index("Date").sort_index()
    cols = list(dict.fromkeys([target] + POLLUTANTS + WEATHER))
    cols = [c for c in cols if c in d.columns]
    d = d[cols]
    full = pd.date_range(d.index.min(), d.index.max(), freq="D")
    return d.reindex(full)


def _features(d: pd.DataFrame, target: str) -> pd.DataFrame:
    y = d[target]
    X = pd.DataFrame(index=d.index)
    for lag in range(0, 7):
        X[f"y_lag{lag}"] = y.shift(lag)
    X["y_lag13"] = y.shift(13)
    X["y_mean7"] = y.rolling(7, min_periods=4).mean()
    X["y_mean30"] = y.rolling(30, min_periods=15).mean()
    X["y_std7"] = y.rolling(7, min_periods=4).std()
    for c in POLLUTANTS + WEATHER:
        if c in d.columns and c != target:
            X[c] = d[c]
            X[f"{c}_mean3"] = d[c].rolling(3, min_periods=2).mean()
    return X


def _add_calendar(X: pd.DataFrame, h: int) -> pd.DataFrame:
    tgt = X.index + pd.Timedelta(days=h)
    X = X.copy()
    X["t_month"] = tgt.month
    X["t_weekday"] = tgt.weekday
    X["t_doy_sin"] = np.sin(2 * np.pi * tgt.dayofyear / 365.25)
    X["t_doy_cos"] = np.cos(2 * np.pi * tgt.dayofyear / 365.25)
    return X


def _group(col: str) -> str:
    if col.startswith("y_"):
        return "hist"
    if col.startswith("t_"):
        return "cal"
    base = col.replace("_mean3", "").replace("_tgt", "")
    return "weather" if base in WEATHER else "poll"


def _model():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=20, l2_regularization=1.0, random_state=0)


def errors(actual, pred, insample_mae) -> dict:
    """Prognozavimo paklaidos (kaip kurso pavyzdyje). Procentinės – tik dienoms, kai faktas > 0."""
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    e = a - p
    nz = np.abs(a) > 0
    return {
        "MAE": np.mean(np.abs(e)),
        "RMSE": np.sqrt(np.mean(e ** 2)),
        "MdAE": np.median(np.abs(e)),
        "MASE": np.mean(np.abs(e)) / insample_mae if insample_mae else np.nan,
        "MAPE": 100 * np.mean(np.abs(e[nz] / a[nz])),
        "sMAPE": 100 * np.mean(np.abs(e) / ((np.abs(a) + np.abs(p)) / 2 + 1e-9)),
        "MAAPE": 100 * np.mean(np.arctan(np.abs(e[nz] / a[nz]))),
    }


def _group_importance(m, X: pd.DataFrame, y: pd.Series, rng, repeats=5) -> dict:
    """Grupinė permutacinė svarba: kiek % padidėja MAE, sumaišius visos grupės požymius."""
    base = np.mean(np.abs(y.values - m.predict(X)))
    out = {}
    for g in GROUPS:
        cols = [c for c in X.columns if _group(c) == g]
        if not cols:
            continue
        inc = []
        for _ in range(repeats):
            Xp = X.copy()
            idx = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].values[idx]
            inc.append(np.mean(np.abs(y.values - m.predict(Xp))) / base - 1)
        out[g] = 100 * float(np.mean(inc))
    return out


@lru_cache(maxsize=256)
def _forecast_cached(city: str, target: str):
    d = _city_series(city, target)
    y = d[target]
    if y.notna().sum() < 400:
        return None
    X0 = _features(d, target)
    last = y.last_valid_index()
    split = last - pd.Timedelta(days=BACKTEST_DAYS)
    insample_mae = float(y[y.index <= split].diff().abs().mean())  # MASE vardiklis
    uni_cols = [c for c in X0.columns if c.startswith("y_")]
    wcols = [c for c in WEATHER if c in d.columns]
    rng = np.random.default_rng(0)

    bt_rows, fc_rows, importance = [], [], {}
    for h in HORIZONS:
        X = _add_calendar(X0, h)
        Xu = _add_calendar(X0[uni_cols], h)
        Xe = X.copy()
        for c in wcols:  # ex-post: faktiniai prognozuojamos dienos orai
            Xe[f"{c}_tgt"] = d[c].shift(-h)
        yt = y.shift(-h)  # tikslas: reikšmė po h dienų
        ok = yt.notna() & X["y_lag0"].notna()

        # --- backtesting: apmokoma tik iki split, vertinama po split
        train = ok & (X.index + pd.Timedelta(days=h) <= split)
        test = ok & (X.index > split)
        m = _model().fit(X[train], yt[train])
        mu = _model().fit(Xu[train], yt[train])
        me = _model().fit(Xe[train], yt[train])
        bt = pd.DataFrame({
            "origin": X.index[test], "date": X.index[test] + pd.Timedelta(days=h), "h": h,
            "actual": yt[test].values,
            "model": m.predict(X[test]),
            "expost": me.predict(Xe[test]),
            "uni": mu.predict(Xu[test]),
            "naive": X.loc[test, "y_lag0"].values,                         # kaip šiandien
            "snaive": y.shift(7 - h).reindex(X.index[test]).values,        # kaip prieš savaitę
        })
        bt_rows.append(bt)
        if h in (1, 7):
            importance[h] = _group_importance(m, X[test], yt[test], rng)

        # --- galutinė prognozė (ex-ante): apmokoma su visais duomenimis
        mf = _model().fit(X[ok], yt[ok])
        p = float(mf.predict(X.loc[[last]])[0])
        res = bt["actual"] - bt["model"]
        fc_rows.append({"date": last + pd.Timedelta(days=h), "h": h, "forecast": max(p, 0.0),
                        "lo": max(p + res.quantile(0.1), 0.0), "hi": p + res.quantile(0.9)})

    bt = pd.concat(bt_rows, ignore_index=True)
    metrics = []
    for h, g in bt.groupby("h"):
        g = g.dropna(subset=["actual"] + list(MODELS))
        for k in MODELS:
            metrics.append({"h": h, "model": k, "n": len(g), **errors(g["actual"], g[k], insample_mae)})
    return {
        "last": last,
        "history": y.loc[last - pd.Timedelta(days=90):last],
        "forecast": pd.DataFrame(fc_rows),
        "backtest": bt,
        "metrics": pd.DataFrame(metrics),   # ilgas formatas: h, model, n, MAE, RMSE, ...
        "importance": importance,           # {1: {grupė: +% MAE}, 7: {...}}
        "insample_mae": insample_mae,
        "split": split,
    }


def forecast(city: str, target: str):
    """Grąžina dict (history, forecast, backtest, metrics, importance) arba None."""
    if (city, target) in _PRE:
        return _PRE[(city, target)]
    return _forecast_cached(city, target)
