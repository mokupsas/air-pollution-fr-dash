"""Iš anksto apskaičiuoja prognozes ir backtesting visiems miestams × rodikliams (lygiagrečiai).

Rezultatas: data/forecasts.pkl.gz (app.py jį įkelia; jei failo nėra – skaičiuojama gyvai).
Paleisti po kiekvieno data/fr_daily.csv arba forecast.py pakeitimo (iš dashboard/ katalogo):
    ../.venv/bin/python precompute_forecasts.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")  # kiekvienas procesas – 2 gijos

import gzip
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import forecast as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "forecasts.pkl.gz")
TARGETS = ["API", "pm25", "pm10", "no2", "o3", "so2", "co"]


def _init():
    df = pd.read_csv(os.path.join(HERE, "data", "fr_daily.csv"), parse_dates=["Date"])
    F.set_data(df[df["Date"] >= "2019-01-01"])


def _run(key):
    return key, F._forecast_cached(*key)


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(HERE, "data", "fr_daily.csv"), usecols=["City"])
    keys = [(c, t) for c in sorted(df["City"].unique()) for t in TARGETS]
    res, t0 = {}, time.time()
    workers = max(1, (os.cpu_count() or 2) // 2)
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        for (city, t), r in ex.map(_run, keys):
            res[(city, t)] = r
            print(f"{city:18s} {t:5s} {'OK' if r is not None else 'per mažai duomenų'}", flush=True)
    with gzip.open(OUT, "wb") as f:
        pickle.dump(res, f)
    ok = sum(r is not None for r in res.values())
    print(f"\n{ok}/{len(res)} prognozių, {time.time() - t0:.0f} s → {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")
