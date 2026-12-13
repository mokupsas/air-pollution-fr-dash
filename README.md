# Oro tarša Prancūzijoje – Dash švieslentė

## Paleidimas savo kompiuteryje

Terminale, būnant `dashboard` aplanke:

```bash
# jei jau yra projekto .venv (aplankas lygiu aukščiau):
../.venv/bin/python app.py

# jei .venv nėra – vieną kartą sukurti:
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

Atsidaryti naršyklėje: **http://localhost:8050**. Sustabdyti: `Ctrl + C`.

## Prognozių perskaičiavimas (tik pakeitus duomenis ar `forecast.py`)

```bash
../.venv/bin/python precompute_forecasts.py   # ~5 min. (lygiagrečiai)
```

`data/meta.json` (skirtukas „Duomenys ir metodika“) generuojamas iš projekto šaknies:
`.venv/bin/python data/benchmark_parallel.py` (reikia `data/raw/`).

## Internete (Render.com)

Šio aplanko turinys keliamas į GitHub repo, o Render'yje sukuriamas „Web Service“ iš to repo.
`render.yaml` nustatymai: build `pip install -r requirements.txt`,
start `gunicorn app:server --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:$PORT`.
