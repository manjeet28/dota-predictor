# dota-predictor

Predicts pro Dota 2 matches from teams, draft and form: win probability, duration and total kills,
before the game and while it is running. Data comes from the public OpenDota and Polymarket APIs.

## Setup

Needs Python 3.11+ and `curl`. On macOS, LightGBM also needs `brew install libomp`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Build the data and models

`data/` is not in the repository. These commands create it; the first pull takes a while.

```bash
.venv/bin/python fetch.py constants
.venv/bin/python fetch.py train --days 1095
.venv/bin/python fetch.py pubs
.venv/bin/python fetch.py live
.venv/bin/python dataset.py
.venv/bin/python odds.py fetch
.venv/bin/python odds.py join
.venv/bin/python model.py train
.venv/bin/python model.py train --profile tier2
.venv/bin/python live.py train
```

## Run

```bash
.venv/bin/python app.py
```

Then open http://localhost:8765.

No API key is required. Set the optional `STEAM_KEY` environment variable to read live games from Steam
instead of OpenDota.

## Files

| File | Purpose |
|---|---|
| `fetch.py` | Pull matches, pub hero stats and live series from OpenDota |
| `dataset.py` | Flatten the raw JSON into one row per match |
| `odds.py` | Pull Polymarket prices and join them to matches |
| `model.py` | Pre-match features, training, walk-forward evaluation, prediction |
| `live.py` | In-game predictions |
| `app.py` | Local web UI |

Method, evaluation results and rejected experiments are in [docs/README.md](docs/README.md).

Predictions are estimates for research and entertainment, not betting advice.
