# Sports Predict

Sports Predict estimates match outcomes for IPL cricket, football and NBA basketball with small scikit-learn models. Each model is shown next to a simple baseline, and the app says plainly when a model does not beat it. It is a local Flask app with a SQLite database.

**The bundled matches are simulated.** A program generated them with invented team strengths. They say nothing about real teams, their form or their results. Every prediction made from them is a scenario on that data, not a forecast.

Football and NBA use in-match statistics (possession, shots, rebounds, assists, shooting), so their output is a what-if estimate. IPL uses only what is known after the toss.

## Quick start

Windows (PowerShell):

```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
flask --app app init
python app.py
```

Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
flask --app app init
python app.py
```

Open http://127.0.0.1:5080. `init` takes about ten seconds. Tests: `pip install -r requirements-dev.txt`, then `python -m pytest -q` (about four minutes).

## Commands

- `flask --app app init`: migrate, load the simulated matches, train any sport without an active simulated model. Running it again changes nothing.
- `flask --app app import-matches SPORT FILE`: validate a CSV completely and store it, or reject it and name the line.
- `flask --app app train SPORT --source simulated|imported --seed N`: train a new version and make it active.
- `flask --app app activate SPORT VERSION`: make an older version active, e.g. `activate nba simulated-v1`.
- `flask --app app models`: list versions with their log loss and baseline verdict.
- `flask --app app clean-artifacts`: remove stale temp files and unregistered model files past the grace period.
- `flask --app app backup FILE`: write a consistent copy of the database. FILE must not exist.

## Real matches: CSV format

One file per sport. Columns may come in any order; extra or missing columns are refused. An optional `played_on` column (YYYY-MM-DD on every row, or none) enables a date split.

- football: `home_team,away_team,possession,shots_on_target,home_goals,away_goals,winner` (winner: Home, Away or Draw)
- ipl: `team1,team2,toss_winner,toss_decision,venue,winner,team1_runs,team2_runs` (winner: a team name)
- nba: `home_team,away_team,rebounds,assists,shooting_percentage,home_score,away_score,winner` (winner: Home or Away)

`examples/` has one valid file per sport, 30 matches each. Each file is checked on its own, so a match present in two files is stored twice and counts twice in training.

## How the evaluation works

- 80/20 split: by date when every row has one, otherwise seeded and stratified.
- Logistic regression and random forest, each with a small fixed grid, chosen by 5-fold log loss on the training part. Encoders and scalers are inside a Pipeline, fitted on training rows only.
- Baseline: the outcome frequencies of the training part.
- The test part is used once for the report: accuracy, log loss, Brier score, calibration table, and score error against the training mean.
- Verdict: a paired bootstrap of per-match log loss against the baseline (2000 resamples). "Better" only if the whole 95 percent interval is above zero.

## Results on the bundled simulated data

Output of `init` (seed 42), 160 test matches per sport:

| Sport | Chosen model | Accuracy | Log loss | Baseline log loss | Baseline accuracy | Verdict |
|---|---|---|---|---|---|---|
| Football | Random forest | 52.5% | 1.0081 | 1.0443 | 48.8% | better |
| IPL | Random forest | 49.4% | 0.6927 | 0.6931 | 50.6% | no clear difference |
| NBA | Logistic regression | 69.4% | 0.6082 | 0.6647 | 61.9% | no clear difference |

Only football is clearly better than always guessing the average outcome. NBA's log loss is lower, but its 95 percent interval includes zero, so the app does not call it better.

## Guarantees and the tests that prove them

- One key gives one stored answer under eight parallel requests; another payload gives 409: `tests/test_concurrency.py`, `tests/test_services.py`.
- A retry with a key returns the stored answer even after the active model changed or its file vanished: `tests/test_services.py`.
- An outcome is recorded once: `tests/test_services.py`, `tests/test_concurrency.py`.
- Imports are all or nothing; one file imports once: `tests/test_crash.py`, `tests/test_concurrency.py`.
- A kill at every named import and training step keeps the store sound; random kills keep every acknowledged prediction: `tests/test_crash.py`.
- Readers never get an error or a mixed model version during training: `tests/test_concurrency.py`.
- Tampered, truncated, missing or path-escaping model files give 503: `tests/test_routes.py`, `tests/test_training.py`.
- Bad host, foreign origin, wrong content type, oversized bodies, leaked traces and missing headers: `tests/test_routes.py`, `tests/test_api.py`.

## API

- `GET /api/team_stats?sport=&team1=&team2=`: home averages (IPL: suggested venue).
- `POST /api/predict`: JSON with the sport and its fields. Optional `Idempotency-Key`; a replay carries `Idempotent-Replay: true`.
- `POST /api/predictions/<id>/outcome`: `outcome` (A, B or Draw), `team1_score`, `team2_score`.
- `GET /api/predictions?before=<id>`: latest 50 predictions, paged by id.
- `GET /api/models`: active models and their metrics.

Errors are `{"error": "..."}` with 400, 404, 409, 413, 415 or 503.

## Configuration

Environment variables only; the app does not load `.env` files.

- `SPORTS_DB` (default `instance/sports.db`), `SPORTS_ARTEFACTS` (default `instance/artefacts`).
- `SPORTS_HOSTS`: extra allowed Host names, comma separated. 127.0.0.1 and localhost are always allowed.
- `SPORTS_FOREST_TREES` (200), `SPORTS_LR_C_GRID`, `SPORTS_RF_DEPTH_GRID`: model size and search grids.
- `SPORTS_ARTEFACT_GRACE` (3600): seconds before an unregistered model file may be removed.

## Backup and restore

Back up the database and the artefact folder together: each database row names a model file.

- Backup: `flask --app app backup sports-backup.db`, then copy the artefact folder.
- Restore, server stopped: copy the backup over the database file, delete any `-wal` and `-shm` files beside it, copy the artefact folder back, then check with `flask --app app models`.

## Limits

- The data is simulated. The models are small and exist to be compared with a baseline, not for betting or decisions about real teams.
- One machine, one SQLite file, no accounts or authentication. Built for 127.0.0.1, not for deployment.
- Model files are loaded with pickle: the artefact folder must hold only files you trust.
- A training that has renamed its file but not committed is protected from clean-up only by the grace period.
- CI runs the tests on Linux and Windows with Python 3.11 and 3.14. The interface was checked in Chromium only.
