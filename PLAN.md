# Sports Predict: plan to finish the app

Approved by Gemini Neon on 2026-12-26. Keep the three sports, the page URLs (`/`, `/predict`, `/about`) and the API paths. Python 3.11+, Flask, scikit-learn, numpy, SQLite from the standard library. pandas is removed: csv and numpy are enough.

## Defects in the current code
- All 2400 matches come from a random generator with invented team strengths, yet the site calls them historical data across seasons.
- `debug=True` on `0.0.0.0` exposes the Werkzeug debugger to the network.
- Models retrain at every start and are never saved. Only accuracy is shown, with no baseline.
- Possession, shots, rebounds, assists and shooting are statistics from within the match, so the result is a scenario, not a forecast.
- Unknown teams, NaN and out-of-range values are accepted. Exception text goes to the client. `innerHTML` with data values. Scripts and fonts come from CDNs.
- `/api/predict` with a non-object body fails with 500. The CSV files are read again on every request. No tests.

## What the app says about itself
- Bundled data is `simulated`. Every page that shows data or a result says so, as do the README and the API (`data_source: "simulated"` or `"imported"`).
- Football and NBA: `prediction_mode: "in_match_what_if"`, text: "A what-if estimate from in-match statistics, not a forecast." IPL uses only what is known after the toss: `prediction_mode: "after_toss"`, also a scenario on simulated data.
- No invented numbers, seasons, users or claims. No em dashes in the UI or README.

## Structure
```
sports_predict/__init__.py    create_app(config), headers, errors
sports_predict/db.py          connections, transactions, migrations
sports_predict/migrations/    0001_initial.sql
sports_predict/sports.py      per sport: fields, teams, ranges, outcome classes, scores
sports_predict/data.py        simulated generator, CSV parsing, import
sports_predict/training.py    pipelines, evaluation, publishing, artefact loading, clean-up
sports_predict/services.py    predictions, outcomes, history, team averages
sports_predict/web.py         pages and /api
sports_predict/cli.py         commands
app.py, templates/, static/, tests/, examples/ (one valid CSV per sport)
```
The `datasets/` CSV files stay as the simulated source; a test shows the generator still reproduces them byte for byte (newlines aside) without pandas, or the files are regenerated once and pinned by hash in a test.

## Data
SQLite, one connection per request, `foreign_keys=ON`, WAL, `synchronous=FULL`, `busy_timeout=5000`, `isolation_level=None`, writes with `BEGIN IMMEDIATE`. STRICT tables with CHECK constraints:
- `imports`: sport, source (`simulated`/`imported`), file_sha256, row_count, created_at, UNIQUE(sport, source, file_sha256)
- `matches`: import_id, sport, source, played_on (nullable), team_a, team_b, features and scores in typed columns or canonical JSON with a check, outcome (`A`, `B`, `Draw`; Draw only for football); the outcome agrees with the scores
- `model_versions`: sport, source, version number UNIQUE(sport, source, version), algorithm, artefact file name, sha256, size, seed, sklearn_version, python_version, numpy_version, feature_schema_hash, trained rows, data hash, metrics JSON, created_at
- `active_models`: one row per sport, pointing at a version
- `predictions`: model version, input JSON, result JSON, idempotency_key UNIQUE, request hash, created_at
- `outcomes`: prediction_id UNIQUE, actual outcome, scores, recorded_at
- `schema_migrations`

## Commands (`flask --app app ...`)
`init` (migrate, load the bundled simulated data, train all three; repeating it changes nothing), `import-matches SPORT FILE`, `train SPORT --source simulated|imported --seed N`, `activate SPORT VERSION`, `models`, `clean-artifacts`, `backup FILE`. Import, training and activation have no web route.

## ACID
- **Import**: the file is parsed and validated completely, then one transaction inserts the import and all matches. One bad row rejects everything and names its line. The same file twice is refused with a clear message. Limits: 20 MB, 200,000 rows. Imported data may use any team names; the teams offered in the UI come from the data of the active model.
- **Training**: reads one consistent snapshot. The artefact goes to a temp file in the artefact folder, fsync, atomic rename to a name containing its hash, fsync of the folder where the system allows it. Then one transaction takes the next version number, registers the row and moves the active pointer. A kill at any point leaves the previous model active and usable. Two trainings at once both succeed with different version numbers. Simulated and imported rows are never mixed.
- **Loading**: the path is built from the stored file name, must resolve inside the artefact folder, and the bytes are hashed and compared with SQLite before they are deserialised, from the same bytes in memory. A mismatch, a missing file or another scikit-learn version gives 503 and a clear message in the log. Loaded models are cached by version id.
- **Clean-up**: removes temp files older than one hour and artefacts without a row. It never removes a registered file and cannot race with a training that has renamed its file but not yet committed: a lock file or an age limit guards that window.
- **Prediction**: result, input and model version commit together before the answer is sent. `Idempotency-Key`: an identical retry returns the original (`Idempotent-Replay: true`), another payload gives 409. The app works without the header.
- **Outcome**: recorded once (`UNIQUE(prediction_id)`); a second attempt is 409.

## Models and evaluation
- Encoders and scalers are inside a scikit-learn `Pipeline`, fitted only on the training part, also within each fold.
- Split: 80/20. By date when every row has one, otherwise a seeded stratified split. Test rows are used once, for the report.
- Candidates: logistic regression and random forest with a small fixed grid. The choice uses 5-fold log loss on the training part. The baseline is the class frequencies of the training part.
- Report on the test part for baseline, both candidates and the chosen model: accuracy, log loss with explicit labels, Brier score (multi-class, one-hot, sum over classes, documented), and a calibration table with counts. For scores: mean absolute error against the training mean.
- If the chosen model does not beat the baseline in log loss, `/about` and the API say so in plain words.
- The final model is the one evaluated; it is not refitted on test rows. Same data, seed and versions give the same predictions.
- Expected scores are averages shown with one decimal. The app does not alter them to agree with the likelier winner, and says that they can differ.

## API
- `GET /api/team_stats?sport=&team1=&team2=`: averages of the home team from the active model's data (IPL: suggested venue).
- `POST /api/predict`: present fields plus `prediction_id`, `model_version`, `data_source`, `prediction_mode`, `probabilities` for every outcome, `beats_baseline`. `history` contains the latest five meetings.
- `POST /api/predictions/<id>/outcome`, `GET /api/predictions` (latest 50, paged by id), `GET /api/models` (active models and their metrics).
- Strict validation: JSON object, known sport, teams known to the active model and different, toss winner one of the two, known venue, finite numbers in range, integers where the field is a count, no unknown keys. Errors are `{"error": "..."}` with 400, 404, 409, 413, 415, 503. No exception text. Bodies up to 16 KB.

## Security
Default host 127.0.0.1, debug off. Host header allow-list (127.0.0.1, localhost, plus `SPORTS_HOSTS`). State-changing requests need `application/json` and a same-origin or absent `Origin`. Headers: CSP with self only and nothing inline, nosniff, frame-ancestors none, Referrer-Policy. No CDN, no remote fonts.

## UI
Same three pages plus a small prediction log on `/predict`. Editorial: clear type scale, much space, large tabular numbers, thin rules, one accent colour, no neon, no glow, no gradient, no 3D, no loading theatre (the present code waits 500 ms on purpose). The result shows every probability as a labelled bar, expected scores, model version, data source, mode, and how the model compares with the baseline. Works by keyboard and at 375 px. Text through `textContent` only.

## Tests that prove it
pytest, real SQLite files, real processes: parallel predictions with one key, parallel outcomes, parallel imports of one file, parallel trainings, readers during a training; forced kills during import and training at random moments and at each named step; tampered, truncated and missing artefacts; path escape in the file name; clean-up against a running training; metrics against hand-computed values; no leakage (changing test rows does not change the fitted pipeline); reproducibility; route table with hostile input; pages contain the simulated-data notice. CI: Linux and Windows, Python 3.11 and 3.14. The suite stays under 3 minutes (small forests in tests through configuration).

## Out of scope
Live match data, betting advice, accounts, deployment.
