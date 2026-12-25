"""Training, evaluation, artefact publishing, loading and clean-up.

Publishing order (a kill at any step leaves the previous active model untouched):
  1. read one snapshot of the matches, fit everything in memory (no transaction open);
  2. write the pickle to a temp file in the artefact folder, fsync;
  3. atomically rename it to a name that contains its SHA-256;
  4. one write transaction: take the next version number, insert the row, move the pointer.
"""

import json
import logging
import os
import pickle
import platform
import re
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import faults
from .db import canonical_json, read_txn, sha256_hex, utc_now, write_txn
from .errors import ArtefactError, ModelUnavailableError, TrainingError
from .sports import SOURCES, SPORTS

log = logging.getLogger("sports_predict.training")

TEST_FRACTION = 0.2
CALIBRATION_BINS = 10
BOOTSTRAP_RESAMPLES = 2000
TEMP_MAX_AGE_SECONDS = 3600
MIN_TRAINING_ROWS = 20
ALGORITHMS = ("logistic_regression", "random_forest")
ALGORITHM_LABELS = {"logistic_regression": "Logistic regression", "random_forest": "Random forest"}
ARTEFACT_RE = re.compile(r"(ipl|football|nba)-(simulated|imported)-[0-9a-f]{64}\.model")
TEMP_RE = re.compile(r"\.tmp-[0-9a-f]{32}\.part")


# ------------------------------------------------------------------ features and targets

def feature_matrix(sport, rows):
    """rows: iterable of (team_a, team_b, features dict). Returns an object array."""
    rows = list(rows)
    matrix = np.empty((len(rows), len(sport.model_columns)), dtype=object)
    for index, (team_a, team_b, features) in enumerate(rows):
        values = [team_a, team_b]
        values += [features[name] for name in sport.categorical]
        values += [float(features[field.name]) for field in sport.numeric]
        matrix[index, :] = values
    return matrix


def feature_schema_hash(sport):
    payload = {
        "sport": sport.key,
        "columns": list(sport.model_columns),
        "outcomes": list(sport.outcomes),
        "scores": [sport.csv_score_a, sport.csv_score_b],
    }
    return sha256_hex(canonical_json(payload))


def _preprocessor(sport):
    categorical = list(range(2 + len(sport.categorical)))
    transformers = [("cat", OneHotEncoder(handle_unknown="ignore"), categorical)]
    if sport.numeric:
        start = len(categorical)
        transformers.append(("num", StandardScaler(), list(range(start, start + len(sport.numeric)))))
    return ColumnTransformer(transformers, sparse_threshold=0)


# ------------------------------------------------------------------ split

def split_indices(played_on):
    """Return (train_idx, test_idx, split name). By date when every row has a date."""
    count = len(played_on)
    dated = [value is not None for value in played_on]
    if all(dated):
        order = sorted(range(count), key=lambda index: (played_on[index], index))
        test_count = max(1, int(np.ceil(TEST_FRACTION * count)))
        test = sorted(order[-test_count:])
        train = sorted(order[:-test_count])
        return np.array(train), np.array(test), "by date"
    if any(dated):
        raise TrainingError("Some matches have a date and some do not; the file is rejected.")
    return None, None, "random, stratified"


def _stratified_split(y, seed):
    indices = np.arange(len(y))
    try:
        train, test = train_test_split(indices, test_size=TEST_FRACTION, stratify=y, random_state=seed)
    except ValueError:
        raise TrainingError("There are too few matches of one outcome to split the data.") from None
    return np.sort(train), np.sort(test)


# ------------------------------------------------------------------ metrics

def brier_score(y_index, proba, classes):
    """Multi-class Brier score: for each row, the sum over classes of (p - one_hot)^2; mean over rows."""
    one_hot = np.eye(classes)[y_index]
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def classification_metrics(y_index, proba, classes):
    predicted = np.argmax(proba, axis=1)
    return {
        "accuracy": float(np.mean(predicted == y_index)),
        "log_loss": float(log_loss(y_index, proba, labels=list(range(classes)))),
        "brier": brier_score(y_index, proba, classes),
    }


def calibration_table(y_index, proba, bins=CALIBRATION_BINS):
    """Bins of the top predicted probability: how often the top class was right in each bin."""
    top = proba.max(axis=1)
    correct = np.argmax(proba, axis=1) == y_index
    table = []
    for index in range(bins):
        low = index / bins
        high = (index + 1) / bins
        if index == bins - 1:
            mask = (top >= low) & (top <= 1.0)
        else:
            mask = (top >= low) & (top < high)
        count = int(mask.sum())
        table.append({
            "low": round(low, 2),
            "high": round(high, 2),
            "count": count,
            "mean_predicted": float(top[mask].mean()) if count else None,
            "observed": float(correct[mask].mean()) if count else None,
        })
    return table


def per_row_log_loss(y_index, proba):
    picked = proba[np.arange(len(y_index)), y_index]
    return -np.log(np.clip(picked, 1e-15, 1.0))


def paired_comparison(model_losses, baseline_losses, seed):
    """Paired bootstrap of (baseline - model) per-row log loss. Positive favours the model.

    The verdict is "better" only when the whole 95% interval is above zero, "worse" only when it is
    below zero, and "no_clear_difference" otherwise.
    """
    model_losses = np.asarray(model_losses, dtype=float)
    baseline_losses = np.asarray(baseline_losses, dtype=float)
    diffs = baseline_losses - model_losses
    count = len(diffs)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, count, size=(BOOTSTRAP_RESAMPLES, count))
    means = diffs[samples].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    if low > 0:
        verdict = "better"
    elif high < 0:
        verdict = "worse"
    else:
        verdict = "no_clear_difference"
    return {
        "difference": float(diffs.mean()),
        "low": float(low),
        "high": float(high),
        "verdict": verdict,
        "test_rows": count,
    }


def comparison_sentence(comparison):
    rows = comparison["test_rows"]
    if comparison["verdict"] == "better":
        return (f"On {rows} held-out matches this model is clearly better than always guessing "
                "the average outcome.")
    if comparison["verdict"] == "worse":
        return (f"On {rows} held-out matches this model is clearly worse than always guessing "
                "the average outcome.")
    return (f"On {rows} held-out matches this model is not clearly better than always guessing "
            "the average outcome.")


def score_mae(predicted, actual):
    return float(np.mean(np.abs(predicted - actual)))


# ------------------------------------------------------------------ fitting

@dataclass(frozen=True)
class MatchRecord:
    team_a: str
    team_b: str
    played_on: object
    features: dict
    score_a: int
    score_b: int
    outcome: str


@dataclass(frozen=True)
class FitResult:
    bundle: dict
    metrics: dict
    algorithm: str
    split: str
    trained_rows: int
    test_rows: int
    data_hash: str


def fit_models(sport_key, records, *, seed, config):
    """Fit candidates on the training part only and report on the test part once."""
    sport = SPORTS[sport_key]
    if len(records) < MIN_TRAINING_ROWS:
        raise TrainingError(f"At least {MIN_TRAINING_ROWS} matches are needed to train.")
    classes = list(sport.outcomes)
    class_index = {name: index for index, name in enumerate(classes)}
    matrix = feature_matrix(sport, ((r.team_a, r.team_b, r.features) for r in records))
    y = np.array([class_index[r.outcome] for r in records])
    scores = np.array([[r.score_a, r.score_b] for r in records], dtype=float)

    train_idx, test_idx, split = split_indices([r.played_on for r in records])
    if train_idx is None:
        train_idx, test_idx = _stratified_split(y, seed)
    for index, label in enumerate(classes):
        if not np.any(y[train_idx] == index):
            raise TrainingError(f"The training part has no {label} outcome; use more matches.")
    x_train, x_test = matrix[train_idx], matrix[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    s_train, s_test = scores[train_idx], scores[test_idx]

    smallest = int(np.bincount(y_train, minlength=len(classes)).min())
    folds = min(config.cv_folds, smallest)
    if folds < 2:
        raise TrainingError("There are too few matches of one outcome to tune the models.")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    def search(model, grid):
        return GridSearchCV(
            Pipeline([("prep", _preprocessor(sport)), ("model", model)]),
            grid, cv=cv, scoring="neg_log_loss", refit=True,
        ).fit(x_train, y_train)

    logistic = search(
        LogisticRegression(max_iter=1000),
        {"model__C": list(config.lr_c_grid)},
    )
    forest = search(
        RandomForestClassifier(n_estimators=config.forest_trees, random_state=seed, n_jobs=1),
        {"model__max_depth": list(config.rf_depth_grid)},
    )
    cv_log_loss = {
        "logistic_regression": float(-logistic.best_score_),
        "random_forest": float(-forest.best_score_),
    }
    algorithm = "random_forest" if forest.best_score_ > logistic.best_score_ else "logistic_regression"
    candidates = {
        "logistic_regression": logistic.best_estimator_,
        "random_forest": forest.best_estimator_,
    }

    prior = np.bincount(y_train, minlength=len(classes)) / len(y_train)
    metrics = {"baseline": classification_metrics(y_test, np.tile(prior, (len(y_test), 1)), len(classes))}
    proba_by_name = {}
    for name in ALGORITHMS:
        proba_by_name[name] = candidates[name].predict_proba(x_test)
        metrics[name] = classification_metrics(y_test, proba_by_name[name], len(classes))
    metrics["chosen"] = dict(metrics[algorithm])
    comparison = paired_comparison(
        per_row_log_loss(y_test, proba_by_name[algorithm]),
        per_row_log_loss(y_test, np.tile(prior, (len(y_test), 1))),
        seed,
    )

    regressor = Pipeline([("prep", _preprocessor(sport)), ("model", Ridge(alpha=1.0))])
    regressor.fit(x_train, s_train)
    predicted_scores = np.clip(regressor.predict(x_test), 0, None)
    mean_scores = s_train.mean(axis=0)
    mae = score_mae(predicted_scores, s_test)
    mae_baseline = score_mae(np.tile(mean_scores, (len(s_test), 1)), s_test)

    full_metrics = {
        **metrics,
        "chosen_algorithm": algorithm,
        "beats_baseline": comparison["verdict"] == "better",
        "comparison": comparison,
        "comparison_text": comparison_sentence(comparison),
        "calibration": calibration_table(y_test, proba_by_name[algorithm]),
        "score_mae": mae,
        "score_mae_baseline": mae_baseline,
        "cv_log_loss": cv_log_loss,
        "cv_folds": folds,
        "outcome_labels": classes,
    }
    bundle = {
        "format": 1,
        "sport": sport_key,
        "algorithm": algorithm,
        "classes": classes,
        "feature_schema_hash": feature_schema_hash(sport),
        "classifier": candidates[algorithm],
        "regressor": regressor,
    }
    data_hash = sha256_hex(canonical_json([
        [r.team_a, r.team_b, r.played_on, r.features, r.score_a, r.score_b, r.outcome] for r in records
    ]))
    return FitResult(
        bundle=bundle,
        metrics=full_metrics,
        algorithm=algorithm,
        split=split,
        trained_rows=len(train_idx),
        test_rows=len(test_idx),
        data_hash=data_hash,
    )


def build_catalog(sport_key, records):
    sport = SPORTS[sport_key]
    teams = sorted({r.team_a for r in records} | {r.team_b for r in records})
    catalog = {"teams": teams, "venues": [], "home_venue": {}, "home_averages": {}}
    if sport_key == "ipl":
        catalog["venues"] = sorted({r.features["venue"] for r in records})
        counts = {}
        for record in records:
            venue = record.features["venue"]
            per_team = counts.setdefault(record.team_a, {})
            per_team[venue] = per_team.get(venue, 0) + 1
        for team, venues in counts.items():
            catalog["home_venue"][team] = sorted(venues.items(), key=lambda item: (-item[1], item[0]))[0][0]
        return catalog
    for team in teams:
        home = [r.features for r in records if r.team_a == team]
        if not home:
            continue
        averages = {}
        for field in sport.numeric:
            values = [float(features[field.name]) for features in home]
            averages[field.name] = float(np.mean(values))
        catalog["home_averages"][team] = averages
    return catalog


def _publish_file(tmp, final, digest):
    if final.is_file() and sha256_hex(final.read_bytes()) == digest:
        os.remove(tmp)
    else:
        last_error = None
        for _ in range(5):
            try:
                os.replace(tmp, final)
                last_error = None
                break
            except PermissionError as exc:
                last_error = exc
                time.sleep(0.05)
        if last_error is not None:
            raise last_error
    try:
        fd = os.open(str(final.parent), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _remove_quietly(path):
    try:
        os.remove(path)
    except OSError:
        pass


def fetch_records(conn, sport_key, source):
    with read_txn(conn):
        rows = conn.execute(
            "SELECT team_a, team_b, played_on, features, score_a, score_b, outcome FROM matches"
            " WHERE sport = ? AND source = ? ORDER BY id",
            (sport_key, source),
        ).fetchall()
    return [
        MatchRecord(r["team_a"], r["team_b"], r["played_on"], json.loads(r["features"]),
                    r["score_a"], r["score_b"], r["outcome"])
        for r in rows
    ]


def train_and_publish(conn, config, sport_key, source, seed):
    """Train, publish the artefact, register it and make it active. Returns a summary dict."""
    if sport_key not in SPORTS:
        raise TrainingError("Unknown sport.")
    if source not in SOURCES:
        raise TrainingError("The source must be simulated or imported.")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise TrainingError("The seed must be a whole number from 0 to 4294967295.")
    records = fetch_records(conn, sport_key, source)
    if not records:
        raise TrainingError(
            f"There are no {source} matches for {SPORTS[sport_key].name}. "
            "Run init or import-matches first."
        )
    result = fit_models(sport_key, records, seed=seed, config=config)
    catalog = build_catalog(sport_key, records)
    payload = pickle.dumps(result.bundle, protocol=4)
    digest = sha256_hex(payload)
    name = f"{sport_key}-{source}-{digest}.model"

    directory = Path(config.artefact_dir)
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / name
    tmp = directory / f".tmp-{uuid.uuid4().hex}.part"
    try:
        with open(tmp, "xb") as handle:
            handle.write(payload)
            handle.flush()
            faults.hit("train.after_temp_write")
            os.fsync(handle.fileno())
        faults.hit("train.after_fsync")
        _publish_file(tmp, final, digest)
    except BaseException:
        _remove_quietly(tmp)
        raise
    faults.hit("train.after_rename")

    now = utc_now()
    with write_txn(conn):
        if not final.is_file():
            raise TrainingError("The artefact disappeared before it was registered. Train again.")
        version = conn.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 FROM model_versions WHERE sport = ? AND source = ?",
            (sport_key, source),
        ).fetchone()[0]
        cursor = conn.execute(
            "INSERT INTO model_versions (sport, source, version, algorithm, artefact_name, artefact_sha256,"
            " artefact_size, seed, sklearn_version, python_version, numpy_version, feature_schema_hash,"
            " split, trained_rows, test_rows, data_hash, catalog, metrics, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                sport_key, source, version, result.algorithm, name, digest, len(payload), seed,
                sklearn.__version__, platform.python_version(), np.__version__,
                result.bundle["feature_schema_hash"], result.split, result.trained_rows,
                result.test_rows, result.data_hash, canonical_json(catalog),
                canonical_json(result.metrics), now,
            ),
        )
        model_id = cursor.lastrowid
        conn.execute(
            "INSERT INTO active_models (sport, model_version_id, activated_at) VALUES (?, ?, ?)"
            " ON CONFLICT (sport) DO UPDATE SET model_version_id = excluded.model_version_id,"
            " activated_at = excluded.activated_at",
            (sport_key, model_id, now),
        )
        faults.hit("train.before_commit")
    faults.hit("train.after_commit")
    return {
        "id": model_id,
        "sport": sport_key,
        "source": source,
        "version": version,
        "label": version_label(sport_key, source, version),
        "algorithm": result.algorithm,
        "trained_rows": result.trained_rows,
        "test_rows": result.test_rows,
        "metrics": result.metrics,
    }


def version_label(sport_key, source, version):
    return f"{sport_key}-{source}-v{version}"


# ------------------------------------------------------------------ loading

@dataclass(frozen=True)
class LoadedModel:
    id: int
    sport: str
    source: str
    version: int
    algorithm: str
    catalog: dict
    metrics: dict
    bundle: dict
    created_at: str

    @property
    def label(self):
        return version_label(self.sport, self.source, self.version)


class ModelCache:
    """Loaded models keyed by version id. Each version's bytes are checked on its first load."""

    def __init__(self):
        self._lock = threading.Lock()
        self._items = {}

    def get_or_load(self, key, loader):
        with self._lock:
            if key not in self._items:
                self._items[key] = loader()
            return self._items[key]


def artefact_path(directory, name):
    """Resolve a stored file name. Only names of the exact pattern, inside the folder, pass."""
    if not isinstance(name, str) or not ARTEFACT_RE.fullmatch(name):
        raise ArtefactError()
    base = Path(directory).resolve()
    path = (base / name).resolve()
    if path.parent != base:
        raise ArtefactError()
    return path


def _load_row(config, row):
    """Check the file against the registered hash, from the same bytes, then deserialise."""
    try:
        path = artefact_path(config.artefact_dir, row["artefact_name"])
        data = path.read_bytes()
    except (OSError, ArtefactError):
        log.error("model version %s: artefact file is missing or outside the folder", row["id"])
        raise ArtefactError() from None
    if len(data) != row["artefact_size"] or sha256_hex(data) != row["artefact_sha256"]:
        log.error("model version %s: artefact bytes do not match the registered hash", row["id"])
        raise ArtefactError()
    if row["sklearn_version"] != sklearn.__version__:
        log.error(
            "model version %s was trained with scikit-learn %s, runtime is %s",
            row["id"], row["sklearn_version"], sklearn.__version__,
        )
        raise ArtefactError()
    try:
        bundle = pickle.loads(data)
    except Exception:
        log.error("model version %s: artefact could not be deserialised", row["id"])
        raise ArtefactError() from None
    if not isinstance(bundle, dict) or bundle.get("feature_schema_hash") != row["feature_schema_hash"]:
        log.error("model version %s: feature schema does not match", row["id"])
        raise ArtefactError()
    return LoadedModel(
        id=row["id"],
        sport=row["sport"],
        source=row["source"],
        version=row["version"],
        algorithm=row["algorithm"],
        catalog=json.loads(row["catalog"]),
        metrics=json.loads(row["metrics"]),
        bundle=bundle,
        created_at=row["created_at"],
    )


def active_row(conn, sport_key):
    return conn.execute(
        "SELECT mv.* FROM active_models am JOIN model_versions mv ON mv.id = am.model_version_id"
        " WHERE am.sport = ?",
        (sport_key,),
    ).fetchone()


def load_active(conn, config, cache, sport_key):
    row = active_row(conn, sport_key)
    if row is None:
        raise ModelUnavailableError(
            f"The {SPORTS[sport_key].name} model is not trained yet. Run: flask --app app init"
        )
    return cache.get_or_load(row["id"], lambda: _load_row(config, row))


def load_version_for_activation(conn, config, sport_key, source, version):
    row = conn.execute(
        "SELECT * FROM model_versions WHERE sport = ? AND source = ? AND version = ?",
        (sport_key, source, version),
    ).fetchone()
    if row is None:
        return None
    return _load_row(config, row), row["id"]


def activate(conn, config, sport_key, source, version):
    found = load_version_for_activation(conn, config, sport_key, source, version)
    if found is None:
        raise TrainingError("No such model version for this sport.")
    _loaded, model_id = found
    with write_txn(conn):
        conn.execute(
            "INSERT INTO active_models (sport, model_version_id, activated_at) VALUES (?, ?, ?)"
            " ON CONFLICT (sport) DO UPDATE SET model_version_id = excluded.model_version_id,"
            " activated_at = excluded.activated_at",
            (sport_key, model_id, utc_now()),
        )
    return model_id


# ------------------------------------------------------------------ clean-up

def clean_artefacts(conn, config, now=None):
    """Remove stale temp files, and artefacts with no registered row once they are old enough.

    The registered names are read under the write lock, so a training cannot commit between the
    read and the deletes. A training that has renamed its file but not yet committed is protected
    by the age limit (config.artefact_grace_seconds).
    """
    now = time.time() if now is None else now
    directory = Path(config.artefact_dir)
    removed = {"temp_files": 0, "orphans": 0}
    if not directory.is_dir():
        return removed
    with write_txn(conn):
        registered = {row[0] for row in conn.execute("SELECT artefact_name FROM model_versions")}
        for entry in directory.iterdir():
            if not entry.is_file():
                continue
            try:
                age = now - entry.stat().st_mtime
            except OSError:
                continue
            if TEMP_RE.fullmatch(entry.name):
                if age > TEMP_MAX_AGE_SECONDS and _try_remove(entry):
                    removed["temp_files"] += 1
            elif ARTEFACT_RE.fullmatch(entry.name) and entry.name not in registered:
                if age > config.artefact_grace_seconds and _try_remove(entry):
                    removed["orphans"] += 1
    return removed


def _try_remove(path):
    try:
        os.remove(path)
        return True
    except OSError:
        return False
