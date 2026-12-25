"""Predictions, idempotency, outcomes, history, team statistics and page context."""

import json
import math
import re

import numpy as np

from .db import canonical_json, sha256_hex, utc_now, write_txn
from .errors import ConflictError, NotFoundError, ValidationError
from .sports import OUTCOME_A, OUTCOME_B, OUTCOME_DRAW, SPORT_ORDER, SPORTS
from .training import ALGORITHM_LABELS, active_row, feature_matrix, load_active, version_label

EXPECTED_NOTE = "Expected scores are averages. They can differ from the predicted winner."
HISTORY_SIZE = 5
PAGE_SIZE = 50
KEY_RE = re.compile(r"[A-Za-z0-9._:-]{1,128}")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


def _reject_constant(name):
    raise ValueError(name)


def parse_json_object(raw):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValidationError("The body must be UTF-8 JSON.") from None
    try:
        value = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise ValidationError("The body is not valid JSON.") from None
    if not isinstance(value, dict):
        raise ValidationError("The body must be a JSON object.")
    return value


def check_idempotency_key(value):
    if value is None:
        return None
    if not KEY_RE.fullmatch(value):
        raise ValidationError("Idempotency-Key must be 1 to 128 letters, digits, dots, colons, dashes or underscores.")
    return value


def _team(value, teams, field):
    if not isinstance(value, str) or not value or len(value) > 80 or _CONTROL_RE.search(value):
        raise ValidationError(f"{field} must be a team name.")
    if value not in teams:
        raise ValidationError(f"{field} is not a team in the active model's data.")
    return value


def _number(value, field_name, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field_name} must be a number.")
    if field.integer and not isinstance(value, int):
        raise ValidationError(f"{field_name} must be a whole number.")
    if not math.isfinite(value):
        raise ValidationError(f"{field_name} must be a finite number.")
    if value < field.minimum or value > field.maximum:
        raise ValidationError(f"{field_name} must be between {field.minimum:g} and {field.maximum:g}.")
    return int(value) if field.integer else float(value)


def normalise_input(sport, loaded, payload):
    """Check every field against the sport's rules and the active model's catalogue."""
    expected = set(sport.input_fields) | {"sport"}
    unknown = [key for key in payload if key not in expected]
    if unknown:
        raise ValidationError("The request has a field that is not allowed.")
    for key in sport.input_fields:
        if key not in payload:
            raise ValidationError(f"The field {key} is required.")
    catalog = loaded.catalog
    teams = set(catalog["teams"])
    team_a = _team(payload[sport.input_team_a], teams, sport.input_team_a)
    team_b = _team(payload[sport.input_team_b], teams, sport.input_team_b)
    if team_a == team_b:
        raise ValidationError("The two teams must be different.")
    values = {"sport": sport.key, sport.input_team_a: team_a, sport.input_team_b: team_b}
    for name in sport.categorical:
        value = payload[name]
        if name == "toss_winner":
            if value not in (team_a, team_b):
                raise ValidationError("The toss winner must be one of the two teams.")
        elif name == "toss_decision":
            if value not in ("bat", "field"):
                raise ValidationError("The toss decision must be bat or field.")
        elif name == "venue":
            if not isinstance(value, str) or value not in catalog.get("venues", []):
                raise ValidationError("The venue is not in the active model's data.")
        values[name] = value
    for field in sport.numeric:
        values[field.name] = _number(payload[field.name], field.name, field)
    return values


def _features_of(sport, values):
    features = {name: values[name] for name in sport.categorical}
    features.update({field.name: float(values[field.name]) for field in sport.numeric})
    return features


def _label(sport, outcome, team_a, team_b):
    if outcome == OUTCOME_A:
        return team_a
    if outcome == OUTCOME_B:
        return team_b
    return "Draw"


def _history(conn, sport, loaded, team1, team2):
    rows = conn.execute(
        "SELECT team_a, team_b, played_on, score_a, score_b, outcome FROM matches"
        " WHERE sport = ? AND source = ? AND ((team_a = ? AND team_b = ?) OR (team_a = ? AND team_b = ?))"
        " ORDER BY (played_on IS NULL), played_on DESC, id DESC LIMIT ?",
        (sport.key, loaded.source, team1, team2, team2, team1, HISTORY_SIZE),
    ).fetchall()
    history = []
    for row in rows:
        if row["team_a"] == team1:
            score = f"{row['score_a']} - {row['score_b']}"
        else:
            score = f"{row['score_b']} - {row['score_a']}"
        if row["outcome"] == OUTCOME_A:
            winner = row["team_a"]
        elif row["outcome"] == OUTCOME_B:
            winner = row["team_b"]
        else:
            winner = "Draw"
        history.append({
            "team1": team1,
            "team2": team2,
            "winner": winner,
            "score": score,
            "played_on": row["played_on"],
        })
    return history


def compute_prediction(conn, sport, loaded, values):
    team1 = values[sport.input_team_a]
    team2 = values[sport.input_team_b]
    matrix = feature_matrix(sport, [(team1, team2, _features_of(sport, values))])
    classifier = loaded.bundle["classifier"]
    regressor = loaded.bundle["regressor"]
    proba = classifier.predict_proba(matrix)[0]
    scores = np.clip(regressor.predict(matrix)[0], 0, None)
    classes = loaded.bundle["classes"]
    probabilities = [
        {
            "outcome": outcome,
            "label": _label(sport, outcome, team1, team2),
            "percent": round(float(p) * 100, 1),
        }
        for outcome, p in zip(classes, proba)
    ]
    best = int(np.argmax(proba))
    score1 = round(float(scores[0]), 1)
    score2 = round(float(scores[1]), 1)
    if sport.key == "ipl":
        expected = f"{team1}: {score1:.1f} runs, {team2}: {score2:.1f} runs"
    else:
        expected = f"{team1} {score1:.1f} - {score2:.1f} {team2}"
    chosen = loaded.metrics["chosen"]
    return {
        "sport": sport.key,
        "team1": team1,
        "team2": team2,
        "predicted_winner": _label(sport, classes[best], team1, team2),
        "win_probability": round(float(proba[best]) * 100, 1),
        "probabilities": probabilities,
        "expected_details": {"team1_val": score1, "team2_val": score2, "label": sport.score_label},
        "expected_score": expected,
        "expected_note": EXPECTED_NOTE,
        "model_version": loaded.label,
        "model_name": ALGORITHM_LABELS[loaded.algorithm],
        "model_accuracy": round(chosen["accuracy"] * 100, 1),
        "data_source": loaded.source,
        "prediction_mode": sport.prediction_mode,
        "mode_text": sport.mode_text,
        "beats_baseline": bool(loaded.metrics["beats_baseline"]),
        "comparison": loaded.metrics["comparison"],
        "comparison_text": loaded.metrics["comparison_text"],
        "history": _history(conn, sport, loaded, team1, team2),
    }


def _payload_hash(payload):
    """Hash of the canonical raw request. Non-finite numbers get a fixed spelling, so validation still runs."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=True)
    return sha256_hex(text)


def _replay_or_conflict(conn, key, request_hash):
    """Inside a write transaction: the stored (id, answer) for this key, None if the key is new."""
    existing = conn.execute(
        "SELECT id, request_hash, result_json FROM predictions WHERE idempotency_key = ?",
        (key,),
    ).fetchone()
    if existing is None:
        return None
    if existing["request_hash"] != request_hash:
        raise ConflictError("This Idempotency-Key was already used for a different request.")
    return existing["id"], json.loads(existing["result_json"])


def predict(conn, config, cache, payload, key=None):
    """Returns (response dict, replayed flag).

    1. With a key: one write transaction looks the key up before anything else, so a retry gets the
       stored answer whatever the active model is now, and a different payload gets 409.
    2. A new request loads the model, checks the input and computes outside any lock, so slow work
       does not hold up other writers.
    3. One write transaction checks the key again and inserts. The key is UNIQUE, so two racing
       requests with one key cannot both insert; the one that lost gets the stored answer.
    """
    sport_key = payload.get("sport")
    if not isinstance(sport_key, str) or sport_key not in SPORTS:
        raise ValidationError("The sport must be ipl, football or nba.")
    sport = SPORTS[sport_key]
    request_hash = _payload_hash(payload)
    if key is not None:
        with write_txn(conn):
            stored = _replay_or_conflict(conn, key, request_hash)
        if stored is not None:
            return {"prediction_id": stored[0], **stored[1]}, True
    loaded = load_active(conn, config, cache, sport_key)
    values = normalise_input(sport, loaded, payload)
    result = compute_prediction(conn, sport, loaded, values)
    with write_txn(conn):
        if key is not None:
            stored = _replay_or_conflict(conn, key, request_hash)
            if stored is not None:
                return {"prediction_id": stored[0], **stored[1]}, True
        cursor = conn.execute(
            "INSERT INTO predictions (sport, model_version_id, input_json, result_json, idempotency_key,"
            " request_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (sport.key, loaded.id, canonical_json(values), canonical_json(result), key, request_hash, utc_now()),
        )
        return {"prediction_id": cursor.lastrowid, **result}, False


def _outcome_body(payload):
    expected = {"outcome", "team1_score", "team2_score"}
    if set(payload) != expected:
        raise ValidationError("The body must contain outcome, team1_score and team2_score only.")
    outcome = payload["outcome"]
    if outcome not in (OUTCOME_A, OUTCOME_B, OUTCOME_DRAW):
        raise ValidationError("The outcome must be A, B or Draw.")
    scores = []
    for name in ("team1_score", "team2_score"):
        value = payload[name]
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 400:
            raise ValidationError(f"{name} must be a whole number from 0 to 400.")
        scores.append(value)
    score1, score2 = scores
    if outcome == OUTCOME_A and not score1 > score2:
        raise ValidationError("The outcome does not match the scores.")
    if outcome == OUTCOME_B and not score2 > score1:
        raise ValidationError("The outcome does not match the scores.")
    if outcome == OUTCOME_DRAW and score1 != score2:
        raise ValidationError("The outcome does not match the scores.")
    return outcome, score1, score2


def record_outcome(conn, prediction_id, payload):
    outcome, score1, score2 = _outcome_body(payload)
    with write_txn(conn):
        row = conn.execute("SELECT sport FROM predictions WHERE id = ?", (prediction_id,)).fetchone()
        if row is None:
            raise NotFoundError("No such prediction.")
        if outcome == OUTCOME_DRAW and row["sport"] != "football":
            raise ValidationError("Only football matches can end in a draw.")
        if conn.execute("SELECT 1 FROM outcomes WHERE prediction_id = ?", (prediction_id,)).fetchone():
            raise ConflictError("An outcome is already recorded for this prediction.")
        recorded = utc_now()
        conn.execute(
            "INSERT INTO outcomes (prediction_id, outcome, team1_score, team2_score, recorded_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (prediction_id, outcome, score1, score2, recorded),
        )
    return {
        "prediction_id": prediction_id,
        "outcome": {"outcome": outcome, "team1_score": score1, "team2_score": score2, "recorded_at": recorded},
    }


def list_predictions(conn, before=None):
    params = []
    where = ""
    if before is not None:
        where = "WHERE p.id < ?"
        params.append(before)
    rows = conn.execute(
        "SELECT p.id, p.sport, p.result_json, p.created_at, mv.sport AS mv_sport, mv.source AS mv_source,"
        " mv.version AS mv_version, o.outcome, o.team1_score, o.team2_score, o.recorded_at"
        " FROM predictions p JOIN model_versions mv ON mv.id = p.model_version_id"
        f" LEFT JOIN outcomes o ON o.prediction_id = p.id {where}"
        " ORDER BY p.id DESC LIMIT ?",
        (*params, PAGE_SIZE + 1),
    ).fetchall()
    has_more = len(rows) > PAGE_SIZE
    items = []
    for row in rows[:PAGE_SIZE]:
        result = json.loads(row["result_json"])
        outcome = None
        if row["outcome"] is not None:
            outcome = {
                "outcome": row["outcome"],
                "team1_score": row["team1_score"],
                "team2_score": row["team2_score"],
                "recorded_at": row["recorded_at"],
            }
        items.append({
            "prediction_id": row["id"],
            "sport": row["sport"],
            "team1": result["team1"],
            "team2": result["team2"],
            "predicted_winner": result["predicted_winner"],
            "win_probability": result["win_probability"],
            "created_at": row["created_at"],
            "model_version": version_label(row["mv_sport"], row["mv_source"], row["mv_version"]),
            "outcome": outcome,
        })
    next_before = rows[PAGE_SIZE - 1]["id"] if has_more else None
    return {"predictions": items, "next_before": next_before}


def team_stats(conn, config, cache, sport_key, team1, team2):
    if sport_key not in SPORTS:
        raise ValidationError("The sport must be ipl, football or nba.")
    sport = SPORTS[sport_key]
    loaded = load_active(conn, config, cache, sport_key)
    teams = set(loaded.catalog["teams"])
    _team(team1, teams, "team1")
    _team(team2, teams, "team2")
    if sport_key == "ipl":
        venues = loaded.catalog.get("venues", [])
        suggested = loaded.catalog.get("home_venue", {}).get(team1) or (venues[0] if venues else None)
        return {"suggested_venue": suggested}
    averages = loaded.catalog.get("home_averages", {}).get(team1, {})
    stats = {}
    for field in sport.numeric:
        value = averages.get(field.name, field.default)
        stats[field.name] = int(round(value)) if field.integer else round(float(value), 1)
    return stats


def model_summaries(conn):
    """One entry per sport, with metadata and metrics from the active model (no file read)."""
    summaries = []
    for key in SPORT_ORDER:
        sport = SPORTS[key]
        row = active_row(conn, key)
        entry = {
            "key": key,
            "name": sport.name,
            "available": row is not None,
            "prediction_mode": sport.prediction_mode,
            "mode_text": sport.mode_text,
            "score_label": sport.score_label,
            "data_source": None,
            "version": None,
            "algorithm": None,
            "chosen_algorithm": None,
            "trained_rows": None,
            "test_rows": None,
            "split": None,
            "seed": None,
            "metrics": None,
            "beats_baseline": None,
            "comparison": None,
            "comparison_text": None,
            "calibration": None,
            "score_mae": None,
            "score_mae_baseline": None,
            "model_accuracy": None,
            "teams": [],
            "venues": [],
            "numeric_fields": [field.as_dict() for field in sport.numeric],
        }
        if row is not None:
            metrics = json.loads(row["metrics"])
            catalog = json.loads(row["catalog"])
            entry.update({
                "data_source": row["source"],
                "version": version_label(row["sport"], row["source"], row["version"]),
                "algorithm": ALGORITHM_LABELS[row["algorithm"]],
                "chosen_algorithm": metrics["chosen_algorithm"],
                "trained_rows": row["trained_rows"],
                "test_rows": row["test_rows"],
                "split": row["split"],
                "seed": row["seed"],
                "metrics": {
                    "baseline": metrics["baseline"],
                    "logistic_regression": metrics["logistic_regression"],
                    "random_forest": metrics["random_forest"],
                    "chosen": metrics["chosen"],
                },
                "beats_baseline": metrics["beats_baseline"],
                "comparison": metrics["comparison"],
                "comparison_text": metrics["comparison_text"],
                "calibration": metrics["calibration"],
                "score_mae": metrics["score_mae"],
                "score_mae_baseline": metrics["score_mae_baseline"],
                "model_accuracy": round(metrics["chosen"]["accuracy"] * 100, 1),
                "teams": catalog["teams"],
                "venues": catalog.get("venues", []),
            })
        summaries.append(entry)
    return summaries


def data_notice(models):
    available = [m for m in models if m["available"]]
    if not available:
        return "No model is active yet. Run flask --app app init to train on the bundled simulated data."
    if any(m["data_source"] == "simulated" for m in available):
        return (
            "The bundled match data is simulated: it was generated to resemble matches and is not real "
            "results. Every prediction here is a scenario on that data."
        )
    return "The active models are trained on imported match files. Predictions are scenarios, not forecasts."


def predict_page_sports(models):
    sports = {}
    for entry in models:
        sports[entry["key"]] = {
            "name": entry["name"],
            "available": entry["available"],
            "teams": entry["teams"],
            "venues": entry["venues"] if entry["key"] == "ipl" else [],
            "data_source": entry["data_source"],
            "prediction_mode": entry["prediction_mode"],
            "mode_text": entry["mode_text"],
            "model_version": entry["version"],
            "beats_baseline": entry["beats_baseline"],
            "comparison": entry["comparison"],
            "comparison_text": entry["comparison_text"],
            "numeric_fields": entry["numeric_fields"],
        }
    return sports

