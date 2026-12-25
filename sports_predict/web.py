"""Pages and the JSON API. Handlers only parse the request and call services."""

import re

from flask import Blueprint, current_app, g, jsonify, render_template, request

from . import db, services
from .errors import NotFoundError, ValidationError
from .sports import SPORTS
from .training import ModelCache

bp = Blueprint("web", __name__)
_ID_RE = re.compile(r"[1-9][0-9]{0,17}")


def _state():
    from . import STATE_KEY

    return current_app.extensions[STATE_KEY]


def _config():
    return _state()["config"]


def _cache() -> ModelCache:
    return _state()["cache"]


def get_db():
    if "db" not in g:
        g.db = db.connect(_config().database)
    return g.db


def _models():
    return services.model_summaries(get_db())


@bp.get("/")
def home():
    models = _models()
    return render_template("index.html", models=models, data_notice=services.data_notice(models))


@bp.get("/predict")
def predict_page():
    selected = request.args.get("sport", "ipl")
    if selected not in SPORTS:
        selected = "ipl"
    models = _models()
    return render_template(
        "predict.html",
        selected_sport=selected,
        sports=services.predict_page_sports(models),
    )


@bp.get("/about")
def about():
    return render_template("about.html", models=_models())


@bp.get("/api/team_stats")
def api_team_stats():
    stats = services.team_stats(
        get_db(), _config(), _cache(),
        request.args.get("sport", ""),
        request.args.get("team1", ""),
        request.args.get("team2", ""),
    )
    return jsonify(stats)


@bp.post("/api/predict")
def api_predict():
    payload = services.parse_json_object(request.get_data(cache=False))
    key = services.check_idempotency_key(request.headers.get("Idempotency-Key"))
    response, replayed = services.predict(get_db(), _config(), _cache(), payload, key)
    result = jsonify(response)
    if replayed:
        result.headers["Idempotent-Replay"] = "true"
    return result


@bp.post("/api/predictions/<string:prediction_id>/outcome")
def api_outcome(prediction_id):
    if not _ID_RE.fullmatch(prediction_id):
        raise NotFoundError("No such prediction.")
    payload = services.parse_json_object(request.get_data(cache=False))
    return jsonify(services.record_outcome(get_db(), int(prediction_id), payload))


@bp.get("/api/predictions")
def api_predictions():
    raw = request.args.get("before")
    before = None
    if raw is not None:
        if not _ID_RE.fullmatch(raw):
            raise ValidationError("before must be a prediction id.")
        before = int(raw)
    return jsonify(services.list_predictions(get_db(), before))


@bp.get("/api/models")
def api_models():
    return jsonify({"models": _models()})
