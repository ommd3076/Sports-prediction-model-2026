"""Application factory: configuration, security headers and error responses."""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from flask import Flask, g, jsonify, render_template, request
from jinja2 import TemplateNotFound
from werkzeug.exceptions import HTTPException

from . import db
from .errors import AppError, PayloadTooLargeError
from .training import ModelCache

ROOT = Path(__file__).resolve().parent.parent
MAX_BODY_BYTES = 16 * 1024
STATE_KEY = "sports_predict"
log = logging.getLogger("sports_predict")

CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:;"
    " font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none';"
    " form-action 'self'; frame-ancestors 'none'"
)
HTTP_MESSAGES = {
    400: "The request is not valid.",
    404: "Not found.",
    405: "That method is not allowed here.",
    413: "The request body is too large.",
    415: "Send the request as application/json.",
}


@dataclass(frozen=True)
class Config:
    database: str = str(ROOT / "instance" / "sports.db")
    artefact_dir: str = str(ROOT / "instance" / "artefacts")
    dataset_dir: str = str(ROOT / "datasets")
    hosts: tuple = ("127.0.0.1", "localhost")
    forest_trees: int = 200
    cv_folds: int = 5
    lr_c_grid: tuple = (0.1, 1.0, 10.0)
    rf_depth_grid: tuple = (4, 8)
    artefact_grace_seconds: int = 3600
    max_import_bytes: int = 20 * 1024 * 1024
    max_import_rows: int = 200000

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        values = {}
        if env.get("SPORTS_DB"):
            values["database"] = env["SPORTS_DB"]
        if env.get("SPORTS_ARTEFACTS"):
            values["artefact_dir"] = env["SPORTS_ARTEFACTS"]
        if env.get("SPORTS_HOSTS"):
            extra = [h.strip().lower() for h in env["SPORTS_HOSTS"].split(",") if h.strip()]
            values["hosts"] = tuple(dict.fromkeys(("127.0.0.1", "localhost") + tuple(extra)))
        if env.get("SPORTS_FOREST_TREES"):
            values["forest_trees"] = int(env["SPORTS_FOREST_TREES"])
        if env.get("SPORTS_LR_C_GRID"):
            values["lr_c_grid"] = tuple(float(v) for v in env["SPORTS_LR_C_GRID"].split(","))
        if env.get("SPORTS_RF_DEPTH_GRID"):
            values["rf_depth_grid"] = tuple(int(v) for v in env["SPORTS_RF_DEPTH_GRID"].split(","))
        if env.get("SPORTS_ARTEFACT_GRACE"):
            values["artefact_grace_seconds"] = int(env["SPORTS_ARTEFACT_GRACE"])
        return cls(**values)


def create_app(config=None):
    cfg = config if config is not None else Config.from_env()
    app = Flask(
        "sports_predict",
        template_folder=str(ROOT / "templates"),
        static_folder=str(ROOT / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES
    app.config["PROPAGATE_EXCEPTIONS"] = False
    app.extensions[STATE_KEY] = {"config": cfg, "cache": ModelCache()}

    conn = db.connect(cfg.database)
    try:
        db.migrate(conn)
    finally:
        conn.close()

    from . import cli, web

    app.register_blueprint(web.bp)
    cli.register(app)
    _install_hooks(app)
    return app


def _install_hooks(app):
    @app.teardown_appcontext
    def _close_db(_exc):
        conn = g.pop("db", None)
        if conn is not None:
            conn.close()

    @app.before_request
    def _check_request():
        cfg = app.extensions[STATE_KEY]["config"]
        hostname = urlsplit("//" + request.host).hostname or ""
        if hostname.lower() not in cfg.hosts:
            return _error(400, "This host is not allowed.")
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            origin = request.headers.get("Origin")
            if origin is not None:
                parts = urlsplit(origin)
                if parts.scheme not in ("http", "https") or parts.netloc.lower() != request.host.lower():
                    return _error(400, "Cross-origin requests are refused.")
            routed = request.routing_exception is None
            if routed and request.path.startswith("/api/") and request.mimetype != "application/json":
                return _error(415, HTTP_MESSAGES[415])
        return None

    @app.after_request
    def _headers(response):
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(AppError)
    def _app_error(err):
        return _error(err.status, err.message)

    @app.errorhandler(HTTPException)
    def _http_error(err):
        status = err.code or 500
        if status == 413:
            return _error(413, PayloadTooLargeError.message)
        return _error(status, HTTP_MESSAGES.get(status, "Something went wrong."))

    @app.errorhandler(Exception)
    def _unexpected(err):
        log.exception("unhandled error: %s", type(err).__name__)
        return _error(500, "Something went wrong.")


def _error(status, message):
    if request.path.startswith("/api/"):
        return jsonify({"error": message}), status
    try:
        return render_template("error.html", status=status, message=message), status
    except TemplateNotFound:
        return f"{status} {message}", status, {"Content-Type": "text/plain; charset=utf-8"}

