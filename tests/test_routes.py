"""Every route: the route table, hostile input, refusals, headers, leaks, notices, escaping and artefacts."""

import re
import shutil
import sqlite3
from pathlib import Path
from urllib.parse import quote

import pytest

from sports_predict import Config, create_app, data, db
from sports_predict.training import train_and_publish

from .conftest import ROOT, FAST
from .procs import PAYLOADS

NBA = PAYLOADS["nba"]
IGNORED_METHODS = {"HEAD", "OPTIONS"}

# Every route the app is allowed to have. A new route must be added here with its methods.
EXPECTED_ROUTES = {
    ("static", "/static/<path:filename>", ("GET",)),
    ("web.home", "/", ("GET",)),
    ("web.predict_page", "/predict", ("GET",)),
    ("web.about", "/about", ("GET",)),
    ("web.api_team_stats", "/api/team_stats", ("GET",)),
    ("web.api_predict", "/api/predict", ("POST",)),
    ("web.api_outcome", "/api/predictions/<string:prediction_id>/outcome", ("POST",)),
    ("web.api_predictions", "/api/predictions", ("GET",)),
    ("web.api_models", "/api/models", ("GET",)),
}

HOSTILE_VALUES = [
    "%00", "..%2F..%2Fetc%2Fpasswd", "..\\..\\windows", "99999999999999999999999999", "-1", "0",
    "'; DROP TABLE predictions;--", "<script>alert(1)</script>", "a" * 5000, "%ff%fe", "1e999", "null",
    "NaN", "Infinity", "%E2%80%AE", "\u0000", "[]", "{}",
]
HOSTILE_BODIES = [
    b"", b"[]", b"null", b"true", b"1", b'"text"', b"{", b"\xff\xfe\x00", b'{"sport": 1}',
    b'{"sport": "nba", "rebounds": NaN}', b'{"sport": "nba", "rebounds": 1e999}',
    b'{"sport": "nba", "rebounds": "44"}', b'{"outcome": "A", "team1_score": 1e999, "team2_score": 0}',
    b'{"sport": "nba", "home_team": "Miami Heat", "away_team": "Miami Heat"}',
    b"[" * 15000, b'{"a": ' + b"[" * 3000 + b"]" * 3000 + b"}", b'{"sport": "nba"' + b" " * 40,
    b"<script>alert(1)</script>",
]
BODY_TYPES = ["application/json", "text/plain", "application/x-www-form-urlencoded", "multipart/form-data"]


@pytest.fixture(scope="module")
def module_app(tmp_path_factory):
    """One trained app for the read-only tests in this module. Each test gets its own client."""
    root = tmp_path_factory.mktemp("routes")
    cfg = Config(
        database=str(root / "data" / "sports.db"),
        artefact_dir=str(root / "artefacts"),
        dataset_dir=str(ROOT / "datasets"),
        artefact_grace_seconds=3600,
        **FAST,
    )
    app = create_app(cfg)
    result = app.test_cli_runner().invoke(args=["init"])
    assert result.exit_code == 0, result.output
    return app


@pytest.fixture
def client(module_app):
    return module_app.test_client()


def _route_rows(app):
    rows = []
    for rule in app.url_map.iter_rules():
        methods = tuple(sorted(rule.methods - IGNORED_METHODS))
        rows.append((rule.endpoint, rule.rule, methods))
    return rows


def _concrete(rule_text, value):
    return re.sub(r"<(?:[a-z]+:)?[a-z_]+>", lambda _m: quote(value, safe=""), rule_text)


# ---------------------------------------------------------------- the route table

def test_every_route_has_an_expectation(module_app):
    actual = {(endpoint, rule, methods) for endpoint, rule, methods in _route_rows(module_app)}
    expected = {(endpoint, rule, tuple(sorted(methods))) for endpoint, rule, methods in EXPECTED_ROUTES}
    missing = expected - actual
    unexpected = actual - expected
    assert not missing, f"routes that disappeared: {sorted(missing)}"
    assert not unexpected, f"new routes without an expectation: {sorted(unexpected)}"


# ---------------------------------------------------------------- hostile input never gives 500

def test_hostile_path_and_query_values_never_give_500(module_app, client):
    failures = []
    for endpoint, rule_text, methods in _route_rows(module_app):
        if endpoint == "static" or not methods:
            continue
        for value in HOSTILE_VALUES:
            path = _concrete(rule_text, value)
            query = f"?sport={quote(value)}&team1={quote(value)}&team2={quote(value)}&before={quote(value)}"
            for method in methods:
                response = client.open(path + query, method=method, json={"sport": value} if method == "POST" else None)
                if response.status_code >= 500:
                    failures.append((method, path[:60], response.status_code))
    assert failures == []


def test_hostile_bodies_and_content_types_never_give_500(module_app, client):
    failures = []
    for path in ("/api/predict", "/api/predictions/1/outcome", "/api/predictions/99999/outcome"):
        for body in HOSTILE_BODIES:
            for content_type in BODY_TYPES:
                response = client.post(path, data=body, content_type=content_type)
                if response.status_code >= 500:
                    failures.append((path, content_type, body[:30], response.status_code))
    assert failures == []


def test_hostile_json_sport_and_team_values_are_refused_as_400(module_app, client):
    for payload in ({"sport": None}, {"sport": ["nba"]}, {"sport": "NBA"}, {**NBA, "home_team": None},
                    {**NBA, "rebounds": [1]}, {**NBA, "rebounds": None}):
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 400, payload
        assert "error" in response.get_json()


# ---------------------------------------------------------------- refusals at the edge

@pytest.mark.parametrize("path", ["/", "/predict", "/about", "/api/models", "/api/team_stats?sport=nba"])
def test_wrong_host_is_refused_on_every_kind_of_page(client, path):
    response = client.get(path, headers={"Host": "evil.example"})
    assert response.status_code == 400
    assert b"evil.example" not in response.data


def test_foreign_origin_on_a_post_is_refused(client):
    response = client.post("/api/predict", json=NBA, headers={"Origin": "https://evil.example"})
    assert response.status_code == 400
    assert response.get_json()["error"]


def test_wrong_content_type_on_api_post_is_415_json(client):
    response = client.post("/api/predict", data=b"{}", content_type="text/plain")
    assert response.status_code == 415
    assert response.get_json() == {"error": "Send the request as application/json."}


def test_oversized_body_is_413_with_a_generic_message(client):
    response = client.post("/api/predict", data=b"{" + b" " * (17 * 1024), content_type="application/json")
    assert response.status_code == 413
    assert response.get_json()["error"] == "The request body is too large."


# ---------------------------------------------------------------- headers and leaks

EXPECTED_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
}


def _sample_answers(client):
    return [
        client.get("/"),
        client.get("/predict"),
        client.get("/predict?sport=nope"),
        client.get("/about"),
        client.get("/api/models"),
        client.get("/api/team_stats?sport=nba&team1=x&team2=y"),
        client.get("/api/predictions"),
        client.get("/api/predictions?before=abc"),
        client.get("/static/css/does-not-exist.css"),
        client.get("/no-such-page"),
        client.post("/api/models"),
        client.post("/api/predict", data=b"{}", content_type="text/plain"),
        client.post("/api/predict", data=b"[]", content_type="application/json"),
        client.post("/api/predict", json={**NBA, "rebounds": "x"}),
        client.post("/api/predict", json={**NBA, "rebounds": 44}, headers={"Origin": "https://x.example"}),
        client.post("/api/predict", data=b" " * 17000, content_type="application/json"),
        client.post("/api/predictions/1/outcome", json={"outcome": "A"}),
        client.get("/", headers={"Host": "other.example"}),
    ]


def test_security_headers_are_on_every_kind_of_answer(client):
    answers = _sample_answers(client)
    assert {a.status_code for a in answers} >= {200, 400, 404, 405, 413, 415}
    for response in answers:
        assert response.headers["Content-Security-Policy"].startswith("default-src 'self'")
        assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
        assert "'unsafe-inline'" not in response.headers["Content-Security-Policy"]
        for name, value in EXPECTED_HEADERS.items():
            assert response.headers[name] == value, (response.status_code, name)


def test_no_stack_trace_or_path_is_ever_in_a_body(client):
    forbidden = ["Traceback", 'File "', str(ROOT), str(ROOT).replace("\\", "/"), ".py\"", "sqlite3", "OperationalError"]
    for response in _sample_answers(client):
        text = response.get_data(as_text=True)
        for needle in forbidden:
            assert needle not in text, (response.status_code, needle)


def test_unexpected_error_shows_the_generic_message_only(module_app, client, monkeypatch):
    from sports_predict import services

    def explode(_conn):
        raise RuntimeError(f"secret detail at {ROOT}")

    monkeypatch.setattr(services, "model_summaries", explode)
    response = client.get("/about")
    assert response.status_code == 500
    text = response.get_data(as_text=True)
    assert "Something went wrong." in text
    assert "secret detail" not in text and str(ROOT) not in text
    response = client.get("/api/models")
    assert response.status_code == 500
    assert response.get_json() == {"error": "Something went wrong."}


# ---------------------------------------------------------------- simulated-data notice

@pytest.mark.parametrize("path", ["/", "/predict", "/about"])
def test_simulated_notice_is_on_every_data_page(client, path):
    text = client.get(path).get_data(as_text=True).lower()
    assert "simulated" in text
    assert "real" in text


# ---------------------------------------------------------------- hostile team names are escaped

def test_hostile_team_names_from_an_imported_file_are_escaped_in_html(module_app, client):
    config = module_app.extensions["sports_predict"]["config"]
    hostile = "<img src=x onerror=alert(1)>"
    raw = data.simulated_csv("nba").decode("utf-8").replace("Miami Heat", hostile).encode("utf-8")
    conn = db.connect(config.database)
    try:
        parsed = data.parse_csv("nba", raw, max_bytes=config.max_import_bytes, max_rows=config.max_import_rows)
        data.store_import(conn, parsed, "imported")
        train_and_publish(conn, config, "nba", "imported", 3)
    finally:
        conn.close()
    fresh = create_app(config).test_client()
    body = fresh.get("/predict?sport=nba").get_data(as_text=True)
    assert "<img src=x" not in body
    assert "&lt;img src=x onerror=alert(1)&gt;" in body
    about = fresh.get("/about").get_data(as_text=True)
    assert "<img src=x" not in about


# ---------------------------------------------------------------- artefact failures are 503

def _active_artefact(app):
    config = app.extensions["sports_predict"]["config"]
    conn = db.connect(config.database)
    try:
        name = conn.execute(
            "SELECT mv.artefact_name FROM active_models am JOIN model_versions mv ON mv.id = am.model_version_id"
            " WHERE am.sport = 'nba'"
        ).fetchone()[0]
    finally:
        conn.close()
    return config, Path(config.artefact_dir) / name


@pytest.fixture
def own_app(tmp_path):
    root = tmp_path / "own"
    cfg = Config(
        database=str(root / "data" / "sports.db"),
        artefact_dir=str(root / "artefacts"),
        dataset_dir=str(ROOT / "datasets"),
        artefact_grace_seconds=3600,
        **FAST,
    )
    app = create_app(cfg)
    assert app.test_cli_runner().invoke(args=["init"]).exit_code == 0
    return app


def _predict_status(app):
    return app.test_client().post("/api/predict", json=NBA)


def test_tampered_artefact_gives_503(own_app):
    _config, path = _active_artefact(own_app)
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    path.write_bytes(bytes(raw))
    response = _predict_status(create_app(_config))
    assert response.status_code == 503
    assert "error" in response.get_json()


def test_truncated_artefact_gives_503(own_app):
    config, path = _active_artefact(own_app)
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    assert _predict_status(create_app(config)).status_code == 503


def test_missing_artefact_gives_503_without_the_path(own_app):
    config, path = _active_artefact(own_app)
    path.unlink()
    response = _predict_status(create_app(config))
    assert response.status_code == 503
    assert str(config.artefact_dir) not in response.get_data(as_text=True)


def test_path_escaping_artefact_name_gives_503(own_app):
    config, path = _active_artefact(own_app)
    outside = Path(config.artefact_dir).parent / path.name
    shutil.copy(path, outside)
    conn = sqlite3.connect(config.database)
    try:
        conn.execute("PRAGMA ignore_check_constraints = ON")
        conn.execute("UPDATE model_versions SET artefact_name = ? WHERE sport = 'nba' AND source = 'simulated'",
                     (f"../{path.name}",))
        conn.commit()
    finally:
        conn.close()
    response = _predict_status(create_app(config))
    assert response.status_code == 503
    assert "error" in response.get_json()
