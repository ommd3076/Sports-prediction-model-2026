"""HTTP behaviour: routes, hostile input, host and origin checks, headers, pages and errors."""

import json

import pytest

from sports_predict import Config, create_app

NBA = {
    "sport": "nba", "home_team": "Miami Heat", "away_team": "Boston Celtics",
    "rebounds": 44, "assists": 25, "shooting_percentage": 46.0,
}
ALLOWED = {200, 400, 404, 405, 409, 413, 415, 503}


def _json_error(response):
    body = response.get_json()
    assert isinstance(body, dict) and isinstance(body.get("error"), str)
    return body["error"]


# ---------------------------------------------------------------- routes and pages

def test_route_table_has_the_planned_endpoints(app):
    endpoints = {rule.endpoint for rule in app.url_map.iter_rules()}
    assert {"web.home", "web.predict_page", "web.about"} <= endpoints
    rules = {rule.rule for rule in app.url_map.iter_rules()}
    assert {"/api/team_stats", "/api/predict", "/api/predictions/<string:prediction_id>/outcome",
            "/api/predictions", "/api/models"} <= rules


@pytest.mark.parametrize("path", ["/", "/predict", "/about", "/predict?sport=nba", "/predict?sport=zzz"])
def test_pages_render_and_mention_simulated_data(trained_app, client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert b"simulated" in response.data.lower()


def test_unknown_predict_sport_falls_back_to_ipl(trained_app, client):
    assert client.get("/predict?sport=zzz").status_code == 200


def test_unknown_page_is_a_plain_not_found(client):
    response = client.get("/no/such/page")
    assert response.status_code == 404
    assert b"Traceback" not in response.data


def test_unknown_api_path_and_wrong_method_are_json(client):
    response = client.get("/api/nothing")
    assert response.status_code == 404 and _json_error(response)
    response = client.delete("/api/predict")
    assert response.status_code == 405 and _json_error(response)


def test_api_models_lists_every_sport_with_comparison(trained_app, client):
    body = client.get("/api/models").get_json()
    assert [m["key"] for m in body["models"]] == ["ipl", "football", "nba"]
    for model in body["models"]:
        assert model["available"] is True
        assert model["comparison"]["verdict"] in ("better", "no_clear_difference", "worse")
        assert model["comparison_text"]


# ---------------------------------------------------------------- predict and outcome

def test_predict_answer_has_the_contract_fields(trained_app, client):
    response = client.post("/api/predict", json=NBA)
    assert response.status_code == 200
    body = response.get_json()
    for key in ("prediction_id", "sport", "team1", "team2", "predicted_winner", "win_probability",
                "probabilities", "expected_details", "expected_score", "model_version", "model_name",
                "model_accuracy", "data_source", "prediction_mode", "mode_text", "beats_baseline",
                "comparison", "comparison_text", "history"):
        assert key in body
    assert body["comparison"]["verdict"] in ("better", "no_clear_difference", "worse")


def test_idempotent_replay_is_marked_in_the_header(trained_app, client):
    headers = {"Idempotency-Key": "api-key-1"}
    first = client.post("/api/predict", json=NBA, headers=headers)
    second = client.post("/api/predict", json=NBA, headers=headers)
    assert first.headers.get("Idempotent-Replay") is None
    assert second.headers["Idempotent-Replay"] == "true"
    assert first.get_json()["prediction_id"] == second.get_json()["prediction_id"]
    third = client.post("/api/predict", json={**NBA, "rebounds": 40}, headers=headers)
    assert third.status_code == 409


def test_outcome_and_listing_round_trip(trained_app, client):
    prediction_id = client.post("/api/predict", json=NBA).get_json()["prediction_id"]
    body = {"outcome": "A", "team1_score": 101, "team2_score": 97}
    assert client.post(f"/api/predictions/{prediction_id}/outcome", json=body).status_code == 200
    assert client.post(f"/api/predictions/{prediction_id}/outcome", json=body).status_code == 409
    listing = client.get("/api/predictions").get_json()
    assert listing["predictions"][0]["outcome"]["team1_score"] == 101
    assert listing["next_before"] is None


def test_team_stats_endpoint(trained_app, client):
    assert "rebounds" in client.get("/api/team_stats?sport=nba&team1=Miami%20Heat&team2=Boston%20Celtics").get_json()
    assert "suggested_venue" in client.get(
        "/api/team_stats?sport=ipl&team1=Mumbai%20Indians&team2=Chennai%20Super%20Kings").get_json()


# ---------------------------------------------------------------- hostile input

HOSTILE_BODIES = [
    b"", b"[]", b"null", b"\"text\"", b"{", b"\xff\xfe", b'{"a": NaN}', b'{"a": Infinity}',
    b'{"sport": 1}', b'{"sport": "nba", "home_team": {}}', b"[" * 5000, b'{"sport": "ipl", "x": 1e999}',
    json.dumps({"sport": "nba", "home_team": "Miami Heat", "away_team": "Miami Heat"}).encode(),
    b'{"sport":"nba","home_team":"\\u0000"}', b'{"outcome": "A", "team1_score": 1, "team2_score": 0}',
]
HOSTILE_PATHS = [
    ("POST", "/api/predict"),
    ("POST", "/api/predictions/1/outcome"),
    ("POST", "/api/predictions/abc/outcome"),
    ("POST", "/api/predictions/0/outcome"),
    ("POST", "/api/predictions/99999999999999999999999999/outcome"),
    ("GET", "/api/predictions?before=-1"),
    ("GET", "/api/predictions?before=abc"),
    ("GET", "/api/predictions?before=99999999999999999999999999"),
    ("GET", "/api/team_stats"),
    ("GET", "/api/team_stats?sport=nba&team1=x&team2=y"),
    ("GET", "/api/team_stats?sport=%00&team1=%ff&team2=%0a"),
    ("GET", "/predict?sport=<script>"),
]


@pytest.mark.parametrize("body", HOSTILE_BODIES)
@pytest.mark.parametrize("content_type", ["application/json", "text/plain"])
def test_hostile_bodies_never_cause_a_server_error(trained_app, client, body, content_type):
    for path in ("/api/predict", "/api/predictions/1/outcome"):
        response = client.post(path, data=body, content_type=content_type)
        assert response.status_code in ALLOWED, (path, response.status_code)
        assert b"Traceback" not in response.data
        if response.status_code >= 400 and response.mimetype == "application/json":
            assert "error" in response.get_json()


@pytest.mark.parametrize("method,path", HOSTILE_PATHS)
def test_hostile_paths_and_queries_are_refused_cleanly(trained_app, client, method, path):
    kwargs = {"json": {"outcome": "A"}} if method == "POST" else {}
    response = client.open(path, method=method, **kwargs)
    assert response.status_code in ALLOWED
    assert b"Traceback" not in response.data
    assert b"sqlite" not in response.data.lower()
    if path.startswith("/api/"):
        assert response.mimetype == "application/json"
        assert _json_error(response)


@pytest.mark.parametrize("key", ["a b", "x" * 200, "\u00e9t\u00e9", "bad/slash"])
def test_bad_idempotency_keys_are_refused(trained_app, client, key):
    response = client.post("/api/predict", json=NBA, headers={"Idempotency-Key": key})
    assert response.status_code == 400
    assert "Idempotency-Key" in _json_error(response)


def test_oversized_body_is_refused_with_413(trained_app, client):
    body = b'{"sport":"nba","pad":"' + b"a" * 20000 + b'"}'
    response = client.post("/api/predict", data=body, content_type="application/json")
    assert response.status_code == 413
    assert _json_error(response)


def test_wrong_content_type_is_415(trained_app, client):
    response = client.post("/api/predict", data=json.dumps(NBA), content_type="text/plain")
    assert response.status_code == 415
    assert _json_error(response)


def test_error_text_never_contains_exception_details(trained_app, client):
    response = client.post("/api/predict", json={"sport": "nba", "home_team": None})
    assert response.status_code == 400
    assert "NoneType" not in response.get_data(as_text=True)


# ---------------------------------------------------------------- host, origin and headers

@pytest.mark.parametrize("host", ["evil.example", "127.0.0.1.evil.com", "example.localhost.evil"])
def test_unknown_host_header_is_refused(trained_app, client, host):
    assert client.get("/", headers={"Host": host}).status_code == 400
    assert client.get("/api/models", headers={"Host": host}).status_code == 400


@pytest.mark.parametrize("host", ["127.0.0.1:5080", "localhost:5080", "localhost"])
def test_allowed_hosts_are_served(trained_app, client, host):
    assert client.get("/api/models", headers={"Host": host}).status_code == 200


def test_cross_origin_post_is_refused(trained_app, client):
    for origin in ("http://evil.example", "null", "ftp://localhost", "http://localhost.evil"):
        response = client.post("/api/predict", json=NBA, headers={"Origin": origin})
        assert response.status_code == 400, origin


def test_same_origin_post_is_allowed(trained_app, client):
    response = client.post("/api/predict", json=NBA, headers={"Origin": "http://localhost"})
    assert response.status_code == 200


def test_security_headers_are_set(trained_app, client):
    for response in (client.get("/"), client.get("/api/models"), client.get("/nope")):
        csp = response.headers["Content-Security-Policy"]
        assert "default-src 'self'" in csp
        assert "frame-ancestors 'none'" in csp
        assert "unsafe-inline" not in csp and "unsafe-eval" not in csp
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["Referrer-Policy"]


def test_debug_is_off_and_errors_are_generic(app):
    assert app.debug is False and app.testing is False


# ---------------------------------------------------------------- without models

def test_without_models_the_api_says_which_command_to_run(cfg):
    app = create_app(Config(**{**cfg.__dict__, "database": cfg.database + ".empty"}))
    client = app.test_client()
    response = client.post("/api/predict", json=NBA)
    assert response.status_code == 503
    assert "flask --app app init" in _json_error(response)
    models = client.get("/api/models").get_json()["models"]
    assert all(m["available"] is False for m in models)
    assert client.get("/predict").status_code == 200
    assert b"init" in client.get("/").data
