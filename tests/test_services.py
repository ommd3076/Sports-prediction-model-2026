"""Predictions, idempotency, outcomes, history, paging, team statistics and page context."""

import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from sports_predict import data, db, services
from sports_predict.errors import ConflictError, NotFoundError, ValidationError, ModelUnavailableError
from sports_predict.training import ModelCache, load_active, train_and_publish

IPL = {
    "sport": "ipl", "team1": "Mumbai Indians", "team2": "Chennai Super Kings",
    "toss_winner": "Mumbai Indians", "toss_decision": "field", "venue": "Wankhede Stadium",
}
FOOTBALL = {
    "sport": "football", "home_team": "Arsenal", "away_team": "Chelsea",
    "possession": 55, "shots_on_target": 6,
}
NBA = {
    "sport": "nba", "home_team": "Miami Heat", "away_team": "Boston Celtics",
    "rebounds": 44, "assists": 25, "shooting_percentage": 46.0,
}


@pytest.fixture
def ctx(trained_app, cfg):
    config = trained_app.extensions["sports_predict"]["config"]
    return config, ModelCache(), db.connect(cfg.database)


def _predict(ctx, payload, key=None):
    config, cache, connection = ctx
    return services.predict(connection, config, cache, dict(payload), key)


def _loaded(ctx, sport):
    config, cache, connection = ctx
    return load_active(connection, config, cache, sport)


# ---------------------------------------------------------------- input rules

@pytest.mark.parametrize(
    "change,fragment",
    [
        ({"extra": 1}, "not allowed"),
        ({"team2": "Mumbai Indians"}, "different"),
        ({"team2": "Nobody FC"}, "not a team"),
        ({"team1": 5}, "team name"),
        ({"toss_winner": "Punjab Kings"}, "toss winner"),
        ({"toss_decision": "bowl"}, "bat or field"),
        ({"venue": "Lord's"}, "venue"),
    ],
)
def test_ipl_input_rules(ctx, change, fragment):
    with pytest.raises(ValidationError, match=fragment):
        _predict(ctx, {**IPL, **change})


@pytest.mark.parametrize(
    "change,fragment",
    [
        ({"possession": 50.5}, "whole number"),
        ({"possession": True}, "number"),
        ({"possession": 101}, "between"),
        ({"possession": float("nan")}, "whole number"),
        ({"shots_on_target": "5"}, "number"),
        ({"shots_on_target": float("inf")}, "whole number"),
    ],
)
def test_football_numeric_rules(ctx, change, fragment):
    with pytest.raises(ValidationError, match=fragment):
        _predict(ctx, {**FOOTBALL, **change})


def test_missing_field_is_named(ctx):
    payload = dict(NBA)
    del payload["assists"]
    with pytest.raises(ValidationError, match="assists"):
        _predict(ctx, payload)


def test_nba_shooting_out_of_range_is_refused(ctx):
    with pytest.raises(ValidationError, match="between"):
        _predict(ctx, {**NBA, "shooting_percentage": 100.5})


def test_unknown_sport_is_refused(ctx):
    with pytest.raises(ValidationError, match="ipl, football or nba"):
        _predict(ctx, {"sport": "hockey"})


def test_missing_model_names_the_command(cfg, conn):
    with pytest.raises(ModelUnavailableError, match="flask --app app init"):
        services.predict(conn, cfg, ModelCache(), dict(NBA))


# ---------------------------------------------------------------- results

def test_probabilities_are_labelled_and_sum_to_about_100(ctx):
    response, _ = _predict(ctx, FOOTBALL)
    labels = [p["outcome"] for p in response["probabilities"]]
    assert labels == ["A", "B", "Draw"]
    total = sum(p["percent"] for p in response["probabilities"])
    assert abs(total - 100) < 0.3
    assert response["probabilities"][2]["label"] == "Draw"
    assert response["win_probability"] == max(p["percent"] for p in response["probabilities"])


def test_ipl_and_nba_never_predict_a_draw(ctx):
    for payload in (IPL, NBA):
        response, _ = _predict(ctx, payload)
        assert response["predicted_winner"] != "Draw"
        assert [p["outcome"] for p in response["probabilities"]] == ["A", "B"]


def test_modes_and_sources_are_stated(ctx):
    ipl, _ = _predict(ctx, IPL)
    nba, _ = _predict(ctx, NBA)
    assert ipl["prediction_mode"] == "after_toss"
    assert nba["prediction_mode"] == "in_match_what_if"
    assert nba["mode_text"] == "A what-if estimate from in-match statistics, not a forecast."
    assert ipl["data_source"] == "simulated"
    assert ipl["model_version"] == "ipl-simulated-v1"


def test_expected_scores_have_one_decimal_and_a_note(ctx):
    response, _ = _predict(ctx, FOOTBALL)
    details = response["expected_details"]
    assert details["team1_val"] == round(details["team1_val"], 1)
    assert details["label"] == "Expected goals"
    assert "can differ" in response["expected_note"]
    assert response["expected_score"].startswith("Arsenal ")


def test_identical_requests_give_identical_probabilities(ctx):
    first, _ = _predict(ctx, NBA)
    second, _ = _predict(ctx, NBA)
    assert first["probabilities"] == second["probabilities"]
    assert first["expected_details"] == second["expected_details"]


def test_history_is_the_latest_meetings_in_either_order(ctx):
    config, cache, connection = ctx
    row = connection.execute(
        "SELECT team_a, team_b FROM matches WHERE sport = 'ipl' AND source = 'simulated' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    team1, team2 = row["team_b"], row["team_a"]
    response, _ = _predict(ctx, {**IPL, "team1": team1, "team2": team2,
                                 "toss_winner": team1, "venue": "Wankhede Stadium"})
    history = response["history"]
    assert 1 <= len(history) <= 5
    expected = connection.execute(
        "SELECT team_a, team_b, score_a, score_b, outcome FROM matches WHERE sport = 'ipl'"
        " AND source = 'simulated' AND ((team_a = ? AND team_b = ?) OR (team_a = ? AND team_b = ?))"
        " ORDER BY id DESC LIMIT 5",
        (team1, team2, team2, team1),
    ).fetchall()
    assert len(history) == len(expected)
    for item, match in zip(history, expected):
        assert item["team1"] == team1 and item["team2"] == team2
        if match["team_a"] == team1:
            assert item["score"] == f"{match['score_a']} - {match['score_b']}"
        else:
            assert item["score"] == f"{match['score_b']} - {match['score_a']}"
        if match["outcome"] == "A":
            assert item["winner"] == match["team_a"]
        else:
            assert item["winner"] == match["team_b"]


# ---------------------------------------------------------------- idempotency

def test_same_key_and_payload_returns_the_original(ctx):
    first, replayed_first = _predict(ctx, NBA, key="retry-1")
    second, replayed_second = _predict(ctx, NBA, key="retry-1")
    assert replayed_first is False
    assert replayed_second is True
    assert second["prediction_id"] == first["prediction_id"]
    assert second["probabilities"] == first["probabilities"]


def test_same_key_with_another_payload_is_a_conflict(ctx):
    _predict(ctx, NBA, key="retry-2")
    with pytest.raises(ConflictError):
        _predict(ctx, {**NBA, "rebounds": 45}, key="retry-2")


def test_parallel_requests_with_one_key_store_one_prediction(ctx, cfg):
    config, cache, _connection = ctx

    def call(_index):
        connection = db.connect(cfg.database)
        try:
            return services.predict(connection, config, cache, dict(NBA), "parallel-key")
        finally:
            connection.close()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(call, range(8)))
    ids = {response["prediction_id"] for response, _ in results}
    assert len(ids) == 1
    assert sum(1 for _, replayed in results if not replayed) == 1
    count = _connection.execute("SELECT COUNT(*) FROM predictions WHERE idempotency_key = 'parallel-key'").fetchone()[0]
    assert count == 1


def test_retry_with_key_survives_a_missing_artefact(ctx):
    config, _cache, connection = ctx
    response, _ = _predict(ctx, NBA, key="retry-artefact")
    name = connection.execute(
        "SELECT mv.artefact_name FROM active_models am JOIN model_versions mv ON mv.id = am.model_version_id"
        " WHERE am.sport = 'nba'"
    ).fetchone()[0]
    os.remove(os.path.join(config.artefact_dir, name))
    again, replayed = _predict((config, ModelCache(), connection), NBA, key="retry-artefact")
    assert replayed is True
    assert again == response


def test_retry_with_key_survives_another_model_becoming_active(ctx):
    config, _cache, connection = ctx
    response, _ = _predict(ctx, NBA, key="retry-switch")
    raw = data.simulated_csv("nba").decode("utf-8").replace("Miami Heat", "Zed Heat").encode("utf-8")
    parsed = data.parse_csv("nba", raw, max_bytes=20 * 1024 * 1024, max_rows=200000)
    data.store_import(connection, parsed, "imported")
    train_and_publish(connection, config, "nba", "imported", 1)
    fresh = (config, ModelCache(), connection)
    again, replayed = _predict(fresh, NBA, key="retry-switch")
    assert replayed is True
    assert again == response
    with pytest.raises(ValidationError):
        _predict(fresh, NBA)


def test_key_conflict_is_reported_before_the_model_is_checked(ctx):
    config, _cache, connection = ctx
    _predict(ctx, NBA, key="retry-conflict")
    os.remove(os.path.join(config.artefact_dir, connection.execute(
        "SELECT mv.artefact_name FROM active_models am JOIN model_versions mv ON mv.id = am.model_version_id"
        " WHERE am.sport = 'nba'").fetchone()[0]))
    with pytest.raises(ConflictError):
        _predict((config, ModelCache(), connection), {**NBA, "rebounds": 45}, key="retry-conflict")


def test_key_replay_ignores_the_order_of_fields(ctx):
    first, _ = _predict(ctx, NBA, key="retry-order")
    reordered = dict(reversed(list(NBA.items())))
    second, replayed = _predict(ctx, reordered, key="retry-order")
    assert replayed is True
    assert second["prediction_id"] == first["prediction_id"]


def test_requests_without_a_key_are_each_stored(ctx):
    first, _ = _predict(ctx, NBA)
    second, _ = _predict(ctx, NBA)
    assert first["prediction_id"] != second["prediction_id"]


# ---------------------------------------------------------------- outcomes

def _record(ctx, prediction_id, body):
    config, cache, connection = ctx
    return services.record_outcome(connection, prediction_id, body)


def test_outcome_is_recorded_once(ctx):
    response, _ = _predict(ctx, NBA)
    body = {"outcome": "A", "team1_score": 101, "team2_score": 99}
    assert _record(ctx, response["prediction_id"], body)["outcome"]["outcome"] == "A"
    with pytest.raises(ConflictError):
        _record(ctx, response["prediction_id"], body)


def test_parallel_outcomes_record_exactly_one(ctx, cfg):
    response, _ = _predict(ctx, NBA)
    prediction_id = response["prediction_id"]

    def call(_index):
        connection = db.connect(cfg.database)
        try:
            services.record_outcome(connection, prediction_id,
                                   {"outcome": "B", "team1_score": 90, "team2_score": 95})
            return "ok"
        except ConflictError:
            return "conflict"
        finally:
            connection.close()

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(call, range(6)))
    assert results.count("ok") == 1
    assert results.count("conflict") == 5


@pytest.mark.parametrize(
    "body,fragment",
    [
        ({"outcome": "A", "team1_score": 1}, "only"),
        ({"outcome": "A", "team1_score": 1, "team2_score": 1, "x": 1}, "only"),
        ({"outcome": "Home", "team1_score": 1, "team2_score": 0}, "A, B or Draw"),
        ({"outcome": "A", "team1_score": True, "team2_score": 0}, "whole number"),
        ({"outcome": "A", "team1_score": -1, "team2_score": 0}, "whole number"),
        ({"outcome": "A", "team1_score": 1.5, "team2_score": 0}, "whole number"),
        ({"outcome": "A", "team1_score": 0, "team2_score": 1}, "does not match"),
        ({"outcome": "Draw", "team1_score": 1, "team2_score": 1}, "football"),
    ],
)
def test_outcome_body_rules(ctx, body, fragment):
    response, _ = _predict(ctx, IPL)
    with pytest.raises(ValidationError, match=fragment):
        _record(ctx, response["prediction_id"], body)


def test_football_draw_is_allowed(ctx):
    response, _ = _predict(ctx, FOOTBALL)
    result = _record(ctx, response["prediction_id"],
                     {"outcome": "Draw", "team1_score": 2, "team2_score": 2})
    assert result["outcome"]["outcome"] == "Draw"


def test_outcome_for_unknown_prediction_is_not_found(ctx):
    with pytest.raises(NotFoundError):
        _record(ctx, 999999, {"outcome": "A", "team1_score": 2, "team2_score": 1})


# ---------------------------------------------------------------- listing

def test_listing_pages_by_id_fifty_at_a_time(ctx):
    for _ in range(55):
        _predict(ctx, NBA)
    config, cache, connection = ctx
    first = services.list_predictions(connection)
    assert len(first["predictions"]) == 50
    assert first["next_before"] == first["predictions"][-1]["prediction_id"]
    second = services.list_predictions(connection, before=first["next_before"])
    assert len(second["predictions"]) == 5
    assert second["next_before"] is None
    assert all(item["outcome"] is None for item in first["predictions"])
    assert first["predictions"][0]["model_version"] == "nba-simulated-v1"


def test_listing_shows_recorded_outcomes(ctx):
    response, _ = _predict(ctx, NBA)
    _record(ctx, response["prediction_id"], {"outcome": "A", "team1_score": 3, "team2_score": 1})
    config, cache, connection = ctx
    item = services.list_predictions(connection)["predictions"][0]
    assert item["outcome"]["outcome"] == "A"
    assert item["outcome"]["team1_score"] == 3


# ---------------------------------------------------------------- team statistics

def test_team_stats_are_home_averages_from_the_active_data(ctx):
    config, cache, connection = ctx
    stats = services.team_stats(connection, config, cache, "football", "Arsenal", "Chelsea")
    assert set(stats) == {"possession", "shots_on_target"}
    rows = connection.execute(
        "SELECT features FROM matches WHERE sport = 'football' AND source = 'simulated' AND team_a = 'Arsenal'"
    ).fetchall()
    values = [json.loads(r[0])["possession"] for r in rows]
    assert stats["possession"] == round(sum(values) / len(values))


def test_team_stats_suggest_a_venue_for_ipl(ctx):
    config, cache, connection = ctx
    result = services.team_stats(connection, config, cache, "ipl", "Mumbai Indians", "Chennai Super Kings")
    assert result["suggested_venue"] in _loaded(ctx, "ipl").catalog["venues"]


def test_team_stats_refuse_unknown_teams_and_sports(ctx):
    config, cache, connection = ctx
    with pytest.raises(ValidationError):
        services.team_stats(connection, config, cache, "nba", "Nobody", "Miami Heat")
    with pytest.raises(ValidationError):
        services.team_stats(connection, config, cache, "tennis", "A", "B")


# ---------------------------------------------------------------- page context

def test_model_summaries_report_metrics_for_every_sport(ctx):
    config, cache, connection = ctx
    models = services.model_summaries(connection)
    assert [m["key"] for m in models] == ["ipl", "football", "nba"]
    for entry in models:
        assert entry["available"] is True
        assert entry["data_source"] == "simulated"
        assert set(entry["metrics"]) == {"baseline", "logistic_regression", "random_forest", "chosen"}
        assert len(entry["calibration"]) == 10
        assert entry["teams"]


def test_unavailable_sport_is_reported_as_such(ctx):
    config, cache, connection = ctx
    connection.execute("DELETE FROM active_models WHERE sport = 'football'")
    models = {m["key"]: m for m in services.model_summaries(connection)}
    assert models["football"]["available"] is False
    assert models["football"]["metrics"] is None
    assert models["football"]["teams"] == []
    assert models["football"]["prediction_mode"] == "in_match_what_if"


def test_data_notice_says_simulated_or_nothing_is_active():
    none_active = [{"available": False, "data_source": None}]
    assert "flask --app app init" in services.data_notice(none_active)
    simulated = [{"available": True, "data_source": "simulated"}]
    assert "simulated" in services.data_notice(simulated)
    imported = [{"available": True, "data_source": "imported"}]
    assert "simulated" not in services.data_notice(imported)


def test_predict_page_sports_offer_teams_venues_and_fields(ctx):
    config, cache, connection = ctx
    sports = services.predict_page_sports(services.model_summaries(connection))
    assert sports["ipl"]["venues"] and sports["football"]["venues"] == []
    names = [f["name"] for f in sports["nba"]["numeric_fields"]]
    assert names == ["rebounds", "assists", "shooting_percentage"]
    assert sports["ipl"]["numeric_fields"] == []
    assert sports["football"]["model_version"] == "football-simulated-v1"
