"""Real processes on one SQLite file and one artefact folder, released together by a start barrier."""

import json

import pytest

from sports_predict import data, services
from sports_predict.training import ModelCache, load_active, version_label

from .procs import PAYLOADS, check_registered_artefacts, collect, open_db, seed_simulated, start_together, train_here

NBA = PAYLOADS["nba"]


@pytest.fixture
def nba_db(cfg):
    """A database with the simulated NBA matches and one trained (active) model, version 1."""
    conn = open_db(cfg)
    try:
        seed_simulated(conn, "nba")
        train_here(conn, cfg, "nba", seed=1)
        yield conn
    finally:
        conn.close()


def _rows(conn, sql, *params):
    return conn.execute(sql, params).fetchall()


def test_eight_requests_with_one_key_store_one_row_and_one_answer(cfg, nba_db, tmp_path):
    specs = [("predict", {"payload": NBA, "key": "conc-same"}) for _ in range(8)]
    answers = collect(start_together(cfg, specs, tmp_path / "barrier"))
    assert [a["status"] for a in answers] == [200] * 8
    assert len({json.dumps(a["response"], sort_keys=True) for a in answers}) == 1
    assert sum(1 for a in answers if not a["replayed"]) == 1
    rows = _rows(nba_db, "SELECT id FROM predictions WHERE idempotency_key = 'conc-same'")
    assert len(rows) == 1
    assert answers[0]["response"]["prediction_id"] == rows[0][0]


def test_eight_requests_with_one_key_and_other_payloads_give_one_answer_and_409s(cfg, nba_db, tmp_path):
    specs = [("predict", {"payload": {**NBA, "rebounds": 40 + i}, "key": "conc-clash"}) for i in range(8)]
    answers = collect(start_together(cfg, specs, tmp_path / "barrier"))
    statuses = sorted(a["status"] for a in answers)
    assert statuses == [200] + [409] * 7
    assert all(a["status"] == 409 for a in answers if a["status"] != 200)
    rows = _rows(nba_db, "SELECT COUNT(*) FROM predictions WHERE idempotency_key = 'conc-clash'")
    assert rows[0][0] == 1


def test_eight_outcomes_for_one_prediction_one_wins(cfg, nba_db, tmp_path):
    response, _ = services.predict(nba_db, cfg, ModelCache(), dict(NBA), None)
    body = {"outcome": "A", "team1_score": 101, "team2_score": 99}
    specs = [("outcome", {"prediction_id": response["prediction_id"], "body": body}) for _ in range(8)]
    answers = collect(start_together(cfg, specs, tmp_path / "barrier"))
    assert sorted(a["status"] for a in answers) == [200] + [409] * 7
    rows = _rows(nba_db, "SELECT COUNT(*) FROM outcomes WHERE prediction_id = ?", response["prediction_id"])
    assert rows[0][0] == 1


def test_eight_imports_of_one_file_one_wins_and_the_row_count_is_right(cfg, tmp_path):
    conn = open_db(cfg)
    conn.close()
    raw = data.simulated_csv("ipl")
    path = tmp_path / "same.csv"
    path.write_bytes(raw)
    rows = len(data.parse_csv("ipl", raw, max_bytes=cfg.max_import_bytes, max_rows=cfg.max_import_rows).rows)
    specs = [("import", {"sport": "ipl", "path": str(path)}) for _ in range(8)]
    answers = collect(start_together(cfg, specs, tmp_path / "barrier"))
    assert sorted(a["status"] for a in answers) == [201] + [409] * 7
    conn = open_db(cfg)
    try:
        imports = _rows(conn, "SELECT id, row_count FROM imports WHERE sport = 'ipl' AND source = 'imported'")
        assert len(imports) == 1
        stored = _rows(conn, "SELECT COUNT(*) FROM matches WHERE import_id = ?", imports[0][0])[0][0]
        assert imports[0][1] == rows == stored
    finally:
        conn.close()


def test_four_trainings_at_once_get_versions_1_to_4_and_one_loadable_active_model(cfg, tmp_path):
    conn = open_db(cfg)
    try:
        seed_simulated(conn, "nba")
    finally:
        conn.close()
    specs = [("train", {"sport": "nba", "source": "simulated", "seed": seed}) for seed in (1, 2, 3, 4)]
    answers = collect(start_together(cfg, specs, tmp_path / "barrier"))
    assert [a["status"] for a in answers] == [200] * 4, answers
    conn = open_db(cfg)
    try:
        versions = sorted(r[0] for r in _rows(conn, "SELECT version FROM model_versions WHERE sport = 'nba'"))
        assert versions == [1, 2, 3, 4]
        active = load_active(conn, cfg, ModelCache(), "nba")
        assert active.label in {version_label("nba", "simulated", v) for v in versions}
        assert _rows(conn, "SELECT COUNT(*) FROM active_models WHERE sport = 'nba'")[0][0] == 1
        check_registered_artefacts(conn, cfg)
    finally:
        conn.close()


def _labels_and_accuracy(conn):
    out = {}
    for row in _rows(conn, "SELECT version, metrics FROM model_versions WHERE sport = 'nba' AND source = 'simulated'"):
        metrics = json.loads(row[1])
        out[version_label("nba", "simulated", row[0])] = round(metrics["chosen"]["accuracy"] * 100, 1)
    return out


def test_readers_during_trainings_never_get_an_error_or_a_mixed_version(cfg, nba_db, tmp_path):
    stop = tmp_path / "stop"
    readers = [("read", {"payload": NBA, "stop": str(stop), "max_seconds": 150}) for _ in range(3)]
    trainers = [("train", {"sport": "nba", "source": "simulated", "seed": s}) for s in (11, 12)]
    procs = start_together(cfg, readers + trainers, tmp_path / "barrier")
    trained = collect(procs[3:])
    stop.touch()
    answers = collect(procs[:3])
    assert [t["status"] for t in trained] == [200, 200], trained
    accuracy = _labels_and_accuracy(nba_db)
    seen = []
    for reader in answers:
        assert reader["status"] == 200
        assert reader["answers"], "a reader made no prediction"
        for answer in reader["answers"]:
            assert answer["status"] == 200, answer
            assert answer["model_version"] in accuracy
            assert answer["model_accuracy"] == accuracy[answer["model_version"]]
            seen.append(answer["model_version"])
    assert seen, "no reader saw a model"
    check_registered_artefacts(nba_db, cfg)


def test_clean_up_loops_during_trainings_never_remove_a_registered_file(cfg, nba_db, tmp_path):
    stop = tmp_path / "stop"
    cleaners = [("clean", {"stop": str(stop), "max_seconds": 150}) for _ in range(2)]
    trainers = [("train", {"sport": "nba", "source": "simulated", "seed": s}) for s in (21, 22)]
    procs = start_together(cfg, cleaners + trainers, tmp_path / "barrier")
    trained = collect(procs[2:])
    stop.touch()
    cleaned = collect(procs[:2])
    assert [t["status"] for t in trained] == [200, 200], trained
    for cleaner in cleaned:
        errors = [run for run in cleaner["runs"] if "status" in run]
        assert errors == [], errors
    check_registered_artefacts(nba_db, cfg)
    assert len(_rows(nba_db, "SELECT id FROM model_versions WHERE sport = 'nba'")) == 3
