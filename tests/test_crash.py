"""Killing real processes at every named step of import and training, and at random moments.

After each kill the store must be sound: integrity_check ok, no dangling foreign keys, every import
complete (all or nothing), the active model still loads and answers, every registered artefact
present with the right hash, and a new run succeeds.
"""

import json
import random
import shutil
import time
from pathlib import Path

import pytest

from sports_predict import Config, data, faults, services
from sports_predict.training import ModelCache, load_active

from .conftest import FAST, ROOT, run_flask
from .procs import PAYLOADS, check_registered_artefacts, open_db, seed_simulated, spawn, train_here

IMPORT_POINTS = [p for p in faults.POINTS if p.startswith("import.")]
TRAIN_POINTS = [p for p in faults.POINTS if p.startswith("train.")]
NBA = PAYLOADS["nba"]


def _config(root):
    return Config(
        database=str(root / "data" / "sports.db"),
        artefact_dir=str(root / "artefacts"),
        dataset_dir=str(ROOT / "datasets"),
        artefact_grace_seconds=3600,
        **FAST,
    )


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """One database with simulated NBA matches and one trained NBA model. Copied for every test."""
    root = tmp_path_factory.mktemp("template")
    cfg = _config(root)
    conn = open_db(cfg)
    try:
        seed_simulated(conn, "nba")
        train_here(conn, cfg, "nba", seed=1)
    finally:
        conn.close()
    return root


@pytest.fixture
def store(template, tmp_path):
    """A private copy of the template: its own database file and artefact folder."""
    root = tmp_path / "store"
    shutil.copytree(template, root)
    return _config(root)


def _import_file(cfg, rows, name="subset.csv"):
    lines = data.simulated_csv("nba").decode("utf-8").splitlines()
    path = Path(cfg.database).parent / name
    path.write_text("\n".join(lines[: rows + 1]) + "\n", encoding="utf-8")
    return path


def _imported_rows(conn):
    return conn.execute(
        "SELECT i.id, i.row_count, (SELECT COUNT(*) FROM matches m WHERE m.import_id = i.id) AS stored"
        " FROM imports i WHERE i.source = 'imported'"
    ).fetchall()


def assert_store_is_sound(cfg, *, active_labels=None):
    """The invariants that must hold after any kill.

    Every active model must load and answer. active_labels, when given, also names the exact
    version each NBA answer must come from.
    """
    conn = open_db(cfg)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        for row in _imported_rows(conn):
            assert row["stored"] == row["row_count"], f"import {row['id']} is partly stored"
        check_registered_artefacts(conn, cfg)
        active = conn.execute("SELECT sport FROM active_models").fetchall()
        assert active, "no model is active"
        for (sport,) in active:
            loaded = load_active(conn, cfg, ModelCache(), sport)
            if active_labels and sport in active_labels:
                assert loaded.label == active_labels[sport]
            if sport == "nba":
                response, _ = services.predict(conn, cfg, ModelCache(), dict(NBA), None)
                assert response["model_version"] == loaded.label
    finally:
        conn.close()


def _active_nba(cfg):
    conn = open_db(cfg)
    try:
        return conn.execute(
            "SELECT mv.version FROM active_models am JOIN model_versions mv ON mv.id = am.model_version_id"
            " WHERE am.sport = 'nba'"
        ).fetchone()[0]
    finally:
        conn.close()


def test_every_fault_point_is_covered_by_a_test():
    assert sorted(IMPORT_POINTS + TRAIN_POINTS) == sorted(faults.POINTS)


@pytest.mark.parametrize("point", IMPORT_POINTS)
def test_kill_during_import_leaves_all_or_nothing(store, tmp_path, point):
    path = _import_file(store, 300)
    killed = run_flask(store, ["import-matches", "nba", str(path)], fault=point)
    assert killed.returncode == faults.KILL_EXIT_CODE, killed.stderr[-800:]
    conn = open_db(store)
    try:
        rows = _imported_rows(conn)
    finally:
        conn.close()
    if point == "import.before_commit":
        assert rows == []
    else:
        assert len(rows) == 1 and rows[0]["stored"] == 300
    assert_store_is_sound(store, active_labels={"nba": "nba-simulated-v1"})
    again = run_flask(store, ["import-matches", "nba", str(path)])
    if point == "import.before_commit":
        assert again.returncode == 0, again.stderr[-800:]
    else:
        assert again.returncode != 0 and "already been imported" in (again.stdout + again.stderr)
    assert_store_is_sound(store, active_labels={"nba": "nba-simulated-v1"})


@pytest.mark.parametrize("point", TRAIN_POINTS)
def test_kill_during_training_keeps_the_previous_model_or_switches_once(store, point):
    killed = run_flask(store, ["train", "nba", "--source", "simulated", "--seed", "5"], fault=point)
    assert killed.returncode == faults.KILL_EXIT_CODE, killed.stderr[-800:]
    if point == "train.after_commit":
        expected = "nba-simulated-v2"
    else:
        expected = "nba-simulated-v1"
    assert_store_is_sound(store, active_labels={"nba": expected})
    if point == "train.after_temp_write":
        leftovers = list(Path(store.artefact_dir).glob(".tmp-*.part"))
        assert len(leftovers) == 1
    again = run_flask(store, ["train", "nba", "--source", "simulated", "--seed", "6"])
    assert again.returncode == 0, again.stderr[-800:]
    assert_store_is_sound(store, active_labels={"nba": "nba-simulated-v3" if point == "train.after_commit"
                                                else "nba-simulated-v2"})


def _spawn_mixed(cfg, csv_path, ack, start):
    return spawn(cfg, "loop_mixed", {"sport": "nba", "csv": str(csv_path), "ack": str(ack), "start": start})


def _spawn_predictions(cfg, prefix, ack):
    return spawn(cfg, "loop_predict", {"payload": NBA, "prefix": prefix, "ack": str(ack)})


def _acks(path):
    if not Path(path).exists():
        return []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            # a kill can land mid-line only before the fsync; such a line was never acknowledged
            continue
    return records


def test_random_kills_during_imports_and_trainings_keep_the_store_sound(store, tmp_path):
    rng = random.Random(20261226)
    csv_path = Path(store.database).parent / "full.csv"
    csv_path.write_bytes(data.simulated_csv("nba"))
    ack = tmp_path / "ack-mixed.jsonl"
    kills = 0
    for round_index in range(8):
        proc = _spawn_mixed(store, csv_path, ack, start=round_index * 1000)
        time.sleep(rng.uniform(0.8, 4.0))
        proc.kill()
        proc.communicate()
        kills += 1
        acked = _acks(ack)
        conn = open_db(store)
        try:
            for record in acked:
                if record["kind"] == "import":
                    row = conn.execute("SELECT row_count FROM imports WHERE id = ?", (record["import_id"],)).fetchone()
                    assert row is not None, "an acknowledged import is missing"
                else:
                    row = conn.execute("SELECT id FROM model_versions WHERE id = ?", (record["id"],)).fetchone()
                    assert row is not None, "an acknowledged model is missing"
        finally:
            conn.close()
        assert_store_is_sound(store)
    assert kills >= 8
    assert _active_nba(store) >= 1


def test_random_kills_during_predictions_keep_every_acknowledged_id(store, tmp_path):
    rng = random.Random(7)
    ack_dir = tmp_path / "acks"
    ack_dir.mkdir()
    kills = 0
    acknowledged = []
    for round_index in range(8):
        ack = ack_dir / f"round-{round_index}.jsonl"
        proc = _spawn_predictions(store, f"round{round_index}", ack)
        time.sleep(rng.uniform(1.5, 4.0))
        proc.kill()
        proc.communicate()
        kills += 1
        acknowledged.extend(_acks(ack))
        assert_store_is_sound(store)
    assert kills >= 8
    assert acknowledged, "no prediction was acknowledged before the kills"
    conn = open_db(store)
    try:
        for record in acknowledged:
            row = conn.execute(
                "SELECT idempotency_key FROM predictions WHERE id = ?", (record["prediction_id"],)
            ).fetchone()
            assert row is not None, f"acknowledged prediction {record['prediction_id']} is missing"
            assert row[0] == record["key"]
    finally:
        conn.close()
