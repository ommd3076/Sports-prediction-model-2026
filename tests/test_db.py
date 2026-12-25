"""Schema, constraints, pragmas, transactions and migrations."""

import sqlite3

import pytest

from sports_predict import db


def _insert_import(conn, sport="ipl", source="imported", sha="a" * 64):
    cursor = conn.execute(
        "INSERT INTO imports (sport, source, file_sha256, row_count, created_at) VALUES (?, ?, ?, 1, 't')",
        (sport, source, sha),
    )
    return cursor.lastrowid


def _insert_match(conn, import_id, **overrides):
    row = {
        "import_id": import_id, "sport": "ipl", "source": "imported", "played_on": None,
        "team_a": "A", "team_b": "B", "features": "{}", "score_a": 2, "score_b": 1, "outcome": "A",
    }
    row.update(overrides)
    conn.execute(
        "INSERT INTO matches (import_id, sport, source, played_on, team_a, team_b, features, score_a,"
        " score_b, outcome) VALUES (:import_id, :sport, :source, :played_on, :team_a, :team_b, :features,"
        " :score_a, :score_b, :outcome)",
        row,
    )


def test_migrate_is_idempotent(conn):
    db.migrate(conn)
    db.migrate(conn)
    rows = conn.execute("SELECT version, name FROM schema_migrations").fetchall()
    assert [(r[0], r[1]) for r in rows] == [(1, "initial")]


def test_connection_settings(conn):
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    assert conn.isolation_level is None


def test_every_table_is_strict(conn):
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_schema WHERE type = 'table'")]
    for name in ["imports", "matches", "model_versions", "active_models", "predictions", "outcomes"]:
        assert name in tables
        sql = conn.execute("SELECT sql FROM sqlite_schema WHERE name = ?", (name,)).fetchone()[0]
        assert sql.rstrip().endswith("STRICT;") or sql.rstrip().endswith("STRICT")


def test_strict_tables_reject_wrong_types(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO imports (sport, source, file_sha256, row_count, created_at)"
            " VALUES ('ipl', 'imported', ?, 'many', 't')",
            ("b" * 64,),
        )


def test_outcome_must_agree_with_scores(conn):
    import_id = _insert_import(conn)
    with pytest.raises(sqlite3.IntegrityError):
        _insert_match(conn, import_id, score_a=1, score_b=2, outcome="A")
    with pytest.raises(sqlite3.IntegrityError):
        _insert_match(conn, import_id, score_a=2, score_b=2, outcome="Draw")
    _insert_match(conn, import_id, score_a=2, score_b=1, outcome="A")


def test_draw_is_only_allowed_for_football(conn):
    import_id = _insert_import(conn)
    with pytest.raises(sqlite3.IntegrityError):
        _insert_match(conn, import_id, score_a=1, score_b=1, outcome="Draw")
    _insert_match(conn, import_id, sport="football", source="imported", score_a=1, score_b=1, outcome="Draw")


def test_team_names_must_differ_and_be_present(conn):
    import_id = _insert_import(conn)
    with pytest.raises(sqlite3.IntegrityError):
        _insert_match(conn, import_id, team_b="A")
    with pytest.raises(sqlite3.IntegrityError):
        _insert_match(conn, import_id, team_a="")


def test_played_on_format_is_checked(conn):
    import_id = _insert_import(conn)
    with pytest.raises(sqlite3.IntegrityError):
        _insert_match(conn, import_id, played_on="2030/01/01")
    _insert_match(conn, import_id, played_on="2030-01-01")


def test_features_must_be_a_json_object(conn):
    import_id = _insert_import(conn)
    with pytest.raises(sqlite3.IntegrityError):
        _insert_match(conn, import_id, features="[1]")


def test_duplicate_import_is_refused_by_unique_key(conn):
    _insert_import(conn, sha="c" * 64)
    with pytest.raises(sqlite3.IntegrityError):
        _insert_import(conn, sha="c" * 64)


def test_foreign_keys_are_enforced(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO active_models (sport, model_version_id, activated_at) VALUES ('ipl', 999, 't')"
        )


def test_model_file_name_is_limited_to_safe_characters(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO model_versions (sport, source, version, algorithm, artefact_name, artefact_sha256,"
            " artefact_size, seed, sklearn_version, python_version, numpy_version, feature_schema_hash,"
            " split, trained_rows, test_rows, data_hash, catalog, metrics, created_at)"
            " VALUES ('ipl', 'simulated', 1, 'random_forest', '../x.model', ?, 1, 1, 'v', 'v', 'v', ?,"
            " 'by date', 1, 1, ?, '{}', '{}', 't')",
            ("a" * 64, "b" * 64, "c" * 64),
        )


def test_write_txn_rolls_back_on_error(conn):
    with pytest.raises(RuntimeError):
        with db.write_txn(conn):
            _insert_import(conn, sha="d" * 64)
            raise RuntimeError("boom")
    assert conn.execute("SELECT COUNT(*) FROM imports").fetchone()[0] == 0
    assert not conn.in_transaction


def test_write_txn_commits_and_read_txn_sees_snapshot(conn, cfg):
    other = db.connect(cfg.database)
    try:
        with db.read_txn(conn):
            before = conn.execute("SELECT COUNT(*) FROM imports").fetchone()[0]
            with db.write_txn(other):
                _insert_import(other, sha="e" * 64)
            after_inside = conn.execute("SELECT COUNT(*) FROM imports").fetchone()[0]
        after = conn.execute("SELECT COUNT(*) FROM imports").fetchone()[0]
    finally:
        other.close()
    assert (before, after_inside, after) == (0, 0, 1)


def test_second_writer_waits_for_the_lock(conn, cfg):
    other = db.connect(cfg.database)
    try:
        with db.write_txn(conn):
            _insert_import(conn, sha="f" * 64)
            with pytest.raises(sqlite3.OperationalError):
                other.execute("BEGIN IMMEDIATE")
    finally:
        other.close()
