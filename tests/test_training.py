"""Metrics, leakage, reproducibility, publishing with kills, loading checks and clean-up."""

import json
import os
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import sklearn

from sports_predict import data, db, services, training
from sports_predict.errors import ArtefactError, ModelUnavailableError, TrainingError
from sports_predict.faults import KILL_EXIT_CODE
from sports_predict.sports import DATASET_FILES, SPORTS

from .conftest import ROOT, run_flask, start_flask


def _wait_for_new_artefact(cfg, before, timeout=120):
    """Poll until a child has renamed its artefact into place (it then waits at before_commit)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        new = {p.name for p in Path(cfg.artefact_dir).iterdir()} - before
        if any(name.endswith(".model") for name in new):
            return new
        time.sleep(0.1)
    raise AssertionError("the child never renamed its artefact")


def _names(cfg):
    return {p.name for p in Path(cfg.artefact_dir).iterdir()}


def _bundled_rows(conn, sport_key, source="simulated"):
    return training.fetch_records(conn, sport_key, source)


# ---------------------------------------------------------------- metric arithmetic

def test_log_loss_accuracy_and_brier_match_hand_values():
    y = np.array([0, 1])
    proba = np.array([[0.8, 0.2], [0.4, 0.6]])
    metrics = training.classification_metrics(y, proba, 2)
    assert metrics["accuracy"] == pytest.approx(1.0)
    expected_log_loss = -(np.log(0.8) + np.log(0.6)) / 2
    assert metrics["log_loss"] == pytest.approx(expected_log_loss)
    # Row 1: (0.8-1)^2 + (0.2-0)^2 = 0.08; row 2: (0.4-0)^2 + (0.6-1)^2 = 0.32; mean 0.2.
    assert metrics["brier"] == pytest.approx(0.2)


def test_brier_sums_over_all_three_classes():
    y = np.array([2])
    proba = np.array([[0.2, 0.3, 0.5]])
    # (0.2)^2 + (0.3)^2 + (0.5-1)^2 = 0.04 + 0.09 + 0.25
    assert training.brier_score(y, proba, 3) == pytest.approx(0.38)


def test_accuracy_counts_the_argmax_class():
    y = np.array([0, 0, 1])
    proba = np.array([[0.6, 0.4], [0.3, 0.7], [0.1, 0.9]])
    assert training.classification_metrics(y, proba, 2)["accuracy"] == pytest.approx(2 / 3)


def test_calibration_table_counts_and_observed_rates():
    y = np.array([0, 1, 0])
    proba = np.array([[0.8, 0.2], [0.35, 0.65], [0.62, 0.38]])
    table = training.calibration_table(y, proba)
    assert len(table) == 10
    assert sum(bin_["count"] for bin_ in table) == 3
    top_eight = table[8]
    assert top_eight["count"] == 1 and top_eight["observed"] == pytest.approx(1.0)
    assert top_eight["mean_predicted"] == pytest.approx(0.8)
    six = table[6]
    assert six["count"] == 2
    assert six["mean_predicted"] == pytest.approx((0.65 + 0.62) / 2)
    assert six["observed"] == pytest.approx(1.0)
    empty = table[0]
    assert empty["count"] == 0 and empty["mean_predicted"] is None and empty["observed"] is None


def test_score_mae_is_plain_mean_absolute_error():
    predicted = np.array([[10.0, 20.0], [30.0, 40.0]])
    actual = np.array([[12.0, 18.0], [30.0, 46.0]])
    assert training.score_mae(predicted, actual) == pytest.approx((2 + 2 + 0 + 6) / 4)


# ---------------------------------------------------------------- split and leakage

def _football_records(conn):
    return training.fetch_records(conn, "football", "simulated")


def test_random_split_is_stratified_and_seeded(conn, trained_app):
    records = _football_records(conn)
    y = np.array([["A", "B", "Draw"].index(r.outcome) for r in records])
    first = training._stratified_split(y, 42)
    second = training._stratified_split(y, 42)
    assert np.array_equal(first[0], second[0])
    assert len(first[1]) == 160 and len(first[0]) == 640


def test_date_split_puts_the_latest_rows_in_the_test_part():
    dates = ["2030-01-03", "2030-01-01", "2030-01-02", "2030-01-04", "2030-01-05"]
    train_idx, test_idx, name = training.split_indices(dates)
    assert name == "by date"
    assert list(test_idx) == [4]
    assert sorted(train_idx) == [0, 1, 2, 3]


def test_split_with_some_dates_is_refused():
    with pytest.raises(TrainingError):
        training.split_indices(["2030-01-01", None])


def test_scaler_is_fitted_on_the_training_part_only(conn, trained_app):
    """Changing test-part values must not move the fitted scaler."""
    records = _football_records(conn)
    y = np.array([["A", "B", "Draw"].index(r.outcome) for r in records])
    train_idx, test_idx = training._stratified_split(y, 42)
    base = training.fit_models("football", records, seed=42, config=trained_app.extensions["sports_predict"]["config"])
    changed = list(records)
    for index in test_idx:
        original = records[index]
        features = dict(original.features, possession=99.0, shots_on_target=39)
        changed[index] = training.MatchRecord(
            original.team_a, original.team_b, original.played_on, features,
            original.score_a, original.score_b, original.outcome,
        )
    moved = training.fit_models("football", changed, seed=42, config=trained_app.extensions["sports_predict"]["config"])

    def scaler_mean(result):
        return result.bundle["regressor"].named_steps["prep"].transformers_[1][1].mean_

    expected = np.array([
        np.mean([float(records[i].features["possession"]) for i in train_idx]),
        np.mean([float(records[i].features["shots_on_target"]) for i in train_idx]),
    ])
    assert np.allclose(scaler_mean(base), expected)
    assert np.allclose(scaler_mean(moved), expected)


def test_same_seed_and_data_give_the_same_predictions(conn, trained_app):
    config = trained_app.extensions["sports_predict"]["config"]
    records = _bundled_rows(conn, "nba")
    first = training.fit_models("nba", records, seed=7, config=config)
    second = training.fit_models("nba", records, seed=7, config=config)
    assert first.metrics == second.metrics
    matrix = training.feature_matrix(SPORTS["nba"], [(r.team_a, r.team_b, r.features) for r in records[:20]])
    assert np.array_equal(
        first.bundle["classifier"].predict_proba(matrix),
        second.bundle["classifier"].predict_proba(matrix),
    )


def test_too_few_matches_are_refused(conn, trained_app):
    config = trained_app.extensions["sports_predict"]["config"]
    with pytest.raises(TrainingError):
        training.fit_models("ipl", _bundled_rows(conn, "ipl")[:10], seed=1, config=config)


def test_report_fields_are_present_for_every_sport(conn, trained_app):
    config = trained_app.extensions["sports_predict"]["config"]
    for sport in ("ipl", "football", "nba"):
        result = training.fit_models(sport, _bundled_rows(conn, sport), seed=42, config=config)
        assert result.split == "random, stratified"
        assert result.trained_rows == 640 and result.test_rows == 160
        for key in ("baseline", "logistic_regression", "random_forest", "chosen"):
            assert set(result.metrics[key]) == {"accuracy", "log_loss", "brier"}
        assert len(result.metrics["calibration"]) == 10
        assert result.metrics["chosen_algorithm"] in training.ALGORITHMS
        assert result.metrics["score_mae"] >= 0


# ---------------------------------------------------------------- publishing

def _version_rows(conn, sport):
    return conn.execute(
        "SELECT mv.id, mv.version, mv.artefact_name FROM model_versions mv WHERE sport = ? ORDER BY version",
        (sport,),
    ).fetchall()


def _active_version(conn, sport):
    row = conn.execute(
        "SELECT mv.version FROM active_models am JOIN model_versions mv ON mv.id = am.model_version_id"
        " WHERE am.sport = ?",
        (sport,),
    ).fetchone()
    return None if row is None else row[0]


def test_publish_registers_the_artefact_and_activates_it(conn, cfg, trained_app):
    summary = training.train_and_publish(conn, trained_app.extensions["sports_predict"]["config"],
                                         "ipl", "simulated", 3)
    assert summary["version"] == 2
    row = conn.execute("SELECT * FROM model_versions WHERE id = ?", (summary["id"],)).fetchone()
    path = Path(cfg.artefact_dir) / row["artefact_name"]
    assert path.is_file()
    assert path.stat().st_size == row["artefact_size"]
    assert training.sha256_hex(path.read_bytes()) == row["artefact_sha256"]
    assert _active_version(conn, "ipl") == 2


def test_simulated_and_imported_rows_are_never_mixed(conn, cfg, trained_app):
    config = trained_app.extensions["sports_predict"]["config"]
    raw = (ROOT / "datasets" / DATASET_FILES["ipl"]).read_bytes()
    lines = raw.decode().splitlines()
    head = "\n".join(lines[:41]).encode() + b"\n"
    parsed = data.parse_csv("ipl", head, max_bytes=10**7, max_rows=10**5)
    data.store_import(conn, parsed, "imported")
    summary = training.train_and_publish(conn, config, "ipl", "imported", 5)
    assert summary["trained_rows"] + summary["test_rows"] == 40
    catalog = json.loads(conn.execute("SELECT catalog FROM model_versions WHERE id = ?",
                                      (summary["id"],)).fetchone()[0])
    expected = sorted({r.team_a for r in parsed.rows} | {r.team_b for r in parsed.rows})
    assert catalog["teams"] == expected


def test_training_without_data_is_refused(conn, trained_app):
    config = trained_app.extensions["sports_predict"]["config"]
    with pytest.raises(TrainingError, match="no imported matches"):
        training.train_and_publish(conn, config, "nba", "imported", 1)


def test_bad_seed_is_refused(conn, trained_app):
    config = trained_app.extensions["sports_predict"]["config"]
    with pytest.raises(TrainingError):
        training.train_and_publish(conn, config, "nba", "simulated", -1)
    with pytest.raises(TrainingError):
        training.train_and_publish(conn, config, "nba", "simulated", True)


KILL_POINTS = [
    ("train.after_temp_write", "temp"),
    ("train.after_fsync", "temp"),
    ("train.after_rename", "orphan"),
    ("train.before_commit", "orphan"),
]


@pytest.mark.parametrize("point,leftover", KILL_POINTS)
def test_kill_before_commit_keeps_the_previous_model(cfg, conn, trained_app, point, leftover):
    before_rows = _version_rows(conn, "nba")
    before_files = _names(cfg)
    result = run_flask(cfg, ["train", "nba", "--seed", "9"], fault=point)
    assert result.returncode == KILL_EXIT_CODE, result.stderr
    assert _version_rows(conn, "nba") == before_rows
    assert _active_version(conn, "nba") == 1
    new_files = _names(cfg) - before_files
    if leftover == "temp":
        assert any(name.startswith(".tmp-") for name in new_files)
    else:
        assert any(name.startswith("nba-simulated-") for name in new_files)
    loaded = training.load_active(conn, trained_app.extensions["sports_predict"]["config"],
                                  training.ModelCache(), "nba")
    assert loaded.version == 1


def test_kill_after_commit_keeps_the_new_model(cfg, conn, trained_app):
    result = run_flask(cfg, ["train", "nba", "--seed", "9"], fault="train.after_commit")
    assert result.returncode == KILL_EXIT_CODE, result.stderr
    assert _active_version(conn, "nba") == 2
    loaded = training.load_active(conn, trained_app.extensions["sports_predict"]["config"],
                                  training.ModelCache(), "nba")
    assert loaded.version == 2


def test_parallel_trainings_get_different_versions(cfg, conn, trained_app):
    # The first child sleeps inside its write transaction after inserting its row. The second child
    # starts once the first has renamed its file, so it reads the version number while the first
    # transaction is still uncommitted.
    before = _names(cfg)
    first = start_flask(cfg, ["train", "nba", "--seed", "11"], fault="train.before_commit:pause=3")
    _wait_for_new_artefact(cfg, before)
    second = start_flask(cfg, ["train", "nba", "--seed", "12"])
    outputs = [process.communicate(timeout=300) for process in (first, second)]
    assert [first.returncode, second.returncode] == [0, 0], outputs
    versions = [r["version"] for r in conn.execute(
        "SELECT version FROM model_versions WHERE sport = 'nba' AND source = 'simulated'")]
    assert sorted(versions) == [1, 2, 3]
    assert _active_version(conn, "nba") in (2, 3)


def test_version_is_chosen_inside_the_transaction(cfg, conn, trained_app, monkeypatch):
    """Thread A holds the write transaction; thread B has fitted and read the table before A commits.

    B must wait for the lock and then take the next number, not reuse A's number.
    """
    config = trained_app.extensions["sports_predict"]["config"]
    a_inside = threading.Event()
    b_fitted = threading.Event()
    release = threading.Event()
    real_hit = training.faults.hit
    real_fit = training.fit_models
    results = {}

    def hit(point):
        if point == "train.before_commit" and threading.current_thread().name == "A":
            a_inside.set()
            release.wait(60)
        real_hit(point)

    def fit(*args, **kwargs):
        result = real_fit(*args, **kwargs)
        if threading.current_thread().name == "B":
            b_fitted.set()
        return result

    monkeypatch.setattr(training.faults, "hit", hit)
    monkeypatch.setattr(training, "fit_models", fit)

    def run(name, seed):
        connection = db.connect(cfg.database)
        try:
            results[name] = training.train_and_publish(connection, config, "nba", "simulated", seed)
        except Exception as exc:  # noqa: BLE001 - recorded and asserted below
            results[name] = exc
        finally:
            connection.close()

    thread_a = threading.Thread(target=run, args=("A", 51), name="A")
    thread_a.start()
    assert a_inside.wait(120)
    thread_b = threading.Thread(target=run, args=("B", 52), name="B")
    thread_b.start()
    assert b_fitted.wait(120)
    time.sleep(0.5)
    release.set()
    thread_a.join(120)
    thread_b.join(120)
    assert not isinstance(results["A"], Exception), results["A"]
    assert not isinstance(results["B"], Exception), results["B"]
    assert {results["A"]["version"], results["B"]["version"]} == {2, 3}
    assert sorted(r["version"] for r in conn.execute(
        "SELECT version FROM model_versions WHERE sport = 'nba' AND source = 'simulated'")) == [1, 2, 3]


def test_readers_see_the_old_model_until_the_commit(cfg, conn, trained_app):
    config = trained_app.extensions["sports_predict"]["config"]
    child = start_flask(cfg, ["train", "nba", "--seed", "21"], fault="train.before_commit:pause=4")
    _wait_for_new_artefact(cfg, _names(cfg))
    loaded = training.load_active(conn, config, training.ModelCache(), "nba")
    assert loaded.version == 1
    result = services.predict(conn, config, training.ModelCache(), {
        "sport": "nba", "home_team": "Miami Heat", "away_team": "Boston Celtics",
        "rebounds": 44, "assists": 25, "shooting_percentage": 46.0,
    })[0]
    assert result["model_version"] == "nba-simulated-v1"
    out, err = child.communicate(timeout=300)
    assert child.returncode == 0, err
    assert _active_version(conn, "nba") == 2


def test_clean_up_does_not_remove_a_fresh_file_of_a_training_in_progress(cfg, conn, trained_app):
    # The child pauses after the rename and before it takes the write lock: the window in which its
    # file is on disk but not yet registered. Only the age limit protects the file there.
    child = start_flask(cfg, ["train", "nba", "--seed", "31"], fault="train.after_rename:pause=4")
    new = _wait_for_new_artefact(cfg, _names(cfg))
    assert not (new & _registered(conn))
    removed = training.clean_artefacts(conn, trained_app.extensions["sports_predict"]["config"])
    assert removed["orphans"] == 0
    assert all((Path(cfg.artefact_dir) / name).is_file() for name in new)
    out, err = child.communicate(timeout=300)
    assert child.returncode == 0, err
    assert _active_version(conn, "nba") == 2
    assert all((Path(cfg.artefact_dir) / row["artefact_name"]).is_file()
               for row in _version_rows_names(conn))


def _registered(conn):
    return {row[0] for row in conn.execute("SELECT artefact_name FROM model_versions")}


def _version_rows_names(conn):
    return conn.execute("SELECT artefact_name FROM model_versions").fetchall()


# ---------------------------------------------------------------- loading checks

def _loader(trained_app, cfg, conn, sport="nba"):
    config = trained_app.extensions["sports_predict"]["config"]
    return training.load_active(conn, config, training.ModelCache(), sport)


def _active_path(conn, cfg, sport="nba"):
    row = conn.execute(
        "SELECT mv.artefact_name FROM active_models am JOIN model_versions mv ON mv.id = am.model_version_id"
        " WHERE am.sport = ?",
        (sport,),
    ).fetchone()
    return Path(cfg.artefact_dir) / row[0]


def test_tampered_artefact_is_refused_before_deserialising(cfg, conn, trained_app):
    path = _active_path(conn, cfg)
    original = path.read_bytes()
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 0x01]))
    with pytest.raises(ArtefactError):
        _loader(trained_app, cfg, conn)
    path.write_bytes(original)
    assert _loader(trained_app, cfg, conn).version == 1


def test_appended_bytes_are_refused_by_the_hash_alone(cfg, conn, trained_app):
    """The pickle still loads with trailing bytes, so only the SHA-256 comparison can catch this."""
    path = _active_path(conn, cfg)
    original = path.read_bytes()
    extended = original + b"\x00" * 16
    path.write_bytes(extended)
    conn.execute("UPDATE model_versions SET artefact_size = ? WHERE artefact_name = ?",
                 (len(extended), path.name))
    try:
        with pytest.raises(ArtefactError):
            _loader(trained_app, cfg, conn)
    finally:
        conn.execute("UPDATE model_versions SET artefact_size = ? WHERE artefact_name = ?",
                     (len(original), path.name))
        path.write_bytes(original)


def test_truncated_artefact_is_refused(cfg, conn, trained_app):
    path = _active_path(conn, cfg)
    path.write_bytes(path.read_bytes()[:100])
    with pytest.raises(ArtefactError):
        _loader(trained_app, cfg, conn)


def test_missing_artefact_is_refused(cfg, conn, trained_app):
    _active_path(conn, cfg).unlink()
    with pytest.raises(ArtefactError):
        _loader(trained_app, cfg, conn)


def test_other_scikit_learn_version_is_refused(cfg, conn, trained_app):
    conn.execute("UPDATE model_versions SET sklearn_version = '0.0.1' WHERE sport = 'nba'")
    with pytest.raises(ArtefactError):
        _loader(trained_app, cfg, conn)
    conn.execute("UPDATE model_versions SET sklearn_version = ? WHERE sport = 'nba'", (sklearn.__version__,))


def test_no_active_model_names_the_command(conn, trained_app, cfg):
    conn.execute("DELETE FROM active_models WHERE sport = 'football'")
    config = trained_app.extensions["sports_predict"]["config"]
    with pytest.raises(ModelUnavailableError, match="flask --app app init"):
        training.load_active(conn, config, training.ModelCache(), "football")


@pytest.mark.parametrize("name", ["../x.model", "..\\x.model", "/etc/passwd", "sub/ipl.model", "",
                                  "ipl-simulated-" + "a" * 64 + ".txt"])
def test_hostile_artefact_names_are_refused(cfg, name):
    with pytest.raises(ArtefactError):
        training.artefact_path(cfg.artefact_dir, name)


def test_valid_artefact_name_stays_inside_the_folder(cfg):
    name = "ipl-simulated-" + "a" * 64 + ".model"
    path = training.artefact_path(cfg.artefact_dir, name)
    assert path.parent == Path(cfg.artefact_dir).resolve()


# ---------------------------------------------------------------- clean-up

def test_clean_up_removes_old_orphans_and_temp_files_only(cfg, conn, trained_app):
    config = trained_app.extensions["sports_predict"]["config"]
    directory = Path(cfg.artefact_dir)
    orphan = directory / ("ipl-simulated-" + "b" * 64 + ".model")
    orphan.write_bytes(b"x")
    registered = _active_path(conn, cfg, "ipl")
    old = time.time() - 7200
    old_temp = directory / ("." + "tmp-" + "c" * 32 + ".part")
    old_temp.write_bytes(b"x")
    fresh_temp = directory / ("." + "tmp-" + "d" * 32 + ".part")
    fresh_temp.write_bytes(b"x")
    for path in (orphan, old_temp, registered):
        os.utime(path, (old, old))
    removed = training.clean_artefacts(conn, config)
    assert removed == {"temp_files": 1, "orphans": 1}
    assert not orphan.exists() and not old_temp.exists()
    assert fresh_temp.exists() and registered.exists()


def test_clean_up_with_zero_grace_still_keeps_registered_files(cfg, conn, trained_app):
    config = trained_app.extensions["sports_predict"]["config"]
    registered = _active_path(conn, cfg, "football")
    os.utime(registered, (time.time() - 99999, time.time() - 99999))
    training.clean_artefacts(conn, replace(config, artefact_grace_seconds=0))
    assert registered.exists()


def test_activate_moves_the_pointer_to_an_older_version(conn, trained_app, cfg):
    config = trained_app.extensions["sports_predict"]["config"]
    training.train_and_publish(conn, config, "football", "simulated", 4)
    assert _active_version(conn, "football") == 2
    training.activate(conn, config, "football", "simulated", 1)
    assert _active_version(conn, "football") == 1
    with pytest.raises(TrainingError):
        training.activate(conn, config, "football", "simulated", 9)


# ---------------------------------------------------------------- paired comparison verdicts

def _constructed(verdict_case):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=160)
    baseline = np.full((160, 2), 0.5)
    if verdict_case == "better":
        model = np.where(y[:, None] == np.arange(2), 0.9, 0.1)
    elif verdict_case == "worse":
        model = np.where(y[:, None] == np.arange(2), 0.1, 0.9)
    else:
        # The probability on the true class is 0.45 or 0.55 at random, so the average loss matches
        # the baseline's 0.5 and the paired differences scatter around zero.
        true_prob = np.where(rng.random(160) < 0.5, 0.45, 0.55)
        model = np.where(y[:, None] == np.arange(2), true_prob[:, None], 1 - true_prob[:, None])
    return y, model, baseline


@pytest.mark.parametrize("case,verdict", [
    ("better", "better"),
    ("worse", "worse"),
    ("no_clear", "no_clear_difference"),
])
def test_paired_bootstrap_verdicts(case, verdict):
    y, model, baseline = _constructed(case)
    comparison = training.paired_comparison(
        training.per_row_log_loss(y, model), training.per_row_log_loss(y, baseline), seed=42
    )
    assert comparison["verdict"] == verdict
    assert comparison["test_rows"] == 160
    assert comparison["low"] <= comparison["difference"] <= comparison["high"]
    if verdict == "better":
        assert comparison["low"] > 0
    elif verdict == "worse":
        assert comparison["high"] < 0
    else:
        assert comparison["low"] <= 0 <= comparison["high"]
    text = training.comparison_sentence(comparison)
    assert "160 held-out matches" in text
    if verdict == "better":
        assert "clearly better" in text
    elif verdict == "worse":
        assert "clearly worse" in text
    else:
        assert "not clearly better" in text


def test_bootstrap_is_reproducible_for_a_seed():
    y, model, baseline = _constructed("no_clear")
    losses = (training.per_row_log_loss(y, model), training.per_row_log_loss(y, baseline))
    assert training.paired_comparison(*losses, seed=5) == training.paired_comparison(*losses, seed=5)


def test_trained_models_store_a_comparison_and_matching_flag(conn, trained_app):
    config = trained_app.extensions["sports_predict"]["config"]
    result = training.fit_models("ipl", training.fetch_records(conn, "ipl", "simulated"), seed=42, config=config)
    comparison = result.metrics["comparison"]
    assert comparison["verdict"] in ("better", "no_clear_difference", "worse")
    assert result.metrics["beats_baseline"] == (comparison["verdict"] == "better")
    assert result.metrics["comparison_text"] == training.comparison_sentence(comparison)
