"""Shared fixtures. Every test uses its own SQLite file and artefact folder under tmp_path."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sports_predict import Config, create_app, db  # noqa: E402

FAST = {"forest_trees": 5, "lr_c_grid": (1.0,), "rf_depth_grid": (4,)}


@pytest.fixture
def cfg(tmp_path):
    return Config(
        database=str(tmp_path / "data" / "sports.db"),
        artefact_dir=str(tmp_path / "artefacts"),
        dataset_dir=str(ROOT / "datasets"),
        artefact_grace_seconds=3600,
        **FAST,
    )


@pytest.fixture
def conn(cfg):
    connection = db.connect(cfg.database)
    db.migrate(connection)
    yield connection
    connection.close()


@pytest.fixture
def app(cfg):
    return create_app(cfg)


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def trained_app(app):
    """An app whose three sports were initialised from the bundled simulated files."""
    result = app.test_cli_runner().invoke(args=["init"])
    assert result.exit_code == 0, result.output
    return app


def child_env(cfg, fault=None):
    env = dict(os.environ)
    env.pop("SPORTS_FAULT_POINT", None)
    env.update({
        "SPORTS_DB": cfg.database,
        "SPORTS_ARTEFACTS": cfg.artefact_dir,
        "SPORTS_FOREST_TREES": str(cfg.forest_trees),
        "SPORTS_LR_C_GRID": ",".join(str(v) for v in cfg.lr_c_grid),
        "SPORTS_RF_DEPTH_GRID": ",".join(str(v) for v in cfg.rf_depth_grid),
        "SPORTS_ARTEFACT_GRACE": str(cfg.artefact_grace_seconds),
    })
    if fault is not None:
        env["SPORTS_FAULT_POINT"] = fault
    return env


def run_flask(cfg, args, fault=None, timeout=300):
    """Run a real `flask --app app` command in a child process."""
    return subprocess.run(
        [sys.executable, "-m", "flask", "--app", "app", *args],
        cwd=str(ROOT),
        env=child_env(cfg, fault),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def start_flask(cfg, args, fault=None):
    return subprocess.Popen(
        [sys.executable, "-m", "flask", "--app", "app", *args],
        cwd=str(ROOT),
        env=child_env(cfg, fault),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
