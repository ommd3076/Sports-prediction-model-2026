"""Parent-side helpers: start real child processes, release them together, collect their answers."""

import json
import subprocess
import sys
import time
from pathlib import Path

from sports_predict import data, db
from sports_predict.db import sha256_hex
from sports_predict.training import artefact_path, train_and_publish

from .conftest import ROOT, child_env

PAYLOADS = {
    "ipl": {
        "sport": "ipl", "team1": "Mumbai Indians", "team2": "Chennai Super Kings",
        "toss_winner": "Mumbai Indians", "toss_decision": "field", "venue": "Wankhede Stadium",
    },
    "football": {
        "sport": "football", "home_team": "Arsenal", "away_team": "Chelsea",
        "possession": 55, "shots_on_target": 6,
    },
    "nba": {
        "sport": "nba", "home_team": "Miami Heat", "away_team": "Boston Celtics",
        "rebounds": 44, "assists": 25, "shooting_percentage": 46.0,
    },
}
LIMITS = {"max_bytes": 20 * 1024 * 1024, "max_rows": 200000}


def spawn(cfg, op, args, fault=None):
    return subprocess.Popen(
        [sys.executable, "-m", "tests.workers", op, json.dumps(args)],
        cwd=str(ROOT),
        env=child_env(cfg, fault),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def start_together(cfg, specs, barrier_dir, timeout=180):
    """Start one child per (op, args) spec and release them at the same moment.

    Each child imports, then announces itself with a ready file and waits for the go file. The
    parent waits until every child is ready (or one has already exited) before it creates go.
    """
    folder = Path(barrier_dir)
    folder.mkdir(parents=True, exist_ok=True)
    procs = [spawn(cfg, op, {**args, "barrier": str(folder)}) for op, args in specs]
    deadline = time.time() + timeout
    while sum(1 for _ in folder.glob("ready-*")) < len(procs):
        if time.time() > deadline or any(p.poll() is not None for p in procs):
            break
        time.sleep(0.02)
    (folder / "go").touch()
    return procs


def collect(procs, timeout=420):
    """Wait for every child and return its JSON answer. A child with no answer fails loudly."""
    answers = []
    for proc in procs:
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate()
            raise AssertionError(f"child timed out\n{err[-2000:]}") from None
        lines = [line for line in out.splitlines() if line.startswith("{")]
        if proc.returncode != 0 or not lines:
            raise AssertionError(f"child exited with {proc.returncode}\n{err[-2000:]}")
        answers.append(json.loads(lines[-1]))
    return answers


def seed_simulated(conn, sport):
    """Store the bundled simulated matches of one sport (no training)."""
    raw = data.simulated_csv(sport)
    parsed = data.parse_csv(sport, raw, **LIMITS)
    try:
        return data.store_import(conn, parsed, "simulated")
    except Exception:
        return None


def train_here(conn, cfg, sport, source="simulated", seed=1):
    return train_and_publish(conn, cfg, sport, source, seed)


def open_db(cfg):
    conn = db.connect(cfg.database)
    db.migrate(conn)
    return conn


def check_registered_artefacts(conn, cfg):
    """Every registered model file exists, has the registered size and SHA-256."""
    rows = conn.execute("SELECT id, artefact_name, artefact_size, artefact_sha256 FROM model_versions").fetchall()
    for row in rows:
        path = artefact_path(cfg.artefact_dir, row["artefact_name"])
        data_bytes = path.read_bytes()
        assert len(data_bytes) == row["artefact_size"], f"model {row['id']}: size differs"
        assert sha256_hex(data_bytes) == row["artefact_sha256"], f"model {row['id']}: hash differs"
    return len(rows)
