"""Flask commands: init, import-matches, train, activate, models, clean-artifacts, backup."""

import json
import os
import re
import sqlite3
from pathlib import Path

import click
from flask import current_app
from flask.cli import with_appcontext

from . import db
from .data import SIMULATED_SEED, parse_csv, simulated_csv, store_import
from .errors import AppError, ConflictError
from .sports import DATASET_FILES, SOURCES, SPORT_ORDER, SPORTS
from .training import active_row, activate, clean_artefacts, train_and_publish, version_label


def _state():
    from . import STATE_KEY

    return current_app.extensions[STATE_KEY]["config"]


def _connect(cfg):
    conn = db.connect(cfg.database)
    db.migrate(conn)
    return conn


def _fail(err):
    raise click.ClickException(err.message)


def _summary(summary):
    metrics = summary["metrics"]
    chosen = metrics["chosen"]
    baseline = metrics["baseline"]
    click.echo(
        f"Trained {summary['label']} ({summary['algorithm']}), now active. "
        f"Test rows {summary['test_rows']}, trained rows {summary['trained_rows']}."
    )
    click.echo(
        f"  log loss {chosen['log_loss']:.4f} vs baseline {baseline['log_loss']:.4f}."
    )
    click.echo("  " + metrics["comparison_text"])


def register(app):
    @app.cli.command("init")
    @with_appcontext
    def init_command():
        """Load the bundled simulated data and train every sport that has no active model."""
        cfg = _state()
        conn = _connect(cfg)
        try:
            for key in SPORT_ORDER:
                path = Path(cfg.dataset_dir) / DATASET_FILES[key]
                if not path.is_file():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(simulated_csv(key))
                parsed = parse_csv(key, path.read_bytes(), max_bytes=cfg.max_import_bytes,
                                   max_rows=cfg.max_import_rows)
                try:
                    store_import(conn, parsed, "simulated")
                    click.echo(f"{SPORTS[key].name}: loaded {len(parsed.rows)} simulated matches.")
                except ConflictError:
                    click.echo(f"{SPORTS[key].name}: simulated matches already loaded.")
                active = active_row(conn, key)
                if active is not None and active["source"] == "simulated":
                    click.echo(f"{SPORTS[key].name}: active model {active['sport']}-simulated-v{active['version']} kept.")
                    continue
                summary = train_and_publish(conn, cfg, key, "simulated", SIMULATED_SEED)
                _summary(summary)
        except AppError as err:
            _fail(err)
        finally:
            conn.close()

    @app.cli.command("import-matches")
    @click.argument("sport", type=click.Choice(SPORT_ORDER))
    @click.argument("file", type=click.Path(exists=True, dir_okay=False))
    @with_appcontext
    def import_command(sport, file):
        """Validate a CSV file completely and store all its matches, or none of them."""
        cfg = _state()
        size = os.path.getsize(file)
        if size > cfg.max_import_bytes:
            raise click.ClickException("The file is larger than the 20 MB limit.")
        with open(file, "rb") as handle:
            raw = handle.read(cfg.max_import_bytes + 1)
        conn = _connect(cfg)
        try:
            parsed = parse_csv(sport, raw, max_bytes=cfg.max_import_bytes, max_rows=cfg.max_import_rows)
            import_id = store_import(conn, parsed, "imported")
        except AppError as err:
            _fail(err)
        finally:
            conn.close()
        click.echo(
            f"Imported {len(parsed.rows)} {SPORTS[sport].name} matches as import {import_id}. "
            f"Train them with: flask --app app train {sport} --source imported"
        )

    @app.cli.command("train")
    @click.argument("sport", type=click.Choice(SPORT_ORDER))
    @click.option("--source", type=click.Choice(SOURCES), default="simulated", show_default=True)
    @click.option("--seed", type=int, default=SIMULATED_SEED, show_default=True)
    @with_appcontext
    def train_command(sport, source, seed):
        """Train a model on one source and make it the active model for the sport."""
        cfg = _state()
        conn = _connect(cfg)
        try:
            summary = train_and_publish(conn, cfg, sport, source, seed)
        except AppError as err:
            _fail(err)
        finally:
            conn.close()
        _summary(summary)

    @app.cli.command("activate")
    @click.argument("sport", type=click.Choice(SPORT_ORDER))
    @click.argument("version")
    @with_appcontext
    def activate_command(sport, version):
        """Make an existing version active, e.g. activate ipl simulated-v2."""
        match = re.fullmatch(r"(simulated|imported)-v([1-9][0-9]{0,8})", version)
        if match is None:
            raise click.ClickException("VERSION looks like simulated-v2 or imported-v1.")
        cfg = _state()
        conn = _connect(cfg)
        try:
            activate(conn, cfg, sport, match.group(1), int(match.group(2)))
        except AppError as err:
            _fail(err)
        finally:
            conn.close()
        click.echo(f"{version_label(sport, match.group(1), int(match.group(2)))} is now active.")

    @app.cli.command("models")
    @with_appcontext
    def models_command():
        """List every model version and which one is active."""
        cfg = _state()
        conn = _connect(cfg)
        try:
            rows = conn.execute(
                "SELECT mv.*, am.model_version_id AS active_id FROM model_versions mv"
                " LEFT JOIN active_models am ON am.model_version_id = mv.id ORDER BY mv.sport, mv.source, mv.version"
            ).fetchall()
        finally:
            conn.close()
        if not rows:
            click.echo("No models yet. Run: flask --app app init")
            return
        for row in rows:
            metrics = json.loads(row["metrics"])
            chosen_log_loss = metrics["chosen"]["log_loss"]
            marker = "active" if row["active_id"] is not None else ""
            click.echo(
                f"{version_label(row['sport'], row['source'], row['version']):<26} {row['algorithm']:<20}"
                f" trained {row['trained_rows']:>6} test {row['test_rows']:>6}"
                f" log loss {chosen_log_loss:.4f} beats baseline {metrics['beats_baseline']!s:<5} {marker}"
            )

    @app.cli.command("clean-artifacts")
    @with_appcontext
    def clean_command():
        """Remove stale temp files and unregistered model files older than the grace period."""
        cfg = _state()
        conn = _connect(cfg)
        try:
            removed = clean_artefacts(conn, cfg)
        finally:
            conn.close()
        click.echo(f"Removed {removed['temp_files']} temp files and {removed['orphans']} unregistered artefacts.")

    @app.cli.command("backup")
    @click.argument("file", type=click.Path(dir_okay=False))
    @with_appcontext
    def backup_command(file):
        """Write a consistent copy of the database to FILE, which must not exist yet."""
        cfg = _state()
        target = Path(file)
        if target.exists():
            raise click.ClickException("The backup file already exists.")
        target.parent.mkdir(parents=True, exist_ok=True)
        source = db.connect(cfg.database)
        destination = sqlite3.connect(str(target))
        try:
            source.backup(destination)
        finally:
            destination.close()
            source.close()
        click.echo(f"Backup written to {target}")
