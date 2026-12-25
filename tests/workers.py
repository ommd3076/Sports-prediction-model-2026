"""Child-process operations for the concurrency and crash tests.

Run as ``python -m tests.workers OP JSON_ARGS``. The child reads its configuration from the
environment (SPORTS_DB, SPORTS_ARTEFACTS, ...), waits at a start barrier if one is given, runs one
operation and prints one JSON line. Errors are reported as the HTTP status the app would use.
"""

import json
import os
import sys
import time
import traceback
from pathlib import Path

from sports_predict import Config, data, db, services
from sports_predict.errors import AppError
from sports_predict.training import ModelCache, clean_artefacts, train_and_publish

BARRIER_TIMEOUT = 120


def _barrier(args):
    """Announce readiness, then wait until the parent creates the go file."""
    path = args.get("barrier")
    if not path:
        return
    folder = Path(path)
    (folder / f"ready-{os.getpid()}").touch()
    deadline = time.time() + BARRIER_TIMEOUT
    while not (folder / "go").exists():
        if time.time() > deadline:
            raise SystemExit("start barrier timed out")
        time.sleep(0.005)


def _context(args):
    cfg = Config.from_env()
    return cfg, db.connect(cfg.database)  # the parent migrates before any child starts


def _error(exc):
    if isinstance(exc, AppError):
        return {"status": exc.status, "error": exc.message}
    return {"status": 500, "error": type(exc).__name__}


def op_predict(args):
    """One prediction with an optional key."""
    _barrier(args)
    cfg, conn = _context(args)
    try:
        response, replayed = services.predict(conn, cfg, ModelCache(), args["payload"], args.get("key"))
        return {"status": 200, "replayed": replayed, "response": response}
    except Exception as exc:  # reported to the parent, never hidden
        return _error(exc)
    finally:
        conn.close()


def op_outcome(args):
    _barrier(args)
    cfg, conn = _context(args)
    try:
        services.record_outcome(conn, int(args["prediction_id"]), args["body"])
        return {"status": 200}
    except Exception as exc:
        return _error(exc)
    finally:
        conn.close()


def op_import(args):
    _barrier(args)
    cfg, conn = _context(args)
    try:
        raw = Path(args["path"]).read_bytes()
        parsed = data.parse_csv(args["sport"], raw, max_bytes=cfg.max_import_bytes, max_rows=cfg.max_import_rows)
        import_id = data.store_import(conn, parsed, "imported")
        return {"status": 201, "import_id": import_id, "rows": len(parsed.rows)}
    except Exception as exc:
        return _error(exc)
    finally:
        conn.close()


def op_train(args):
    _barrier(args)
    cfg, conn = _context(args)
    try:
        summary = train_and_publish(conn, cfg, args["sport"], args["source"], int(args["seed"]))
        return {"status": 200, "version": summary["version"], "label": summary["label"]}
    except Exception as exc:
        return {**_error(exc), "trace": traceback.format_exc()[-800:]}
    finally:
        conn.close()


def op_read(args):
    """Predict without a key until the stop file appears. Every answer is recorded."""
    _barrier(args)
    cfg, conn = _context(args)
    cache = ModelCache()
    stop = Path(args["stop"])
    seen = []
    deadline = time.time() + args.get("max_seconds", 120)
    try:
        while not stop.exists() and time.time() < deadline:
            try:
                response, _ = services.predict(conn, cfg, cache, dict(args["payload"]), None)
                seen.append({
                    "status": 200,
                    "model_version": response["model_version"],
                    "model_accuracy": response["model_accuracy"],
                    "prediction_id": response["prediction_id"],
                })
            except Exception as exc:
                seen.append(_error(exc))
        return {"status": 200, "answers": seen}
    finally:
        conn.close()


def op_clean(args):
    """Run clean-up until the stop file appears."""
    _barrier(args)
    cfg, conn = _context(args)
    stop = Path(args["stop"])
    runs = []
    deadline = time.time() + args.get("max_seconds", 120)
    try:
        while not stop.exists() and time.time() < deadline:
            try:
                runs.append(clean_artefacts(conn, cfg))
            except Exception as exc:
                runs.append(_error(exc))
        return {"status": 200, "runs": runs}
    finally:
        conn.close()


def op_loop_mixed(args):
    """Crash-test loop: alternate imports and trainings, acknowledging each commit to a file."""
    cfg, conn = _context(args)
    ack = Path(args["ack"])
    raw_full = Path(args["csv"]).read_bytes()
    lines = raw_full.decode("utf-8").splitlines()
    step = int(args.get("start", 0))
    while True:
        step += 1
        rows = 100 + (step * 37) % 600
        text = "\n".join([lines[0]] + lines[1:rows + 1]) + "\n"
        parsed = data.parse_csv(args["sport"], text.encode("utf-8"),
                                max_bytes=cfg.max_import_bytes, max_rows=cfg.max_import_rows)
        try:
            import_id = data.store_import(conn, parsed, "imported")
            _ack(ack, {"kind": "import", "import_id": import_id, "rows": len(parsed.rows)})
        except Exception:
            pass
        try:
            summary = train_and_publish(conn, cfg, args["sport"], "imported", step)
            _ack(ack, {"kind": "train", "label": summary["label"], "id": summary["id"]})
        except Exception:
            pass


def op_loop_predict(args):
    """Crash-test loop: keyed predictions, acknowledging each committed id to a file."""
    cfg, conn = _context(args)
    ack = Path(args["ack"])
    cache = ModelCache()
    index = 0
    while True:
        index += 1
        key = f"{args['prefix']}-{index}"
        response, _ = services.predict(conn, cfg, cache, dict(args["payload"]), key)
        _ack(ack, {"kind": "prediction", "prediction_id": response["prediction_id"], "key": key})


def _ack(path, record):
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


OPS = {
    "predict": op_predict,
    "outcome": op_outcome,
    "import": op_import,
    "train": op_train,
    "read": op_read,
    "clean": op_clean,
    "loop_mixed": op_loop_mixed,
    "loop_predict": op_loop_predict,
}


def main(argv):
    op = argv[1]
    args = json.loads(argv[2]) if len(argv) > 2 else {}
    result = OPS[op](args)
    if result is not None:
        sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
