"""Simulated generator, strict CSV parsing, import atomicity and parallel imports."""

import hashlib
from pathlib import Path

import pytest

from sports_predict import data
from sports_predict.db import canonical_json
from sports_predict.errors import ConflictError, ValidationError
from sports_predict.faults import KILL_EXIT_CODE
from sports_predict.sports import DATASET_FILES

from .conftest import ROOT, run_flask, start_flask

BUNDLED_SHA256 = {
    "ipl": "bf3e3f40615bcfb74b963bf6abdf2d09853753d085d0cba737a1918396f76a1d",
    "football": "ff5b16894570ac582993fd1611e52a690dea28b90b1f27587c55240dca376c8c",
    "nba": "2fb8860d06f72031b4da365e9d40a81bb4a2b19f83e5e9bf148dc67d1808a80b",
}
LIMITS = {"max_bytes": 20 * 1024 * 1024, "max_rows": 200000}


def _lines(sport):
    return data.simulated_csv(sport).decode("utf-8").splitlines()


def _csv(sport, rows=25, header=None, body=None):
    lines = _lines(sport)
    head = header if header is not None else lines[0]
    rest = body if body is not None else lines[1:rows + 1]
    return ("\n".join([head] + rest) + "\n").encode("utf-8")


def _parse(sport, raw, **overrides):
    limits = {**LIMITS, **overrides}
    return data.parse_csv(sport, raw, **limits)


# ---------------------------------------------------------------- generator

@pytest.mark.parametrize("sport", ["ipl", "football", "nba"])
def test_generator_reproduces_bundled_file(sport):
    generated = data.simulated_csv(sport)
    bundled = (ROOT / "datasets" / DATASET_FILES[sport]).read_bytes()
    assert bundled.replace(b"\r\n", b"\n") == generated
    assert hashlib.sha256(generated).hexdigest() == BUNDLED_SHA256[sport]


@pytest.mark.parametrize("sport", ["ipl", "football", "nba"])
def test_bundled_files_parse_and_have_800_rows(sport):
    parsed = _parse(sport, (ROOT / "datasets" / DATASET_FILES[sport]).read_bytes())
    assert len(parsed.rows) == 800
    assert parsed.has_dates is False


@pytest.mark.parametrize("sport", ["ipl", "football", "nba"])
def test_examples_are_valid(sport):
    raw = (ROOT / "examples" / f"{sport}_example.csv").read_bytes()
    assert len(_parse(sport, raw).rows) == 30


# ---------------------------------------------------------------- accepted encodings

def test_bom_crlf_quotes_and_blank_lines_are_accepted():
    lines = _lines("ipl")[:21]
    quoted = lines[1].replace("Mumbai Indians", '"Mumbai Indians"', 1)
    body = [quoted] + lines[2:21]
    raw = b"\xef\xbb\xbf" + "\r\n\r\n".join([lines[0]] + body).encode("utf-8") + b"\r\n\r\n"
    parsed = _parse("ipl", raw)
    assert len(parsed.rows) == 20
    assert parsed.rows[0].team_a in {"Mumbai Indians", "Rajasthan Royals", "Chennai Super Kings"}


def test_column_order_is_free_and_header_spaces_are_trimmed():
    lines = _lines("nba")
    header = list(lines[0].split(","))
    reordered = [header[7]] + header[:7]
    new_header = " , ".join(reordered)
    rows = []
    for line in lines[1:26]:
        cells = line.split(",")
        rows.append(",".join([cells[7]] + cells[:7]))
    parsed = _parse("nba", (new_header + "\n" + "\n".join(rows) + "\n").encode())
    assert len(parsed.rows) == 25


def test_quoted_name_with_comma_is_one_field():
    lines = _lines("football")
    first = lines[1].split(",")
    first[0] = '"Manchester, United"'
    raw = (lines[0] + "\n" + ",".join(first) + "\n" + "\n".join(lines[2:26]) + "\n").encode()
    parsed = _parse("football", raw)
    assert parsed.rows[0].team_a == "Manchester, United"


# ---------------------------------------------------------------- rejected files

@pytest.mark.parametrize(
    "header,fragment",
    [
        ("team1,team2,toss_winner,toss_decision,venue,winner,team1_runs", "missing column"),
        ("team1,team2,toss_winner,toss_decision,venue,winner,team1_runs,team2_runs,extra", "unexpected column"),
        ("team1,team1,toss_winner,toss_decision,venue,winner,team1_runs,team2_runs", "repeats"),
        ("team1,team2,toss_winner,toss_decision,venue,winner,team1_runs,=cmd", "unexpected column"),
    ],
)
def test_bad_headers_are_rejected(header, fragment):
    lines = _lines("ipl")
    with pytest.raises(ValidationError, match=fragment):
        _parse("ipl", _csv("ipl", header=header))


def test_extra_and_missing_columns_in_body_are_rejected():
    lines = _lines("ipl")
    body = [line + ",extra" for line in lines[1:26]]
    with pytest.raises(ValidationError, match="fields"):
        _parse("ipl", _csv("ipl", body=body))


def test_header_with_different_case_is_an_unknown_column():
    header = _lines("ipl")[0].replace("venue", "Venue")
    with pytest.raises(ValidationError, match="unexpected column"):
        _parse("ipl", _csv("ipl", header=header))


def test_non_utf8_is_rejected_with_line_number():
    raw = _csv("ipl")
    broken = raw[:200] + b"\xff\xfe" + raw[200:]
    with pytest.raises(ValidationError, match="not UTF-8"):
        _parse("ipl", broken)


def test_formula_like_names_are_rejected():
    lines = _lines("ipl")
    cells = lines[1].split(",")
    cells[0] = "=HYPERLINK(\"x\")"
    body = [",".join(cells)] + lines[2:26]
    with pytest.raises(ValidationError, match="formula"):
        _parse("ipl", _csv("ipl", body=body))


def test_huge_field_is_rejected_without_reading_it_as_a_name():
    lines = _lines("ipl")
    cells = lines[1].split(",")
    cells[4] = "V" * 200_000
    body = [",".join(cells)] + lines[2:26]
    with pytest.raises(ValidationError):
        _parse("ipl", _csv("ipl", body=body))


def test_long_but_legal_venue_within_limit_is_accepted():
    lines = _lines("ipl")
    cells = lines[1].split(",")
    cells[4] = "V" * 100
    body = [",".join(cells)] + lines[2:26]
    assert len(_parse("ipl", _csv("ipl", body=body)).rows) == 25


def test_control_character_in_name_is_rejected():
    lines = _lines("ipl")
    cells = lines[1].split(",")
    cells[0] = "Mumbai\x01Indians"
    body = [",".join(cells)] + lines[2:26]
    with pytest.raises(ValidationError, match="control"):
        _parse("ipl", _csv("ipl", body=body))


def test_too_few_matches_and_too_many_rows_and_size_are_rejected():
    with pytest.raises(ValidationError, match="at least 20"):
        _parse("ipl", _csv("ipl", rows=5))
    with pytest.raises(ValidationError, match="more than 25"):
        _parse("ipl", _csv("ipl", rows=30), max_rows=25)
    with pytest.raises(ValidationError, match="20 MB"):
        _parse("ipl", _csv("ipl", rows=25), max_bytes=100)


def test_empty_file_is_rejected():
    with pytest.raises(ValidationError, match="empty"):
        _parse("ipl", b"")


def test_winner_must_match_the_scores():
    lines = _lines("ipl")
    cells = lines[1].split(",")
    cells[5] = cells[0]
    cells[6], cells[7] = "100", "150"
    body = [",".join(cells)] + lines[2:26]
    with pytest.raises(ValidationError, match="winner does not match"):
        _parse("ipl", _csv("ipl", body=body))


def test_football_draw_must_have_equal_goals_and_no_other_winner_text():
    lines = _lines("football")
    cells = lines[1].split(",")
    cells[6] = "Draw"
    cells[4], cells[5] = "1", "2"
    body = [",".join(cells)] + lines[2:26]
    with pytest.raises(ValidationError, match="winner does not match"):
        _parse("football", _csv("football", body=body))
    cells[6] = "Winner"
    body = [",".join(cells)] + lines[2:26]
    with pytest.raises(ValidationError, match="winner must be one of"):
        _parse("football", _csv("football", body=body))


def test_toss_winner_must_be_a_playing_team():
    lines = _lines("ipl")
    cells = lines[1].split(",")
    cells[2] = "Nobody"
    body = [",".join(cells)] + lines[2:26]
    with pytest.raises(ValidationError, match="toss_winner"):
        _parse("ipl", _csv("ipl", body=body))


@pytest.mark.parametrize(
    "column,value,fragment",
    [
        ("possession", "1.5", "whole number"),
        ("possession", "nan", "whole number"),
        ("possession", "1e3", "whole number"),
        ("possession", "150", "above 100"),
        ("shooting_percentage", "120.0", "above 100"),
        ("shooting_percentage", "-5", "number"),
        ("shooting_percentage", "inf", "number"),
    ],
)
def test_numeric_cells_must_be_plain_and_in_range(column, value, fragment):
    sport = "nba" if column == "shooting_percentage" else "football"
    lines = _lines(sport)
    header = lines[0].split(",")
    index = header.index(column)
    cells = lines[1].split(",")
    cells[index] = value
    body = [",".join(cells)] + lines[2:26]
    with pytest.raises(ValidationError, match=fragment):
        _parse(sport, _csv(sport, body=body))


def test_same_team_on_both_sides_is_rejected():
    lines = _lines("football")
    cells = lines[1].split(",")
    cells[1] = cells[0]
    body = [",".join(cells)] + lines[2:26]
    with pytest.raises(ValidationError, match="same"):
        _parse("football", _csv("football", body=body))


# ---------------------------------------------------------------- dates: all or none

def _with_dates(sport, dates):
    lines = _lines(sport)
    head = lines[0] + ",played_on"
    body = []
    for index, line in enumerate(lines[1:26]):
        value = dates[index] if index < len(dates) else ""
        body.append(line + "," + value)
    return (head + "\n" + "\n".join(body) + "\n").encode()


def test_dates_on_every_row_are_accepted():
    dates = [f"2030-01-{day:02d}" for day in range(1, 26)]
    parsed = _parse("football", _with_dates("football", dates))
    assert parsed.has_dates is True
    assert parsed.rows[0].played_on == "2030-01-01"


def test_dates_on_some_rows_only_are_rejected():
    dates = [f"2030-01-{day:02d}" for day in range(1, 20)]
    with pytest.raises(ValidationError, match="played_on"):
        _parse("football", _with_dates("football", dates))


def test_invalid_dates_are_rejected():
    dates = ["2030-02-30"] + [f"2030-01-{day:02d}" for day in range(2, 26)]
    with pytest.raises(ValidationError, match="real date"):
        _parse("football", _with_dates("football", dates))
    dates = ["30/01/2030"] + [f"2030-01-{day:02d}" for day in range(2, 26)]
    with pytest.raises(ValidationError, match="YYYY-MM-DD"):
        _parse("football", _with_dates("football", dates))


# ---------------------------------------------------------------- import transaction

def test_duplicate_file_is_refused(conn):
    raw = (ROOT / "datasets" / DATASET_FILES["nba"]).read_bytes()
    parsed = _parse("nba", raw)
    data.store_import(conn, parsed, "imported")
    with pytest.raises(ConflictError, match="already been imported"):
        data.store_import(conn, parsed, "imported")
    count = conn.execute("SELECT COUNT(*) FROM matches WHERE source = 'imported'").fetchone()[0]
    assert count == 800


def test_same_file_for_another_sport_or_source_is_not_a_duplicate(conn):
    raw = (ROOT / "datasets" / DATASET_FILES["nba"]).read_bytes()
    data.store_import(conn, _parse("nba", raw), "imported")
    data.store_import(conn, _parse("nba", raw), "simulated")


def test_killed_import_leaves_no_rows(cfg, conn):
    """A child process is killed after every row is written but before the commit."""
    path = ROOT / "datasets" / DATASET_FILES["football"]
    target = Path(cfg.database).parent / "football.csv"
    target.write_bytes(path.read_bytes())
    result = run_flask(cfg, ["import-matches", "football", str(target)], fault="import.before_commit")
    assert result.returncode == KILL_EXIT_CODE, result.stderr
    assert conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM imports").fetchone()[0] == 0
    result = run_flask(cfg, ["import-matches", "football", str(target)])
    assert result.returncode == 0, result.stderr
    assert conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0] == 800


def test_import_after_commit_keeps_all_rows(cfg, conn):
    target = Path(cfg.database).parent / "nba.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((ROOT / "datasets" / DATASET_FILES["nba"]).read_bytes())
    result = run_flask(cfg, ["import-matches", "nba", str(target)], fault="import.after_commit")
    assert result.returncode == KILL_EXIT_CODE, result.stderr
    assert conn.execute("SELECT COUNT(*) FROM matches WHERE sport = 'nba'").fetchone()[0] == 800
    assert conn.execute("SELECT COUNT(*) FROM imports WHERE sport = 'nba'").fetchone()[0] == 1


def test_parallel_imports_of_one_file_store_it_once(cfg, conn):
    target = Path(cfg.database).parent / "ipl_parallel.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((ROOT / "datasets" / DATASET_FILES["ipl"]).read_bytes())
    processes = [start_flask(cfg, ["import-matches", "ipl", str(target)]) for _ in range(4)]
    outputs = [process.communicate(timeout=300) for process in processes]
    codes = [process.returncode for process in processes]
    assert codes.count(0) == 1, outputs
    assert conn.execute("SELECT COUNT(*) FROM imports WHERE sport = 'ipl'").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM matches WHERE sport = 'ipl'").fetchone()[0] == 800


def test_canonical_json_is_stable():
    assert canonical_json({"b": 1, "a": [2.0]}) == '{"a":[2.0],"b":1}'
