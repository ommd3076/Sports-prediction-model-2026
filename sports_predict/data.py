"""Simulated match generator, strict CSV parsing and the import transaction.

The generator reproduces the bundled files in ``datasets/`` byte for byte. It exists so the
simulated source is documented and reproducible; the bundled files remain the source of truth.
"""

import csv
import io
import random
import re
from dataclasses import dataclass
from datetime import date

import numpy as np

from . import faults
from .db import canonical_json, sha256_hex, utc_now, write_txn
from .errors import ConflictError, ValidationError
from .sports import IPL_TEAMS, IPL_VENUES, FOOTBALL_TEAMS, NBA_TEAMS, OUTCOME_A, OUTCOME_B, OUTCOME_DRAW, SPORTS

SIMULATED_SEED = 42
MIN_MATCHES = 20
BOM = b"\xef\xbb\xbf"

SIMULATED_HEADERS = {
    "ipl": ("team1", "team2", "toss_winner", "toss_decision", "venue", "winner", "team1_runs", "team2_runs"),
    "football": ("home_team", "away_team", "possession", "shots_on_target", "home_goals", "away_goals", "winner"),
    "nba": (
        "home_team", "away_team", "rebounds", "assists", "shooting_percentage",
        "home_score", "away_score", "winner",
    ),
}

IPL_HOME_VENUES = {
    "Chennai Super Kings": "MA Chidambaram Stadium (Chepauk)",
    "Mumbai Indians": "Wankhede Stadium",
    "Royal Challengers Bangalore": "M Chinnaswamy Stadium",
    "Kolkata Knight Riders": "Eden Gardens",
    "Gujarat Titans": "Narendra Modi Stadium",
    "Delhi Capitals": "Arun Jaitley Stadium",
    "Lucknow Super Giants": "Ekana Cricket Stadium",
    "Sunrisers Hyderabad": "Rajiv Gandhi International Stadium",
    "Rajasthan Royals": "Sawai Mansingh Stadium",
    "Punjab Kings": "Sawai Mansingh Stadium",
}
IPL_STRENGTH = {
    "Chennai Super Kings": 1.2, "Mumbai Indians": 1.15, "Gujarat Titans": 1.1,
    "Royal Challengers Bangalore": 1.05, "Kolkata Knight Riders": 1.02,
    "Lucknow Super Giants": 1.0, "Rajasthan Royals": 1.0, "Delhi Capitals": 0.95,
    "Sunrisers Hyderabad": 0.9, "Punjab Kings": 0.85,
}
FOOTBALL_STRENGTH = {
    "Manchester City": 1.3, "Liverpool": 1.25, "Real Madrid": 1.25, "Barcelona": 1.15,
    "Arsenal": 1.1, "Chelsea": 1.0, "Manchester United": 0.95, "Tottenham Hotspur": 0.9,
}
NBA_STRENGTH = {
    "Boston Celtics": 1.25, "Milwaukee Bucks": 1.2, "Golden State Warriors": 1.15,
    "Phoenix Suns": 1.1, "Los Angeles Lakers": 1.05, "Miami Heat": 1.0,
    "Brooklyn Nets": 0.9, "Chicago Bulls": 0.85,
}


def _fmt(value):
    return repr(float(value)) if isinstance(value, (float, np.floating)) else str(int(value))


def _ipl_rows():
    random.seed(SIMULATED_SEED)
    np.random.seed(SIMULATED_SEED)
    strength = IPL_STRENGTH
    rows = []
    for _ in range(800):
        t1, t2 = random.sample(IPL_TEAMS, 2)
        venue = random.choice(IPL_VENUES)
        toss_winner = t1 if random.random() < 0.5 else t2
        toss_decision = "field" if random.random() < 0.6 else "bat"
        p_t1 = 0.5
        if IPL_HOME_VENUES.get(t1) == venue:
            p_t1 += 0.12
        if IPL_HOME_VENUES.get(t2) == venue:
            p_t1 -= 0.12
        p_t1 += (strength[t1] - strength[t2]) * 0.25
        if toss_winner == t1 and toss_decision == "field":
            p_t1 += 0.05
        elif toss_winner == t2 and toss_decision == "field":
            p_t1 -= 0.05
        p_t1 = max(0.1, min(0.9, p_t1))
        winner = t1 if random.random() < p_t1 else t2
        base_runs = 160
        if venue in ("M Chinnaswamy Stadium", "Wankhede Stadium"):
            base_runs = 180
        elif venue == "MA Chidambaram Stadium (Chepauk)":
            base_runs = 150
        t1_runs = int(np.random.normal(base_runs + (strength[t1] - 1) * 20, 20))
        t2_runs = int(np.random.normal(base_runs + (strength[t2] - 1) * 20, 20))
        if winner == t1 and t1_runs <= t2_runs:
            t1_runs = t2_runs + random.randint(1, 10)
        elif winner == t2 and t2_runs <= t1_runs:
            t2_runs = t1_runs + random.randint(1, 10)
        rows.append([t1, t2, toss_winner, toss_decision, venue, winner,
                     _fmt(max(80, t1_runs)), _fmt(max(80, t2_runs))])
    return rows


def _football_rows():
    random.seed(SIMULATED_SEED)
    np.random.seed(SIMULATED_SEED)
    strength = FOOTBALL_STRENGTH
    rows = []
    for _ in range(800):
        ht, at = random.sample(FOOTBALL_TEAMS, 2)
        st_diff = strength[ht] - strength[at]
        avg_possession = 50 + (st_diff * 15)
        possession = int(np.random.normal(avg_possession, 5))
        possession = max(20, min(80, possession))
        ht_shots = int(np.random.poisson(4 + (strength[ht] * 1.5) + (possession - 50) * 0.1))
        at_shots = int(np.random.poisson(4 + (strength[at] * 1.5) - (possession - 50) * 0.1))
        ht_shots = max(0, ht_shots)
        at_shots = max(0, at_shots)
        ht_goals = int(np.random.poisson(ht_shots * 0.22 + 0.3))
        at_goals = int(np.random.poisson(at_shots * 0.18 + 0.1))
        if ht_goals > at_goals:
            winner = "Home"
        elif at_goals > ht_goals:
            winner = "Away"
        else:
            winner = "Draw"
        rows.append([ht, at, _fmt(possession), _fmt(ht_shots), _fmt(ht_goals), _fmt(at_goals), winner])
    return rows


def _nba_rows():
    random.seed(SIMULATED_SEED)
    np.random.seed(SIMULATED_SEED)
    strength = NBA_STRENGTH
    rows = []
    for _ in range(800):
        ht, at = random.sample(NBA_TEAMS, 2)
        ht_rebounds = int(np.random.normal(44 + (strength[ht] - 1.0) * 5, 4))
        ht_assists = int(np.random.normal(25 + (strength[ht] - 1.0) * 6, 3))
        ht_pct = round(float(np.random.normal(46.5 + (strength[ht] - 1.0) * 8, 2.5)), 1)
        ht_score = int(np.random.normal(108 + (ht_pct - 46.5) * 2.5 + (strength[ht] - 1.0) * 10, 8))
        at_score = int(np.random.normal(105 + (strength[at] - 1.0) * 10, 8))
        if ht_score == at_score:
            if random.random() < 0.55:
                ht_score += random.choice([2, 3, 5, 7])
            else:
                at_score += random.choice([2, 3, 5, 7])
        winner = "Home" if ht_score > at_score else "Away"
        rows.append([
            ht, at, _fmt(max(20, ht_rebounds)), _fmt(max(10, ht_assists)),
            _fmt(max(30.0, min(70.0, ht_pct))), _fmt(ht_score), _fmt(at_score), winner,
        ])
    return rows


_GENERATORS = {"ipl": _ipl_rows, "football": _football_rows, "nba": _nba_rows}


def simulated_csv(sport_key):
    """The bundled simulated file for a sport, as bytes with LF line endings."""
    lines = [",".join(SIMULATED_HEADERS[sport_key])]
    lines.extend(",".join(row) for row in _GENERATORS[sport_key]())
    return ("\n".join(lines) + "\n").encode("utf-8")


# ---------------------------------------------------------------- strict CSV parsing

_INT_RE = re.compile(r"[0-9]{1,6}")
_FLOAT_RE = re.compile(r"[0-9]{1,3}(?:\.[0-9]{1,3})?")
_SCORE_RE = re.compile(r"[0-9]{1,4}")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_NAME_LIMIT = 80
_VENUE_LIMIT = 100


@dataclass(frozen=True)
class MatchRow:
    team_a: str
    team_b: str
    played_on: object
    features: dict
    score_a: int
    score_b: int
    outcome: str


@dataclass(frozen=True)
class ParsedFile:
    sport: str
    sha256: str
    rows: tuple
    has_dates: bool


def _fail(line, text):
    raise ValidationError(f"line {line}: {text}")


def _name(value, column, line):
    text = value.strip()
    if not text:
        _fail(line, f"{column} is empty")
    limit = _VENUE_LIMIT if column == "venue" else _NAME_LIMIT
    if len(text) > limit:
        _fail(line, f"{column} is longer than {limit} characters")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        _fail(line, f"{column} contains a control character")
    if text[0] in "=+-@":
        _fail(line, f"{column} starts with a character that spreadsheets read as a formula")
    return text


def _int(value, column, line, limit):
    text = value.strip()
    if not _INT_RE.fullmatch(text):
        _fail(line, f"{column} must be a whole number")
    number = int(text)
    if number > limit:
        _fail(line, f"{column} is above {limit}")
    return number


def _score(value, column, line, limit):
    text = value.strip()
    if not _SCORE_RE.fullmatch(text):
        _fail(line, f"{column} must be a whole number")
    number = int(text)
    if number > limit:
        _fail(line, f"{column} is above {limit}")
    return number


def _check_header(sport, header):
    if any(not cell for cell in header):
        raise ValidationError("the header has an empty column name")
    seen = set()
    for cell in header:
        if cell in seen:
            raise ValidationError(f"the header repeats the column {cell!r}")
        seen.add(cell)
    required = set(sport.csv_columns)
    allowed = required | {"played_on"}
    unknown = sorted(seen - allowed)
    if unknown:
        raise ValidationError(f"unexpected column {unknown[0]!r}")
    missing = sorted(required - seen)
    if missing:
        raise ValidationError(f"missing column {missing[0]!r}")


def _row(sport, cells, has_dates, line):
    get = dict(zip(cells[0], cells[1]))
    team_a = _name(get[sport.csv_team_a], sport.csv_team_a, line)
    team_b = _name(get[sport.csv_team_b], sport.csv_team_b, line)
    if team_a == team_b:
        _fail(line, "the two teams are the same")
    features = {}
    for name in sport.categorical:
        if name == "toss_decision":
            value = get[name].strip()
            if value not in ("bat", "field"):
                _fail(line, "toss_decision must be bat or field")
            features[name] = value
        elif name == "toss_winner":
            features[name] = _name(get[name], name, line)
            if features[name] not in (team_a, team_b):
                _fail(line, "toss_winner must be one of the two teams")
        else:
            features[name] = _name(get[name], name, line)
    for field in sport.numeric:
        if field.integer:
            features[field.name] = _int(get[field.name], field.name, line, int(field.maximum))
        else:
            text = get[field.name].strip()
            if not _FLOAT_RE.fullmatch(text):
                _fail(line, f"{field.name} must be a number with up to three decimals")
            value = float(text)
            if value > field.maximum:
                _fail(line, f"{field.name} is above {field.maximum:g}")
            features[field.name] = value
        if features[field.name] < field.minimum:
            _fail(line, f"{field.name} is below {field.minimum:g}")
    score_a = _score(get[sport.csv_score_a], sport.csv_score_a, line, sport.score_max)
    score_b = _score(get[sport.csv_score_b], sport.csv_score_b, line, sport.score_max)
    raw_winner = get[sport.csv_winner].strip()
    if sport.winner_map is None:
        if raw_winner == team_a:
            outcome = OUTCOME_A
        elif raw_winner == team_b:
            outcome = OUTCOME_B
        else:
            _fail(line, "winner must be one of the two teams")
    else:
        if raw_winner not in sport.winner_map:
            _fail(line, f"winner must be one of {', '.join(sport.winner_map)}")
        outcome = sport.winner_map[raw_winner]
    if outcome == OUTCOME_A and not score_a > score_b:
        _fail(line, "winner does not match the scores")
    if outcome == OUTCOME_B and not score_b > score_a:
        _fail(line, "winner does not match the scores")
    if outcome == OUTCOME_DRAW and score_a != score_b:
        _fail(line, "winner does not match the scores")
    played_on = None
    if has_dates:
        text = get["played_on"].strip()
        if not _DATE_RE.fullmatch(text):
            _fail(line, "played_on must be a date in YYYY-MM-DD form")
        try:
            date.fromisoformat(text)
        except ValueError:
            _fail(line, "played_on is not a real date")
        played_on = text
    return MatchRow(team_a, team_b, played_on, features, score_a, score_b, outcome)


def parse_csv(sport_key, raw, *, max_bytes, max_rows):
    """Validate a whole file. Nothing is stored here; any problem rejects the file."""
    sport = SPORTS[sport_key]
    if len(raw) > max_bytes:
        raise ValidationError("The file is larger than the 20 MB limit.")
    sha = sha256_hex(raw)
    body = raw[len(BOM):] if raw.startswith(BOM) else raw
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        line = body[: exc.start].count(b"\n") + 1
        raise ValidationError(f"The file is not UTF-8 text (line {line}).") from None
    reader = csv.reader(io.StringIO(text, newline=""))
    header = None
    has_dates = False
    rows = []
    try:
        for record in reader:
            line = reader.line_num
            if header is None:
                if not record or all(not cell.strip() for cell in record):
                    continue
                header = [cell.strip() for cell in record]
                _check_header(sport, header)
                has_dates = "played_on" in header
                continue
            if not record or (len(record) == 1 and not record[0].strip()):
                continue
            if len(record) != len(header):
                _fail(line, f"has {len(record)} fields, the header has {len(header)}")
            if len(rows) >= max_rows:
                raise ValidationError(f"The file has more than {max_rows} matches.")
            rows.append(_row(sport, (header, record), has_dates, line))
    except csv.Error:
        raise ValidationError(f"line {reader.line_num}: the CSV is malformed.") from None
    if header is None:
        raise ValidationError("The file is empty.")
    if len(rows) < MIN_MATCHES:
        raise ValidationError(f"The file needs at least {MIN_MATCHES} matches; it has {len(rows)}.")
    return ParsedFile(sport_key, sha, tuple(rows), has_dates)


def store_import(conn, parsed, source):
    """Insert the import and every match in one transaction. Returns the import id."""
    now = utc_now()
    with write_txn(conn):
        duplicate = conn.execute(
            "SELECT id FROM imports WHERE sport = ? AND source = ? AND file_sha256 = ?",
            (parsed.sport, source, parsed.sha256),
        ).fetchone()
        if duplicate is not None:
            raise ConflictError("This file has already been imported for this sport.")
        cursor = conn.execute(
            "INSERT INTO imports (sport, source, file_sha256, row_count, created_at) VALUES (?, ?, ?, ?, ?)",
            (parsed.sport, source, parsed.sha256, len(parsed.rows), now),
        )
        import_id = cursor.lastrowid
        conn.executemany(
            "INSERT INTO matches (import_id, sport, source, played_on, team_a, team_b, features,"
            " score_a, score_b, outcome) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    import_id, parsed.sport, source, row.played_on, row.team_a, row.team_b,
                    canonical_json(row.features), row.score_a, row.score_b, row.outcome,
                )
                for row in parsed.rows
            ],
        )
        faults.hit("import.before_commit")
    faults.hit("import.after_commit")
    return import_id
