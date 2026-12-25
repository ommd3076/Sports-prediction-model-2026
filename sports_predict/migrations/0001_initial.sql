-- Initial schema. Every table is STRICT and every rule the code relies on is also a CHECK.

CREATE TABLE imports (
    id INTEGER PRIMARY KEY,
    sport TEXT NOT NULL CHECK (sport IN ('ipl', 'football', 'nba')),
    source TEXT NOT NULL CHECK (source IN ('simulated', 'imported')),
    file_sha256 TEXT NOT NULL CHECK (length(file_sha256) = 64 AND file_sha256 NOT GLOB '*[^0-9a-f]*'),
    row_count INTEGER NOT NULL CHECK (row_count BETWEEN 1 AND 200000),
    created_at TEXT NOT NULL,
    UNIQUE (sport, source, file_sha256)
) STRICT;

CREATE TABLE matches (
    id INTEGER PRIMARY KEY,
    import_id INTEGER NOT NULL REFERENCES imports (id),
    sport TEXT NOT NULL CHECK (sport IN ('ipl', 'football', 'nba')),
    source TEXT NOT NULL CHECK (source IN ('simulated', 'imported')),
    played_on TEXT CHECK (
        played_on IS NULL OR (length(played_on) = 10 AND played_on GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]')
    ),
    team_a TEXT NOT NULL CHECK (length(team_a) BETWEEN 1 AND 80),
    team_b TEXT NOT NULL CHECK (length(team_b) BETWEEN 1 AND 80 AND team_b <> team_a),
    features TEXT NOT NULL CHECK (json_valid(features) AND json_type(features) = 'object'),
    score_a INTEGER NOT NULL CHECK (score_a BETWEEN 0 AND 400),
    score_b INTEGER NOT NULL CHECK (score_b BETWEEN 0 AND 400),
    outcome TEXT NOT NULL CHECK (outcome IN ('A', 'B', 'Draw')),
    CHECK (
        (outcome = 'A' AND score_a > score_b)
        OR (outcome = 'B' AND score_b > score_a)
        OR (outcome = 'Draw' AND score_a = score_b AND sport = 'football')
    )
) STRICT;

CREATE INDEX matches_by_sport_source ON matches (sport, source, id);
CREATE INDEX matches_by_pair ON matches (sport, source, team_a, team_b);

CREATE TABLE model_versions (
    id INTEGER PRIMARY KEY,
    sport TEXT NOT NULL CHECK (sport IN ('ipl', 'football', 'nba')),
    source TEXT NOT NULL CHECK (source IN ('simulated', 'imported')),
    version INTEGER NOT NULL CHECK (version >= 1),
    algorithm TEXT NOT NULL CHECK (algorithm IN ('logistic_regression', 'random_forest')),
    artefact_name TEXT NOT NULL CHECK (
        length(artefact_name) BETWEEN 1 AND 120 AND artefact_name NOT GLOB '*[^a-z0-9.-]*'
    ),
    artefact_sha256 TEXT NOT NULL CHECK (length(artefact_sha256) = 64 AND artefact_sha256 NOT GLOB '*[^0-9a-f]*'),
    artefact_size INTEGER NOT NULL CHECK (artefact_size > 0),
    seed INTEGER NOT NULL,
    sklearn_version TEXT NOT NULL,
    python_version TEXT NOT NULL,
    numpy_version TEXT NOT NULL,
    feature_schema_hash TEXT NOT NULL CHECK (length(feature_schema_hash) = 64),
    split TEXT NOT NULL CHECK (split IN ('by date', 'random, stratified')),
    trained_rows INTEGER NOT NULL CHECK (trained_rows >= 1),
    test_rows INTEGER NOT NULL CHECK (test_rows >= 1),
    data_hash TEXT NOT NULL CHECK (length(data_hash) = 64),
    catalog TEXT NOT NULL CHECK (json_valid(catalog) AND json_type(catalog) = 'object'),
    metrics TEXT NOT NULL CHECK (json_valid(metrics) AND json_type(metrics) = 'object'),
    created_at TEXT NOT NULL,
    UNIQUE (sport, source, version)
) STRICT;

CREATE TABLE active_models (
    sport TEXT PRIMARY KEY CHECK (sport IN ('ipl', 'football', 'nba')),
    model_version_id INTEGER NOT NULL REFERENCES model_versions (id),
    activated_at TEXT NOT NULL
) STRICT;

CREATE TABLE predictions (
    id INTEGER PRIMARY KEY,
    sport TEXT NOT NULL CHECK (sport IN ('ipl', 'football', 'nba')),
    model_version_id INTEGER NOT NULL REFERENCES model_versions (id),
    input_json TEXT NOT NULL CHECK (json_valid(input_json)),
    result_json TEXT NOT NULL CHECK (json_valid(result_json)),
    idempotency_key TEXT UNIQUE CHECK (idempotency_key IS NULL OR length(idempotency_key) BETWEEN 1 AND 128),
    request_hash TEXT NOT NULL CHECK (length(request_hash) = 64),
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE outcomes (
    id INTEGER PRIMARY KEY,
    prediction_id INTEGER NOT NULL UNIQUE REFERENCES predictions (id),
    outcome TEXT NOT NULL CHECK (outcome IN ('A', 'B', 'Draw')),
    team1_score INTEGER NOT NULL CHECK (team1_score BETWEEN 0 AND 400),
    team2_score INTEGER NOT NULL CHECK (team2_score BETWEEN 0 AND 400),
    recorded_at TEXT NOT NULL,
    CHECK (
        (outcome = 'A' AND team1_score > team2_score)
        OR (outcome = 'B' AND team2_score > team1_score)
        OR (outcome = 'Draw' AND team1_score = team2_score)
    )
) STRICT;
