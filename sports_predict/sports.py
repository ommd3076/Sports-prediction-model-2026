"""Per-sport definitions: input fields, CSV layout, ranges, outcome classes and wording."""

from dataclasses import dataclass

OUTCOME_A = "A"
OUTCOME_B = "B"
OUTCOME_DRAW = "Draw"

IPL_TEAMS = (
    "Chennai Super Kings", "Mumbai Indians", "Royal Challengers Bangalore",
    "Kolkata Knight Riders", "Gujarat Titans", "Delhi Capitals",
    "Lucknow Super Giants", "Sunrisers Hyderabad", "Rajasthan Royals", "Punjab Kings",
)
IPL_VENUES = (
    "MA Chidambaram Stadium (Chepauk)", "Wankhede Stadium", "M Chinnaswamy Stadium",
    "Eden Gardens", "Ekana Cricket Stadium", "Arun Jaitley Stadium",
    "Rajiv Gandhi International Stadium", "Narendra Modi Stadium", "Sawai Mansingh Stadium",
)
FOOTBALL_TEAMS = (
    "Manchester United", "Manchester City", "Liverpool", "Chelsea",
    "Arsenal", "Tottenham Hotspur", "Real Madrid", "Barcelona",
)
NBA_TEAMS = (
    "Los Angeles Lakers", "Golden State Warriors", "Boston Celtics",
    "Brooklyn Nets", "Milwaukee Bucks", "Miami Heat", "Chicago Bulls",
    "Phoenix Suns",
)

IN_MATCH_TEXT = "A what-if estimate from in-match statistics, not a forecast."
AFTER_TOSS_TEXT = "A what-if estimate from the toss and the venue, not a forecast."


@dataclass(frozen=True)
class NumericField:
    name: str
    label: str
    minimum: float
    maximum: float
    step: float
    default: float
    integer: bool

    def as_dict(self):
        return {
            "name": self.name,
            "label": self.label,
            "min": self.minimum,
            "max": self.maximum,
            "step": self.step,
            "default": self.default,
            "integer": self.integer,
        }


@dataclass(frozen=True)
class Sport:
    key: str
    name: str
    input_team_a: str
    input_team_b: str
    csv_team_a: str
    csv_team_b: str
    categorical: tuple
    numeric: tuple
    csv_winner: str
    csv_score_a: str
    csv_score_b: str
    # None: the winner column holds a team name. Otherwise a map from CSV value to outcome.
    winner_map: object
    draw_allowed: bool
    score_max: int
    prediction_mode: str
    mode_text: str
    score_label: str
    score_unit: str

    @property
    def input_fields(self):
        return (self.input_team_a, self.input_team_b) + self.categorical + tuple(f.name for f in self.numeric)

    @property
    def csv_columns(self):
        return (
            (self.csv_team_a, self.csv_team_b)
            + self.categorical
            + tuple(f.name for f in self.numeric)
            + (self.csv_winner, self.csv_score_a, self.csv_score_b)
        )

    @property
    def model_columns(self):
        """Order of the feature matrix: two teams, categorical features, numeric features."""
        return ("team_a", "team_b") + self.categorical + tuple(f.name for f in self.numeric)

    @property
    def outcomes(self):
        return (OUTCOME_A, OUTCOME_B, OUTCOME_DRAW) if self.draw_allowed else (OUTCOME_A, OUTCOME_B)

    def numeric_field(self, name):
        for field in self.numeric:
            if field.name == name:
                return field
        raise KeyError(name)


SPORTS = {
    "ipl": Sport(
        key="ipl",
        name="IPL cricket",
        input_team_a="team1",
        input_team_b="team2",
        csv_team_a="team1",
        csv_team_b="team2",
        categorical=("toss_winner", "toss_decision", "venue"),
        numeric=(),
        csv_winner="winner",
        csv_score_a="team1_runs",
        csv_score_b="team2_runs",
        winner_map=None,
        draw_allowed=False,
        score_max=400,
        prediction_mode="after_toss",
        mode_text=AFTER_TOSS_TEXT,
        score_label="Expected runs",
        score_unit="runs",
    ),
    "football": Sport(
        key="football",
        name="Football",
        input_team_a="home_team",
        input_team_b="away_team",
        csv_team_a="home_team",
        csv_team_b="away_team",
        categorical=(),
        numeric=(
            NumericField("possession", "Possession (%)", 0, 100, 1, 50, True),
            NumericField("shots_on_target", "Shots on target", 0, 40, 1, 5, True),
        ),
        csv_winner="winner",
        csv_score_a="home_goals",
        csv_score_b="away_goals",
        winner_map={"Home": OUTCOME_A, "Away": OUTCOME_B, "Draw": OUTCOME_DRAW},
        draw_allowed=True,
        score_max=30,
        prediction_mode="in_match_what_if",
        mode_text=IN_MATCH_TEXT,
        score_label="Expected goals",
        score_unit="goals",
    ),
    "nba": Sport(
        key="nba",
        name="NBA basketball",
        input_team_a="home_team",
        input_team_b="away_team",
        csv_team_a="home_team",
        csv_team_b="away_team",
        categorical=(),
        numeric=(
            NumericField("rebounds", "Rebounds", 0, 100, 1, 44, True),
            NumericField("assists", "Assists", 0, 60, 1, 25, True),
            NumericField("shooting_percentage", "Shooting percentage (%)", 0, 100, 0.1, 46.0, False),
        ),
        csv_winner="winner",
        csv_score_a="home_score",
        csv_score_b="away_score",
        winner_map={"Home": OUTCOME_A, "Away": OUTCOME_B},
        draw_allowed=False,
        score_max=250,
        prediction_mode="in_match_what_if",
        mode_text=IN_MATCH_TEXT,
        score_label="Expected points",
        score_unit="points",
    ),
}

SPORT_ORDER = ("ipl", "football", "nba")
SOURCES = ("simulated", "imported")
DATASET_FILES = {
    "ipl": "ipl_matches.csv",
    "football": "football_matches.csv",
    "nba": "nba_matches.csv",
}
