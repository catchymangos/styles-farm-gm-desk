"""League settings and model constants. Edit here if the league changes."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"

# ESPN "Styles Farm" scoring (confirmed from league settings 2026-11-13)
SKATER_WEIGHTS = {
    "goals": 2.0,
    "assists": 1.0,
    "ppPoints": 0.5,
    "shPoints": 0.5,
    "shots": 0.1,
    "hits": 0.1,
    "blockedShots": 0.5,
}
GOALIE_WEIGHTS = {
    "wins": 4.0,
    "goalsAgainst": -2.0,
    "saves": 0.2,
    "shutouts": 3.0,
    "otLosses": 1.0,
}

LINEUP = {"F": 9, "D": 5, "UTIL": 1, "G": 2, "BENCH": 5, "IR": 1}
ACQUISITIONS_PER_WEEK = 7

CURRENT_SEASON = 20262027
REGULAR_SEASON = 2


def season_label(season_id: int) -> str:
    s = str(season_id)
    return f"{s[:4]}-{s[6:]}"


def prev_season(season_id: int, n: int = 1) -> int:
    start = season_id // 10000 - n
    return start * 10000 + start + 1
