"""Opponent and home ice in goalie values."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
import lineup  # noqa: E402
import opponent  # noqa: E402

FORM = {"CHI": (2.2, 3.6), "COL": (3.8, 2.6)}


def test_form_counts_recent_games_more_and_pulls_short_records_to_the_league():
    old, new = [1] * 20, [5] * 20
    rows = [dict(date=f"2026-10-{i + 1:02d}", gameId=i, team="AAA", goalsFor=x, goalsAgainst=3) for i, x in enumerate(old + new) if i < 31]
    rows += [dict(date="2026-10-01", gameId=99, team="BBB", goalsFor=9, goalsAgainst=3)]
    f = opponent.form(pd.DataFrame(rows))
    league = pd.DataFrame(rows)["goalsFor"].mean()
    assert f["AAA"][0] > pd.DataFrame(rows[:31])["goalsFor"].mean()
    assert league < f["BBB"][0] < 5
    assert f["AAA"][1] == pytest.approx(3)


def test_easier_opponent_and_home_ice_raise_the_number_and_a_gap_leaves_the_model():
    a, b = ("A", "COL", False, 2.0, "model"), ("B", "CHI", True, 1.8, "model")
    v = opponent.goalie_values([a, b], FORM)
    assert v["B"] > v["A"] > 0
    assert opponent.adjusted(2.0, True, 3, 3) > opponent.adjusted(2.0, False, 3, 3)
    assert opponent.goalie_values([a, ("B", "XXX", True, 1.8, "model")], FORM) == {}
    assert opponent.goalie_values([a, ("B", "CHI", True, 1.8, "season")], FORM) == {}


def test_lineup_falls_back_to_the_opponent_and_survives_missing_tables(monkeypatch):
    def day():
        return [dict(name=n, kind="G", plays=True, out=False, opp=o, vs=vs, value=v, value_src="model")
                for n, o, vs, v in (("A", "COL", "@ COL", 2.0), ("B", "CHI", "vs CHI", 1.8))]
    monkeypatch.setattr(opponent, "load_form", lambda season: FORM)
    q = day()
    lineup._add_opponent(q, "2026-12-26", [])
    assert q[1]["value"] > q[0]["value"] and q[0]["value_src"] == "model + opponent"

    def gone(season):
        raise OSError("no tables")
    monkeypatch.setattr(opponent, "load_form", gone)
    q, errors = day(), []
    lineup._add_opponent(q, "2026-12-26", errors)
    assert [x["value"] for x in q] == [2.0, 1.8] and errors
