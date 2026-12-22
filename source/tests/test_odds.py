"""Betting odds in same-day goalie values."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
import lineup  # noqa: E402
import odds  # noqa: E402


def book(home, away, name="DraftKings"):
    return dict(provider=dict(name=name), homeTeamOdds=dict(moneyLine=home), awayTeamOdds=dict(moneyLine=away))


def test_margin_is_removed_and_live_or_one_sided_books_are_skipped():
    assert odds.home_chance([book(-110, -110)]) == pytest.approx(0.5)
    assert odds.home_chance([book(500, -900, "ESPN Bet - Live Odds"), book(None, 120), book(-200, 170)]) == pytest.approx(0.643, abs=0.001)
    assert odds.home_chance([]) is None


def test_favourite_moves_ahead_but_one_missing_game_leaves_every_goalie_on_the_model():
    rows = [("A", "MIN", 2.2, "model"), ("B", "FLA", 1.8, "model")]
    v = odds.goalie_values(rows, {"MIN": 0.40, "FLA": 0.62})
    assert v["B"] > v["A"] > 0
    assert odds.goalie_values(rows, {"MIN": 0.40}) == {}
    assert odds.goalie_values(rows[:1] + [("B", "FLA", 1.8, "season")], {"MIN": 0.40, "FLA": 0.62}) == {}


def goalies():
    return [dict(name=n, team=t, kind="G", plays=True, out=False, value=v, value_src="model", gstatus="Confirmed by ESPN")
            for n, t, v in (("A", "MIN", 2.2), ("B", "FLA", 1.8))]


def test_lineup_uses_odds_and_survives_a_failed_source(monkeypatch):
    monkeypatch.setattr(odds, "win_chances", lambda date, teams: {"MIN": 0.40, "FLA": 0.62})
    q, errors = goalies(), []
    assert lineup._add_odds(q, "2026-12-22", errors) and q[1]["value"] > q[0]["value"]
    assert q[1]["gstatus"] == "Confirmed by ESPN, team 62% to win by the odds"

    def down(date, teams):
        raise OSError("down")
    monkeypatch.setattr(odds, "win_chances", down)
    q = goalies()
    assert not lineup._add_odds(q, "2026-12-22", errors)
    assert [x["value"] for x in q] == [2.2, 1.8] and errors
