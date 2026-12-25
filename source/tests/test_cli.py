"""Smoke test of the CLI on simulated data (network calls are stubbed)."""
import pandas as pd
import pytest

from fmodel import cli
from tests.synth import make


@pytest.fixture
def stub(monkeypatch, tmp_path):
    sk, gk, tm, P, G = make(seasons=(20252026, 20262027), games=40)
    monkeypatch.setattr(cli, "load_seasons", lambda seasons, refresh_current=False: {"skaters": sk, "goalies": gk, "teams": tm})
    # future schedule: every team plays every other day for the rest of the season
    days = pd.date_range("2026-11-01", "2027-04-15", freq="2D")
    rows = [{"team": t, "gameId": i * 100 + j, "date": d, "opp": "XXX", "home": True}
            for i, d in enumerate(days) for j, t in enumerate(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"])]
    monkeypatch.setattr(cli, "team_schedule", lambda teams, season: pd.DataFrame(rows))
    roster = tmp_path / "roster.toml"
    roster.write_text('F = ["Player 1000", "Player 1001"]\nD = ["Player 1010"]\nG = ["Goalie 0"]\nBENCH = ["Nobody"]\nTAKEN = []\n')
    return roster


def test_roster_players_compare_trade(stub, capsys):
    d = "2026-11-25"
    cli.main(["roster", "--date", d, "--roster", str(stub)])
    out = capsys.readouterr().out
    assert "Player 1000" in out and "Goalie 0" in out and "No data found for:** Nobody" in out
    cli.main(["players", "--date", d, "--roster", str(stub), "--pos", "D", "--top", "5"])
    out = capsys.readouterr().out
    assert "| Player 1010 |" not in out and out.count("\n| Player 1") == 5, out
    cli.main(["compare", "--date", d, "Player 1000", "Player 1050"])
    assert "Player 1050" in capsys.readouterr().out
    cli.main(["trade", "--date", d, "--give", "Player 1000", "--get", "Player 1050,Player 1051"])
    assert "Rest of season" in capsys.readouterr().out
