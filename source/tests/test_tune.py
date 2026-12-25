from fmodel import tune
from tests.synth import make


def test_backtest_report_end_to_end(monkeypatch, tmp_path):
    seasons = (20212022, 20222023, 20232024, 20242025, 20252026, 20262027)
    sk, gk, tm, P, G = make(seasons=seasons, games=24, n_per_team=8)
    monkeypatch.setattr(tune, "load_seasons", lambda s: {"skaters": sk, "goalies": gk, "teams": tm})
    out = tmp_path / "backtest.md"
    tune.run_backtest_report(out, quick=True)
    txt = out.read_text()
    assert "Skaters, 2025-26" in txt and "Goalies per start, 2026-27" in txt
    assert (tmp_path / "tuned_params.json").exists()
