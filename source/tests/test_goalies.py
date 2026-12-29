"""Learned goalie start share (fmodel/goalies.py) and how the lineup simulation uses it."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fmodel import cli, goalies
from fmodel.model import Params, project_goalies
from tests.synth import make

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
from adddrop import goalie_points_confirmed, start_chance, value_matrix  # noqa: E402


@pytest.fixture(scope="module")
def tables():
    return make(seasons=(20242025, 20252026), games=40)[1:3]


def test_features_ignore_later_games(tables):
    gk, tm = tables
    now = gk[gk["season"] == 20252026]
    cut = now["date"].sort_values().iloc[len(now) // 2]
    a = goalies.features(gk, tm, cut, Params())
    g2, t2 = gk.copy(), tm.copy()
    g2.loc[g2["date"] >= cut, ["fpts", "saves", "gamesStarted"]] *= 5
    t2.loc[t2["date"] >= cut, ["shotsAgainst", "goalsFor"]] *= 5
    pd.testing.assert_frame_equal(a, goalies.features(g2, t2, cut, Params()))


def test_one_net_per_team(tables):
    gk, tm = tables
    end = gk["date"].max() + pd.Timedelta(days=1)
    f = goalies.features(gk, tm, end, Params())
    p = goalies.predict(f, goalies.load_coefs())
    assert p.notna().all().all() and (p[["share_week", "share_ros"]] > 0).all().all()
    assert (p.groupby(f["team"])[["share_week", "share_ros"]].sum() <= 1 + 1e-9).all().all()


def test_cli_falls_back_without_weights(tables, monkeypatch, tmp_path):
    gk, tm = tables
    monkeypatch.setattr(goalies, "PARAMS_FILE", tmp_path / "none.json")
    end = gk["date"].max() + pd.Timedelta(days=1)
    pg = project_goalies(gk, tm, end)
    out = cli._goalie_shares(pg, gk, tm, end, Params())
    assert (out["share_ros"] == pg["start_share"]).all() and (out["share_week"] == pg["start_share"]).all()


def test_start_chance_by_day_reaches_the_lineup():
    days = pd.date_range("2026-12-22", periods=10)
    r = dict(name="A", kind="G", model=True, model_team="AAA", start_share=0.2, share_week=0.4, share_ros=0.6, rate=3.0 * 0.6)
    c = start_chance(r, days)
    assert c[6] == 0.4 and c[7] == 0.6
    assert (start_chance(dict(start_share=0.2), days) == 0.2).all()
    V = value_matrix([r], pd.DataFrame(dict(team="AAA", date=days)), days, 0)
    assert np.allclose(V[0], 3.0 * c)                                       # pts/start itself does not change
    assert np.allclose(goalie_points_confirmed(V, c[None], ["AAA"]), V[0])
    assert np.allclose(goalie_points_confirmed(V[:, 7:], np.array([0.6]), ["AAA"]), V[0, 7:])
