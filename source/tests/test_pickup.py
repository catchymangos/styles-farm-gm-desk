"""Learned pts/gm and games-played forecast (fmodel/pickup.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fmodel import cli, pickup
from fmodel.model import Params, project_skaters
from fmodel.picktest import pair_scores
from tests.synth import make

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
from adddrop import _dress_chance  # noqa: E402


@pytest.fixture(scope="module")
def sk():
    return make(seasons=(20242025, 20252026), games=40)[0]


def test_features_ignore_later_games(sk):
    now = sk[sk["season"] == 20252026]
    cut = now["date"].sort_values().iloc[len(now) // 2]
    a = pickup.features(sk, cut, Params())
    changed = sk.copy()
    changed.loc[changed["date"] >= cut, ["fpts", "goals", "shots", "toi"]] *= 10
    pd.testing.assert_frame_equal(a, pickup.features(changed, cut, Params()))


def test_missed_games_lower_the_forecast(sk):
    now = sk[sk["season"] == 20252026]
    end = now["date"].max() + pd.Timedelta(days=1)
    pid = now["playerId"].iloc[0]
    team = now.loc[now["playerId"] == pid, "team"].iloc[-1]
    last5 = now[now["team"] == team].drop_duplicates("gameId").sort_values("date")["gameId"].tail(5)
    hurt = sk[~((sk["playerId"] == pid) & sk["gameId"].isin(last5))]
    c = pickup.load_coefs()
    fa, fb = pickup.features(sk, end, Params()).loc[[pid]], pickup.features(hurt, end, Params()).loc[[pid]]
    assert fa["missed"].iloc[0] == 0 and fb["missed"].iloc[0] == 5
    a, b = pickup.predict(fa, c).iloc[0], pickup.predict(fb, c).iloc[0]
    assert b["avail_week"] < a["avail_week"] - 0.3 and b["avail_ros"] < a["avail_ros"]
    assert 0 <= b["avail_week"] <= 1 and np.isfinite(b["rate"])


def test_cli_falls_back_without_weights(sk, monkeypatch, tmp_path):
    monkeypatch.setattr(pickup, "PARAMS_FILE", tmp_path / "none.json")
    end = sk["date"].max() + pd.Timedelta(days=1)
    ps = project_skaters(sk, end)
    out = cli._pickup(ps, sk, end, Params())
    assert (out["proj_fpg"] == ps["proj_fpg"]).all() and (out["avail_ros"] == ps["avail"]).all()


def test_dress_chance_by_day():
    days = pd.date_range("2026-12-22", periods=10)
    r = dict(avail=0.5, avail_week=0.97, avail_ros=0.88, dressed_last=True)
    v = _dress_chance(r, days, False)
    assert v[6] == 0.97 and v[7] == 0.88
    assert _dress_chance(dict(r, dressed_last=False), days, False) == 0.9
    assert _dress_chance(r, days, True) == 0.9


def test_pair_scores_counts_and_ties():
    d = pd.DataFrame({"season": 1, "week": 1, "grp": "F", "playerId": [1, 2, 3], "y": [3.0, 2.0, 1.0],
                      "good": [3, 2, 1], "bad": [1, 2, 3], "flat": [1, 1, 1]})
    r = pair_scores(d, ["good", "bad", "flat"], "y", "bad", boots=20)
    assert list(r["picks right %"]) == [100, 0, 50]
