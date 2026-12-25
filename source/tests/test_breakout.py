"""Breakout watch (fmodel/breakout.py)."""
import pandas as pd
import pytest

from fmodel import breakout
from tests.synth import make


@pytest.fixture(scope="module")
def season():
    sk = make(seasons=(20252026,), games=40)[0]
    use = sk[["playerId", "gameId"]].assign(pp_sec=60.0, missed=1.0)
    return sk, use


def table(sk, rate=1.5):
    return pd.DataFrame(dict(playerId=sk["playerId"].unique(), kind="F", proj_fpg=rate, dressed_last=True))


def test_changes_ignore_games_on_or_after_the_date(season):
    sk, use = season
    cut = sk["date"].sort_values().iloc[len(sk) // 2]
    late = sk.copy()
    late.loc[late["date"] >= cut, ["fpts", "toi", "shots"]] *= 5
    a, b = (breakout.changes(breakout.add_usage(d, use), cut) for d in (sk, late))
    pd.testing.assert_frame_equal(a, b)


def test_more_ice_time_is_named_and_raises_the_chance(season):
    sk, use = season
    end, pid = sk["date"].max() + pd.Timedelta(days=1), sk["playerId"].iloc[0]
    more = sk.copy()
    last5 = more[more["playerId"] == pid].sort_values("date").index[-5:]
    more.loc[last5, "toi"] += 300
    base, up = (breakout.watch(table(sk), end, d, use).loc[pid] for d in (sk, more))
    assert up["chance"] > base["chance"]
    assert up["trend"] == "rising" and any("ice time" in w for w in up["why"])


def test_hot_streak_alone_is_called_a_streak():
    r = dict(season=1.5, rate=1.5, now_fpts=2.6, was_min=17, now_min=17, was_ppshare=.4, now_ppshare=.4, was_att=3, now_att=3)
    trend, why = breakout.reasons(r)
    assert trend == "streak" and "no bigger role" in why[0]


def test_missing_power_play_minutes_raise(season):
    sk, use = season
    with pytest.raises(ValueError):
        breakout.add_usage(sk, use.iloc[: len(use) // 2])


def test_view_matches_on_nhl_id(season):
    sk, use = season
    w = breakout.watch(table(sk, 3.0), sk["date"].max() + pd.Timedelta(days=1), sk, use)
    a, b = w.index[0], w.index[1]
    v = breakout.view(w, [dict(pid=int(a), name="Mine")], [dict(pid=int(b), name="Free"), dict(name="No model row")])
    assert {p["name"] for p in v["free"]} <= {"Free"} and {p["name"] for p in v["mine"]} <= {"Mine"}
