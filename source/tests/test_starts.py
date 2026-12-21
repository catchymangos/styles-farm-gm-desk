"""Week view: start chances, slot picks and skater slots."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
import starts  # noqa: E402

RATES = {(s, last, b): {"rested": 0.6, "first": 0.6, "second": 0.05 if last else 0.85}[s]
         for s in ("rested", "first", "second") for last in (True, False) for b in range(4)}


def g(name, team, p, value, season):
    return dict(name=name, team=team, p=p, value=value, season=season)


def used(goalies):
    starts.pick_slots(goalies)
    return {x["name"] for x in goalies if x["use"]}


def test_back_to_back_splits_and_named_starter_carries_forward():
    assert starts.chain(0.8, 1.0, ["first", "second"], [1.0, None], RATES) == [1.0, pytest.approx(0.05)]
    assert starts.chain(0.8, 1.0, ["first", "second"], [0.0, None], RATES) == [0.0, pytest.approx(0.85)]


def test_spot():
    assert starts.spot(1, 3) == "second"
    assert starts.spot(2, 1) == "first"
    assert starts.spot(None, None) == "rested"


def test_near_tie_goes_to_better_season_and_non_starters_stay_out():
    assert used([g("A", "MIN", 0.6, 2.0, 2.7), g("B", "MIN", 0.4, 2.7, 0.9), g("C", "FLA", 0.6, 1.8, 2.9)]) == {"A", "C"}
    assert used([g("A", "MIN", 1.0, 2.0, 2.7), g("B", "MIN", 0.0, 2.2, 0.9)]) == {"A"}


def test_teammates_share_one_net():
    pair = [g("A", "MIN", 0.7, 2, 2), g("B", "MIN", 0.5, 2, 2)]
    starts.share_net(pair)
    assert sum(x["p"] for x in pair) == pytest.approx(1)


def test_start_rates_learn_that_back_to_backs_split():
    days = [d for w in range(30) for d in (w * 7, w * 7 + 1, w * 7 + 4)]
    df = pd.DataFrame(dict(season=1, team="MIN", playerId=[1, 2, 1] * 30,
                           date=[str((pd.Timestamp("2026-01-01") + pd.Timedelta(days=d)).date()) for d in days]))
    r = starts.start_rates(df)
    assert all(r["second", True, b] < 0.5 for b in (1, 2))


def test_skater_overflow_uses_utility_then_sits():
    sk = [dict(name=f"F{i}", team="X", kind="F", model=True, rate=3 - i / 10) for i in range(11)]
    d = starts.skater_day(sk, {"X"})
    assert (len(d["F"]), d["UTIL"], d["sits"]) == (9, ["F9"], ["F10"])
