import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
from adddrop import blockers, lineup_points  # noqa: E402


def test_lineup_fills_slots_daily():
    # 11 F, 6 D, 3 G over 2 days; day 2 only half the forwards play
    V = np.vstack([np.full((11, 2), 2.0), np.full((6, 2), 1.0), np.full((3, 2), 3.0)])
    V[:6, 1] = 0.0
    kinds = np.array(["F"] * 11 + ["D"] * 6 + ["G"] * 3)
    day = lineup_points(V, kinds)
    assert day[0] == 9 * 2 + 5 * 1 + 2 + 2 * 3     # UTIL takes the 10th forward
    assert day[1] == 5 * 2 + 5 * 1 + 1 + 2 * 3     # only 5 F play, UTIL takes 6th D


def sk(name, ppg, gp, flag=""):
    return dict(name=name, kind="F", espn_ppg=ppg, espn_gp=gp, flag=flag)


def test_guards():
    assert blockers(sk("A", 2.0, 25), sk("D", 1.5, 25)) == []
    assert blockers(sk("A", 1.5, 25), sk("D", 2.5, 28))           # never drop a better real scorer
    assert blockers(sk("A", 2.5, 6), sk("D", 1.5, 25))            # add needs a sample
    assert blockers(sk("A", 1.9, 25), sk("D", 1.8, 25, "BUY-LOW: x"))  # don't sell low
