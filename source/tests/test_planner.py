"""Add planner, paper team and daily snapshot."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))
import planner  # noqa: E402
import shadow  # noqa: E402
import snapshot  # noqa: E402


def sk(name, ppg=1.5, rate=1.5, kind="F", gp=30, **k):
    return dict(name=name, kind=kind, espn_ppg=ppg, espn_gp=gp, rate=rate, avail_ros=.9, model=True, state="free_agent", **k)


def net(name, value, share=.5, gp=20, ppg=1.5, **k):
    return dict(name=name, kind="G", espn_ppg=ppg, espn_gp=gp, proj_fp_start=value, start_share=share, model=True, state="free_agent", **k)


def go(mine, fa, V=None, starts=(), used=0, **k):
    """Everyone plays daily unless V says otherwise; `starts`: goalies named for today, the rest have no game."""
    rows = mine + fa
    val = np.array([[r["proj_fp_start"] if r["kind"] == "G" else r["rate"]] * 5 for r in rows], float)
    ch = np.array([[float(r["kind"] != "G" or r["name"] in starts)] + [float(r["kind"] != "G")] * 4 for r in rows])
    for n, x in (V or {}).items():
        val[[r["name"] for r in rows].index(n)] = x
    return planner.plan(rows, val, ch, list(range(len(mine))), list(range(len(mine), len(rows))), used, 100, **k)


STARS = [sk(f"Star {i}", 2.5, 2.0) for i in range(8)]
WEAK = sk("Weak", 1.4, 1.4)


def pairs(p):
    return [(m["add"], m["drop"]) for m in p["moves"]]


def test_fills_an_empty_skater_slot_with_the_best_free_agent():
    assert pairs(go(STARS + [WEAK], [sk("Good", 1.8, 1.8), sk("Fair", 1.5, 1.5)], {"Weak": 0}))[0] == ("Good", "Weak")


def test_never_drops_a_skater_who_scores_more_than_the_add():
    for better in (sk("Weak", 1.9, 1.4), sk("Weak", 1.4, 1.9)):
        assert "Weak" not in [d for _, d in pairs(go(STARS + [better], [sk("Add", 1.8, 1.8)], {"Weak": 0}))]


def test_goalie_add_replaces_only_a_goalie_and_only_if_named_to_start():
    nets = [net(n, 2.0, s) for n, s in (("A", .7), ("B", .6), ("C", .4), ("D", .1))]
    got = go(STARS + nets, [net("Hot", 3.0)], starts={"Hot", "A"})
    assert pairs(got) == [("Hot", "D")] and got["moves"][0]["kind"] == "G"
    assert pairs(go(STARS + nets, [net("Hot", 3.0)], starts={"A"})) == []


def test_skaters_and_goalies_share_the_weekly_adds():
    nets = [net("C", 2.0, .4), net("D", 2.0, .1)]
    fa = [sk("Good", 1.8, 1.8), net("Hot", 3.0), net("Warm", 2.9)]
    args = STARS + [WEAK] + nets, fa, {"Weak": 0}, {"Hot", "Warm"}
    assert len(pairs(go(*args))) == planner.MAX_MOVES
    assert len(pairs(go(*args, used=6))) == 1 and pairs(go(*args, used=7)) == []
    assert len(pairs(go(*args, moves_today=2))) == 1


def test_unknown_adds_used_means_no_moves():
    got = go(STARS + [WEAK], [sk("Good", 1.8, 1.8)], {"Weak": 0}, used=None)
    assert got["moves"] == [] and "log is missing" in got["why"]


def test_skips_waivers_and_small_samples():
    fa = [sk("Waiver", 2, 2) | {"state": "waivers"}, sk("Rookie", 2, 2, gp=4), net("New", 5.0, gp=2)]
    assert pairs(go(STARS + [WEAK, net("D", 1.0, .1)], fa, {"Weak": 0}, {"New"})) == []


def test_two_slots_take_the_two_best_starters():
    v, p = np.array([[3.0], [2.0], [1.0]]), np.array([[1.0], [1.0], [1.0]])
    assert planner.slot_points(v, p)[0] == pytest.approx(5.0)
    assert planner.slot_points(v, np.array([[.5], [1.0], [1.0]]))[0] == pytest.approx(.5 * 5 + .5 * 3)


def test_adds_used_counts_this_matchup_only(tmp_path):
    f = tmp_path / "t.json"
    row = lambda ts, team="Styles Farm": dict(ts=ts, team=team, add=["A"], drop=["B"])
    f.write_text(json.dumps(dict(rows=[row("2026-12-22T17:06:06+00:00"), row("2026-12-21T04:30:00+00:00"),  # Sunday 11:30 PM Toronto
                                       row("2026-12-21T05:30:00+00:00"), row("2026-12-22T17:00:00+00:00", "Other")])))
    assert planner.adds_used("2026-12-28", f) == 2 and planner.adds_used("2026-12-28", tmp_path / "none.json") is None


def _league():
    days = pd.date_range("2026-12-21", periods=10)
    sched = pd.DataFrame([dict(team=t, date=d, opp=o, home=h) for d in days for t, o, h in (("AAA", "BBB", True), ("BBB", "AAA", False))])
    mine = [r | {"team": "AAA", "pid": i} for i, r in enumerate(STARS)] + [WEAK | {"team": "CCC", "pid": 50}]  # CCC never plays
    return sched, mine, [sk("Good", 1.8, 1.8, team="BBB", pid=60), sk("Next", 1.7, 1.7, team="BBB", pid=61)]


def test_paper_team_keeps_its_moves_and_resets_adds_on_monday():
    sched, mine, fa = _league()
    st = {}
    a = shadow.step(st, "2026-12-26", mine, fa, sched, {}, set(), {})
    assert pairs(a) == [("Good", "Weak")] and st["used"] == 1
    again = shadow.step(st, "2026-12-26", mine, fa, sched, {}, set(), {}, claimed={"good"})
    assert len(again["moves"]) == 1 and again["lost"] == ["Good"]  # a repeat run the same day makes no second move
    assert "Weak" in [r["name"] for r in again["real"]] and "Weak" not in [r["name"] for r in again["paper"]]
    shadow.step(st, "2026-12-28", mine, fa, sched, {}, set(), {})
    assert st["used"] == 0


def test_no_points_today_from_a_game_already_under_way():
    sched, mine, _ = _league()
    V, _c = shadow.matrices(mine, sched, "2026-12-26", {}, {"AAA"}, {})
    assert V[0, 0] == 0 and V[0, 1] == 2.0


def test_goalie_chance_follows_the_named_starter():
    sched, _, _ = _league()
    rows = [net("Jo Starter", 2.0, team="AAA"), net("Al Backup", 2.0, team="AAA")]
    _, c = shadow.matrices(rows, sched, "2026-12-26", {"AAA": dict(goalie="Jo Starter", status="Confirmed")}, set(), {})
    assert c[0, 0] == 1 and c[1, 0] == 0 and c[0, 1] == .5


def test_night_uses_the_best_lineup_among_players_who_dressed():
    r = [sk(f"P{i}", rate=2 - i / 10) | {"pid": i} for i in range(12)]
    pts = {i: 1.0 for i in range(1, 12)}
    assert shadow.night(r, pts, set(pts)) == (10.0, 10, 0)  # nine forwards and the UTIL


def test_snapshot(tmp_path):
    scout = dict(players={"Good": dict(role=dict(found=True, line="F1", pp="PP1", ir=False))})
    p = snapshot.save("2026-12-22", [WEAK], [sk("Good", owned=40.0)], {"Styles Farm": [WEAK], "Other": [WEAK]}, scout,
                      {"weak": dict(status="Out", short="", date=None)}, tmp_path)
    d = json.loads(gzip.decompress(p.read_bytes()))
    assert d["free_agents"][0]["owned"] == 40.0 and list(d["teams"]) == ["Other"] and d["roles"]["Good"] == dict(line="F1", pp="PP1")
