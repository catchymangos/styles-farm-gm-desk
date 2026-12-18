"""This week block (dashboard/week.py) on a small synthetic league."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
import week  # noqa: E402

MON = pd.Timestamp("2026-12-14")


def P(name, kind, rate, slot="Bench", team="AAA", injury="Active", state=None, **kw):
    pos = {"F": "C", "D": "D", "G": "G"}[kind]
    r = dict(name=name, team=team, model_team=team, pos=pos, kind=kind, slot=slot, injury=injury, model=True,
             espn_ppg=rate, espn_gp=25, avail=1.0, flag="", games_week=2, games_next=3, games_ros=30)
    if kind == "G":
        r.update(proj_fp_start=rate, start_share=0.5, rate=rate * 0.5)
    else:
        r.update(rate=rate)
    if state:
        r["state"] = state
    r["proj_ros"] = r["rate"] * 30
    r.update(kw)
    return r


def sched():
    # AAA plays Fri and Sun this week, BBB only Sat, then everyone every other day to mid-February
    rows = []
    gid = 0
    for t, ds in (("AAA", [4, 6]), ("BBB", [5]), ("CCC", [4, 5, 6])):
        for d in ds:
            gid += 1
            rows.append(dict(team=t, gameId=gid, date=MON + pd.Timedelta(days=d), opp="X", home=True))
    for t in ("AAA", "BBB", "CCC"):
        for d in range(7, 60, 2):
            gid += 1
            rows.append(dict(team=t, gameId=gid, date=MON + pd.Timedelta(days=d), opp="X", home=True))
    return pd.DataFrame(rows)


def league(ir_healthy=False):
    mine = [P(f"My F{i}", "F", 1.6, slot="F") for i in range(9)] + [P(f"My D{i}", "D", 1.3, slot="D") for i in range(5)]
    mine += [P("My Util", "F", 1.5, slot="UTIL"), P("Bench F", "F", 0.6, team="BBB"), P("Bench D", "D", 0.5, team="BBB"),
             P("My G1", "G", 4.0, slot="G"), P("My G2", "G", 3.6, slot="G"), P("Spare F", "F", 0.7, team="BBB"),
             P("Spare D", "D", 0.6, team="BBB"), P("Spare G", "G", 2.0, team="BBB")]
    mine.append(P("IR Guy", "D", 1.9, slot="IR", injury="Active" if ir_healthy else "IR"))
    fas = [P("Streamer", "F", 2.0, team="CCC", state="free_agent"),
           P("Waiver Star", "F", 2.5, team="CCC", state="waivers"),
           P("Hurt FA", "F", 2.5, team="CCC", state="free_agent", injury="OUT"),
           P("Dud", "F", 0.3, team="CCC", state="free_agent")]
    opp = [P(f"Their F{i}", "F", 1.7, slot="F", team="CCC") for i in range(9)] + [P(f"Their D{i}", "D", 1.4, slot="D", team="CCC") for i in range(5)]
    opp += [P("Their G1", "G", 3.8, slot="G", team="CCC"), P("Their G2", "G", 3.4, slot="G", team="CCC"),
            P("Their IR", "F", 3.0, slot="IR", team="CCC", injury="IR")]
    return mine, fas, {"Rivals": opp}


MATCHUP = dict(week=12, me=60.0, opp="Rivals", opp_pts=58.0, ends="2026-12-20")


def run(ir_healthy=False, tx=None, adds_ok=True, verdicts="all"):
    mine, fas, lg = league(ir_healthy)
    if verdicts == "all":  # default: the desk would replace anyone
        verdicts = {r["name"]: "Replace" for r in mine}
    return week.build(mine, fas, lg, sched(), MON + pd.Timedelta(days=7), MON + pd.Timedelta(days=4), MATCHUP,
                      tx if tx is not None else [], adds_ok=adds_ok, verdicts=verdicts)


def test_projection_and_nights():
    w = run()
    assert w["opp"] == "Rivals" and w["week"] == 12
    assert [n["date"] for n in w["nights"]] == ["2026-12-18", "2026-12-19", "2026-12-20"]
    sat = w["nights"][1]
    assert sat["games"] == 2 and sat["skaters"] == 4  # only my BBB skaters play Saturday
    assert sat["open"]["F"] == 7 and sat["open"]["D"] == 3
    assert w["proj"]["me_final"] == round(60 + w["proj"]["me_left"], 1)
    assert w["proj"]["opp_left"] > w["proj"]["me_left"]  # they play every night, we skip Saturday
    assert 0 <= w["proj"]["win"] <= 1


def test_stream_plan_fills_empty_nights_within_rules():
    w = run()
    assert w["plan"], "an empty Saturday should be streamed"
    names = {m["add"] for m in w["plan"]}
    assert "Waiver Star" not in names and "Hurt FA" not in names  # waivers and injured never streamed
    for m in w["plan"]:
        assert m["week"] >= week.WEEK_MIN and m["ros"] >= week.WEEK_ROS_FLOOR
    assert w["with_plan"]["me_left"] > w["proj"]["me_left"]
    assert w["with_plan"]["win"] >= w["proj"]["win"]
    assert len(w["plan"]) <= w["adds"]["left"]


def test_adds_counted_from_this_matchup_only():
    tx = [dict(ts="2026-12-15T15:00:00Z", team="Styles Farm", add=["A"], drop=["B"]),
          dict(ts="2026-12-14T03:00:00Z", team="Styles Farm", add=["C"], drop=["D"]),  # Sunday evening in Toronto
          dict(ts="2026-12-16T15:00:00Z", team="Rivals", add=["E"], drop=["F"])]
    w = run(tx=tx)
    assert w["adds"]["used"] == 1 and w["adds"]["left"] == 6


def test_no_adds_left_means_no_plan():
    tx = [dict(ts="2026-12-15T15:00:00Z", team="Styles Farm", add=[f"P{i}"], drop=["x"]) for i in range(7)]
    w = run(tx=tx)
    assert w["adds"]["left"] == 0 and w["plan"] == [] and w["with_plan"] is None


def test_stale_free_agents_block_the_plan():
    w = run(adds_ok=False)
    assert w["plan"] == [] and w["adds_ok"] is False


def test_healthy_player_in_ir_comes_first():
    w = run(ir_healthy=True)
    assert w["first"] and w["first"][0]["name"] == "IR Guy"
    f = w["first"][0]
    assert f["drop"] != "IR Guy" and f["ros"] >= 0  # a 1.9 pts/gm defenceman back in the lineup never costs points
    # the plan starts from the roster with him active
    assert all(m["drop"] != f["drop"] for m in w["plan"])
    assert run()["first"] == []


def test_drops_follow_the_desk_calls():
    names = {n["name"] for n in league()[0]}
    replace = {"Bench F": "Replace", "Spare F": "Replace", "Spare D": "Replace"}
    calls = {n: "Keep: core" for n in names} | {"Bench D": "Keep"} | replace
    w = run(verdicts=calls)
    assert w["plan"]
    for m in w["plan"]:
        assert m["drop"] in replace or m["drop_call"] == "Streamer"
    assert sum(m["ros"] for m in w["plan"]) >= week.WEEK_ROS_FLOOR
    assert run(verdicts={n: "Keep" for n in names})["plan"] == []
