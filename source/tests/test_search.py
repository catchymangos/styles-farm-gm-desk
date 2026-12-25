"""Player search recommendations (dashboard/search.py) on a small synthetic league."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
import search  # noqa: E402


def P(name, kind, rate, gp=25, ppg=None, slot="Bench", team="AAA", injury="Active", **kw):
    pos = {"F": "C", "D": "D", "G": "G"}[kind]
    r = dict(name=name, team=team, model_team=team, pos=pos, kind=kind, slot=slot, injury=injury, model=True,
             espn_ppg=rate if ppg is None else ppg, espn_gp=gp, avail=1.0, flag="", games_week=3, games_next=3, games_ros=20)
    if kind == "G":
        r.update(proj_fp_start=rate, start_share=0.5, rate=rate * 0.5)
    else:
        r.update(rate=rate)
    r["proj_ros"] = (r["rate"]) * 20
    r.update(kw)
    return r


def league():
    sched = pd.DataFrame([dict(team=t, date=pd.Timestamp("2026-12-09") + pd.Timedelta(days=d), opp="X", home=True)
                          for t in ("AAA", "BBB") for d in range(0, 40, 2)])
    mine = [P(f"My F{i}", "F", 1.5, slot="F") for i in range(9)] + [P(f"My D{i}", "D", 1.2, slot="D") for i in range(5)]
    mine += [P("My Util", "F", 1.4, slot="UTIL"), P("Weak F", "F", 0.8), P("My G1", "G", 4.0, slot="G"),
             P("My G2", "G", 3.5, slot="G"), P("Spare G", "G", 3.0), P("Hurt Guy", "F", 2.0, slot="IR", injury="IR"),
             dict(name="Mystery Man", team="AAA", pos="C", kind="F", slot="Bench", injury="Active", model=False, espn_ppg=1.0, espn_gp=10)]
    fas = [P("Star FA", "F", 2.2, team="BBB", state="free_agent"),
           P("Small Sample", "F", 2.4, gp=4, team="BBB", state="free_agent"),
           P("Scrub FA", "F", 0.5, team="BBB", state="free_agent")]
    other = [P(f"Their F{i}", "F", 1.6, slot="F", team="BBB") for i in range(9)] + [P(f"Their D{i}", "D", 1.3, slot="D", team="BBB") for i in range(5)]
    other += [P("Their Star", "F", 3.0, slot="UTIL", team="BBB"), P("Their G1", "G", 3.8, slot="G", team="BBB"), P("Their G2", "G", 3.4, slot="G", team="BBB"),
              P("Their Bench", "F", 0.9, team="BBB")]
    rows = [r for r in mine + fas + other if r.get("model")]
    table = pd.DataFrame([dict(name=r["name"], team=r["model_team"], pos=r["pos"], kind=r["kind"], gp=r["espn_gp"], gs=r["espn_gp"],
                               proj_fpg=r.get("rate"), fpg_season=r["espn_ppg"], proj_fp_start=r.get("proj_fp_start"),
                               fp_per_start_season=r["espn_ppg"], games_week=3, proj_ros=r["proj_ros"], flag="", toi_proj=18.0) for r in rows]
                         + [dict(name="Nobody Lists Him", team="AAA", pos="C", kind="F", gp=12, gs=0, proj_fpg=1.1, fpg_season=1.0,
                                 proj_fp_start=None, fp_per_start_season=None, games_week=3, proj_ros=20.0, flag="", toi_proj=14.0)])
    ctx = dict(sched=sched, week_end=pd.Timestamp("2026-12-14"))
    out = search.build(mine, fas, {"Styles Farm": mine, "Rivals": other}, table, ctx, "2026-12-09")
    return out


OUT = league()
R = OUT["recs"]


def test_plan_never_reuses_a_roster_spot():
    drops = [m["drop"] for m in OUT["plan"]]
    assert len(drops) == len(set(drops))
    assert OUT["plan"][0]["add"] == "Star FA"


def test_free_agent_calls():
    assert R["Star FA"]["verdict"] == "Add" and R["Star FA"]["plan_step"] == 1
    assert R["Star FA"]["vs"] in ("Spare G", "Weak F")
    assert R["Scrub FA"]["verdict"] in ("Pass", "Next in line")
    small = R["Small Sample"]
    assert small["verdict"] in ("Watch", "Pass", "Next in line")
    assert small["verdict"] != "Add"


def test_my_player_calls():
    drop = OUT["plan"][0]["drop"]
    assert R[drop]["verdict"] == "Replace" and R[drop]["vs"] == "Star FA"
    assert R["My F0"]["verdict"].startswith("Keep")
    assert R["Hurt Guy"]["verdict"] == "Hold on IR"
    assert R["Mystery Man"]["verdict"] == "No call" and "model projection" in R["Mystery Man"]["missing"]
    assert all(R[n]["side"] == "mine" for n in ("My F0", "Hurt Guy"))


def test_trade_offers_are_fair_to_both_sides():
    offers = [r for r in R.values() if r["verdict"] == "Trade for"]
    for r in offers:
        t = r["trade"]
        assert t["me"]["ros"] >= search.TRADE_MIN and t["them"] >= 0 and t["them_paper"] >= 0 and t["me_paper"] >= 0
    assert R["Their Bench"]["verdict"] == "Not a fit"


def test_two_for_one_needs_a_headliner():
    rows = [P("Star", "F", 3.0), P("Scrub A", "F", 1.0), P("Scrub B", "F", 1.1), P("Good", "F", 2.9)]
    assert not search._headliner(rows, (1, 2), rows[0])
    assert search._headliner(rows, (1, 3), rows[0])


def test_unlisted_players_get_no_call():
    names = [u["name"] for u in OUT["unlisted"]]
    assert names == ["Nobody Lists Him"]
    assert "Nobody Lists Him" not in R


def test_signed_numbers_round_like_the_page():
    assert search._s(26.5) == "+27" and search._s(-0.4) == "±0" and search._s(-2.25, 1) == "−2.3"


def test_trade_list_covers_the_roster_without_repeating_itself():
    import trades
    mk = lambda give, get, ros, team="Rivals": dict(give=give, get=get, team=team, me=dict(ros=ros), them=1.0)
    offers = [mk(["A"], "X", 20), mk(["A", "B"], "X", 30), mk(["A"], "Y", 19, "T2"), mk(["A"], "Z", 18, "T3"), mk(["C"], "W", 12), mk(["D"], "V", 11)]
    got = trades.shortlist(offers)
    assert [o["get"] for o in got] == ["X", "Y", "W"]     # A leads two at most, Rivals appears twice at most
    assert got[0]["give"] == ["A", "B"]


def test_offers_never_include_hurt_players_and_keep_goalie_limits():
    names = {g for t in OUT["offers"] for g in t["give"]}
    assert "Hurt Guy" not in names and "Mystery Man" not in names
    for t in OUT["offers"]:
        assert t["me"]["ros"] >= search.TRADE_MIN and min(t["them"], t["them_paper"], t["me_paper"]) >= 0
        assert set(t["give"]) | {t["get"]} <= set(t["players"])


def test_season_numbers_of_other_teams_come_from_the_newer_source():
    import trades
    table = pd.DataFrame([dict(playerId=9, kind="G", gs=30)])
    old = dict(model=True, kind="F", pid=1, espn_ppg=2.37, espn_gp=27, season_fpg=2.51, gp=34)
    assert (lambda r: (r["espn_ppg"], r["espn_gp"]))(trades.season_now(old, table)) == (2.51, 34)
    fresher = dict(model=True, kind="F", pid=1, espn_ppg=2.0, espn_gp=35, season_fpg=1.9, gp=34)
    assert trades.season_now(fresher, table)["espn_ppg"] == 2.0
    goalie = dict(model=True, kind="G", pid=9, espn_ppg=3.7, espn_gp=22, season_fp_start=3.4, gp=31)
    assert (lambda r: (r["espn_ppg"], r["espn_gp"]))(trades.season_now(goalie, table)) == (3.4, 30)
