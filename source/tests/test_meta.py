"""Goalie slots scored with confirmed starters, live box-score scoring, and the signal chips."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
sys.path.insert(0, str(ROOT / "gameday"))
from adddrop import goalie_points_confirmed  # noqa: E402
import gameday as gd  # noqa: E402


def test_two_goalies_on_different_teams_match_expected_value():
    V = np.array([[2.0 * .6, 0.0], [3.0 * .7, 3.0 * .7]])  # pts/start x share, per team game
    got = goalie_points_confirmed(V, np.array([.6, .7]), ["A", "B"])
    assert np.allclose(got, V.sum(axis=0))


def test_third_goalie_fills_nights_a_top_two_goalie_sits():
    share = np.array([.6, .6, .6])
    V = np.full((3, 1), 2.0) * share[:, None]
    got = goalie_points_confirmed(V, share, ["A", "B", "C"])[0]
    blind = np.sort(V[:, 0])[-2:].sum()               # top two by expected value: 2.4
    # informed: E[min(starters, 2)] x 2 pts = (1.8 - P(all three start)) x 2
    assert np.isclose(got, (1.8 - .6 ** 3) * 2.0) and got > blind


def test_two_goalies_from_one_team_never_both_start():
    share = np.array([.7, .3])
    V = np.array([[3.0], [2.0]]) * share[:, None]
    got = goalie_points_confirmed(V, share, ["MIN", "MIN"])[0]
    assert np.isclose(got, .7 * 3.0 + .3 * 2.0)


def test_power_play_and_empty_net_strength():
    assert gd._strength("1451", scorer_home=False) == "sh"   # 4 skaters vs 5: shorthanded for the away team
    assert gd._strength("1451", scorer_home=True) == "pp"
    assert gd._strength("0651", scorer_home=False) == "ev"   # extra attacker with the net empty is not a power play
    assert gd._strength("1541", scorer_home=False) == "pp"


def test_league_scoring_of_a_box_score_line():
    line = dict(G=1, A=2, PPP=1, SHP=1, SOG=1, HIT=0, BLK=1)  # Mark Stone, VGK @ MTL 2026-12-08
    assert round(gd.fpts(line, False), 1) == 5.6
    assert round(gd.fpts(dict(W=1, GA=3, SV=37, SO=0, OTL=0), True), 1) == 5.4


def _chips(p, r):
    html = (ROOT / "dashboard" / "template.html").read_text()
    js = html[html.index("// <search-text>"):html.index("// </search-text>")]
    prog = js + f"\nconst modelRate = p => p.rate; console.log(JSON.stringify(signalChips({json.dumps(p)}, {json.dumps(r)})));"
    return json.loads(subprocess.run(["node", "-e", prog], capture_output=True, text=True, check=True).stdout)


def test_signal_chips_put_a_number_in_context():
    p = dict(name="William Nylander", kind="F", injury="Active")
    r = dict(form=dict(l5=0.56, season=1.78, toi_l5=16.0, toi_season=19.3), shoot=dict(g=11, xg=9.6, g_minus_xg=1.4, pp_toi=2.57),
             role=dict(found=True, pp="PP1"))
    c = {x["kind"]: x for x in _chips(p, r)}
    assert c["cold"]["short"] == "Cold 0.6"
    assert c["cold"]["long"] == "Cold: 0.56 fantasy pts/gm over his last 5 games, 1.78 on the season"
    assert c["toi"]["short"] == "TOI −3:18" and "16:00 a game over his last 5, 19:18 on the season" in c["toi"]["long"]
    assert c["pp"]["short"] == "PP1" and "due" not in c and "lucky" not in c


def test_goalie_chips_use_save_percentage_not_goals():
    p = dict(name="Jesper Wallstedt", kind="G", injury="Active")
    r = dict(form=dict(l5=-0.36, season=3.28, starts=26), shoot=dict(svp=0.893, svp_base=0.911, sa=679))
    c = {x["kind"]: x for x in _chips(p, r)}
    assert c["cold"]["long"].startswith("Cold: -0.36 fantasy pts/start over his last 5 starts")
    assert c["due"]["long"] == "Due: save percentage .893, against his normal .911"
