"""Player-search text helpers (template.html, between the search-text markers) run in node."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

TEMPLATE = Path(__file__).resolve().parent.parent / "dashboard" / "template.html"
NODE = shutil.which("node")
LAF = {"kind": "skater", "form": dict(l5=3.56, l10=2.77, season=2.25, toi_l5=20.4, toi_season=18.4, toi_last=18.3),
       "shoot": dict(g=7, sog=85, xg=11.5, g_minus_xg=-4.5, pp_toi=2.85),
       "role": dict(found=True, line="F1", mates=["Artemi Panarin", "Adrian Kempe"], pp="PP1"),
       "mix": {k: dict(pg=v, n=1) for k, v in dict(G=.54, A=.54, PPP=.13, SHP=0, SOG=.33, HIT=.33, BLK=.38).items()}}
PLAYERS = [dict(name="Alex Laferriere", kind="F", pos="RW", status="fa", rate=1.97, espn_ppg=2.22, espn_gp=27, proj_ros=97, games_ros=50),
           dict(name="Will Smith", kind="F", pos="RW", status="mine", rate=1.46, espn_ppg=1.40, espn_gp=34, proj_ros=73, games_ros=51),
           dict(name="Brady Smith", kind="F", pos="C", status="team", rate=1.0, espn_ppg=1.1, espn_gp=20),
           dict(name="Jonathan Lekkerimaki", kind="F", pos="RW", status="fa", rate=1.5),
           dict(name="Juuso Välimäki", kind="D", pos="D", status="unlisted", rate=1.2)]


def run(expr: str):
    src = TEMPLATE.read_text()
    blocks = "\n".join(re.search(rf"// <{m}>(.*?)// </{m}>", src, re.S).group(1) for m in ("scout-text", "search-text"))
    helpers = "\n".join(l for l in src.splitlines() if re.match(r"const (fmt|sgn|last|cap|unitOf|gpWord|modelRate) =", l))
    js = f"const DATA = {{}};\n{helpers}\n{blocks}\nconst P = {json.dumps(PLAYERS)}, laf = {json.dumps(LAF)};\nconsole.log(JSON.stringify({expr}));"
    return json.loads(subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True).stdout)


pytestmark = pytest.mark.skipif(not NODE, reason="node not installed")


def test_search_ranks_last_names_and_yours_first():
    assert [p["name"] for p in run('searchPlayers(P, "smith")')] == ["Will Smith", "Brady Smith"]
    assert run('searchPlayers(P, "laf")')[0]["name"] == "Alex Laferriere"
    assert run('searchPlayers(P, "valim")')[0]["name"] == "Juuso Välimäki"   # accents fold
    assert run('searchPlayers(P, "w smi")')[0]["name"] == "Will Smith"
    assert run('searchPlayers(P, "")') == []


def test_playing_lines_are_neutral_and_number_led():
    t = run('playingLines(P[0], laf)')
    assert t[0] == "2.22 fantasy pts/gm this season, 2.77 over his last 10 games and 3.56 over his last 5: heating up."
    assert "ice time is up: 20.4 min" in t[1]
    assert "line 1 with Panarin and Kempe, on PP1 (2.9 PP min a game)." in t[2]
    assert "more goals should come" in t[3]
    assert run('playingLines(P[2], null)')[-1].startswith("No game-by-game data")


def test_compare_gives_single_night_odds():
    t = run('compareLines(P[0], P[1])')
    assert t[0] == "The model rates Laferriere 0.51 fantasy pts/gm higher: about a 60/40 edge on any one night."
    assert "Laferriere averages 2.22 fantasy pts/gm to Smith's 1.40" in t[1]
    assert "projects Laferriere for 24 more fantasy points" in t[2]


def test_missing_data_is_named():
    assert run('missingData({status: "unlisted", model: true}, null)') == [
        "ESPN ownership and season stats (he isn't in today's ESPN pull)", "game logs"]


def test_goalie_text_never_says_scores():
    g = dict(name="Filip Gustavsson", kind="G", pos="G", status="mine", proj_fp_start=2.27, espn_ppg=2.47, espn_gp=3, proj_ros=38, games_ros=52)
    rep = {"kind": "goalie", "form": dict(l5=2.47, season=2.47, starts=3, wins=2, starts_l10=3, team_l10=10), "shoot": dict(svp=0.905, svp_base=0.907)}
    text = " ".join(run(f'playingLines({json.dumps(g)}, {json.dumps(rep)})') + run(f'compareLines({json.dumps(g)}, P[0])'))
    assert " scores" not in text and "outscores" not in text
    assert "fantasy pts a start" in text and "save percentage is .905" in text


def test_reason_tags_mark_each_factor_for_or_against():
    # Laferriere (a, favoured) vs Will Smith (b): scoring, forecast, luck back the call; no Smith scout -> "none"
    tags = run('reasonTags(Object.assign({}, P[0], {games_week: 3, games_next: 3}), Object.assign({}, P[1], {games_week: 2, games_next: 2}), laf, null)')
    tone = {t["key"]: t["tone"] for t in tags}
    assert tone["Scoring"] == "good" and tone["Forecast"] == "good" and tone["Games"] == "good"
    assert tone["Minutes"] == "none" and tone["Luck"] == "none"
    assert "2.22 fantasy pts/gm this season" in tags[0]["line"]
    assert run('reasonCount(%s)' % json.dumps(tags))["for"] == 3


def test_reason_tags_against_and_cross_position():
    smith = {"form": {"toi_season": 18.7}, "shoot": {"g": 10, "xg": 12.0}, "role": {"found": True, "pp": "PP2"}}
    tags = run('reasonTags(P[1], P[0], %s, laf)' % json.dumps(smith))
    tone = {t["key"]: t["tone"] for t in tags}
    assert tone["Scoring"] == "bad" and tone["Power play"] == "bad"
    assert any("1 goal" not in t["line"] or "goals" in t["line"] for t in tags)
    # forward vs defenceman: minutes are not comparable, so no Minutes tag
    assert "Minutes" not in {t["key"] for t in run('reasonTags(P[0], P[4], laf, null)')}
    # skater vs goalie: compare playing time per team game, not minutes or luck
    g = dict(name="Filip Gustavsson", kind="G", pos="G", espn_ppg=0.15, proj_fp_start=2.26)
    keys = run('reasonTags(P[0], %s, laf, {form: {starts_l10: 3, team_l10: 10}})' % json.dumps(g))
    k = {t["key"]: t for t in keys}
    assert set(k) == {"Scoring", "Starts", "Forecast", "Games"} - ({"Games"} if "Games" not in k else set())
    assert k["Starts"]["tone"] == "good" and "30%" in k["Starts"]["line"]
    assert k["Forecast"]["tone"] == "good" and "0.68" in k["Forecast"]["line"]
