"""The Moves tab's scout prose (template.html, between the scout-text markers) run in node on fixed reports."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

TEMPLATE = Path(__file__).resolve().parent.parent / "dashboard" / "template.html"
NODE = shutil.which("node")

LAF = {"kind": "skater", "form": dict(l5=3.56, l10=2.77, season=2.25, toi_l5=20.4, toi_season=19.8, toi_last=18.3),
       "shoot": dict(g=7, sog=85, pct=0.082, base=0.095, xpct=0.135, xpct_base=0.114, xg=11.5, g_minus_xg=-4.5, pp_toi=2.85, pp_rank=4, pp_team="LAK"),
       "role": dict(found=True, line="F1", mates=["Artemi Panarin", "Adrian Kempe"], pp="PP1"), "gp": 26,
       "mix": {k: dict(pg=v, n={"HIT": 86, "BLK": 20}.get(k, 1)) for k, v in dict(G=.54, A=.54, PPP=.13, SHP=0, SOG=.33, HIT=.33, BLK=.38).items()}}
SMITH = {"kind": "skater", "form": dict(l5=0.92, l10=1.1, season=1.41, toi_l5=15.2, toi_season=18.8, toi_last=18.2),
         "shoot": dict(g=9, sog=71, pct=0.127, base=0.143, xpct=0.156, xg=11.1, g_minus_xg=-2.1, pp_toi=3.62),
         "role": dict(found=True, line="F1", mates=["Macklin Celebrini"], pp="PP2"),
         "mix": {k: dict(pg=v, n=1) for k, v in dict(G=.56, A=.38, PPP=.12, SHP=.02, SOG=.22, HIT=.03, BLK=.08).items()}}
MOVE = {"kind": "F", "gain": 38, "add": dict(name="Alex Laferriere", kind="F", espn_ppg=2.25, espn_gp=26, rate=2.1, injury="Active"),
        "drop": dict(name="Will Smith", kind="F", espn_ppg=1.41, espn_gp=32, rate=1.4, injury="Active")}


def run(expr: str):
    src = TEMPLATE.read_text()
    block = re.search(r"// <scout-text>(.*?)// </scout-text>", src, re.S).group(1)
    helpers = "\n".join(l for l in src.splitlines() if re.match(r"const (fmt|sgn|last|cap|unitOf|gpWord) =", l))
    js = f"const DATA = {{}};\n{helpers}\n{block}\nconst m = {json.dumps(MOVE)}, ra = {json.dumps(LAF)}, rd = {json.dumps(SMITH)};\nconsole.log(JSON.stringify({expr}));"
    return json.loads(subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True).stdout)


@pytest.mark.skipif(not NODE, reason="node not installed")
def test_take_is_active_and_number_led():
    t = run("scoutTake(m, ra, rd)")
    text = " ".join(t["text"])
    assert "Laferriere plays 20.4 min a night on line 1 and PP1." in text
    assert "Smith has dropped to 15.2 min, down 3.6, on line 1 and PP2." in text
    assert "Over the last 5 games Laferriere averages 3.56 fantasy pts/gm to Smith's 0.92." in text
    assert "7 goals on 11.5 expected goals, so more goals should come." in text
    for label in ("Verdict:", "Role:", "Luck check:", "Production:", "is playing"):
        assert label not in text
    assert t["catch"] is None


@pytest.mark.skipif(not NODE, reason="node not installed")
def test_catch_and_confidence():
    c = run("confidence(m, ra, rd)")
    assert c["label"] == "strong" and c["change"][0] == "If Laferriere loses his PP1 spot, this move gets weaker."
    flipped = run("scoutTake({...m, add: m.drop, drop: m.add}, rd, ra)")
    assert "Laferriere runs PP1 and Smith doesn't" in flipped["catch"]
    assert "Laferriere has the better last 5 games, 3.56 fantasy pts/gm to Smith's 0.92." in " ".join(flipped["text"])


@pytest.mark.skipif(not NODE, reason="node not installed")
def test_full_report_reads_as_a_story():
    usage = run('usageStory("Laferriere", ra)')
    assert usage.startswith("Laferriere plays on the top line with Panarin and Kempe and gets 2.9 min of power play a game, 4th most on LAK (PP1).")
    assert "up from 18.3 last year" in usage
    assert "cutting his minutes: 15.2 lately, down from 18.8" in run('usageStory("Smith", rd)')
    form = run('formStory("Laferriere", ra, "add")')
    assert form.startswith("Laferriere is heating up: 3.56 fantasy pts/gm over his last 5 games, against 2.25 on the season.")
    assert "only 7 goals on 11.5 expected goals" in form and "scoring should rise" in form
    assert "this slump isn't bad luck" in run('formStory("Smith", rd, "drop")')
    mix = run("mixStory(m, ra, rd)")
    assert "Shots, hits and blocks earn him 1.04 fantasy pts/gm on their own, against 0.33 for Smith" in mix
    assert run("healthStory(m, {risk: {gp: 26, team_gp: 26, missed: 0, injury: 'Active'}}, {risk: {gp: 32, team_gp: 32, missed: 0, injury: 'Active'}})") \
        == "Both are healthy and neither has missed a game."
    for text in (usage, form, mix):  # no stat-dump fragments like "Shoots 8.2% (7 on 85)"
        assert "Shoots" not in text and "last 10" not in text
