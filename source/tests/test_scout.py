import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))

import scout  # noqa: E402


def test_text_report_skater_and_missing():
    rep = {"kind": "skater", "form": dict(l5=3.5, l10=2.7, season=2.2, toi_l5=20.4, toi_season=19.8, toi_last=18.3),
           "shoot": dict(g=7, sog=85, pct=0.082, base=0.095, xpct=0.135, xg=11.5, g_minus_xg=-4.5, pp_toi=2.85),
           "role": dict(found=True, line="F1", mates=["A B", "C D"], pp="PP1"),
           "games": [dict(date="2026-12-03", opp="vs MIN", g=0, a=0, ppp=0, sog=2, hit=3, blk=0, toi="20:59", fp=0.5)]}
    out = "".join(scout.text_report("X Y", rep))
    assert "line F1 with A B and C D, PP1" in out and "due for more" in out and "| 2026-12-03 | vs MIN |" in out
    assert "no game data" in "".join(scout.text_report("Z", None))


def test_candidates_takes_top_free_agents_per_position():
    fas = [dict(name=f"F{i}", kind="F", model=True, proj_ros=i) for i in range(30)]
    c = scout.candidates([dict(name="Me", kind="D", model=True)], fas)
    assert c[0]["name"] == "Me" and len(c) == 1 + scout.FA_PER_KIND and c[1]["name"] == "F29"
