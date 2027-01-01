"""python tests/test_gm_plan.py"""
import sys
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R), str(R/'dashboard'), str(R/'gameday')]
import gameday, gm_plan as g
T = g.TZ
puck = {"2027-01-01": datetime(2027, 1, 1, 14, tzinfo=T)}
assert g.add_counts_on(datetime(2027, 1, 1, 13, 59, tzinfo=T), puck) == "2027-01-01"
assert g.add_counts_on(datetime(2027, 1, 1, 14, 35, tzinfo=T), puck) == "2027-01-02"      # the Will Smith case
assert g.add_counts_on(datetime(2027, 1, 2, 23, tzinfo=T), {}) == "2027-01-02"             # no games that day
games = [dict(start=datetime(2027, 1, 1, h, tzinfo=T)) for h in (16, 14)]
assert gameday.pickup_deadline(games, datetime(2027, 1, 1, 14, 35, tzinfo=T))[0] is False
assert gameday.pickup_deadline(games, datetime(2027, 1, 1, 12, tzinfo=T))[0] is True
assert gameday.pickup_deadline([], datetime(2027, 1, 1, 12, tzinfo=T)) == (True, None)
# settle: a slightly better idea does not change the plan, a claim or a clearly better one does
old = [dict(day="2027-01-04", add="A", drop="X", score=2.0)]
new = [dict(day="2027-01-04", add="B", drop="X", score=3.0)]
ok = dict(today="2027-01-03", rostered={"X"}, free={"A", "B"}, out=set())
assert g.settle(old, new, **ok) == (old, [])
assert g.settle(old, [dict(new[0], score=3.6)], **ok)[0][0]["add"] == "B"
p, n = g.settle(old, new, **(ok | dict(free={"B"})))
assert p[0]["add"] == "B" and "no longer a free agent" in n[0]
p, n = g.settle(old, [], **(ok | dict(rostered={"A"})))
assert p == [] and n[0].startswith("Done")
# book: core stays, hurt skater goes, never more than the adds left
days = [pd.Timestamp("2027-01-04") + pd.Timedelta(days=i) for i in range(10)]
sk = lambda n, r, k="F", **q: dict(name=n, kind=k, model=True, model_team="T", rate=r, avail_ros=.9, espn_ppg=r, espn_gp=30, injury="Active") | q
gl = lambda n, r: dict(name=n, kind="G", model=True, model_team="T", rate=r, proj_fp_start=r, start_share=.5, espn_ppg=r, espn_gp=20, injury="Active")
rows = [sk(f"m{i}", 2 - i*.02) for i in range(17)] + [sk("hurt", 2.5, injury="IR")] + [gl(f"g{i}", 1+i*.1) for i in range(4)]
n = len(rows); rows += [sk(f"fa{i}", 1.9) for i in range(5)] + [gl(f"fg{i}", 1.2) for i in range(3)] + [sk(f"fd{i}", 1.5, "D") for i in range(4)]
sched = pd.DataFrame([dict(team="T", date=d, opp="O", home=True) for d in days])
b = g.Board(rows, sched, days, {"hurt": "2027-02-20"}, {})
mv = g.book(b, list(range(n)), list(range(n, len(rows))), [0, 3, 6], {"2027-01-04": 4}, 30)
assert 0 < len(mv) <= 4 and mv[0]["drop"] == "hurt", mv
core = {f"m{i}" for i in range(14)}
assert not core & {m["drop"] for m in mv} and not {"g1", "g2", "g3"} & {m["drop"] for m in mv}
print("all passed")
