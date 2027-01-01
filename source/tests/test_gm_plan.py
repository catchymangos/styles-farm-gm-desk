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

# settle: a missed small move is dropped, a missed main one rolls on, a move can drop someone added earlier in the plan
kw = dict(today="2027-01-05", rostered={"X"}, free={"A", "B"}, out=set())
assert g.settle([dict(old[0], small=True)], [], **kw)[0] == []
assert g.settle(old, [], **kw)[0][0]["day"] == "2027-01-05"
chain = old + [dict(day="2027-01-07", add="B", drop="A", score=2.0)]
assert len(g.settle(chain, [], **kw)[0]) == 2
# book: a booked move is made first, scored afresh, and counts against the adds left
fx = [dict(day="2027-01-04", add="fa3", drop="m16")]
mv = g.book(b, list(range(n)), list(range(n, len(rows))), [0, 3, 6], {"2027-01-04": 2}, 30, fx)
assert (mv[0]["add"], mv[0]["drop"]) == ("fa3", "m16") and len(mv) == 2, mv
# page: books once, keeps the plan on a rebuild, marks what is done, adds nothing on a day that isn't a visit
import json, tempfile
tmp = Path(tempfile.mkdtemp()) / "state.json"
me, fas = rows[:n], [dict(r, state="free_agent") for r in rows[n:]]
mu = dict(opp="Them", next=dict(week=2, opp="Next"))
foe = {k: [dict(r, name=f"{k}{r['name']}", slot="F") for r in me] for k in ("Them", "Next")}
sch = pd.DataFrame([dict(team="T", date=pd.Timestamp("2027-01-04") + pd.Timedelta(days=i), opp="O", home=True) for i in range(30)])
pk = {str((pd.Timestamp("2027-01-04") + pd.Timedelta(days=i)).date()): datetime(2027, 1, 4, 19, tzinfo=T) + timedelta(i) for i in range(21)}
run = lambda mine, when, used=0, free=fas: g.page(mine, free, foe, sch, mu, [], used, when, pk, {"hurt": "2027-02-20"}, {"O": (3, 3)}, tmp)
p1 = run(me, datetime(2027, 1, 4, 8, tzinfo=T))
pairs = lambda p: [(m["day"], m["add"], m["drop"]) for m in p["moves"]]
assert p1["moves"] and p1["next"]["opp"] == "Next" and sum(m["day"] == "2027-01-04" for m in p1["moves"]) <= 3
assert pairs(run(me, datetime(2027, 1, 4, 9, tzinfo=T))) == pairs(p1)
first = p1["moves"][0]
new = next(r for r in fas if r["name"] == first["add"])
me2 = [new if r["name"] == first["drop"] else r for r in me]
p2 = run(me2, datetime(2027, 1, 4, 12, tzinfo=T), 1, [r for r in fas if r is not new])
assert [m["add"] for m in p2["done"]] == [first["add"]] and pairs(p2) == pairs(p1)[1:]
tue = run(me2, datetime(2027, 1, 5, 9, tzinfo=T), 1, [r for r in fas if r is not new])
due = {m["add"] for m in p1["moves"][1:] if m["day"] == "2027-01-04"}
assert {m["add"] for m in tue["moves"] if m["day"] == "2027-01-05"} <= due
# alerts: only the plan's moves, only before the first puck, small ones left alone
st = tmp.with_name("s.json")
st.write_text(json.dumps(dict(moves=[dict(day="2027-01-01", add="A", drop="X", worth=2, span="s"), dict(day="2027-01-03", add="B", drop="Y", worth=2, span="s")])))
assert [m["add"] for m in gameday.plan_moves("2027-01-01", set(), datetime(2027, 1, 1, 12, tzinfo=T), games, st)[0]] == ["A"]
assert gameday.plan_moves("2027-01-01", set(), datetime(2027, 1, 1, 15, tzinfo=T), games, st)[0] == []
assert gameday.plan_moves("2027-01-01", {"A"}, datetime(2027, 1, 1, 12, tzinfo=T), games, st)[0] == []
# player calls: nothing outside the plan is an add
import search
rec = dict(A=dict(verdict="Pass", side="fa"), Z=dict(verdict="Add", side="fa", vs="X", gains=dict(ros=20)), X=dict(verdict="Keep", side="mine"), Q=dict(verdict="Replace", side="mine", vs="Z", gains=dict(ros=12)))
search._weekly_calls(rec, [dict(day="2027-01-04", add="A", drop="X", gain=2.0, worth=2.0)])
assert [rec[k]["verdict"] for k in "AZXQ"] == ["Add", "Not this week", "Replace", "Keep for now"]
print("all passed")
