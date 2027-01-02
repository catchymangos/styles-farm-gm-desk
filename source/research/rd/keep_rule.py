"""Idea 1 (2027-01-02): a keep-by-value rule in place of the GM plan's fixed core. Pass mark in ../LOG.md, written first.

The GM plan names 15 skaters and 3 goalies at the week's first visit who are never dropped while healthy. The rule
tested here protects a healthy skater only while his rest-of-season value above the best free agents
(rate x dress share minus the third-best free agent at his position, times team games left) is at least X points, and
locks the best K goalies instead of 3. Everything else is the frozen GM plan.

  python research/rd/keep_rule.py tune    grid on the rebuilt 2022-23 to 2026-27 seasons (data/replay_rd), 8 seeds
  python research/rd/keep_rule.py exam    ONE run of the frozen choice on 2019-20, 2020-21, 2021-22, 16 seeds

Also counts drops of a healthy skater ranked in the roster's top 9 (the Nylander case).
"""
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent
try:
    import numba  # noqa: F401
except ImportError:
    sys.path.insert(0, str(HERE / "_nonumba"))
src = (RES / "gm_plan_replay.py").read_text()
src = src.replace("DATA=Path(__file__).resolve().parent.parent/'data'/'replay'",
                  "DATA=Path(__file__).resolve().parent.parent/'data'/'replay_rd'")
edits = [
    ("res=np.zeros((D,12))", "res=np.zeros((D,13))"),
    ("if P[17]>0 and act[t] and wd[t]!=cw:", "if (P[17]>0 or P[19]>0) and act[t] and wd[t]!=cw:"),
    ("for j in z[:3]:gcore[mg[j]]=True", "for j in z[:int(P[19])]:gcore[mg[j]]=True"),
    ("elif ok[o,t] and core[o]:continue",
     "elif ok[o,t] and core[o]:continue\n                        elif P[18]>0 and ok[o,t] and (V[o]-rep[grp[o]])*G>=P[18]:continue"),
    ("own[ro[bo]]=0 if ok[ro[bo],t] else 3;own[ba]=1;ro[bo]=ba;left-=1;moves+=1",
     "res[t,12]+=1. if (ok[ro[bo],t] and rk[bo]<9) else 0.\n                own[ro[bo]]=0 if ok[ro[bo],t] else 3;own[ba]=1;ro[bo]=ba;left-=1;moves+=1"),
]
for a, b in edits:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
g = types.ModuleType("gm_plan_replay_keep")
g.__file__ = str(RES / "gm_plan_replay.py")
sys.modules["gm_plan_replay_keep"] = g
exec(compile(src, g.__file__, "exec"), g.__dict__)

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

B = dict(tau=.3, g2=.2, uu=.03, hurt=g.HURT, glow=4)
TODAY = (1, (1, 1, 1, 0, 0, 0, 3, .65, 0, 2, 0, 0, 1, .08, 1, 1, -1, 0, 0, 0), "random", 3)
GM = (2, g.PL(core=15, **B) + (0, 3), "fixed", 3)                    # the live GM plan, unchanged


def keep(X, K):
    return (2, g.PL(core=0, **B) + (X, K), "fixed", 3)


def job(a):
    s, mode, P, how, k, seeds, off = a
    x, q, out = g.S[s], g.Q[s], []
    for seat in range(6):
        me, ot = g.deal(s, seat)
        mg, og = g.dealg(s, seat)
        for sd in range(off, off + seeds):
            rng = np.random.default_rng([s, seat, sd])
            act = g.days(x, how, k, rng)
            kn = rng.random(q["gv"].shape) < g.KNOWN
            r = g.run(mode, np.array(P, float), *[x[c] for c in g.ARGS], *[q[c] for c in g.GA], me, ot, mg, og,
                      sd * 10 + seat, act, kn)
            d = pd.DataFrame(r[:, [0, 1, 2, 3, 4, 5, 6, 7, 12]],
                             columns=["sk", "sadds", "games", "qual", "gadds", "gpts", "gst", "gx", "stardrops"])
            d["wk"] = x["wd"]
            w = d.groupby("wk").sum()
            w["seat"], w["sd"] = seat, sd
            out.append(w.iloc[1:-1].reset_index())
    w = pd.concat(out)
    w["pts"] = w.sk + w.gpts
    w["adds"] = w.sadds + w.gadds
    w["season"] = s
    return w


def run_all(variants, seasons, seeds):
    L = [(s,) + v + (seeds, 0) for _, v in variants for s in seasons]
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(job, L))
    n = len(seasons)
    return {variants[i][0]: pd.concat(R[i * n:(i + 1) * n]) for i in range(len(variants))}


def stardrops(v):
    """healthy top-9 skater drops per team per season"""
    return v.groupby(["season", "seat", "sd"]).stardrops.sum().mean()


def compare(r, a, b, base="today"):
    e = g.weekly(r[a]) - g.weekly(r[b])
    c = g.ci(e)
    w = 100 * (g.wins(r[a], r[base]) - g.wins(r[b], r[base]))
    seedgroups = [(g.weekly(r[a][r[a].sd % 4 == k]) - g.weekly(r[b][r[b].sd % 4 == k])).mean() for k in range(4)]
    return e, c, w, seedgroups


GRID = [(X, K) for K in (3, 2) for X in (5, 10, 20, 30, 45, 60)]
TUNE, EXAM = [20222023, 20232024, 20242025, 20252026, 20262027], [20192020, 20202021, 20212022]
FROZEN = (10, 2)   # frozen 2027-01-02 after tuning, before the exam (see LOG.md)

if __name__ == "__main__":
    what = sys.argv[1]
    if what == "tune":
        V = [("today", TODAY), ("GM plan", GM)] + [(f"keep X={X} K={K}", keep(X, K)) for X, K in GRID]
        r = run_all(V, TUNE, 8)
        print(f"GM plan: star drops {stardrops(r['GM plan']):.2f}/team-season")
        for nm in r:
            if nm in ("today", "GM plan"):
                continue
            e, c, w, sg = compare(r, nm, "GM plan")
            print(f"{nm:16s} {e.mean():+.2f} ({c[0]:.1f} to {c[1]:.1f}) win {w.mean():+.1f} star drops {stardrops(r[nm]):.2f} "
                  f"adds {r[nm].adds.mean():.1f}", e.groupby(level=0).mean().round(2).to_dict())
    elif what == "exam":
        assert FROZEN is not None, "freeze the choice first"
        V = [("today", TODAY), ("GM plan", GM), ("keep rule", keep(*FROZEN))]
        r = run_all(V, EXAM, 16)
        e, c, w, sg = compare(r, "keep rule", "GM plan")
        e2, c2, w2, _ = compare(r, "GM plan", "today")
        print(f"exam {EXAM}, frozen {FROZEN}")
        print(f"keep rule vs GM plan: {e.mean():+.2f} ({c[0]:.2f} to {c[1]:.2f}), seasons",
              e.groupby(level=0).mean().round(2).to_dict(), f"seed groups {np.round(sg, 2)}, win {w.mean():+.1f}")
        print(f"star drops: keep rule {stardrops(r['keep rule']):.2f}, GM plan {stardrops(r['GM plan']):.2f} per team-season")
        print(f"for scale, GM plan vs today's advice: {e2.mean():+.2f} ({c2[0]:.2f} to {c2[1]:.2f}), win {w2.mean():+.1f}",
              e2.groupby(level=0).mean().round(2).to_dict())
        for nm, v in r.items():
            print(nm, v[["pts", "sk", "gpts", "adds"]].mean().round(1).to_dict())
