"""Check the week view's goalie start chances: rates learned on 2025-26, scored on 2026-27, up to 4 team games ahead."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
import starts  # noqa: E402

frames = []
for s in ("20252026", "20262027"):
    g = pd.read_csv(ROOT / "data" / "tables" / f"goalies_{s}.csv.gz")
    frames.append(g[g.gamesStarted == 1])
rates = starts.start_rates(frames[0])
rows = []
for _, x in frames[1].sort_values("date").groupby("team"):
    ids, days = x.playerId.tolist(), pd.to_datetime(x.date).tolist()
    gap = [None] + [(b - a).days for a, b in zip(days, days[1:])] + [None]
    for i in range(10, len(ids) - 3):
        top = pd.Series(ids[i - 10:i]).value_counts()
        spots = [starts.spot(gap[j], gap[j + 1]) for j in range(i, i + 4)]
        for pid in top.index[:2]:
            ps = starts.chain(top[pid] / 10, float(ids[i - 1] == pid), spots, [None] * 4, rates)
            rows += [(h + 1, p, top[pid] / 10, ids[i + h] == pid) for h, p in enumerate(ps)]
r = pd.DataFrame(rows, columns=["ahead", "p", "share", "started"])
r["brier"], r["brier_share"] = (r.p - r.started) ** 2, (r.share - r.started) ** 2
print(r.groupby("ahead")[["brier", "brier_share"]].mean().round(3).to_string())
print(r.groupby(pd.cut(r.p, [0, .1, .3, .5, .7, .9, 1])).agg(said=("p", "mean"), started=("started", "mean"), n=("p", "size")).round(2).to_string())
