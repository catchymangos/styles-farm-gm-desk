"""Build replay inputs (data/replay/<season>.npz) from the saved game tables. Rebuilt 2027-01-02; the original builder
was never saved. It reproduces the old files' definitions where they could be checked (see ../LOG.md):

  skaters  pts, dr (dressed), plays (his team as of the week's start plays), seas, gp, last: exact matches on 2022-23.
           ok (healthy): dressed for his team's last game and on a team at the week's start: 99.97% match.
           rate, av: the learned pickup model (pts/gm and the rest-of-season dress share) at each week's start.
  goalies  gp (actual pts on a start day), gn (starts so far), gs (pts/start so far), gh (share of the team's last 10
           games he started), gl (his team plays), gb (model pts/start before the day), gv (pts/start against that
           night's opponent, only on nights he started). gb and gv follow the old meaning, not its exact numbers.

Pickup weights: fitted here on 2022-23 to 2025-26 only (numpy, no scikit-learn), so seasons before 2022-23 are built
with weights that never saw them. Every season, including the tuning seasons, is built with the same weights.

  python research/rd/replay_build.py fit              checkpoints for 2022-23..2025-26 and the weights (a few minutes)
  python research/rd/replay_build.py build 20192020   one season -> data/replay_rd/20192020.npz
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
from fmodel import pickup                       # noqa: E402
from fmodel.cli import load_params              # noqa: E402
from fmodel.config import prev_season           # noqa: E402
from fmodel.model import _norm_pos, project_goalies, team_strength, per_start_points, log5  # noqa: E402

TABLES = SRC / "data" / "tables"
OUT = SRC / "data" / "replay_rd"
WEIGHTS = Path(__file__).resolve().parent / "pickup_params_2022_2026.json"
FIT_SEASONS = (20222023, 20232024, 20242025, 20252026)


def _read(kind, seasons):
    fs = [TABLES / f"{kind}_{s}.csv.gz" for s in seasons]
    return pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in fs if f.exists()], ignore_index=True)


def skaters(season):
    sk = _read("skaters", [prev_season(season, k) for k in range(4, -1, -1)])
    sk["grp"] = sk["pos"].map(_norm_pos)
    return sk


# ------------------------------------------------------------------ weights, numpy versions of pickup.fit
def _ridge(X, y, w, alpha):
    w = w / w.sum() * len(w)
    xm, ym = (X * w[:, None]).sum(0) / w.sum(), (y * w).sum() / w.sum()
    Xc = X - xm
    b = np.linalg.solve(Xc.T @ (Xc * w[:, None]) + alpha * np.eye(X.shape[1]), Xc.T @ (w * (y - ym)))
    return b, ym - xm @ b


def _logit(Z, pos, neg, C):
    """L2 logistic regression on grouped counts (pos and neg weights per row), intercept unpenalized: sklearn's objective."""
    n, k = Z.shape
    A = np.c_[Z, np.ones(n)]
    b = np.zeros(k + 1)
    P = np.r_[np.ones(k) / C, 0.0]
    for _ in range(100):
        p = 1 / (1 + np.exp(-(A @ b)))
        g = A.T @ (pos * (p - 1) + neg * p) + P * b
        H = (A * ((pos + neg) * p * (1 - p))[:, None]).T @ A + np.diag(P)
        step = np.linalg.solve(H, g)
        b -= step
        if np.abs(step).max() < 1e-9:
            break
    return b[:k], b[k]


def fit(d):
    out = {"rate": {}}
    r = d[d["n_ros"] > 0]
    X, y = pickup._rate_design(r), r["pts_ros"] / r["n_ros"] - r["model"]
    w = (r["n_ros"] / (r["n_ros"] + 15) * np.where(r["pool"], 1.0, 0.4)).to_numpy(float)
    for grp in ("F", "D"):
        m = (r["grp"] == grp).to_numpy()
        mu, sd = X[m].mean(), X[m].std().replace(0, 1)
        Z = ((X[m] - mu) / sd).fillna(0).to_numpy(float)
        # sklearn's Ridge does not rescale weights; keep its scale so alpha means the same
        ww = w[m]
        xm, ym = (Z * ww[:, None]).sum(0) / ww.sum(), (y[m].to_numpy() * ww).sum() / ww.sum()
        Zc = Z - xm
        b = np.linalg.solve(Zc.T @ (Zc * ww[:, None]) + 3000 * np.eye(Z.shape[1]), Zc.T @ (ww * (y[m].to_numpy() - ym)))
        out["rate"][grp] = pickup._pack(X.columns, mu, sd, b, ym - xm @ b)
    for k, sfx, least in (("avail_week", "week", 1), ("avail_ros", "ros", 10)):
        t = d[d[f"g_{sfx}"] >= least]
        A = pickup._avail_design(t)
        mu, sd = A.mean(), A.std().replace(0, 1)
        Z = ((A - mu) / sd).to_numpy(float)
        g = t[f"g_{sfx}"].to_numpy(float)
        n = np.minimum(t[f"n_{sfx}"].to_numpy(float), g)
        wt = np.where(t["pool"], 1.0, 0.3)
        b, c = _logit(Z, n * wt, (g - n) * wt, 1.0)
        out[k] = pickup._pack(A.columns, mu, sd, b, c)
    return out


def fit_weights():
    params = load_params()
    parts = []
    for s in FIT_SEASONS:
        parts.append(pickup.checkpoints(skaters(s), params, s))
        print("checkpoints", s, len(parts[-1]), flush=True)
    d = pd.concat(parts, ignore_index=True)
    c = fit(d)
    c["fitted_on"], c["rows"] = list(FIT_SEASONS), len(d)
    WEIGHTS.write_text(json.dumps(c))
    return c


# ------------------------------------------------------------------ one season
def build(season):
    params, coefs = load_params(), json.loads(WEIGHTS.read_text())
    sk = skaters(season)
    cur = sk[sk["season"] == season]
    first = cur["date"].min()
    d0 = first + pd.Timedelta(days=(7 - first.dayofweek) % 7)
    D = int((cur["date"].max() - d0).days) + 1
    W = (D + 6) // 7
    t_of = lambda dt: (dt - d0).dt.days  # noqa: E731
    cur = cur.assign(t=t_of(cur["date"]))

    feats = []
    for k in range(W):
        f = pickup.features(sk, d0 + pd.Timedelta(days=7 * k), params)
        feats.append(f.join(pickup.predict(f, coefs)))
    ids = np.array(sorted(set().union(*[f.index for f in feats])))
    idx = {p: i for i, p in enumerate(ids)}
    n = len(ids)
    rate, seas, av, gp, last = (np.full((n, W), np.nan) for _ in range(5))
    for k, f in enumerate(feats):
        i = f.index.map(idx).to_numpy()
        rate[i, k], av[i, k], seas[i, k], gp[i, k], last[i, k] = f["rate"], f["avail_ros"], f["s0_fpts"], f["gp"], f["s1_fpts"]
    gp = np.nan_to_num(gp)
    grp = (pd.Series(ids).map(cur.groupby("playerId")["grp"].first()) == "D").astype(int).to_numpy()
    names = pd.Series(ids).map(cur.groupby("playerId")["name"].last()).fillna("").astype(str).to_numpy().astype("U24")

    c = cur[cur["playerId"].isin(idx) & (cur["t"] >= 0) & (cur["t"] < D)]
    pts = np.zeros((n, D))
    dr = np.zeros((n, D), bool)
    np.add.at(pts, (c["playerId"].map(idx).to_numpy(), c["t"].to_numpy()), c["fpts"].to_numpy())
    dr[c["playerId"].map(idx).to_numpy(), c["t"].to_numpy()] = True

    tg = cur.drop_duplicates(["team", "gameId"])
    games = {tm: np.sort(x["t"].unique()) for tm, x in tg.groupby("team")}
    g = cur[cur["playerId"].isin(idx)].sort_values(["date", "gameId"])
    plays = np.zeros((n, D), bool)
    ok = np.zeros((n, D), bool)
    for p, x in g.groupby("playerId"):
        i, tt, te = idx[p], x["t"].to_numpy(), x["team"].to_numpy()
        mine = set(tt)
        for t in range(D):
            ws = 7 * (t // 7)
            j = np.searchsorted(tt, ws, side="left") - 1          # team as of the week's start
            if j < 0:
                continue
            plays[i, t] = t in set(games[te[j]])
            j2 = np.searchsorted(tt, t, side="left") - 1          # his team's last game before today
            gl_ = games[te[j2]]
            q = np.searchsorted(gl_, t, side="left")
            ok[i, t] = q >= 1 and gl_[q - 1] in mine
    wd, dow = np.arange(D) // 7, np.arange(D) % 7

    G = goalies(season, d0, D, params)
    out = dict(ids=ids, rate=rate.astype(np.float32), seas=seas.astype(np.float32), av=av.astype(np.float32),
               gp=gp.astype(np.float32), last=last.astype(np.float32), grp=grp, pts=pts.astype(np.float32), dr=dr,
               plays=plays, ok=ok, wd=wd, dow=dow, names=names)
    out.update({f"g_{k}": v.astype(np.float32) for k, v in G.items() if k != "ids"})
    out["g_ids"] = G["ids"]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{season}.npz", **out)
    return out


def goalies(season, d0, D, params):
    gk = _read("goalies", [prev_season(season, k) for k in range(3, -1, -1)])
    tm = _read("teams", [prev_season(season, k) for k in range(3, -1, -1)])
    cg = gk[gk["season"] == season].assign(t=lambda x: (x["date"] - d0).dt.days)
    ct = tm[tm["season"] == season].assign(t=lambda x: (x["date"] - d0).dt.days)
    st = cg[cg["gamesStarted"] > 0]
    gids = np.array(sorted(st["playerId"].unique()))
    gi = {p: j for j, p in enumerate(gids)}
    ng = len(gids)
    gv, gpt, gb, gs, gn, gh, gl = (np.zeros((ng, D)) for _ in range(7))
    team_games = {t: x.sort_values(["date", "gameId"]) for t, x in ct.groupby("team")}
    started = {p: set(x["gameId"]) for p, x in st.groupby("playerId")}
    apps = cg.sort_values(["date", "gameId"])
    for t in range(D):
        day = d0 + pd.Timedelta(days=t)
        pr = project_goalies(gk, tm, day, params)
        ts = team_strength(tm, day, params)
        pr = pr.set_index("playerId") if len(pr) else pr
        past = apps[apps["date"] < day]
        cur_team = past.groupby("playerId")["team"].last()
        sp = st[st["date"] < day].groupby("playerId")["fpts"].agg(["sum", "size"])
        today = st[st["t"] == t].set_index("playerId")
        for p in gids:
            j = gi[p]
            if not len(pr) or p not in pr.index:               # no NHL game in the history window yet: not in the pool
                continue
            team = cur_team.get(p)                             # his team in his last game this season
            if team is not None:
                gl[j, t] = float(((ct["team"] == team) & (ct["t"] == t)).any())
            if p in sp.index:
                gn[j, t], gs[j, t] = sp.loc[p, "size"], sp.loc[p, "sum"] / sp.loc[p, "size"]
            if gn[j, t] > 0 and len(pr) and p in pr.index:
                gb[j, t] = pr.loc[p, "proj_fp_start"]
                tgm = team_games.get(team)
                rec = tgm[tgm["date"] < day].tail(params.start_window) if tgm is not None else None
                if rec is not None and len(rec):
                    gh[j, t] = len(set(rec["gameId"]) & started[p]) / len(rec)
            if p in today.index:
                r = today.loc[p]
                gpt[j, t] = r["fpts"]
                team = r["team"]
                if gn[j, t] > 0 and len(pr) and p in pr.index:
                    q = pr.loc[p]
                    opp = ts["win_pct"].get(r["opp"], 0.5)
                    v = per_start_points(q["sv_proj"], q["sa_pg"], q["win_pct"], opp, q["_lg_otl"], q["_so_cal"])
                    gv[j, t] = max(float(v), 0.01)
    return dict(ids=gids, gv=gv, gp=gpt, gb=gb, gs=gs, gn=gn, gh=gh, gl=gl)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        c = fit_weights()
        print("fitted on", c["fitted_on"], c["rows"], "->", WEIGHTS)
    elif sys.argv[1] == "build":
        for s in sys.argv[2:]:
            o = build(int(s))
            print("built", s, o["pts"].shape, o["g_gv"].shape, flush=True)
