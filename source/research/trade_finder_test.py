"""Does the page's trade rule win points? Replay of the trade finder on past seasons (12-25). Compact research code.

  python research/trade_finder_test.py            the page's rule, every team holding four goalies (4 minutes, four cores)
  python research/trade_finder_test.py goalies    rivals hold two or three goalies, as in the real league, and "careful"
                                                  is replaced by "only deals that give a goalie and get a skater"

Bar, set before the first run: up to three accepted deals must add 1.0+ actual lineup points a week, the whole 95% range
above zero, and be positive in at least four of five seasons. No setting was tuned; the rule is the one in search.py.

Six teams (11 F, 7 D, 4 G each) are dealt from what a manager would have ranked at that date. My team first makes its free
agent upgrades (10+ points, up to six), as the page assumes. Then the best offer is taken, up to three in a row: 1-for-1 or
2-for-1, +10 rest-of-season lineup points for me by the model, no loss for me at season pts/gm, no loss for them by the model
or at season pts/gm, a headliner within 0.25 in a 2-for-1. "careful" adds: no loss for them when last season counts too.
Scored on what happened next: real lineup points to the end of the season with the deals against without, rosters then fixed.
Limits: every offer is accepted; goalies who share an NHL team are not linked; rosters are simulated.
"""
import os; os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from numba import njit
DATA = Path(__file__).resolve().parent.parent / "data" / "replay"
WEEKS = (6, 10, 14)


@njit(cache=True)
def score(ids, m, V, P, grp):
    """Expected lineup points: V value a night (goalies: per start), P chance of a start (skaters 1), 0 when idle."""
    T = V.shape[1]; tot = 0.
    f = np.empty(24); d = np.empty(24); g = np.empty(8); p = np.empty(8)
    for t in range(T):
        a = b = c = 0
        for q in range(m):
            i = ids[q]; v = V[i, t]
            if v <= 0: continue
            if grp[i] == 0: f[a] = v; a += 1
            elif grp[i] == 1: d[b] = v; b += 1
            else: g[c] = v; p[c] = P[i, t]; c += 1
        x = 0.
        if a > 9: f[:a].sort(); x = f[a - 10]; tot += f[a - 9:a].sum()
        else: tot += f[:a].sum()
        y = 0.
        if b > 5: d[:b].sort(); y = d[b - 6]; tot += d[b - 5:b].sum()
        else: tot += d[:b].sum()
        tot += max(x, y)
        if c:
            p1 = 1.; p2 = 0.
            for q in np.argsort(-g[:c]):
                tot += g[q] * p[q] * (p1 + p2); p2 = p2 * (1 - p[q]) + p1 * p[q]; p1 *= 1 - p[q]
    return tot


@njit(cache=True)
def swap(ro, m, out1, out2, inn, buf):
    k = 0
    for q in range(m):
        if ro[q] != out1 and ro[q] != out2: buf[k] = ro[q]; k += 1
    if inn >= 0: buf[k] = inn; k += 1
    return k


@njit(cache=True)
def best(own, V, S, L, P, grp, rate, seas, fa, careful, gonly):
    """Best legal offer for team 0: (gain, give1, give2, get, fill, their cut)."""
    n = len(own); me = np.where(own == 0)[0]; m = len(me); buf = np.empty(30, np.int64); b2 = np.empty(30, np.int64)
    sm = score(me, m, V, P, grp); sp = score(me, m, S, P, grp); worth = np.zeros(n)
    for i in range(n): worth[i] = (V[i] * P[i]).sum()
    res = (0., -1, -1, -1, -1, -1); bg = 10.
    myg = 0
    for i in me: myg += grp[i] == 2
    for t in range(1, 6):
        th = np.where(own == t)[0]; h = len(th); tg = 0
        for i in th: tg += grp[i] == 2
        s0 = score(th, h, V, P, grp); s1 = score(th, h, S, P, grp); s2 = score(th, h, L, P, grp)
        for x in th:
            k = swap(me, m, -1, -1, x, buf)
            free = score(buf, k, V, P, grp) - sm
            if free < bg: continue
            for a in range(m):
                for b in range(-1, a):
                    i = me[a]; j = me[b] if b >= 0 else -1
                    if b >= 0:
                        ok = (rate[i] >= rate[x] - .25 and seas[i] >= seas[x] - .25) or (rate[j] >= rate[x] - .25 and seas[j] >= seas[x] - .25)
                        if not ok: continue
                    gg = (grp[i] == 2) + (j >= 0 and grp[j] == 2); xg = grp[x] == 2
                    if gonly and (gg == 0 or xg): continue
                    if myg - gg + xg < 2 or myg - gg + xg > 4 or tg + gg - xg > 4 or tg + gg - xg < 2: continue
                    fill = -1
                    if j < 0:
                        k = swap(me, m, i, -2, x, buf); g = score(buf, k, V, P, grp) - sm
                    else:
                        k = swap(me, m, i, j, x, buf); g = -1e9
                        for f in fa:
                            buf[k] = f; q = score(buf, k + 1, V, P, grp) - sm
                            if q > g: g = q; fill = f
                        buf[k] = fill; k += 1
                    if g <= bg: continue
                    if score(buf, k, S, P, grp) < sp: continue
                    k = swap(th, h, x, -2, i, b2); cut = -1
                    if j >= 0:
                        b2[k] = j; k += 1; w = 1e9
                        for q in range(k):
                            if worth[b2[q]] < w: w = worth[b2[q]]; cut = b2[q]
                        z = 0
                        for q in range(k):
                            if b2[q] != cut: b2[z] = b2[q]; z += 1
                        k = z
                    if score(b2, k, V, P, grp) < s0 or score(b2, k, S, P, grp) < s1: continue
                    if careful and score(b2, k, L, P, grp) < s2: continue
                    bg = g; res = (g, i, j, x, fill, cut)
    return res


def real(z, sk, go, t0):
    """Points the roster really scored from day t0: skaters who dressed, best rate first; the best two goalies who started."""
    g, r = z["grp"][sk], np.nan_to_num(z["rate"][sk]); tot = 0.
    for d in range(t0, len(z["wd"])):
        i = np.where(z["dr"][sk, d] & z["plays"][sk, d])[0]; i = i[np.argsort(-r[i, z["wd"][d]])]; f = q = u = 0
        for j in i:
            if g[j] == 0 and f < 9: f += 1
            elif g[j] == 1 and q < 5: q += 1
            elif u == 0: u = 1
            else: continue
            tot += z["pts"][sk[j], d]
        v = np.nan_to_num(z["g_gv"][go, d]); o = [j for j in np.argsort(-v)[:2] if v[j] > 0]
        tot += np.nan_to_num(z["g_gp"][go[o], d]).sum() if o else 0.
    return tot


def job(a):
    s, k, seat, careful, few = a; z = np.load(DATA / f"{s}.npz"); z = {c: z[c] for c in z.files}
    if k >= z["rate"].shape[1] - 2: return []
    t = int(np.argmax(z["wd"] >= k)); n = len(z["grp"]); G = z["g_gb"].shape[0]; N = lambda x: np.nan_to_num(x.astype(float))
    ra, se, la, gp = N(z["rate"][:, k]), N(z["seas"][:, k]), N(z["last"][:, k]), z["gp"][:, k]; av = np.nan_to_num(z["av"][:, k].astype(float), nan=.8)
    ok = z["ok"][:, t] & (gp >= 10); bl = np.where(la > 0, (se * gp + 40 * la) / (gp + 40), se); view = np.where(la > 0, (se * gp + 20 * la) / (gp + 20), se)
    gb, gs, gn, gh = (N(z[c][:, t]) for c in ("g_gb", "g_gs", "g_gn", "g_gh")); gok = gn >= 5
    grp = np.r_[z["grp"], np.full(G, 2)].astype(np.int64); pl = z["plays"][:, t:].astype(float); gl = (N(z["g_gl"][:, t:]) > 0).astype(float); T = pl.shape[1]
    mat = lambda sk, go: np.ascontiguousarray(np.vstack([(sk * av)[:, None] * pl, np.maximum(go, 0)[:, None] * gl]))
    V, S, L = mat(ra, gb), mat(se, gs), mat(bl, gb * .5 + gs * .5)
    P = np.ascontiguousarray(np.vstack([np.ones((n, T)), np.clip(gh, 0, .95)[:, None] * gl]))
    rate, seas = np.r_[ra, gb], np.r_[se, gs]; own = np.full(n + G, -1, np.int64); good = np.r_[ok, gok]
    rank = np.r_[view, np.maximum(gs * .5 + gb * .5, 0) * gh]
    for gr, m in ((0, 66), (1, 42), (2, 24)):
        for i, j in enumerate(np.argsort(-np.where(good & (grp == gr), rank, -9))[:m]):
            r, p = divmod(i, 6); own[j] = p if r % 2 == 0 else 5 - p
    if few:    # each rival keeps his best two or three goalies
        for p in range(6):
            if p != seat:
                j = np.where((own == p) & (grp == 2))[0]; own[j[np.argsort(-rank[j])][2 + p % 2:]] = -1
    own = np.where(own == seat, 0, np.where(own == 0, seat, own))
    worth = (V * P).sum(1); sc = lambda ids: score(np.array(ids, np.int64), len(ids), V, P, grp)
    for _ in range(6):    # free-agent upgrades first, as the page's plan does (skater for skater, goalie for goalie)
        me = np.where(own == 0)[0]; b0 = sc(me); top = (10., -1, -1)
        for gr in (0, 1, 2):
            c = np.where((own < 0) & good & (grp == gr))[0]; c = c[np.argsort(-worth[c])][:3]; mine = me[grp[me] == gr]; mine = mine[np.argsort(worth[mine])][:3]
            for a_ in c:
                for d in mine:
                    if seas[a_] < seas[d] - .25: continue
                    g = sc([i for i in me if i != d] + [a_]) - b0
                    if g > top[0]: top = (g, a_, d)
        if top[1] < 0: break
        own[top[2]] = -1; own[top[1]] = 0
    split = lambda: (np.where((own == 0) & (grp < 2))[0], np.where((own == 0) & (grp == 2))[0] - n)
    base = real(z, *split(), t); wk = T / 7; out = []; exp = 0.
    for step in (1, 2, 3):
        c = np.where((own < 0) & good & (grp < 2))[0]; fa = c[np.argsort(-worth[c])][:3]
        g, i, j, x, fill, cut = best(own, V, S, L, P, grp, rate, seas, fa, careful and not few, careful and few)
        if x < 0:
            out.append((s, k, seat, careful, step, 0, exp / wk, out[-1][7] if out else 0., "")); continue
        rival = own[x]; own[x] = 0; own[i] = rival
        if j >= 0: own[j] = rival; own[fill] = 0
        if cut >= 0: own[cut] = -1
        exp += g; kind = "G for skater" if grp[x] < 2 and (grp[i] == 2 or (j >= 0 and grp[j] == 2)) else "other"
        out.append((s, k, seat, careful, step, 1, exp / wk, (real(z, *split(), t) - base) / wk, kind))
    return out


if __name__ == "__main__":
    seasons = [int(p.stem) for p in sorted(DATA.glob("*.npz"))]
    few = 'goalies' in sys.argv
    J = [(s, k, seat, c, few) for s in seasons for k in WEEKS for seat in range(6) for c in (False, True)]
    job(J[0])    # compile once
    with ProcessPoolExecutor(4) as ex: R = [r for x in ex.map(job, J, chunksize=3) for r in x]
    d = pd.DataFrame(R, columns="season week seat careful step made exp act kind".split()); rng = np.random.default_rng(0)
    for c, x in d.groupby("careful"):
        for st in (1, 3):
            q = x[x.step == st]; w = q.groupby(["season", "week"]).act.mean().to_numpy(); i = rng.integers(0, len(w), (5000, len(w)))
            lo, hi = np.percentile(w[i].mean(1), [2.5, 97.5])
            print(("goalie for skater only" if few else "careful") if c else "page rule", f"up to {st}: expected {q.exp.mean():+.2f}, actual {q.act.mean():+.2f} ({lo:.2f} to {hi:.2f}) a week, ahead {np.mean(q.act > 0):.0%},",
                  "by season", q.groupby("season").act.mean().round(2).to_dict())
        f = x[(x.step == 1) & (x.made == 1)]; print("   deals made", int(x.made.sum()), "of", len(x), "| first deal by kind", f.groupby("kind").act.agg(["mean", "size"]).round(2).to_dict("index"))
