"""Do advanced stats beat the live goalie model at picking the better of two same-night starters? (12-22)

  python research/advanced_goalie_test.py <folder with MoneyPuck shots_<year>.zip for 2020 to 2026>

Shot files: moneypuck.com/data.htm (free for non-commercial use, credit MoneyPuck.com). Goalie and team tables of
2020-21 to 2022-23 are downloaded the first time (fmodel.data.build_season). Every start from 2022-23 on is predicted
with weights fitted on earlier seasons only; ranges are 95% bootstrap intervals over nights.
The last lines print the weights used in dashboard/opponent.py, fitted on the completed seasons.
Results: reports/advanced-stats-2026-12-22.md. Takes about two minutes.
"""
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fmodel.cli import load_params  # noqa: E402
from fmodel.data import build_season  # noqa: E402
from fmodel.model import project_goalies, team_strength  # noqa: E402

YEARS = range(2020, 2027)
CODES = {"S.J": "SJS", "T.B": "TBL", "N.J": "NJD", "L.A": "LAK"}
TEAM = ["xGoal", "goal", "hd", "pk", "shotWasOnGoal"]
GOALIE = ["gsax", "gsax_hd", "gsax_pk"]
LOOKBACK = pd.Timedelta(days=900)


def shots(folder: Path) -> pd.DataFrame:
    parts = []
    for y in YEARS:
        z = zipfile.ZipFile(folder / f"shots_{y}.zip")
        s = pd.read_csv(z.open(z.namelist()[0]), usecols=[
            "game_id", "isPlayoffGame", "team", "xGoal", "goal", "goalieIdForShot", "homeTeamCode", "awayTeamCode",
            "homeSkatersOnIce", "awaySkatersOnIce", "shotWasOnGoal", "shotOnEmptyNet"])
        s = s[(s["isPlayoffGame"] == 0) & (s["shotOnEmptyNet"] == 0)]
        parts.append(s.assign(gameId=y * 1000000 + s["game_id"]))
    s = pd.concat(parts, ignore_index=True)
    home = s["team"] == "HOME"
    s["off"] = pd.Series(np.where(home, s["homeTeamCode"], s["awayTeamCode"])).replace(CODES)
    s["def"] = pd.Series(np.where(home, s["awayTeamCode"], s["homeTeamCode"])).replace(CODES)
    more = np.where(home, s["homeSkatersOnIce"] > s["awaySkatersOnIce"], s["awaySkatersOnIce"] > s["homeSkatersOnIce"])
    high = s["xGoal"] >= 0.2
    s["gsax"] = s["xGoal"] - s["goal"]
    s["hd"], s["pk"] = s["xGoal"] * high, s["xGoal"] * more
    s["gsax_hd"], s["gsax_pk"] = s["gsax"] * high, s["gsax"] * more
    return s


def before(games: pd.DataFrame, key: str, cols: list[str], half_life: float, pull: float, who, when) -> np.ndarray:
    """Per-game averages of `cols` from games before each date, recent ones counting more, pulled to the league mean."""
    mean, hist = games[cols].mean().to_numpy(), {}
    for k, x in games.sort_values("date").groupby(key):
        total, n, out = np.zeros(len(cols)), 0.0, []
        for r in x[cols].to_numpy(float):
            total, n = total * 0.5 ** (1 / half_life) + r, n * 0.5 ** (1 / half_life) + 1
            out.append((total + mean * pull) / (n + pull))
        hist[k] = (x["date"].sort_values().to_numpy(), np.array(out))
    rows = []
    for k, d in zip(who, when):
        i = np.searchsorted(hist[k][0], np.datetime64(d)) - 1 if k in hist else -1
        rows.append(hist[k][1][i] if i >= 0 else mean)
    return np.array(rows)


def _day(args):
    gk, tm, d, params = args
    n = gk[(gk["date"] == d) & (gk["gamesStarted"] == 1)][["playerId", "team", "opp", "home", "fpts", "season", "date"]]
    pr = project_goalies(gk[gk["date"] < d], tm, d, params)
    n = n.merge(pr[["playerId", "proj_fp_start"]], on="playerId")
    return n.assign(opp_win=n["opp"].map(team_strength(tm, d, params)["win_pct"]).fillna(0.5))


def starts(folder: Path) -> tuple[pd.DataFrame, dict]:
    seasons = [build_season(y * 10001 + 1) for y in YEARS]
    gk, tm, sk = (pd.concat([s[k] for s in seasons], ignore_index=True) for k in ("goalies", "teams", "skaters"))
    where = sk.drop_duplicates(["gameId", "team"])
    gk = gk.merge(where[["gameId", "team", "home"]], on=["gameId", "team"])
    gk["home"] = (gk["home"] == "H").astype(float)
    days = sorted(gk.loc[gk["season"] >= 20212022, "date"].unique())
    jobs = ((gk[(gk["date"] >= d - LOOKBACK) & (gk["date"] <= d)], tm[(tm["date"] >= d - LOOKBACK) & (tm["date"] < d)],
             d, load_params()) for d in map(pd.Timestamp, days))
    with ProcessPoolExecutor(4) as ex:
        d = pd.concat(ex.map(_day, jobs, chunksize=8), ignore_index=True)
    s, date = shots(folder), where.set_index("gameId")["date"].groupby(level=0).first()
    team = s.groupby(["gameId", "off", "def"])[TEAM].sum().reset_index()
    goalie = s[s["goalieIdForShot"] > 0].groupby(["gameId", "goalieIdForShot"])[GOALIE].sum().reset_index()
    team, goalie = (x.assign(date=x["gameId"].map(date)).dropna(subset="date") for x in (team, goalie))
    for name, key, side in (("opp_makes", "off", "opp"), ("opp_allows", "def", "opp"), ("own_makes", "off", "team"), ("own_allows", "def", "team")):
        d[[f"{name}_{c}" for c in TEAM]] = before(team, key, TEAM, 20, 8, d[side], d["date"])
    d[GOALIE] = before(goalie, "goalieIdForShot", GOALIE, 100, 25, d["playerId"], d["date"])
    opp = lambda *c: [f"opp_{k}_{x}" for x in c for k in ("makes", "allows")]  # noqa: E731
    return d, {
        "home ice": ["home"], "opponent win %, home": ["opp_win", "home"], "opponent goals, home": opp("goal") + ["home"],
        "opponent xG, home": opp("xGoal") + ["home"], "opponent goals + xG, home": opp("goal", "xGoal") + ["home"],
        "own + opponent xG, home": opp("xGoal") + ["own_makes_xGoal", "own_allows_xGoal", "home"],
        "GSAx": ["gsax"], "GSAx, high danger, short-handed": GOALIE}


def predict(d: pd.DataFrame, sets: dict) -> pd.DataFrame:
    from sklearn.linear_model import RidgeCV
    seasons = sorted(d["season"].unique())
    d["live model"] = d["proj_fp_start"]
    for name, cols in sets.items():
        cols = ["proj_fp_start"] + cols
        for s in seasons[1:]:
            tr, te = d[d["season"] < s], d["season"] == s
            m, sd = tr[cols].mean(), tr[cols].std()
            f = RidgeCV(np.logspace(0, 4, 9)).fit((tr[cols] - m) / sd, tr["fpts"])
            d.loc[te, name] = f.predict((d.loc[te, cols] - m) / sd)
    return d[d["season"] > seasons[0]]


def weights(d: pd.DataFrame, cols: list[str]) -> dict:
    """Plain least squares weights on every completed season (all but the last one in `d`)."""
    t = d[d["season"] < d["season"].max()]
    w = np.linalg.lstsq(np.c_[np.ones(len(t)), t[["proj_fp_start"] + cols]], t["fpts"], rcond=None)[0]
    return {k: round(float(v), 2) for k, v in zip(["base", "model"] + cols, w)}


def pairs(d: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    rows = []
    for _, q in d.groupby("date"):
        y = q["fpts"].to_numpy()
        i, j = np.triu_indices(len(q), 1)
        k = y[i] != y[j]
        i, j = i[k], j[k]
        rows.append([len(i)] + [(np.sign(v[i] - v[j]) * np.sign(y[i] - y[j]) + 1).sum() / 2 for v in (q[m].to_numpy() for m in methods)])
    n = np.array(rows, float)
    boot = np.random.default_rng(0).multinomial(len(n), np.full(len(n), 1 / len(n)), 2000) @ n
    pct, b = 100 * n.sum(0)[1:] / n.sum(0)[0], 100 * boot[:, 1:] / boot[:, :1]
    low, high = np.percentile(b - b[:, :1], [2.5, 97.5], axis=0)
    return pd.DataFrame({"picks right %": pct, "vs live": pct - pct[0], "low": low, "high": high}, index=methods).round(2)


if __name__ == "__main__":
    d, sets = starts(Path(sys.argv[1]))
    fitted = weights(d, sets["opponent goals, home"])
    d = predict(d, sets)
    for label, x in (("2022-23 to 2024-25", d[d["season"] <= 20242025]), ("2025-26 and 2026-27", d[d["season"] >= 20252026]), ("all", d)):
        print(f"\n{label}: {len(x)} starts\n{pairs(x, ['live model'] + list(sets)).to_string()}")
    print("\nweights:", fitted)
