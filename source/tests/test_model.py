import json

import numpy as np
import pandas as pd
import pytest

from fmodel import scoring
from fmodel.backtest import skater_backtest, summarize_skaters, goalie_backtest, summarize_goalies
from fmodel.data import normalize_goalie_rows, normalize_skater_rows
from fmodel.model import Params, project_goalies, project_skaters
from fmodel.nhlapi import Client
from fmodel.players import find
from tests.synth import make


@pytest.fixture(scope="module")
def synth():
    return make()


def test_skater_scoring_matches_league_rules():
    # 1 G, 2 A, 1 PPP, 0 SHP, 4 SOG, 3 HIT, 2 BLK = 2 + 2 + 0.5 + 0.4 + 0.3 + 1.0
    assert scoring.skater_points(dict(goals=1, assists=2, ppPoints=1, shPoints=0, shots=4, hits=3, blockedShots=2)) == pytest.approx(6.2)


def test_goalie_scoring_matches_league_rules():
    # win, 2 GA, 30 saves -> 4 - 4 + 6 = 6 ; shutout win 25 saves -> 4 + 5 + 3 = 12 ; OTL 3 GA 27 SV -> 1 - 6 + 5.4
    assert scoring.goalie_points(dict(wins=1, goalsAgainst=2, saves=30)) == pytest.approx(6.0)
    assert scoring.goalie_points(dict(wins=1, goalsAgainst=0, saves=25, shutouts=1)) == pytest.approx(12.0)
    assert scoring.goalie_points(dict(otLosses=1, goalsAgainst=3, saves=27)) == pytest.approx(0.4)


def test_normalize_api_rows():
    summ = [{"playerId": 1, "gameId": 10, "gameDate": "2025-10-10", "skaterFullName": "David Pastrňák",
             "positionCode": "R", "teamAbbrev": "BOS", "opponentTeamAbbrev": "TOR", "homeRoad": "H",
             "goals": 1, "assists": 1, "ppPoints": 1, "shPoints": 0, "shots": 5, "timeOnIcePerGame": 1200}]
    real = [{"playerId": 1, "gameId": 10, "hits": 2, "blockedShots": 1}]
    df = normalize_skater_rows(summ, real, 20252026)
    assert df.loc[0, "fpts"] == pytest.approx(2 + 1 + 0.5 + 0.5 + 0.2 + 0.5)
    g = normalize_goalie_rows([{"playerId": 2, "gameId": 10, "gameDate": "2025-10-10", "goalieFullName": "X",
                                "teamAbbrev": "BOS", "opponentTeamAbbrev": "TOR", "gamesStarted": 1, "wins": 1,
                                "goalsAgainst": 1, "saves": 29, "shotsAgainst": 30, "shutouts": 0, "otLosses": 0}], 20252026)
    assert g.loc[0, "fpts"] == pytest.approx(4 - 2 + 5.8)


def _fake_session(rows_for_window):
    import re
    import urllib.parse as up

    class Resp:
        def __init__(self, data): self.status_code, self._d = 200, data
        def json(self): return self._d

    class Sess:
        headers = {}
        def get(self, url, timeout):
            q = dict(up.parse_qsl(up.urlparse(url).query))
            f = int(re.search(r"franchiseId=(\d+)", q["cayenneExp"]).group(1))
            all_rows, total = rows_for_window(f)
            start, limit = int(q["start"]), int(q["limit"])
            return Resp({"data": all_rows[start:start + limit], "total": total})
    return Sess()


def test_pagination_pages_each_franchise(tmp_path):
    def rows(f):
        r = [{"playerId": i, "gameId": f} for i in range(23)] if f == 6 else []
        return r, len(r)
    c = Client(cache_dir=tmp_path, sleep=0, session=_fake_session(rows))
    out = c.stats_report("skater", "summary", 20252026, page_size=7, workers=1)
    assert [r["playerId"] for r in out] == list(range(23))


def test_cap_raises(tmp_path):
    import pytest
    from fmodel.nhlapi import FetchError
    c = Client(cache_dir=tmp_path, sleep=0, session=_fake_session(lambda f: ([{"playerId": 1, "gameId": 1}], 10000)))
    with pytest.raises(FetchError):
        c.stats_report("skater", "summary", 20252026, workers=1)


def test_no_lookahead(synth):
    sk, gk, tm, P, G = synth
    cutoff = pd.Timestamp("2025-11-15")
    a = project_skaters(sk, cutoff).set_index("playerId")["proj_fpg"]
    sk2 = sk.copy()
    sk2.loc[sk2["date"] >= cutoff, "goals"] += 5  # tamper with the future
    b = project_skaters(sk2, cutoff).set_index("playerId")["proj_fpg"]
    pd.testing.assert_series_equal(a, b)
    ga = project_goalies(gk, tm, cutoff).set_index("playerId")["proj_fp_start"]
    gk2 = gk.copy(); gk2.loc[gk2["date"] >= cutoff, "saves"] += 50
    gb = project_goalies(gk2, tm, cutoff).set_index("playerId")["proj_fp_start"]
    pd.testing.assert_series_equal(ga, gb)


def test_model_beats_season_average_early(synth):
    """After ~10 games, the regressed model should be closer to true talent than the raw average."""
    sk, gk, tm, P, G = synth
    cutoff = pd.Timestamp("2025-10-28")
    pr = project_skaters(sk, cutoff).set_index("playerId")
    truth = P.set_index("playerId")["true_fpg"]
    j = pr.join(truth, how="inner")
    j = j[j["gp"] > 0]
    mae_model = (j["proj_fpg"] - j["true_fpg"]).abs().mean()
    mae_avg = (j["fpg_season"] - j["true_fpg"]).abs().mean()
    assert mae_model < mae_avg * 0.8, (mae_model, mae_avg)


def test_backtest_runs_and_model_wins(synth):
    sk, gk, tm, P, G = synth
    bt = skater_backtest(sk, 20252026, Params())
    s = summarize_skaters(bt, pairs=3000)
    assert set(s.index) == {"model", "model_opp", "season_avg", "last10", "last_season"}
    assert s.loc["model", "mae_per_game"] < s.loc["season_avg", "mae_per_game"]
    assert s.loc["model", "mae_per_game"] < s.loc["last10", "mae_per_game"]
    assert s.loc["model", "pick_better_player_pct"] > 50


def test_goalies(synth):
    sk, gk, tm, P, G = synth
    pr = project_goalies(gk, tm, pd.Timestamp("2025-12-01")).set_index("playerId")
    assert np.isfinite(pr["proj_fp_start"]).all()
    starters = G[G.share == 0.7]["playerId"]
    backups = G[G.share == 0.3]["playerId"]
    assert pr.loc[starters, "start_share"].mean() > pr.loc[backups, "start_share"].mean()
    gb = goalie_backtest(gk, tm, 20252026)
    gs = summarize_goalies(gb)
    assert gs.loc["model", "mae_per_start"] <= gs.loc["last10", "mae_per_start"] * 1.02


def test_name_lookup_accents_and_team():
    t = pd.DataFrame({"name": ["David Pastrňák", "Sebastian Aho", "Sebastian Aho"], "team": ["BOS", "CAR", "NYI"],
                      "last_date": pd.to_datetime(["2026-11-01", "2026-11-01", "2026-10-01"]), "playerId": [1, 2, 3]})
    assert find(t, "David Pastrnak")["playerId"] == 1
    assert find(t, "Sebastian Aho (NYI)")["playerId"] == 3
    assert find(t, "Sebastian Aho")["playerId"] == 2
    assert find(t, "Nobody Here") is None


def test_opponent_index_finds_weak_defence():
    rows = []
    for gid in range(40):
        for opp, pts in (("BAD", 2.0), ("GOOD", 1.0)):
            for pid in range(4):
                rows.append({"date": pd.Timestamp("2026-10-01") + pd.Timedelta(days=gid), "season": 20262027,
                             "gameId": gid * 10 + (opp == "BAD"), "opp": opp, "pos": "C", "fpts": pts, "playerId": pid})
    from fmodel.model import opponent_index, opponent_multiplier
    oi = opponent_index(pd.DataFrame(rows), "2026-12-31", reg_games=20)
    assert oi.loc["BAD", "F"] > 0 > oi.loc["GOOD", "F"]
    assert opponent_multiplier(oi, ["BAD"], "F", 0.5) > 1 > opponent_multiplier(oi, ["GOOD"], "F", 0.5)
    assert opponent_multiplier(oi, ["BAD"], "D", 0.5) == 1.0  # no D data -> neutral
