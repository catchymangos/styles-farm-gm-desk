"""Simulated seasons with known true talent, for testing the model."""
import numpy as np
import pandas as pd

from fmodel.scoring import goalie_points, skater_points

TEAMS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


def make(seasons=(20242025, 20252026), n_per_team=14, games=60, seed=1):
    rng = np.random.default_rng(seed)
    players = []
    pid = 1000
    for t in TEAMS:
        for i in range(n_per_team):
            d = i >= 9
            toi = rng.uniform(17, 25) if d else rng.uniform(11, 20)
            players.append(dict(
                playerId=pid, name=f"Player {pid}", pos="D" if d else "C", team=t, toi=toi,
                shots60=rng.uniform(3, 6) if d else rng.uniform(5, 11),
                sh=rng.uniform(0.03, 0.06) if d else rng.uniform(0.07, 0.15),
                ast60=rng.uniform(0.6, 1.4) if d else rng.uniform(0.8, 2.0),
                pp60=rng.uniform(0.2, 0.8), hits60=rng.uniform(1, 8), blk60=rng.uniform(3, 8) if d else rng.uniform(0.5, 2.5)))
            pid += 1
    P = pd.DataFrame(players)
    goalies = [dict(playerId=9000 + i, name=f"Goalie {i}", team=t, sv=rng.uniform(0.895, 0.92), share=0.7 if i % 2 == 0 else 0.3)
               for i, t in enumerate(np.repeat(TEAMS, 2))]
    G = pd.DataFrame(goalies)
    sk_rows, g_rows = [], []
    gid = 1
    for s in seasons:
        start = pd.Timestamp(f"{str(s)[:4]}-10-08")
        for gday in range(games):
            day = start + pd.Timedelta(days=2 * gday)
            order = rng.permutation(TEAMS)
            for a, b in zip(order[::2], order[1::2]):
                gid += 1
                ga = {}
                for t, o in ((a, b), (b, a)):
                    sa = rng.poisson(29)
                    tg = G[G.team == t]
                    gl = tg.iloc[0] if rng.random() < tg.iloc[0].share else tg.iloc[1]
                    gaa = rng.binomial(sa, 1 - gl.sv)
                    ga[t] = (gl, sa, gaa, o)
                for t, (gl, sa, gaa, o) in ga.items():
                    gf = ga[o][2]
                    win = int(gf > gaa)
                    if gf == gaa:
                        win = int(rng.random() < 0.5)
                    otl = int(not win and abs(gf - gaa) <= 1 and rng.random() < 0.3)
                    g_rows.append(dict(season=s, gameId=gid, date=day, playerId=gl.playerId, name=gl["name"], team=t, opp=o,
                                       gamesStarted=1, wins=win, losses=int(not win and not otl), otLosses=otl,
                                       goalsAgainst=gaa, saves=sa - gaa, shotsAgainst=sa, shutouts=int(gaa == 0)))
                    for _, p in P[P.team == t].iterrows():
                        if rng.random() < 0.05:
                            continue  # scratched / injured
                        m = max(rng.normal(p.toi, 2), 5) / 60
                        shots = rng.poisson(p.shots60 * m)
                        sk_rows.append(dict(season=s, gameId=gid, date=day, playerId=p.playerId, name=p["name"], pos=p.pos,
                                            team=t, opp=o, home="H", goals=rng.binomial(shots, p.sh), assists=rng.poisson(p.ast60 * m),
                                            ppPoints=rng.poisson(p.pp60 * m), shPoints=rng.poisson(0.02 * m), shots=shots,
                                            toi=m * 3600, hits=rng.poisson(p.hits60 * m), blockedShots=rng.poisson(p.blk60 * m),
                                            has_realtime=True))
    sk = pd.DataFrame(sk_rows)
    sk["fpts"] = skater_points(sk)
    gk = pd.DataFrame(g_rows)
    gk["fpts"] = goalie_points(gk)
    from fmodel.data import team_games
    tm = team_games(gk)
    # true per-game fantasy value
    P["true_fpg"] = (P.toi / 60) * (2 * P.shots60 * P.sh + P.ast60 + 0.5 * P.pp60 + 0.5 * 0.02 + 0.1 * P.shots60 + 0.1 * P.hits60 + 0.5 * P.blk60)
    return sk, gk, tm, P, G
