import numpy as np
import pandas as pd

from fmodel import adapt


def _games():
    # two weeks; player 1 plays both of team A's week-1 games, player 2 one of them
    rows = [(1, "A", 10, "2025-10-07", 3.0), (2, "A", 10, "2025-10-07", 1.0), (1, "A", 11, "2025-10-09", 2.0),
            (1, "A", 12, "2025-10-14", 4.0), (2, "A", 12, "2025-10-14", 5.0)]
    d = pd.DataFrame(rows, columns=["playerId", "team", "gameId", "date", "fpts"])
    return d.assign(date=pd.to_datetime(d["date"]), season=20252026)


def test_running_totals_only_count_finished_weeks():
    players, pts, gp, teams, games = adapt.running_totals(_games(), 20252026)
    one, two = players.get_loc(1), players.get_loc(2)
    assert pts[one, :3].tolist() == [0, 5, 9] and pts[two, :3].tolist() == [0, 1, 6]
    assert gp[one, :3].tolist() == [0, 2, 3] and gp[two, :3].tolist() == [0, 1, 2]
    assert games[teams.get_loc("A"), :3].tolist() == [0, 2, 3]


def test_logit_update_moves_toward_new_results_but_is_held_by_the_past():
    z, start = np.ones((50, 1)), np.array([0.0])
    n, g, w = np.full(50, 9.0), np.full(50, 10.0), np.ones(50)
    loose = adapt._logit_update(z, n, g, w, start, np.eye(1) * 1e-6)
    tight = adapt._logit_update(z, n, g, w, start, np.eye(1) * 1e6)
    assert abs(adapt._sig(loose[0]) - 0.9) < 1e-6
    assert abs(adapt._sig(tight[0]) - 0.5) < 0.01


def test_verdict_needs_a_gain_that_is_big_and_certain():
    row = lambda gain, low: pd.Series([70.0, gain, low, gain + 1], index=["picks right %", "vs live model", "low", "high"])  # noqa: E731
    assert adapt.verdict(row(0.8, 0.3)) == "switch"
    assert adapt.verdict(row(0.8, -0.1)) != "switch"
    assert adapt.verdict(row(0.1, 0.05)) != "switch"
