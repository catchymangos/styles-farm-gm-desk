import pandas as pd

from fmodel import lines

HOME, AWAY = list(range(1, 8)), list(range(11, 18))


def test_shared_ice_counts_5v5_and_power_play_and_ignores_goalies():
    s = [(p, "AAA", 1, 0, 100) for p in HOME[:5]] + [(99, "AAA", 1, 0, 100)]
    s += [(p, "BBB", 1, 0, 100) for p in AWAY[:4]] + [(AWAY[4], "BBB", 1, 0, 60)] + [(98, "BBB", 1, 0, 100)]
    d = pd.DataFrame(lines.shared_ice(1, s, set(HOME + AWAY)), columns=["g", "team", "p1", "p2", "ev", "pp"])
    r = d[(d.p1 == 1) & (d.p2 == 2)].iloc[0]
    assert (r.ev, r.pp) == (60, 40)
    assert d[d.team == "BBB"]["pp"].sum() == 0
    assert not {98, 99} & set(d.p1)


def test_report_reads_both_row_colours():
    row = '<tr class="{}"><td>{}</td><td>1</td><td>{} / 1:00</td><td>{} / 1:00</td><td>00:30</td></tr>'
    t = '<td class="playerHeading + border" colspan="8">19 DOE, JO</td>' + row.format("oddColor", 1, "0:10", "0:40") + row.format("\tevenColor", 2, "2:00", "2:30")
    assert lines.parse_report(t, {19: 7}) == [(7, 1, 10, 40), (7, 1, 120, 150)]


def _season(promote_from):
    pl = pd.DataFrame({"grp": "F", "team": "AAA", "p_goals": [.1, .1, .5, .5, .5, .5], "p_assists": .2, "p_ppPoints": .1}, index=range(1, 7))
    own, mates = [], []
    for g in range(12):
        day, up = pd.Timestamp("2026-10-01") + pd.Timedelta(days=g), g >= promote_from
        for p in range(1, 7):
            own.append((g, "AAA", p, 600, (200 if up else 40) if p == 1 else 200, day, 240))
        for m in range(2, 7):
            mates.append((g, day, 1, m, 200, (200 if m > 2 else 0) if up else (40 if m == 2 else 0)))
    return (pd.DataFrame(mates, columns=["gameId", "date", "p", "m", "ev", "pp"]),
            pd.DataFrame(own, columns=["gameId", "team", "p", "ev", "pp", "date", "team_pp"]), pl)


def test_promotion_flag_uses_only_games_before_the_date():
    c = pd.DataFrame({"date": pd.to_datetime([]), "team": [], "coach": []})
    m, o, pl = _season(promote_from=9)
    assert lines.changes(m, o, c, pl, "2026-10-13").loc[1, "pp_promoted"] == 1
    assert lines.changes(m, o, c, pl, "2026-10-10")["pp_promoted"].sum() == 0
    assert lines.changes(m, o, c, pl, "2026-10-13")["pp_promoted"].sum() == 1


def test_new_coach_skips_one_night_stand_ins():
    day = pd.date_range("2026-10-01", periods=10)
    c = lambda names: pd.DataFrame({"date": day, "team": "AAA", "coach": names})  # noqa: E731
    assert lines.new_coaches(c(["A"] * 7 + ["B"] * 3), pd.Timestamp("2026-10-11")) == {"AAA": 3}
    assert lines.new_coaches(c(["A"] * 9 + ["B"]), pd.Timestamp("2026-10-11")) == {}
    assert lines.new_coaches(c(["A"] * 7 + ["B"] + ["A"] * 2), pd.Timestamp("2026-10-11")) == {}
