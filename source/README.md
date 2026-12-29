# Styles Farm fantasy model

A tested, reproducible projection model for Sameer's ESPN points league
(G 2, A 1, PPP 0.5, SHP 0.5, SOG 0.1, HIT 0.1, BLK 0.5; goalies W 4, GA -2,
SV 0.2, SO 3, OTL 1). It answers keep/drop, start/sit, waiver and trade
questions from NHL game data, not opinions.

## What the model does

**Skaters.** Each stat is a rate per minute of ice time, built from every past
game with time decay (older games count less) and pulled toward the F or D
league average by a fixed amount of "average" ice time. Small samples are
pulled more, big samples barely at all. Goals = shots x shooting %, with
shooting % regressed toward the position norm, so a hot shooting streak is not
projected to continue. Ice time is projected with a short memory so promotions
and demotions show up within a couple of weeks. Points per game = league
weights x projected rates x projected minutes. Weekly and rest-of-season totals
multiply by real team games left and by the chance he dresses (learned layer below).

**Learned layer (2026-12-22, `fmodel/pickup.py`).** The skater projection above is the starting point. A ridge
regression fitted on 2020-21 to 2025-26 turns it, this season, the last two seasons and four recency averages into
`proj_fpg`; a logistic regression forecasts the share of team games he will dress for (`avail_week` for the next 7
days, `avail_ros` for the rest of the season). Weights are in `reports/pickup_params.json`. Refit after each season:
`python -m fmodel.pickup --fit` (needs scikit-learn). Held-out test: `python -m fmodel.pickup --test`, results in
`reports/pickup-model-2026-12-22.md`. Without the weights file the older `stack.py` weights are used.

**Breakout watch (2026-12-22, `fmodel/breakout.py`).** Chance that a skater beats his season average by 0.5+ pts/gm over
the next 28 days, with the reasons (ice time, power-play share, shot attempts, model gap). Shown on the Moves tab; it does
not change projections or add/drop calls. Refit each season: `python -m fmodel.breakout --fit`. Test and what failed:
`reports/breakout-watch-2026-12-22.md`.

**Goalies.** Points per start = 4 P(win) + 1 P(OTL) - 2 GA + 0.2 saves + 3 P(SO),
using the team's regressed shots against and win rate, and the goalie's save %
regressed heavily toward league average (save % is noisy).

**Goalie starts (2026-12-29, `fmodel/goalies.py`).** The share of team games a goalie will start is learned from every season since
2013-14: `share_week` for the next 7 days, `share_ros` for the rest of the season. `start_share` is still the plain share of the last
10. Weights are in `reports/goalie_params.json`; refit after each season with `python -m fmodel.goalies --fit` (needs scikit-learn).
Without the weights file the plain share is used. Test: `reports/goalie-starts-2026-12-29.md`.

**Flags.** SELL-HIGH / BUY-LOW when goals are 2.5+ above/below what his shots and
true shooting % predict (z >= 1.5); ROLE UP / DOWN when TOI moved 2+ minutes
from last season; goalie save % vs true-talent estimate.

**Tuning and testing.** Parameters are chosen on the 2024-25 season, then
tested out-of-sample on 2025-26 and 2026-27 week by week, against season
average, last-10 average and last-season average. See `reports/backtest.md`.

## Setup

Needs Python 3.11+, `pandas`, `requests`, `tabulate` (and `pytest` for tests).
Data comes from `api.nhle.com` and `api-web.nhle.com` and is cached in `data/`.

```
pip install pandas requests tabulate pytest
python -m pytest -q          # unit + simulated-season tests
python -m fmodel fetch       # download 4 seasons of game data
python -m fmodel backtest    # tune + backtest, writes reports/backtest.md
```

## Daily use

Edit `roster.toml` when your roster changes (and paste other teams' players
into `TAKEN` so free-agent lists skip them).

```
python -m fmodel roster --refresh                 # your team: pts/gm, this week, rest of season, flags
python -m fmodel players --pos D --sort week      # best free-agent D for this week's schedule
python -m fmodel players --pos F --sort ros       # best free-agent F rest of season
python -m fmodel players --pos G --sort week      # streaming goalies
python -m fmodel compare "Colton Parayko" "Jake Sanderson"
python -m fmodel trade --give "Nazem Kadri,Colton Parayko" --get "Jake Guentzel"
```

Add `--out reports/<name>.md` to save any report. Add `--date YYYY-MM-DD` to
run as of another day. Ambiguous names: `"Sebastian Aho (CAR)"`.

## Known limits

- No injury feed: availability is inferred from recent games dressed, so a
  player just back from injury is under-projected for a week or two, and a
  player just hurt is over-projected until he misses games.
- ESPN ownership is not reachable, so free-agent lists need the TAKEN list or
  a check in ESPN.
- Opponent strength is used for goalies only; skater projections ignore it.
- Daily lineup crunch (more than 9 F playing on one night) is not modelled.
