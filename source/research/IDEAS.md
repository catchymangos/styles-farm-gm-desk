# Styles Farm R&D: ranked ideas

Updated 2027-01-02. Gains are points a week against the current GM plan (core of 15, 3 visits), with my honest range.
The bar: +2 a week, whole 95% range above zero, a gain in most seasons, then paper weeks beside the live plan.
Nothing goes live without Sameer's OK.

## Step zero (before any exam)
Not an idea with points of its own; every test below depends on it.
1. Done 2027-01-02: `rd/replay_build.py` rebuilds the replay data. Only 2019-20 to 2021-22 could be built (no older
   skater tables, NHL site blocked here), and they have now been used for one exam.
2. Pool 16+ seeds per version and put seed spread into the range.
3. Calibrate rival claims (now one every 1.5 days) from the league's real transactions, read-only.
4. Record every live decision and its outcome each week, so paper weeks start from a clean log.

## Ranked

### 1. A value-based keep rule instead of the fixed core of 15 skaters and 3 goalies
- Tested 2027-01-02: FAILED. +1.25 a week on the untouched seasons (0.43 to 2.08), under the +2 bar, and it drops top-9
  skaters more often than the live plan. Follow-up lead: keep the skater core, lock 2 goalies instead of 3.
- Expected before the test: +1.5 (0.5 to 2.7).
- Why: dropping the core entirely gains +1.2 (2022-25) and +2.7 (2025-27). The core was added so the plan would stop
  dropping players like Nylander for one-game gains. A rule that protects a player only while his rest-of-season value
  above replacement clears a threshold, and locks two goalies instead of three, should keep that protection and recover
  most of the cost. The ceiling is roughly the no-core number, so clearing +2 is possible but not likely.
- Test: pass mark written first: beats the current GM plan by 2+, whole range above zero, up in most untouched seasons,
  and never drops a top-9 rest-of-season skater for a gain that lasts under a week. Tune the threshold and goalie lock
  on 2022-27; one final run on the rebuilt older seasons.

### 2. A week-ahead add optimizer in place of the greedy one-move-at-a-time rule
- Expected: +1.5 (0 to 3.5).
- Why: a good policy turns more visits and more moves into points. This one doesn't: 5 moves a visit loses 0.5 to 0.7,
  daily visits add only 0.7 to 1.8, and it uses about 4.2 of 7 adds. Choosing the week's whole set of adds and drops at
  once, against the schedule, the seven-add limit, the add deadline and the chance a rival takes a player, should use
  the adds better. Re-solved at each visit.
- Test: same split and pass mark as idea 1, run at 3 visits and at every day. It must also gain from every-day visits
  over 3 visits, or the rule is still leaving information unused.

### 3. Draft model for fall 2027, tested on this league's own past drafts
- Expected: +4 (0 to 8) a week, from next season only. The old +8 to +16 is an upper bound from perfect rankings.
- Why: the draft sets most of the season's points, and the replay shows the in-season tools can't make up much.
- Test: rebuild past drafts of this league and others with the pick order and rival tendencies at the time (Flaim's
  draft and history tools, read-only), draft with the model's pre-season rankings for the same seasons, and play each
  season out with the GM plan. Pass mark: +4 a week across drafted seasons, whole range above zero, up in most seasons,
  written before the run. Tune on 2021-22 to 2024-25 drafts, test on 2025-26 and 2026-27.

### 4. Win-chance mode for the Thursday and Sunday visits
- Expected: about 0 points, +3 win-chance points (0 to 6), worth about +1 point a week in win terms.
- Why: the goal is wins. Late in a week the right move depends on the score. Protecting a lead by benching goalies
  failed (-0.3), but chasing a deficit with volume or shutout upside has not been tried.
- Test: pass mark written first: +3 win-chance points against the same week's rivals, whole range above zero, points
  down by no more than 0.5. Same tune/test split. This misses the points bar by design, so it would need Sameer's OK
  to judge it on wins.

### 5. Goalie values for later days: odds-based team ratings and rest-aware start chances
- Expected: +0.5 (-0.5 to 1.5).
- Why: goalies are a large part of the plan's gain, and its goalie picks for future days use plain start shares and
  season opponent strength. Team ratings built from past odds helped same-night picks (+1.4) and work for later days.
  Back-to-backs and rest days should sharpen who starts. But the sizing says perfect start knowledge is worth up to
  about 3 points, so a realistic gain is small.
- Test: fit on 2013-14 to 2022-23 goalie logs and odds, replay the plan with the new values. Pass mark as idea 1.

## Lower
- Trades where the model disagrees with season averages: about +0.5 (-1 to 2) once real acceptance is counted. The
  replay assumes every offer is accepted. Test by logging proposed deals weekly on paper and scoring what would have
  happened.
- Role, injury and lineup news: the injury-timing ceiling is about 0 in the keep/drop rule. The daily news log has
  11 days. Revisit for pickups once it has a season, or if a cheap historical proxy (who gains minutes when a
  teammate goes out) shows room.
- Goalie starts known earlier in the day: worth about 0 under the 3-visit plan (sizing).

## Tried and parked
See the reports for expected goals, on-ice stats, RAPM, zone starts, Edge speed, weekly refits, linemates, power-play
promotions and coach changes.
