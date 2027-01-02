# Styles Farm R&D log

One entry per piece of work, newest last. Every idea tried is counted here, passed or not. Pass marks are written
before a test runs. Points are fantasy points a week; ranges are 95%.

Ideas tried so far in the program (before 2027-01-02, from the reports): about 30 skater-model variants, the
advanced-stats sets, betting lines, breakout watch, goalie starts, the add planner, goalie benching, the trade finder and
the weekly GM plan. Count of program ideas formally tested from 2027-01-02: 0.

---

## 2027-01-02: first step (reproduce, then size)

### Reproducing the weekly GM plan
`python research/gm_plan_replay.py final`, data unchanged since 2026-12-22, code as of commit 2b3ab9a.

| | Report (2027-01-01) | My rerun |
|---|---|---|
| GM plan (core of 15) vs today's advice, same 3 visits | +5.2 (3.1 to 7.3) | +4.8 (2.5 to 6.9) |
| same, vs today's advice every day | +2.0 (-0.4 to 4.5) | +2.8 (0.8 to 4.9) |
| same, vs today's advice one visit a week | +7.1 (4.5 to 9.7) | +6.9 (4.2 to 9.7) |
| plan + injury rule vs today, 3 visits | +7.0 (4.8 to 9.1) | +7.2 (4.7 to 9.6) |
| keeping the core vs not | -1.8 | -2.4 (-3.7 to -1.2) |
| win chance, GM plan vs today 3 visits | 60% vs 50% | 58.3% vs 50% |

Verdict: reproduced within simulation noise, not to the decimal.

Why the numbers differ:
1. numba is not installed here, so the replay ran as plain Python through a stand-in (`rd/_nonumba/`). numba has its
   own random-number generator inside compiled code, so rival claims come out in a different random order.
2. A bug: `rep[g]=x[2]` read past the end of an empty array in early weeks (fewer than three free agents with 10+
   games). Compiled numba does not check this and reads whatever is in memory; plain Python stops. Fixed with a guard
   (`rep=0` in that case). Early weeks are dropped from scoring but the roster carries forward, so it can matter a little.
3. Simulation noise is larger than the report's range suggests. With four other seed sets the same comparison gives
   +5.7, +5.7 and +6.1. Across 16 seeds the mean is +5.6. The 95% range resamples weeks only, so it leaves out about
   plus or minus 0.7 points of seed-to-seed spread. Future tests should pool at least 16 seeds or add that spread.
4. The gain is uneven: about +4.3 in 2025-26 and +9.2 in 2026-27 (9 weeks) across the 16 seeds.

Other findings:
- The script that builds `data/replay/*.npz` is not in the repo, so the replay data can't be rebuilt or extended to
  older seasons from code. That blocks a fresh, untouched exam set.
- 2025-26 and 2026-27 have now been used in many tests, including the sizing runs below. They are no longer a clean
  exam for anything. Honest final tests need older seasons rebuilt and never looked at, plus new weeks from now on.

### Sizing runs (not exams; they looked at all five seasons)
Script: `rd/sizing_2027_01_02.py`. All against the frozen GM plan, 3 visits, seeds 0-3.

| Change | 2022-25 | 2025-27 |
|---|---|---|
| All of today's starters known before the first puck (vs 60%) | +0.1 (-0.6 to 0.8) | -0.0 (-0.9 to 0.8) |
| Only 35% known | -0.9 (-1.5 to -0.2) | -0.3 (-1.1 to 0.7) |
| Every goalie start known all week in advance (ceiling) | +2.8 (1.0 to 4.7) | +0.0 (-3.0 to 2.8) |
| Hurt skater's keep value set by his true healthy share (ceiling, best of 3 scales) | +0.2 (-0.2 to 0.6) | +0.0 (-0.5 to 0.6) |
| Core of 12 instead of 15 | +0.6 (-0.1 to 1.3) | +0.1 (-0.7 to 0.9) |
| Core of 9 | +0.9 (0.2 to 1.7) | +0.3 (-0.7 to 1.2) |
| No core at all (skaters and the 3 fixed goalies) | +1.2 (0.2 to 2.1) | +2.7 (1.4 to 4.0) |
| Core kept, visits every day | +0.7 (-0.9 to 2.3) | +1.8 (0.5 to 3.2) |
| Core kept, up to 5 moves a visit | -0.7 (-1.5 to 0.0) | -0.5 (-1.1 to -0.1) |

What this says:
- Better goalie-start and injury-timing information has little room under the current plan. Even perfect knowledge of
  today's starters, or of how long each injury lasts, adds nothing measurable. Perfect weekly start knowledge is worth
  up to about 3 points, so a realistic forecast would capture well under that.
- The room is in the decision rule. The fixed core costs 1 to 3 points, mostly from the last few spots and the three
  locked goalies (a core of 9 skaters still costs most of it). More visits and more moves a visit should never hurt a
  good policy, yet 5 moves a visit loses points and daily visits add only 1 to 2. The plan uses about 4.2 of 7 adds.
