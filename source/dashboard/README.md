# GM Desk dashboard

Self-contained page: `index.html` (data embedded; opens offline in any browser).

## Refresh
1. Pull fresh ESPN data into `espn/` (Claude does this with the Flaim ESPN connector):
   `roster.json` (your team), `league/others.json` (every other team, for the Trades view), `free_agents_all.json` (top 100 by ownership), `free_agents_extra.json` (deeper D and G).
   Raw Flaim JSON or the compact row format both work.
2. `python dashboard/build.py` (add `--refresh` to re-download this season's NHL games, `--date YYYY-MM-DD` to run as of another day).
3. Republish `index.html` to the Claude artifact.
4. build.py also pushes `site/index.html` (a standalone copy) to GitHub Pages: repo catchymangos/styles-farm-gm-desk, live at https://catchymangos.github.io/styles-farm-gm-desk/. It prints whether the push worked; if not, attach that repo with push access and run `python dashboard/build.py --pages-only`. `--no-pages` skips it.

Sources: NHL game logs via `fmodel` (projections, TOI, availability, schedule), MoneyPuck season summary (xG, PP TOI), ESPN via Flaim (roster, free agents, injury status, season stats).

## Add/drop scan
`python dashboard/adddrop.py --adds-used N --injury "Name=DAYS"` scores every ESPN free agent against every droppable player with a daily lineup simulation (rest of week, next week, rest of season) and writes `reports/adddrop-<date>.md`. Inputs are raw Flaim pulls in `espn/scan/` (roster.json for team 5, fa_C/LW/RW/D/G.json) plus `espn/league/others.json`. Availability comes only from those ESPN pulls, never from the NHL table. `--csv` saves the full add x drop matrix.

## Today's lineup (added 2026-12-04)
`lineup.py` (called by build.py, no extra step) builds start/sit advice for today and tomorrow (Toronto dates): best legal ESPN lineup (9 F, 5 D, 1 UTIL, 2 G) from the current roster, skaters ranked by model pts/gm, goalies by start confidence (confirmed > likely > projected > not announced > projected backup) then model pts/start. It lists what to change versus the ESPN lineup right now, close calls (model gap under 0.2 for skaters; same-tier goalies under 0.5), conflicts (your goalie facing a team with your skaters, your two goalies facing each other, two goalies from one team), who sits, who has no game, who is hurt. Live sources come from `../gameday/gameday.py` (NHL schedule, Daily Faceoff goalies, ESPN probables and injury news); a failed source is listed on the page and the rest still builds.

## Scout reports on moves (added 2026-12-06)
Sameer asked that every suggested move read like a pro scout's report, with real game performances, not just "A projects more than B". `scout.py` (called by build.py, no extra step; kept as-is by `--lineup-only`) builds a report for every rostered player and the top 15 free agents at F, D and G:
last 5 games under league scoring (date, opponent, G, A, PPP, SOG, HIT, BLK, TOI, fantasy pts; goalies W/L, SA, SV, GA), form (last 5 / last 10 / season, ice time now vs season vs last season), role (Daily Faceoff line, linemates, PP unit; MoneyPuck 5-on-4 minutes and team rank), luck (sh% vs prior three seasons, expected sh% from MoneyPuck xG per shot, goals minus xG), where the points come from by category, schedule this week and next with opponents, and risk (games missed, ESPN injury status, sample size).
The Moves tab (redesigned 2026-12-06 after Sameer called the card dense, verbose and passive) shows, on each move: the add/drop names, a confidence label (strong / lean / marginal; goalie moves never above lean), the expected rest-of-season gain, a "tale of the tape" table (season pts/gm, games, last 5, minutes, line and PP unit), then the scout's take as one short paragraph of active, number-led sentences (minutes and role, last-5 scoring, goals vs xG only when they disagree, hits/blocks/shots edge), one "The catch" line for the case against and one "Watch" line for what would flip it. Last-5 game tables and the full scout report are collapsed. The full report is a short narrative per topic comparing the two players, with only the numbers that carry the point: Usage (linemates, PP minutes, ice-time trend), Is the scoring real? (streak, goals vs xG, chance quality), How they score (hits/blocks/shots floor vs goals and assists), Schedule, Health, If he's gone (next two free agents). The prose helpers sit between `// <scout-text>` markers in template.html and are tested in node by `tests/test_scout_text.py`.
The add/drop report (`adddrop.py`) adds the same evidence in text for each move in its plan.
MoneyPuck files are cached in data/moneypuck/ (current season refreshed after 12 h). A source that fails is listed and the rest still builds.
