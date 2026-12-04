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
