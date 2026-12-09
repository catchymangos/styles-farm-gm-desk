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

## Player search (added 2026-12-09)
Sameer asked for a search box where he can look up any player and get a recommendation. `search.py` (called by build.py, no extra step; `--lineup-only` keeps the morning's calls) makes a call for every player in today's ESPN pull, and the page adds a search bar to the sticky tab bar plus a player card (`#player/<name>`; names in Moves and the Players tables open it too).
The card answers, top to bottom: the call (one word plus a sentence naming the other half of the move and the points), why or why not (number-led lines, including the guard that blocked a move), today's start/sit for your players, side-by-side numbers against the other player, how he's playing (league rank, season vs last 10 vs last 5, ice time, line and PP, goals vs xG, scoring floor, schedule), then folded: last 5 games, other options, the trade offer, "compare with another player" (with single-night odds from the lineup audit), and how the call was made with data dates and anything missing.
Calls: one daily best-lineup simulation (the add/drop scan's method and guards) over your roster, every free agent in the pull (main pull plus the scan's per-position pages when pulled the same morning), and every other roster. First a plan of up to 7 moves is built (best unblocked +10 ROS move, re-scored after each), and every other call is made on top of it so two moves never claim the same spot. Your player: Replace / Keep (naming the closest swap and why it was turned down) / Keep: core / Hold on IR, plus what he could bring back in a 1-for-1. Free agent: Add / Stream (+2 this or next week at most -3 ROS) / Watch (guard blocks it) / Stash / Next in line (+5 to +10) / Pass. Other team: Trade for (1-for-1 or 2-for-1 that gains +10 ROS, does not weaken their best lineup by the model or by this season's ESPN pts/gm, and does not cost you by this season's pts/gm; a 2-for-1 must include a player within 0.25 pts/gm of the target, and you refill the spot with the best free agent) / Not a fit (with the reason) / Not now (injured). Players with no model row are never suggested as drops. Players in the NHL data but on no ESPN list get stats only and "Check ESPN".
The Moves tab shows the top 3 of the same plan (Sameer chose this 2026-12-09), so the page gives one answer per player. Tests: tests/test_search.py (synthetic league), tests/test_search_text.py (card text in node).

## Live points, signals and the scoring meta (2026-12-09)

- **Live fantasy points.** Once a game on today's slate starts, `lineup.py` pulls the NHL box score and
  play-by-play for each started game (`gameday.live_box`: PPP/SHP from goal situation codes, an empty-net
  extra attacker is not a power play) and scores every one of your players with the league's rules. The
  Lineup tab then opens on "So far today": points in active slots vs what the model expected, then each
  player's line, with bench points folded away. It updates on every `--lineup-only` run (game-day checks
  and the Refresh button); the page cannot fetch live data itself (artifact CSP; NHL API sends no CORS headers).
- **Signal chips** (`signalChips`, in the search-text block): hot/cold (last 5 vs season), ice-time change,
  PP unit, due/lucky (goals vs expected goals; goalies save % vs normal), injury. A key sits under each list.
- **Scoring meta** (`meta.py`, built inside `search.build`): points per game by stat and position,
  value over replacement per lineup slot, split-half and year-to-year reliability, how many slots each of
  the six rosters fills per night, and what a streaming roster spot would earn. Shown at the top of Moves.
- **Model change:** goalie slots are scored as if goalies are set after starters are confirmed
  (`adddrop.goalie_points_confirmed`, `search.GOALIE_MODE = "confirmed"`), so a 3rd/4th goalie gets credit for
  the nights he fills. The plan also enforces ESPN's 4-goalie roster limit. Effect on 12-09: same plan,
  smaller goalie-drop gains (McAvoy for Gustavsson +85 to +65, Laferriere for Markstrom +45 to +35).
