# GM Desk dashboard

Self-contained page: `index.html` (data embedded; opens offline in any browser).

## Refresh
1. Pull fresh ESPN data into `espn/` with the Flaim ESPN connector (platform espn, sport hockey, league 707615099, season 2026). REQUIRED EVERY DAILY RUN, all in the same session (since 2026-12-09; the page blocks Add calls without them):
   - `roster.json`: get_roster team_id 5, compact format, with `"matchup"` from get_matchups, including `"next": {"week", "opp"}` for next week's opponent (get_matchups with week N+1).
   - `free_agents_all.json`: get_free_agents count 100.
   - `scan/fa_C.json`, `fa_LW.json`, `fa_RW.json`, `fa_D.json` (get_free_agents position X, count 100) and `scan/fa_G.json` (position G, count 100). Raw Flaim JSON; when a result comes back inline rather than as a file, write the rows as `{"data": {"position": X, "freeAgents": [{name, position, proTeam, injuryStatus, stats, pointsPerGame, percentOwned, acquisitionState}]}}`. These replace the old `free_agents_extra.json` (delete it if present).
   - `league/others.json`: get_roster all_teams true (one call), compact format, every team but Styles Farm; team names without trailing spaces and with straight apostrophes.
   - `transactions.json`: get_transactions count 100, as `{"pulled": ISO, "rows": [{"ts": ISO UTC, "team", "add": [names], "drop": [names]}]}`.
   Raw Flaim JSON or the compact row format both work.

   **Freshness guard (`fresh.py`, added 2026-12-09 after McAvoy was claimed at 7:57 AM and still shown as an Add that night).** Pull times live in `espn/pulls.json`. Every build stamps each input whose CONTENT changed since its last stamp (a rewrite is a new pull; copying the folder is not, which is how days-old scan pages passed the old file-time check). You can also stamp by hand: `python dashboard/fresh.py stamp free_agents scan league transactions roster matchup`. Any free agent found on a league roster or in a transaction is dropped. Add calls are switched off (build and, again, the page itself at view time) when the free-agent list or the last check of other teams' moves (others.json or transactions.json) is over 24 h old; scan pages count only when pulled within 3 h of the main list. `python dashboard/fresh.py` prints the current state.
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

## Goalie starts, this week and next (added 2026-12-21)
Sameer asked for a dedicated week view of projected starters because ESPN's auto lineup handles his goalies badly. `starts.py` (called by build.py in both the full build and `--lineup-only`, no extra step) writes `DATA.starts`, shown on the Starts tab: a goalie-by-day grid, then each day's two goalies, the backup plan, and how many skater slots are filled.
Named starters come from Daily Faceoff and ESPN (3 days out). Every other game gets a chance of starting from how often a goalie with the same share of his team's last 10 starts got the next game, by whether he started the last one and by back-to-backs (last season plus this one). `research/start_chance.py` checks it: rates from 2025-26 scored on 2026-27 beat the plain last-10 share at 1 to 4 games ahead (Brier 0.202 vs 0.239 one game ahead), and the stated chances match the results within about 4 points. Slots go to chance x model pts/start; within 0.5 points, the better season pts/start wins. Starts since the saved game tables come from NHL box scores. Tests: tests/test_starts.py.

## Betting odds in same-day goalie calls (added 2026-12-22)
`odds.py` (used by `lineup.py` and `starts.py`, no extra step, no key) reads ESPN's game odds and adjusts model pts/start for each goalie's chance to win that night. Held out on 2025-26 and 2026-27 it picks the better of two same-night starters 54.1% of the time against 52.3% without odds (+1.9, 95% range 0.5 to 3.2). Start confidence still comes first. If any of your goalies' games that day has no odds, the day uses the opponent instead (next section). Odds are usually out only for today, so later days use the opponent and add/drop is unchanged. Player betting lines were tested too and left out. Report: `reports/betting-lines-2026-12-22.md`. Tests: `tests/test_odds.py`.

## Opponent and home ice in goalie numbers (added 2026-12-22)
`opponent.py` (used by `starts.py` and `lineup.py`, no extra step) adjusts model pts/start for who the goalie faces, on every day without betting odds, which is every day after today. It uses the opponent's goals scored and allowed per game (recent games count more) and home ice, from the saved team tables. Over 11,589 starts from 2022-23 to 2026-27 it picks the better of two same-night starters 54.7% of the time against 53.7% without it (+1.0, 95% range 0.4 to 1.6). Add/drop and rest-of-season numbers are unchanged. Report: `reports/advanced-stats-2026-12-22.md`. Test: `research/advanced_goalie_test.py`. Tests: `tests/test_opponent.py`. Undo: copy the files in `backup/2026-12-22-before-opponent/dashboard/` back.

## Weekly GM plan (live 2027-01-01, Sameer chose "Turn on both")
`gm_plan.py` (called by build.py, no extra step) is the only source of add suggestions on the page. It replaced the season plan on Pickups, the stream plan on This week and the one-night pickup on Tonight.
- **The plan.** Visits are Monday, Thursday and Sunday before the day's first NHL game, because ESPN counts a later add only from the next day. It covers the rest of this matchup and the next one. Rules and settings are at the top of the file; don't change them without re-running `research/gm_plan_replay.py`.
- **It holds.** Booked moves are saved in `gm_plan/state.json` in the project folder (not in the throwaway copy; `GMDESK_STORE` overrides). A later build changes one only for a claim, an injury, a changed roster or a move at least 1.5 points better, and lists the reason under "What changed". A missed move rolls to the next day he can make it; a missed small one is dropped.
- **Small moves** (under 1.5 points) are marked optional. Alerts, badges, trades and player calls ignore them.
- **Player calls.** "Not this week" and "Keep for now" replace "Add", "Stream" and "Replace" for anyone outside the plan (`search._weekly_calls`).
- **Adds on the way.** A move in transactions.json that get_roster doesn't show yet is planned as done (`build.pending_swaps`, `DATA.incoming`).
- **Scout.** This week shows next week's opponent: skaters and goalies against yours, worst night, likely goalies, injuries, recent adds. It needs `matchup.next`.
- **Intraday.** `--lineup-only` marks done moves and runs the full build if the plan changes.
- **Daily summary.** Name the plan's non-optional moves due today and their deadline; don't suggest any other add.
- Tests: `tests/test_gm_plan.py`. Report: `reports/gm-plan-2027-01-01.md`. Undo: copy `backup/2027-01-01-before-gm-plan/` back (dashboard files and gameday files) and rebuild.

## Paper team and daily log (added 2026-12-22)
`planner.py` picks weekly adds, skaters and goalies sharing the seven. It missed its bar (+0.9 points a week over the current advice, -1.8 to 3.4), so it is not on the page. `shadow.py` (called by build.py on every refresh) plays it on paper with the real free agents; `python dashboard/shadow.py` scores the paper team against the real one. `snapshot.py` (every full build) saves injuries, lines, ownership and rosters to `data/daily/<date>.json.gz`. Both write straight to the project folder, so there is nothing to copy back; set `GMDESK_STORE` to another folder when testing. Report: `reports/planner-2026-12-22.md`. Tests: `tests/test_planner.py`.

## This week (added 2026-12-18)
Sameer picked "This week mode" so the desk also plays to win the current matchup, not only the rest of the season. `week.py` (called by build.py after `search.build`, no extra step; `--lineup-only` keeps the morning's block) adds `DATA.week` and the page shows it on the This week tab, with a link from the Tonight matchup card.
- **Projection.** The same daily best-lineup simulation as the add/drop scan, run for Styles Farm and for this week's opponent (their non-IR players), from today to the end of the matchup. Win odds use a normal approximation with variance = 3 x points still to come on both sides (weeks 1 to 11 had weekly variance about 2.8 x the mean).
- **Adds left.** Counts Styles Farm adds in `espn/transactions.json` since the matchup's Monday (Toronto dates) against the 7 per week. The page adds anyone on today's roster who was not there at build time, so a move made after 5:47 AM is counted and shown as done.
- **First step.** A healthy player sitting in the IR slot is listed first: ESPN blocks adds until he is moved out, and that needs a drop (no add used). The drop is the one that costs the least.
- **Plan.** Night by night, the best free-agent add for that night onward, if it gains at least 1 point this week. Only players the desk already calls Replace, or a stream added earlier in the plan, can be dropped, and the whole plan may cost at most 10 points over the rest of the season. It respects the adds left and the 4-goalie limit. Free agents are healthy players on ESPN's free-agent list (no waivers); when the free-agent list is stale (fresh.py), no plan is made.
- **Nights.** For each night left: NHL games, your skaters playing, empty F/D/UTIL slots, and expected points for both sides.
- Tests: `tests/test_week.py` (synthetic league).

## Page layout (merged 2026-12-22)
**The sweater look (2026-12-25, Sameer picked it over a rink design and approved it live).** Same screens, data and calls as before, drawn as hockey sweaters on kickplate yellow. Each screen opens on its decision: Tonight on the players to put in (or the best pickup when there are no games), This week on the two projected scores, Pickups on one folded sweater per move. `sweater()`, `foldedSweater()` and `miniSweater()` in template.html draw them in SVG from `KIT` (team colours, no logos) and `GL` (a stroke alphabet: add a glyph there if a name needs one). Always say in words what a sweater's number means. One palette in light and dark mode. This week also says when a Pickups move wants the same roster spot. Undo: copy `backup/2026-12-25-before-sweater/dashboard/template.html` back and rebuild.

`template.html` is the December layout (PR #14): Tonight, This week, Starts, Pickups, My team and Players, with a page for every player. The old names still work as links (#lineup, #moves, #health). Older sections of this file use the old names: Lineup is now Tonight, Moves is Pickups, News is My team. Starts (`DATA.starts`) and Breakout watch (`DATA.radar`, on Pickups) were carried over from the previous layout. Undo: copy the files in `backup/2026-12-22-before-this-week/dashboard/` back.

## Trades to offer (added 2026-12-25)
The Pickups screen lists up to five offers under the moves. `search.py` already scored every 1-for-1 and 2-for-1 for both teams; now every offer that passes goes to `trades.shortlist`, which keeps the biggest gains, each target once, and at most two per player of yours and per team. The old list was built around one named player (`--trade-core`, removed) and went empty when he left the roster.
- **Rule:** +10 rest-of-season lineup points for you by the model on top of the day's plan, no loss for you at season pts/gm, no loss for them by the model or at season pts/gm, a headliner within 0.25 in a 2-for-1, no hurt players offered, 2 to 4 goalies on each roster.
- **Players the plan drops can be offered**, so they bring something back; the page says to offer them first, and names the pickup the trade replaces, if any.
- **Season numbers of other teams' players** come from the NHL game data (`trades.season_now`), because ESPN's all-teams pull has no stats and the saved ones went stale.
- Test: `research/trade_finder_test.py`, `reports/trade-finder-2026-12-25.md`. Undo: copy `backup/2026-12-25-before-trade-finder/dashboard/` back and rebuild.

## Goalie start share (added 2026-12-29)
Add/drop, trades, This week and projected points now use a learned share of starts (`share_week` for 7 days, then `share_ros`, from
`fmodel/goalies.py`) in place of the share of the last 10 starts. Tonight's calls, the Starts tab and the paper team still use their own
numbers. Report: `reports/goalie-starts-2026-12-29.md`. Tests: `tests/test_goalies.py`. Undo: delete `reports/goalie_params.json`
(the old share takes over), or copy `backup/2026-12-29-before-goalie-starts/` back.
