# GM Desk: intraday lineup refresh

Rebuilds the "Today's lineup" part of Sameer's "Styles Farm GM Desk" dashboard with a fresh ESPN roster,
the live matchup score and live goalie/injury sources, then republishes the page. Takes ~2 min.
Used by (a) the page's "Refresh lineup now" button (on-demand scheduled task "GM dashboard lineup refresh
(on demand)") and (b) step 5 of every game-day check (CHECK_PROMPT.md). Work without asking questions.
It does NOT re-pull free agents, but it DOES re-check availability: every refresh pulls the league's rosters and
transactions, and if anyone the page offers as an Add has been claimed, build.py rebuilds the moves in full.

1. If this session has not already pulled them, pull with the Flaim_Fantasy connector (platform espn,
   sport hockey, league_id 707615099, season_year 2026):
   - get_roster team_id 5 (Styles Farm)
   - get_matchups (current matchup period)
   - get_roster all_teams true (every team's current roster, one call)
   - get_transactions count 100
2. Copy the code locally (the mount is slow) and write the roster:
   ```
   rm -rf ~/work/fantasy-model && mkdir -p ~/work && cp -r /mnt/project-files/fantasy-model ~/work/
   ```
   Write ~/work/fantasy-model/dashboard/espn/roster.json in the compact format already in that file
   (pulled, skater_cols, goalie_cols, skaters, goalies rows; same columns) from the fresh get_roster, and set
   "matchup": {week, me, opp, opp_pts, ends} from get_matchups (Styles Farm's side is "me"; use each side's
   currentPoints; opp names: strip trailing spaces, straight apostrophes; ends = that week's Sunday).
   Also keep "next": {week, opp} in "matchup" (next week's opponent, from get_matchups week N+1; copy it from the saved
   file unless the week changed). The scout needs it.
   Write exactly what get_roster shows. A player added after the day's first game joins tomorrow; build.py sees him in
   transactions.json and plans with him already on the team.
   Raw Flaim get_roster JSON with a top-level "matchup" key also works.
   Also write dashboard/espn/league/others.json (every team but Styles Farm, compact format already in that file:
   name, team, pos, slot, injury + stat columns; keep stat rows for players already there, take a new player's
   stats from the free-agent files) and dashboard/espn/transactions.json ({"pulled", "rows": [{ts, team, add,
   drop}]}) from those two pulls. See dashboard/README.md step 1. build.py stamps the pull times itself.
3. Run: `cd ~/work/fantasy-model && python dashboard/build.py --lineup-only`
   It prints "Lineup refresh: ..." and the GitHub Pages result. "Availability changed ... running the full
   build" means a free agent on the page was claimed; the full build then runs (~30 s, longer cold).
   "The weekly plan changed" or "A new add joins tomorrow" also runs the full build, so every screen agrees.
   "ADDS BLOCKED" means the free-agent list is over 24 h old: say so in the run summary. A player new to the roster triggers a
   ~3 min NHL data download; that is expected.
4. Copy back: `cp dashboard/data.json dashboard/index.html /mnt/project-files/fantasy-model/dashboard/ &&
   cp dashboard/site/index.html /mnt/project-files/fantasy-model/dashboard/site/ &&
   cp -r dashboard/espn /mnt/project-files/fantasy-model/dashboard/`
5. Republish the artifact (slug QvB8eXNx2kVWXdFhyKarE9, title "Styles Farm GM Desk", it is public):
   get_artifact for the live version, then publish_files with files [{as: "index.html", path:
   "/mnt/project-files/fantasy-model/dashboard/index.html"}], slug, base_version, shared_live "public",
   artifact_title "Styles Farm GM Desk". If attaching that path is refused, copy index.html to the session's
   working folder and publish from there. On a version conflict, get_artifact again and retry once.
6. On-demand run (the button): post nothing to Sameer unless a step failed; call no_reply_needed and
   resolve the thread. If a step failed (Flaim sign-in expired, publish refused), post one short message
   saying what failed and leave the thread open. Inside a game-day check, follow CHECK_PROMPT.md's ending.
