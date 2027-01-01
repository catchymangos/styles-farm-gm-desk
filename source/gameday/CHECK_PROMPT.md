# Game-day lineup alert: one run

You are checking Sameer's ESPN fantasy hockey team ("Styles Farm", H2H points) shortly before puck drop.
Work end to end without asking questions. He makes the moves himself in ESPN; never claim a move was made.

1. Pull ESPN data with the Flaim_Fantasy connector (platform espn, sport hockey, league_id 707615099, season_year 2026):
   - get_roster with team_id 5
   - get_free_agents with position G, count 50
   - get_matchups (current matchup period; for the dashboard refresh in step 5)
2. Copy the script locally and run it (it reads those two Flaim results from this session's transcript,
   then pulls the live sources: Daily Faceoff starting goalies and team lines, ESPN probable goalies and
   injury news, NHL schedule and shift charts; stats are scored with league rules):
   ```
   mkdir -p ~/gameday && cp /mnt/project-files/fantasy-model/gameday/gameday.py ~/gameday/
   python3 ~/gameday/gameday.py check --out ~/gameday/out --state /mnt/project-files/fantasy-model/gameday/state/alerted.json
   ```
   The same command serves every run kind (early T-90, final T-25 at warmups, late-night wrap). The state
   file stops the same early-exit (player left a game) alert from being sent twice.
   If it says no roster was found, save the two raw Flaim JSON results to ~/gameday/roster.json and
   ~/gameday/goalies.json and rerun with `--roster ~/gameday/roster.json --goalies ~/gameday/goalies.json`.
3. First output line is `ACTION_NEEDED: yes|no`.
   - **yes**: post the alert text from the script to the thread with post_message, as written (you may trim
     wording, but keep every player's pts/gm and GP, and keep "not confirmed" wording where it appears).
     Do not add advice the script did not produce unless you checked it against real stats.
     Pickup deadline: an add only plays today if it is made before the day's FIRST NHL game, whatever time his own game
     starts. Give that time as the deadline. After it, never suggest an add for tonight.
     One plan: the only adds an alert may name are the weekly plan's (the script reads gm_plan/state.json and puts the
     ones due today under "Weekly plan", once a day). Don't add a pickup of your own, and don't offer a different add for
     a player the plan drops. A confirmed free-agent goalie outside the plan stays a note.
     Rename the thread to "Lineup alert <Day Mon D> <time>". Then do step 5, then resolve the thread.
   - **no**: post nothing to Sameer. Do step 5, then call no_reply_needed and resolve the thread.
4. If a step fails outright (Flaim sign-in expired, or the script exits with an ERROR line because no
   starting-goalie source was reachable), post one short message saying exactly what failed and that no
   alert could be checked, then leave the thread open. If the alert ends with an "Unavailable this run"
   line, one backup source failed but the check still ran: follow step 3 as normal (keep that line if you
   post), and do not post just because of it.
5. Dashboard refresh (every run, after any alert is posted, since the alert is time-sensitive): follow
   /mnt/project-files/fantasy-model/gameday/REFRESH_PROMPT.md steps 2-5, reusing the get_roster and
   get_matchups results from step 1. This keeps the GM Desk page's "Today's lineup" current through the
   evening. If the refresh fails, the check still counts: do not post about it unless an alert was also
   posted (then add one line "Dashboard not refreshed: <reason>"), and resolve as usual.
