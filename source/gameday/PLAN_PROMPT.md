# Game-day planner: book today's lineup-alert checks

Runs as the last step of the daily 5:47 AM GM dashboard refresh (one scheduled task, "Daily GM dashboard
refresh"). Work without asking questions. Run this step even if the dashboard steps before it failed.

1. Run:
   ```
   mkdir -p ~/gameday && cp /mnt/project-files/fantasy-model/gameday/gameday.py ~/gameday/
   python3 ~/gameday/gameday.py plan
   ```
   It prints today's NHL games (Toronto date) and `runs`, each with a `kind` and a `run_at` like
   `2026-11-30T17:30:00[America/Toronto]`:
   - `early`: 90 min before each wave's first puck drop (projected starters, injuries).
   - `final`: 25 min before each cluster of start times. About a third of starting goalies are only
     confirmed at warmups, 20-30 min before puck, so this run catches them before lineups lock.
   - `wrap`: after the last wave (by 11:50 PM), to catch players who left a game early.
   All kinds run the same check prompt. Run times depend only on puck drops, not on when this step runs.
2. If there are no games, book nothing; the summary line is "Alerts: no NHL games today".
3. Call list_triggers and skip any run that already has a scheduled task named
   `Game-day lineup alert <date> <HH:MM>` (avoid duplicates; two runs at the same minute need only one task).
4. For each remaining run whose run_at is more than 5 minutes in the future, call create_trigger with:
   - name: `Game-day lineup alert <date> <HH:MM>` (HH:MM = run_at time)
   - run_once_at: the run_at value exactly as printed
   - create_new_session_on_fire: true
   - notifications: {"push": true}
   - initiation: human_schedule
   - prompt: `Game-day lineup alert for Sameer's Styles Farm. Read /mnt/project-files/fantasy-model/gameday/CHECK_PROMPT.md and follow it exactly.`
   If a run_at is already in the past or under 5 minutes away, do that check now in this session by
   following /mnt/project-files/fantasy-model/gameday/CHECK_PROMPT.md (but do not resolve or rename the
   thread until the dashboard summary is posted).
5. Add one line to the dashboard summary: "Alerts booked: <kind HH:MM, ...>" (or skipped as duplicates).
   If create_trigger fails, say in the summary that today's alerts could not be scheduled and why, and
   leave the thread open.
