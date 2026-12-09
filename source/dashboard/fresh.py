"""Freshness and availability guard for the GM Desk.

Why this exists (2026-12-09): McAvoy, Hischier and Brock Nelson were claimed at 7:55 AM ET on Dec 8, two hours
after the morning free-agent pull, and the page kept showing them as Adds that evening. The per-position scan
pages were worse: pulled days earlier, they passed the old "same morning" test because copying the folder
resets file times. So:

  * Pull times come only from espn/pulls.json, written when the data is pulled (`python dashboard/fresh.py
    stamp free_agents scan ...`). File times are never trusted.
  * A free agent is dropped if any league roster (espn/league/others.json, espn/roster.json) or any
    transaction in espn/transactions.json pulled after the free-agent list says he is taken.
  * Add calls are blocked (no free agents reach the plan, the search or the stream pick) unless the
    free-agent list AND an availability check (league rosters or transactions) are both under MAX_AGE_H old.
  * Roster, matchup and lineup inputs older than their limits put a red warning at the top of the page.
"""
from __future__ import annotations

import json
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

ESPN = Path(__file__).resolve().parent / "espn"
PULLS = ESPN / "pulls.json"
MAX_AGE_H = 24          # Sameer's rule: a taken player must never show as an Add more than 24 h after the move
ROSTER_MAX_H = 24       # own roster / lineup slots / injuries
SCAN_SAME_PULL_H = 3    # per-position pages count only if pulled within 3 h of the main free-agent list
KINDS = ("free_agents", "scan", "league", "transactions", "roster", "matchup")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return "".join(c for c in s.lower() if c.isalnum())


def _ts(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def pulls() -> dict[str, datetime | None]:
    d = json.loads(PULLS.read_text()) if PULLS.exists() else {}
    return {k: _ts(d.get(k)) for k in KINDS}


def stamp(kinds: list[str], when: datetime | None = None) -> dict:
    """Record that these inputs were just pulled (call right after writing the files)."""
    bad = [k for k in kinds if k not in KINDS]
    if bad:
        raise SystemExit(f"unknown kinds {bad}; use {KINDS}")
    d = json.loads(PULLS.read_text()) if PULLS.exists() else {}
    t = (when or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    for k in kinds:
        d[k] = t
        d.setdefault("hash", {})[k] = _digest(k)
    PULLS.write_text(json.dumps(d, indent=1))
    return d


FILES = {"free_agents": "free_agents_*.json", "scan": "scan/fa_*.json", "league": "league/others.json",
         "transactions": "transactions.json", "roster": "roster.json", "matchup": "roster.json"}


def _digest(kind: str) -> str | None:
    import hashlib
    fs = sorted(ESPN.glob(FILES[kind]))
    if not fs:
        return None
    h = hashlib.sha256()
    for f in fs:
        h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()[:16]


def autostamp(now: datetime | None = None) -> list[str]:
    """Stamp every input whose CONTENT changed since it was last stamped: a rewrite means a new pull. Copying a
    folder keeps the content, so old files keep their old time (file times would not). Run at every build."""
    d = json.loads(PULLS.read_text()) if PULLS.exists() else {}
    hashes = d.setdefault("hash", {})
    t = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    changed = []
    for k in KINDS:
        h = _digest(k)
        if h and h != hashes.get(k):
            if k in hashes or not d.get(k):  # first sight of a file with no recorded time: unknown age, not "now"
                d[k] = t if k in hashes else d.get(k)
            hashes[k] = h
            changed.append(k)
    PULLS.write_text(json.dumps(d, indent=1))
    return changed


def use_scan() -> bool:
    p = pulls()
    return bool(p["scan"] and p["free_agents"] and abs((p["scan"] - p["free_agents"]).total_seconds()) <= SCAN_SAME_PULL_H * 3600)


def taken() -> dict[str, str]:
    """norm(name) -> why he is not available: on a league roster, or added in a transaction."""
    out: dict[str, str] = {}
    o = ESPN / "league" / "others.json"
    if o.exists():
        for team, v in json.loads(o.read_text()).get("teams", {}).items():
            for r in v.get("skaters", []) + v.get("goalies", []):
                out[norm(r[0])] = f"on {team.strip()}"
    r = ESPN / "roster.json"
    if r.exists():
        d = json.loads(r.read_text())
        rows = d["data"]["roster"] if "data" in d else d.get("skaters", []) + d.get("goalies", [])
        for p in rows:
            out[norm(p["name"] if isinstance(p, dict) else p[0])] = "on Styles Farm"
    t = ESPN / "transactions.json"
    if t.exists():
        # newest first: a later drop makes him available again, a later add takes him
        state: dict[str, tuple[datetime, str]] = {}
        for row in json.loads(t.read_text()).get("rows", []):
            when = _ts(row.get("ts"))
            for n in row.get("add", []):
                k = norm(n)
                if k not in state or when > state[k][0]:
                    state[k] = (when, f"added by {row.get('team', '?')} {when:%b %-d %H:%M} UTC")
            for n in row.get("drop", []):
                k = norm(n)
                if k not in state or when > state[k][0]:
                    state[k] = (when, "")
        for k, (_w, why) in state.items():
            if why:
                out.setdefault(k, why)
    return out


def _age_h(t: datetime | None, now: datetime) -> float | None:
    return None if t is None else round((now - t).total_seconds() / 3600, 1)


def check(now: datetime | None = None) -> dict:
    """Ages of every input and whether Add calls may be shown. Goes into data.json as "fresh"."""
    now = now or datetime.now(timezone.utc)
    p = pulls()
    age = {k: _age_h(v, now) for k, v in p.items()}
    avail_t = max([t for t in (p["league"], p["transactions"]) if t], default=None)
    problems, warnings = [], []
    if p["free_agents"] is None:
        problems.append("No record of when the free-agent list was pulled.")
    elif age["free_agents"] > MAX_AGE_H:
        problems.append(f"The free-agent list is {age['free_agents']:.0f} h old (limit {MAX_AGE_H} h).")
    if avail_t is None:
        problems.append("No league rosters or transactions on record to confirm who is still available.")
    elif _age_h(avail_t, now) > MAX_AGE_H:
        problems.append(f"Last check of other teams' moves is {_age_h(avail_t, now):.0f} h old (limit {MAX_AGE_H} h).")
    if p["scan"] and not use_scan():
        warnings.append("Per-position free-agent pages were not pulled with the main list, so they are left out.")
    if p["roster"] is None or age["roster"] > ROSTER_MAX_H:
        warnings.append("Your ESPN roster is " + (f"{age['roster']:.0f} h old." if age["roster"] is not None else "of unknown age."))
    if p["matchup"] is None or (age["matchup"] or 0) > ROSTER_MAX_H:
        warnings.append("The matchup score is " + (f"{age['matchup']:.0f} h old." if age["matchup"] is not None else "of unknown age."))
    return dict(checked=now.isoformat(timespec="minutes"),
                pulled={k: (v.isoformat(timespec="minutes") if v else None) for k, v in p.items()},
                age_h=age, available_checked=avail_t.isoformat(timespec="minutes") if avail_t else None,
                adds_ok=not problems, problems=problems, warnings=warnings, max_age_h=MAX_AGE_H)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "stamp":
        print(json.dumps(stamp(sys.argv[2:]), indent=1))
    else:
        print(json.dumps(check(), indent=1))
