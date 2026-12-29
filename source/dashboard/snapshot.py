"""One file a day of things nobody archives: injuries, lines and power-play units, ownership, free agents, rosters.

Called by build.py at the end of every full build, no extra step. Writes data/daily/<date>.json.gz (the day's last build
wins), so questions such as "did a promotion to the first power play lead production?" become testable later.
Sources: ESPN via the day's Flaim pulls (rosters, free agents, % owned), ESPN's public injury list, Daily Faceoff lines
as already read by scout.py.
"""
from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

from shadow import STORE

DAILY = STORE / "data" / "daily"
PLAYER = ("name", "team", "pos", "pid", "slot", "injury", "owned", "state", "espn_ppg", "espn_gp", "rate", "proj_fp_start", "start_share", "share_week", "share_ros",
          "avail_week", "avail_ros", "toi", "pp_toi")
ROLE = ("updated", "source", "line", "mates", "pp", "pk", "ir")


def save(day: str, mine: list[dict], fas: list[dict], teams: dict[str, list[dict]], scout: dict | None, injuries: dict | None,
         folder: Path = DAILY) -> Path:
    pick = lambda rows: [{k: r[k] for k in PLAYER if r.get(k) not in (None, "")} for r in rows]
    roles = {n: {k: p["role"][k] for k in ROLE if p["role"].get(k)} for n, p in ((scout or {}).get("players") or {}).items()
             if (p.get("role") or {}).get("found")}
    hurt = {n: dict(v, date=v["date"].isoformat() if v.get("date") else None) for n, v in (injuries or {}).items()}
    data = dict(day=day, saved=datetime.now(timezone.utc).isoformat(timespec="minutes"), mine=pick(mine), free_agents=pick(fas),
                teams={t: pick(r) for t, r in teams.items() if t != "Styles Farm"}, roles=roles, injuries=hurt)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{day}.json.gz"
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(data).encode()))
    tmp.replace(out)
    return out
