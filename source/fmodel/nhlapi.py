"""Thin, cached client for the public NHL APIs.

Two hosts are used:
  api.nhle.com/stats/rest   game-level stat rows (skater summary, skater realtime, goalie summary)
  api-web.nhle.com/v1       schedules
Every response is cached on disk. Completed seasons are cached forever; the
current season is refreshed when the cache is older than `max_age_hours`.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
from pathlib import Path

import requests

from .config import CACHE_DIR, CURRENT_SEASON, REGULAR_SEASON

STATS_BASE = "https://api.nhle.com/stats/rest/en"
WEB_BASE = "https://api-web.nhle.com/v1"
USER_AGENT = "fantasy-model/0.1 (personal research)"


class FetchError(RuntimeError):
    pass


class Client:
    def __init__(self, cache_dir: Path = CACHE_DIR, max_age_hours: float = 6.0,
                 sleep: float = 0.15, session: requests.Session | None = None):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_age = max_age_hours * 3600
        self.sleep = sleep
        self.http = session or requests.Session()
        self.http.headers["User-Agent"] = USER_AGENT

    # ---------- low level ----------
    def _cache_path(self, url: str) -> Path:
        return self.cache_dir / (hashlib.sha1(url.encode()).hexdigest() + ".json")

    def get_json(self, url: str, permanent: bool = False) -> dict:
        path = self._cache_path(url)
        if path.exists():
            age = time.time() - path.stat().st_mtime
            if permanent or age < self.max_age:
                return json.loads(path.read_text())
        last_err = None
        for attempt in range(4):
            try:
                r = self.http.get(url, timeout=30)
                if r.status_code == 200:
                    data = r.json()
                    path.write_text(json.dumps(data))
                    time.sleep(self.sleep)
                    return data
                last_err = f"HTTP {r.status_code} for {url}"
                if r.status_code in (400, 404):
                    break
            except requests.RequestException as e:  # network hiccup
                last_err = f"{type(e).__name__}: {e}"
            time.sleep(1.5 * (attempt + 1))
        raise FetchError(last_err or f"failed: {url}")

    # ---------- stats REST (game level) ----------
    # Since 2026-12-17 the stats REST only accepts NHL.com's canonical query shape: the season as a
    # range written `gameTypeId=G and seasonId<=S and seasonId>=S`, optionally led by
    # `franchiseId=F and `; any gameDate filter, other sort keys order, or a page start that is not a
    # multiple of the page size is rejected with HTTP 400 "Unsupported request (...)". Results are
    # still capped at 10,000 rows per query, so a season is fetched one franchise at a time
    # (a franchise-season is ~1,600 skater-game rows). Checked 2026-12-18.
    FRANCHISES = range(1, 41)

    def stats_report(self, kind: str, report: str, season: int, game_type: int = REGULAR_SEASON,
                     page_size: int = 100, extra_exp: str = "", workers: int = 6, **_ignored) -> list[dict]:
        """All game-level rows of a stats report for one season.

        kind: 'skater' or 'goalie'; report: 'summary', 'realtime', ...
        Fetched per franchise (ids 1-40; defunct ones return nothing), each paged by `page_size`.
        """
        from concurrent.futures import ThreadPoolExecutor

        chunks = list(ThreadPoolExecutor(max_workers=workers).map(
            lambda f: self._report_franchise(kind, report, season, game_type, page_size, extra_exp, f),
            self.FRANCHISES))
        seen, out = set(), []
        for r in (r for c in chunks for r in c):
            key = (r.get("playerId"), r.get("gameId"))
            if key in seen and key != (None, None):
                continue
            seen.add(key)
            out.append(r)
        return out

    def _report_franchise(self, kind, report, season, game_type, page_size, extra_exp, franchise) -> list[dict]:
        sort = json.dumps([{"property": "gameId", "direction": "ASC"},
                           {"property": "playerId", "direction": "ASC"}], separators=(",", ":"))
        exp = f"franchiseId={franchise} and gameTypeId={game_type} and seasonId<={season} and seasonId>={season}"
        if extra_exp:
            exp += f" and {extra_exp}"
        permanent = season < CURRENT_SEASON
        rows: list[dict] = []
        start = 0
        while True:
            q = urllib.parse.urlencode({
                "isAggregate": "false", "isGame": "true", "sort": sort, "start": start,
                "limit": page_size, "cayenneExp": exp,
            })
            data = self.get_json(f"{STATS_BASE}/{kind}/{report}?{q}", permanent=permanent)
            batch = data.get("data", [])
            total = int(data.get("total", 0))
            if start == 0 and total >= 10000:
                raise FetchError(f"{kind}/{report} {season} franchise {franchise}: {total} rows hits the 10k cap")
            rows.extend(batch)
            start += page_size
            if len(batch) < page_size or start >= total:
                break
        return rows

    # ---------- schedule ----------
    def schedule_week(self, date: str) -> dict:
        """api-web schedule for the 7-day 'gameWeek' starting at `date` (YYYY-MM-DD)."""
        return self.get_json(f"{WEB_BASE}/schedule/{date}")


def club_schedule(client: Client, team: str, season: int) -> list[dict]:
    """All games for a team in a season (api-web club-schedule-season)."""
    data = client.get_json(f"{WEB_BASE}/club-schedule-season/{team}/{season}")
    return data.get("games", [])
