"""Name lookup and the combined projection table used by the CLI."""
from __future__ import annotations

import re
import tomllib
import unicodedata
from pathlib import Path

import pandas as pd


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]", "", s.lower().replace("-", " ")).strip()


def find(table: pd.DataFrame, name: str) -> pd.Series | None:
    """Match 'First Last' or 'First Last (TEAM)'; most recently active wins ties."""
    m = re.match(r"^(.*?)\s*\((\w{3})\)\s*$", name)
    team = None
    if m:
        name, team = m.group(1), m.group(2).upper()
    key = norm(name)
    cand = table[table["name"].map(norm) == key]
    if cand.empty:
        last = key.split()[-1] if key else ""
        cand = table[table["name"].map(lambda n: norm(n).split()[-1:] == [last] and norm(n)[:1] == key[:1])]
        if cand["playerId"].nunique() != 1:  # fuzzy match only when unambiguous
            return None
    if team is not None:
        cand = cand[cand["team"] == team]
    if cand.empty:
        return None
    return cand.sort_values("last_date").iloc[-1]


def load_roster(path: Path) -> dict[str, list[str]]:
    with open(path, "rb") as f:
        return tomllib.load(f)
