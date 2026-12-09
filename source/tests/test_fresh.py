"""Availability and freshness guard (dashboard/fresh.py): the McAvoy miss of 2026-12-08."""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
import fresh  # noqa: E402

NOW = datetime(2026, 12, 9, 5, 0, tzinfo=timezone.utc)


def setup(tmp_path, monkeypatch, pulls, others=None, tx=None):
    (tmp_path / "league").mkdir()
    (tmp_path / "pulls.json").write_text(json.dumps(pulls))
    (tmp_path / "league" / "others.json").write_text(json.dumps(others or {"teams": {}}))
    if tx is not None:
        (tmp_path / "transactions.json").write_text(json.dumps(tx))
    monkeypatch.setattr(fresh, "ESPN", tmp_path)
    monkeypatch.setattr(fresh, "PULLS", tmp_path / "pulls.json")


def iso(h):
    return (NOW - timedelta(hours=h)).isoformat()


def test_claimed_player_is_taken(tmp_path, monkeypatch):
    tx = {"rows": [{"ts": "2026-12-08T12:57:42Z", "team": "Beauty and the Crease", "add": ["Charlie McAvoy"], "drop": ["Adam Edstrom"]},
                   {"ts": "2026-12-01T12:00:00Z", "team": "X", "add": ["Adam Edstrom"], "drop": []}]}
    others = {"teams": {"Beauty and the Crease": {"skaters": [["Nico Hischier", "NJD"]], "goalies": []}}}
    setup(tmp_path, monkeypatch, {}, others, tx)
    t = fresh.taken()
    assert "charliemcavoy" in t and "nicohischier" in t
    assert "adamedstrom" not in t  # dropped after his add: available again


def test_adds_blocked_past_24h(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, {"free_agents": iso(25), "league": iso(1), "transactions": iso(1), "roster": iso(1), "matchup": iso(1)})
    c = fresh.check(NOW)
    assert not c["adds_ok"] and "25 h old" in c["problems"][0]


def test_adds_blocked_without_availability_check(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, {"free_agents": iso(2), "league": iso(30), "roster": iso(1), "matchup": iso(1)})
    assert not fresh.check(NOW)["adds_ok"]


def test_adds_ok_when_fresh(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, {"free_agents": iso(2), "scan": iso(2), "transactions": iso(1), "roster": iso(1), "matchup": iso(1)})
    c = fresh.check(NOW)
    assert c["adds_ok"] and not c["warnings"]


def test_old_scan_pages_left_out(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, {"free_agents": iso(2), "scan": iso(80), "transactions": iso(1), "roster": iso(1), "matchup": iso(1)})
    assert not fresh.use_scan()
    assert any("Per-position" in w for w in fresh.check(NOW)["warnings"])


def test_no_pull_record_blocks(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, {})
    c = fresh.check(NOW)
    assert not c["adds_ok"] and c["warnings"]


def test_autostamp_uses_content_not_file_time(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, {"free_agents": iso(30)})
    (tmp_path / "free_agents_all.json").write_text("[1]")
    assert "free_agents" in fresh.autostamp(NOW)               # first sight: hash recorded, old time kept
    assert fresh.pulls()["free_agents"] == NOW - timedelta(hours=30)
    import os, time
    os.utime(tmp_path / "free_agents_all.json", (time.time(), time.time()))  # a copy: new mtime, same content
    assert fresh.autostamp(NOW) == []
    (tmp_path / "free_agents_all.json").write_text("[2]")     # a real new pull
    assert fresh.autostamp(NOW) == ["free_agents"] and fresh.pulls()["free_agents"] == NOW
