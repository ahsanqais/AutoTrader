"""اختبار واجهة التقويم الاقتصادي — منطق صرف، لا شبكة."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from src.ai_engine.calendar import CalendarEvent, is_event_risk_high, load_manual_calendar


def test_no_events_means_no_risk():
    flag, reason = is_event_risk_high([], datetime.now(timezone.utc))
    assert flag is False
    assert reason == ""


def test_high_impact_event_within_lookahead_triggers():
    now = datetime(2026, 7, 15, 12, 0, tzinfo=timezone.utc)
    events = [CalendarEvent(time=now + timedelta(hours=1), impact="high", title="FOMC")]
    flag, reason = is_event_risk_high(events, now, lookahead_hours=2.0)
    assert flag is True
    assert "FOMC" in reason


def test_medium_impact_event_does_not_trigger():
    now = datetime(2026, 7, 15, 12, 0, tzinfo=timezone.utc)
    events = [CalendarEvent(time=now + timedelta(hours=1), impact="medium", title="CPI")]
    flag, _ = is_event_risk_high(events, now, lookahead_hours=2.0)
    assert flag is False


def test_event_outside_window_does_not_trigger():
    now = datetime(2026, 7, 15, 12, 0, tzinfo=timezone.utc)
    events = [CalendarEvent(time=now + timedelta(hours=5), impact="high", title="NFP")]
    flag, _ = is_event_risk_high(events, now, lookahead_hours=2.0)
    assert flag is False


def test_recent_past_high_impact_event_triggers_lookbehind():
    now = datetime(2026, 7, 15, 12, 0, tzinfo=timezone.utc)
    events = [CalendarEvent(time=now - timedelta(minutes=15), impact="high", title="Rate decision")]
    flag, reason = is_event_risk_high(events, now, lookbehind_hours=0.5)
    assert flag is True
    assert "Rate decision" in reason


def test_load_manual_calendar_missing_file_returns_empty():
    assert load_manual_calendar(Path("does_not_exist_anywhere.yaml")) == []


def test_load_manual_calendar_empty_events_returns_empty(tmp_path: Path):
    path = tmp_path / "cal.yaml"
    path.write_text("events: []\n", encoding="utf-8")
    assert load_manual_calendar(path) == []


def test_load_manual_calendar_parses_entries(tmp_path: Path):
    path = tmp_path / "cal.yaml"
    data = {
        "events": [
            {"time": "2026-07-15T14:30:00+00:00", "impact": "high", "title": "FOMC"},
            {"time": "2026-07-16T08:30:00+00:00", "impact": "medium", "title": "CPI"},
        ]
    }
    path.write_text(yaml.dump(data), encoding="utf-8")
    events = load_manual_calendar(path)
    assert len(events) == 2
    assert events[0].impact == "high"
    assert events[0].title == "FOMC"
    assert events[0].time == datetime(2026, 7, 15, 14, 30, tzinfo=timezone.utc)


def test_real_config_file_loads_without_error():
    """config/economic_calendar.yaml يجب أن يبقى صالحاً (فارغ بالتصميم — لا تواريخ مُختلَقة)."""
    path = Path(__file__).resolve().parent.parent / "config" / "economic_calendar.yaml"
    events = load_manual_calendar(path)
    assert events == []
