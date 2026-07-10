"""calendar — واجهة خطر الأحداث الاقتصادية. مصدر البيانات **يدوي حالياً**.

⚠ أمانة متعمّدة: لا يوجد اشتراك API تقويم اقتصادي حيّ في هذا المشروع بعد. هذا
الملف يوفّر الواجهة (CalendarEvent, is_event_risk_high) وتحميلاً من ملف YAML
يدوي — لا يختلق تواريخ أحداث حقيقية (قرارات فائدة، NFP...). المستخدم يملأ
config/economic_calendar.yaml بنفسه، أو يُستبدل load_manual_calendar لاحقاً
بمصدر API حقيقي (نفس التوقيع، بلا تغيير في is_event_risk_high ولا المستدعي).

مطابقة مانيوال SRB: "أطفئ [أدوات الارتداد] يدوياً قبل الأحداث المعروفة مسبقاً
من التقويم الاقتصادي" — event_risk_high هو الترميز الآلي لهذه القاعدة.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import yaml

Impact = Literal["low", "medium", "high"]


@dataclass(frozen=True)
class CalendarEvent:
    time: datetime       # UTC
    impact: Impact
    title: str


def is_event_risk_high(
    events: list[CalendarEvent], now: datetime, lookahead_hours: float = 2.0, lookbehind_hours: float = 0.5
) -> tuple[bool, str]:
    """True إن وُجد حدث impact=high ضمن نافذة [now-lookbehind, now+lookahead].

    النافذة الخلفية القصيرة (افتراضي 30 دقيقة) تغطي فترة التذبذب العنيف مباشرة
    بعد الحدث (السبريد يتّسع، المستويات تُكسر بلا ارتداد — دستور SRB_manual §4.2).
    """
    window_start = now - timedelta(hours=lookbehind_hours)
    window_end = now + timedelta(hours=lookahead_hours)
    for event in events:
        if event.impact == "high" and window_start <= event.time <= window_end:
            return True, f"{event.title} @ {event.time.isoformat()}"
    return False, ""


def load_manual_calendar(path: Path) -> list[CalendarEvent]:
    """يحمّل تقويماً يدوياً من YAML. ملف غائب أو فارغ ⟵ قائمة فارغة (لا خطأ، لا افتراض).

    الصيغة المتوقّعة:
        events:
          - time: "2026-07-15T14:30:00+00:00"
            impact: high
            title: "مثال — استبدله بحدث حقيقي من تقويمك"
    """
    if not path.exists():
        return []

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    events: list[CalendarEvent] = []
    for entry in data.get("events") or []:
        events.append(
            CalendarEvent(
                time=datetime.fromisoformat(entry["time"]),
                impact=entry.get("impact", "medium"),
                title=entry.get("title", ""),
            )
        )
    return events
