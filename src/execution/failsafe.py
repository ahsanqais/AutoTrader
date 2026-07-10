"""failsafe — Kill Switch: نظام إيقاف طوارئ يوقف التداول عند تجاوز حدود الخسارة (مرحلة 6).

بُني من المرحلة 4 لا مُلحقاً في النهاية (دستور المشروع: "الحماية... مدمجة من
المرحلة 4 لا ملحقة"). التشغيل الحيّ (orchestrator) يستشير `can_open_new_position`
قبل كل أمر، ويُغذّي `on_equity_update`/`on_trade_closed` من كل شمعة/صفقة.

⚠ قرار تصميم متعمّد: **لا استئناف تلقائي**. بمجرّد أن يُطلَق المفتاح (triggered=True)
يبقى كذلك حتى `reset()` يدوي صريح — القصد مراجعة بشرية للسبب قبل استئناف التداول،
لا خوارزمية تقرّر بنفسها متى "تعافت" الأمور.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone


@dataclass(frozen=True)
class KillSwitchConfig:
    max_daily_loss_pct: float = 0.05      # دستور settings: max_daily_loss
    max_total_drawdown_pct: float = 0.15  # دستور settings: max_drawdown
    max_consecutive_losses: int = 5
    max_open_positions: int = 1           # صفقة واحدة في الوقت (دستور §1.5)


@dataclass
class KillSwitchState:
    triggered: bool = False
    reason: str = ""
    triggered_at: datetime | None = None
    day_start_equity: float = 0.0
    day_start_date: date = field(default_factory=date.today)
    peak_equity: float = 0.0
    consecutive_losses: int = 0
    last_equity: float = 0.0


class KillSwitch:
    """يُستدعى من orchestrator عند كل تحديث حقيقي (سعر/إغلاق صفقة) — لا يخمّن بمفرده."""

    def __init__(self, config: KillSwitchConfig, initial_equity: float):
        self.config = config
        self.state = KillSwitchState(
            day_start_equity=initial_equity, peak_equity=initial_equity,
            last_equity=initial_equity, day_start_date=date.today(),
        )

    def on_equity_update(self, current_equity: float) -> None:
        """يُستدعى دورياً (كل شمعة/تِك) بقيمة equity الحساب الفعلية من MT5."""
        self._roll_day_if_needed(current_equity)
        self.state.last_equity = current_equity
        self.state.peak_equity = max(self.state.peak_equity, current_equity)

        daily_loss_pct = self._safe_ratio(
            self.state.day_start_equity - current_equity, self.state.day_start_equity
        )
        total_dd_pct = self._safe_ratio(self.state.peak_equity - current_equity, self.state.peak_equity)

        if daily_loss_pct >= self.config.max_daily_loss_pct:
            self._trigger(
                f"تجاوز حدّ الخسارة اليومية: {daily_loss_pct:.2%} >= {self.config.max_daily_loss_pct:.2%}"
            )
        elif total_dd_pct >= self.config.max_total_drawdown_pct:
            self._trigger(
                f"تجاوز حدّ التراجع الكلي: {total_dd_pct:.2%} >= {self.config.max_total_drawdown_pct:.2%}"
            )

    def on_trade_closed(self, pnl: float) -> None:
        """يُستدعى فور إغلاق كل صفقة حيّة (من mt5_broker بعد التسوية)."""
        if pnl < 0:
            self.state.consecutive_losses += 1
            if self.state.consecutive_losses >= self.config.max_consecutive_losses:
                self._trigger(
                    f"{self.state.consecutive_losses} خسائر متتالية >= الحدّ "
                    f"{self.config.max_consecutive_losses}"
                )
        else:
            self.state.consecutive_losses = 0

    def can_open_new_position(self, current_open_count: int) -> bool:
        if self.state.triggered:
            return False
        return current_open_count < self.config.max_open_positions

    def reset(self, note: str = "") -> None:
        """إعادة تعيين **يدوية فقط** — استدعِها بعد مراجعة بشرية للسبب."""
        self.state.triggered = False
        self.state.reason = f"reset: {note}" if note else ""
        self.state.triggered_at = None
        self.state.consecutive_losses = 0

    def to_dict(self) -> dict:
        """تسلسل الحالة لأمان إعادة تشغيل الحلقة الحيّة (src/monitoring/tracker.py)."""
        s = self.state
        return {
            "triggered": s.triggered,
            "reason": s.reason,
            "triggered_at": s.triggered_at.isoformat() if s.triggered_at else None,
            "day_start_equity": s.day_start_equity,
            "day_start_date": s.day_start_date.isoformat(),
            "peak_equity": s.peak_equity,
            "consecutive_losses": s.consecutive_losses,
            "last_equity": s.last_equity,
        }

    @classmethod
    def from_dict(cls, config: KillSwitchConfig, data: dict) -> "KillSwitch":
        """يبني KillSwitch من حالة محفوظة — تُستخدم عند إعادة تشغيل الحلقة بعد

        انقطاع/إعادة تشغيل الجهاز، بدل البدء بحالة صفرية تُفقد معها ذاكرة
        الخسائر المتتالية/قمة equity (قد تُخفي تجاوز حدّ فعلياً حدث قبل الانقطاع)."""
        switch = cls(config, initial_equity=data["day_start_equity"])
        switch.state = KillSwitchState(
            triggered=data["triggered"],
            reason=data["reason"],
            triggered_at=datetime.fromisoformat(data["triggered_at"]) if data["triggered_at"] else None,
            day_start_equity=data["day_start_equity"],
            day_start_date=date.fromisoformat(data["day_start_date"]),
            peak_equity=data["peak_equity"],
            consecutive_losses=data["consecutive_losses"],
            last_equity=data["last_equity"],
        )
        return switch

    # ─────────────────────────────────────────────────────────────────
    def _roll_day_if_needed(self, current_equity: float) -> None:
        today = date.today()
        if today != self.state.day_start_date:
            self.state.day_start_date = today
            self.state.day_start_equity = current_equity

    def _trigger(self, reason: str) -> None:
        if not self.state.triggered:
            self.state.triggered = True
            self.state.reason = reason
            self.state.triggered_at = datetime.now(timezone.utc)

    @staticmethod
    def _safe_ratio(numerator: float, denominator: float) -> float:
        return numerator / denominator if denominator > 0 else 0.0
