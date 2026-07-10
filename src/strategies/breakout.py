"""Breakout — استراتيجية اختراق قناة Donchian (تصميم أصلي، لا مصدر Pine — دستور §4.1:

"لم نبنِه بعد"). قريبة من تتبّع الترند لكنها تلتقط **بداية** الحركة: تدخل عند كسر
أعلى/أدنى سعر لآخر N شمعة (لا التقاطع/الزخم التراكمي كما في MFS).

⚠ Fixed R:R هو الافتراضي (compute_sl_tp الموروث) — لكن use_trailing_stop=True يفعّل
   ملاحقة ربح بأسلوب Chandelier Exit (BaseStrategy.trailing_sl_update، دعمه المحرك
   2026-07-08 بعد إثبات عدم تأثيره على MFS تجريبياً — راجع gate-zero في الذاكرة).
   عندها compute_sl_tp يُعطِّل TP الثابت (∞) — الخروج الوحيد للربح هو الملاحقة.

⚠ use_regime_filter=True يحاكي طبقة AI veto الحيّة (orchestrator.apply_ai_veto):
   يمنع دخولاً **جديداً** حين ATR الحالي يتجاوز متوسطه الطويل بمضاعف قفزة. هذه العتبة
   (regime_atr_spike_mult) مُثبَّتة يدوياً دائماً — لا تُبحث بـ Optuna أبداً، لأن البحث
   فيها يعادل حذف أسوأ الفترات تاريخياً من العيّنة (فلتر يصبح selector بأثر رجعي، لا
   محاكاة فيتو حقيقية). لا يُغلق صفقة مفتوحة (مطابقة لدلالات الفيتو الحيّ: يمنع فتح،
   لا يُصفّي قسراً).

⚠ use_vol يعتمد على عمود volume في df — Tick Volume من MT5 (copy_rates) أو 0.0
   من csv_loader إن غاب الحجم الحقيقي في المصدر (راجع الملفين مباشرة).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, StrategyMetadata, StrategyType
from src.strategies.indicators import core


class BreakoutStrategy(BaseStrategy):
    """اختراق Donchian(N) + تأكيد ATR/حجم + فلتر نظام سوق اختياري + ملاحقة ربح اختيارية."""

    def default_params(self) -> dict[str, Any]:
        return {
            # 1 — قناة Donchian (زناد الدخول)
            "donchian_len": 20,
            # 2 — تأكيد الزخم (ATR + Tick Volume)
            "use_atr_confirm": True, "atr_confirm_mult": 0.5,
            "use_vol": False, "vol_len": 20, "vol_mult": 1.2,
            # 3 — فلتر اتجاه EMA طويل (اختياري، معطّل افتراضياً لعزل حافة الاختراق وحدها)
            "use_trend_filter": False, "trend_ema_len": 200,
            # 4 — فلتر نظام السوق (محاكاة AI veto — راجع رأس الملف؛ عتبة مُثبَّتة دائماً)
            "use_regime_filter": False, "regime_atr_baseline_len": 100, "regime_atr_spike_mult": 2.0,
            # 5 — المخاطر (Fixed R:R افتراضياً؛ أو ملاحقة ربح — راجع رأس الملف)
            "risk_mode": "atr", "atr_len": 14,
            "sl_coef": 2.0, "rr_ratio": 1.5, "sl_floor": 2.50,
            "use_trailing_stop": False, "trail_atr_mult": 2.5,
            # 6 — الجلسة (معطّلة افتراضياً)
            "use_session": False, "session_start": "00:00", "session_end": "23:59",
            "session_tz": "Asia/Jerusalem", "close_eos": False,
        }

    def metadata(self) -> StrategyMetadata:
        return StrategyMetadata(
            name="Breakout", version="v2-regime-trailing", strategy_type=StrategyType.BREAKOUT,
            description=(
                "اختراق قناة Donchian(N) + تأكيد ATR/حجم + فلتر نظام سوق اختياري (محاكاة AI veto) "
                "+ ملاحقة ربح اختيارية (Chandelier Exit). تصميم أصلي (لا مصدر Pine)."
            ),
            suitable_markets=["trending"],
            suitable_timeframes=["1h", "4h"],
            pine_source="",
        )

    # ─────────────────────────────────────────────────────────────────
    def compute_sl_tp(self, entry_price: float, atr_value: float, direction: int) -> dict:
        result = super().compute_sl_tp(entry_price, atr_value, direction)
        if self.params.get("use_trailing_stop", False):
            # TP الثابت يُعطَّل — الخروج الوحيد للربح هو trailing_sl_update (ملاحقة لا سقف)
            result["tp_price"] = float("inf") if direction == 1 else float("-inf")
            result["tp_distance"] = float("inf")
        return result

    def trailing_sl_update(
        self, trade: Any, bar_high: float, bar_low: float, bar_close: float, atr_value: float
    ) -> float | None:
        """Chandelier Exit: أعلى high (Long) / أدنى low (Short) منذ الدخول ∓ trail_atr_mult×ATR."""
        p = self.params
        if not p.get("use_trailing_stop", False) or np.isnan(atr_value):
            return None
        k = p["trail_atr_mult"]
        base = trade.trail_extremum if trade.trail_extremum is not None else trade.entry_price
        if trade.direction == 1:
            new_extremum = max(base, bar_high)
            trade.trail_extremum = new_extremum
            return new_extremum - k * atr_value
        else:
            new_extremum = min(base, bar_low)
            trade.trail_extremum = new_extremum
            return new_extremum + k * atr_value

    # ─────────────────────────────────────────────────────────────────
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        close, high, low = df["close"], df["high"], df["low"]
        idx = df.index
        true_series = pd.Series(True, index=idx)

        atr_val = core.atr(high, low, close, p["atr_len"])

        # ── قناة Donchian: أعلى/أدنى سعر لآخر N شمعة **سابقة** (shift(1) يمنع lookahead) ──
        donchian_upper = high.rolling(p["donchian_len"]).max().shift(1)
        donchian_lower = low.rolling(p["donchian_len"]).min().shift(1)

        long_trig = close > donchian_upper
        short_trig = close < donchian_lower

        # ── تأكيد الزخم: يتجاوز حافة القناة بمضاعف ATR، لا كسراً هامشياً عند الحافة ──
        if p["use_atr_confirm"]:
            atr_confirm_long = close > (donchian_upper + p["atr_confirm_mult"] * atr_val)
            atr_confirm_short = close < (donchian_lower - p["atr_confirm_mult"] * atr_val)
        else:
            atr_confirm_long = atr_confirm_short = true_series

        # ── الحجم (اختياري — معطّل افتراضياً، راجع رأس الملف) ──
        if p["use_vol"]:
            vol_sma_prev = core.sma(df["volume"], p["vol_len"]).shift(1)
            vol_ok = df["volume"] > (vol_sma_prev * p["vol_mult"])
        else:
            vol_ok = true_series

        # ── فلتر اتجاه EMA طويل (اختياري) — يمنع اختراقاً معاكساً للاتجاه العام ──
        if p["use_trend_filter"]:
            trend_ema = core.ema(close, p["trend_ema_len"])
            trend_long_ok = close > trend_ema
            trend_short_ok = close < trend_ema
        else:
            trend_long_ok = trend_short_ok = true_series

        # ── فلتر نظام السوق (اختياري) — محاكاة AI veto: يمنع دخولاً جديداً حين ATR الحالي
        # يتجاوز متوسطه الطويل بمضاعف قفزة (قفزة تقلّب شبيهة بأزمة/حدث سياسي حاد). shift(1)
        # يستثني الشمعة الحالية من متوسطها الخاص — نقيس مقابل "الطبيعي قبل هذه القفزة" لا
        # متوسطاً امتصّ القفزة نفسها جزئياً. عتبة regime_atr_spike_mult مُثبَّتة دائماً (لا Optuna).
        if p["use_regime_filter"]:
            atr_baseline = core.sma(atr_val, p["regime_atr_baseline_len"]).shift(1)
            regime_ok = atr_val < (atr_baseline * p["regime_atr_spike_mult"])
        else:
            regime_ok = true_series

        # ── الجلسة (اختياري) ──
        bar_seconds = self._infer_bar_seconds(idx)
        sess_relevant = bar_seconds <= 3600
        if p["use_session"] and sess_relevant:
            sess_ok = self._session_mask(idx, p["session_start"], p["session_end"], p["session_tz"])
        else:
            sess_ok = true_series

        long_cond = (
            long_trig.to_numpy() & atr_confirm_long.to_numpy() & vol_ok.to_numpy()
            & trend_long_ok.to_numpy() & regime_ok.to_numpy() & sess_ok.to_numpy()
        )
        short_cond = (
            short_trig.to_numpy() & atr_confirm_short.to_numpy() & vol_ok.to_numpy()
            & trend_short_ok.to_numpy() & regime_ok.to_numpy() & sess_ok.to_numpy()
        )
        signal = np.where(long_cond, 1, np.where(short_cond, -1, 0))

        out = pd.DataFrame(index=idx)
        out["signal"] = signal
        out["atr"] = atr_val
        return out

    # ─────────────────────────────────────────────────────────────────
    @staticmethod
    def _infer_bar_seconds(idx: pd.DatetimeIndex) -> int:
        diffs = idx.to_series().diff().dropna()
        return int(diffs.median().total_seconds()) if not diffs.empty else 3600

    @staticmethod
    def _session_mask(idx: pd.DatetimeIndex, start: str, end: str, tz: str) -> pd.Series:
        local = idx.tz_convert(tz) if idx.tz is not None else idx.tz_localize("UTC").tz_convert(tz)
        times = local.time
        start_t = pd.to_datetime(start, format="%H:%M").time()
        end_t = pd.to_datetime(end, format="%H:%M").time()
        if start_t <= end_t:
            mask = (times >= start_t) & (times < end_t)
        else:
            mask = (times >= start_t) | (times < end_t)
        return pd.Series(mask, index=idx)
