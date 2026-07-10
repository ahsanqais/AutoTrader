"""
BaseStrategy — الفئة الأم لكل الاستراتيجيات
===========================================

كل استراتيجية ترث هذه الفئة وتُنفّذ:
    1. generate_signals()  → إشارات Buy/Sell/Hold
    2. get_params()        → إعدادات الاستراتيجية الحالية
    3. metadata            → الاسم، النوع، الأسواق المناسبة

الثوابت المعمارية (من المرجع الهندسي):
    - الدخول على افتتاح الشمعة التالية
    - SL/TP مجمّدان عند الدخول
    - صفقة واحدة في الوقت
    - حجم ثابت في الباكتست
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.strategies.indicators.atr import calculate_atr, calculate_sl_tp


# ─── ثوابت ──────────────────────────────────────────────────────────────

class Signal(int, Enum):
    """إشارة التداول."""
    BUY = 1
    HOLD = 0
    SELL = -1


class StrategyType(str, Enum):
    """نوع الاستراتيجية."""
    TREND_FOLLOWING = "trend_following"
    MEAN_REVERSION = "mean_reversion"
    BREAKOUT = "breakout"
    SR_BOUNCE = "sr_bounce"


@dataclass
class StrategyMetadata:
    """بيانات وصفية للاستراتيجية."""
    name: str
    version: str
    strategy_type: StrategyType
    description: str
    suitable_markets: list[str] = field(default_factory=list)
    suitable_timeframes: list[str] = field(default_factory=list)
    pine_source: str = ""  # مسار ملف Pine Script الأصلي


@dataclass
class TradeSetup:
    """إعداد صفقة مقترحة من الاستراتيجية."""
    signal: Signal
    entry_price: float              # سعر الدخول المتوقع (open الشمعة التالية)
    sl_price: float                 # سعر وقف الخسارة
    tp_price: float                 # سعر جني الأرباح
    atr_at_entry: float             # ATR المجمّد
    sl_source: str = "ATR"          # مصدر SL: "ATR" أو "Floor" أو "Fixed"
    confidence: float = 1.0         # درجة الثقة (0-1)
    reason: str = ""                # سبب الإشارة
    bar_index: int = 0              # فهرس شمعة الإشارة


# ─── بروفايلات الفريمات ───────────────────────────────────────────────

def get_timeframe_category(timeframe_minutes: int) -> str:
    """تصنيف الفريم حسب الدقائق.
    
    Returns: 'scalp' (<=15m), 'intraday' (>15m <=60m), 'swing' (>60m)
    """
    if timeframe_minutes <= 15:
        return "scalp"
    elif timeframe_minutes <= 60:
        return "intraday"
    else:
        return "swing"


# ─── الفئة الأم ───────────────────────────────────────────────────────

class BaseStrategy(ABC):
    """الفئة الأم لكل الاستراتيجيات.
    
    كل استراتيجية ترث هذه الفئة وتُنفّذ generate_signals().
    الفئة توفّر البنية التحتية المشتركة:
    SL/TP calculation, ATR handling, timeframe profiles.
    """

    def __init__(self, params: dict[str, Any] | None = None):
        """Args:
            params: إعدادات مخصصة (تُدمج مع الافتراضية).
        """
        self._params = {**self.default_params()}
        if params:
            self._params.update(params)

    # ─── مطلوب من الفئات الفرعية ─────────────────────────────────────

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """توليد إشارات التداول.
        
        Args:
            df: DataFrame بأعمدة OHLCV (أحرف صغيرة).
            
        Returns:
            DataFrame بإضافة أعمدة:
                signal: إشارة (1=Buy, -1=Sell, 0=Hold)
                + أي أعمدة إضافية تحتاجها الاستراتيجية
        """
        ...

    @abstractmethod
    def metadata(self) -> StrategyMetadata:
        """إرجاع بيانات وصفية للاستراتيجية."""
        ...

    @abstractmethod
    def default_params(self) -> dict[str, Any]:
        """الإعدادات الافتراضية للاستراتيجية."""
        ...

    # ─── مشترك ──────────────────────────────────────────────────────────

    @property
    def params(self) -> dict[str, Any]:
        """الإعدادات الحالية."""
        return self._params.copy()

    def update_params(self, new_params: dict[str, Any]) -> None:
        """تحديث الإعدادات."""
        self._params.update(new_params)

    def compute_sl_tp(
        self,
        entry_price: float,
        atr_value: float,
        direction: int,
    ) -> dict:
        """حساب SL/TP بناءً على إعدادات الاستراتيجية.
        
        يستخدم ATR المجمّد عند الدخول (قاعدة معمارية ثابتة).
        """
        p = self._params
        risk_mode = p.get("risk_mode", "atr")

        if risk_mode == "atr":
            return calculate_sl_tp(
                entry_price=entry_price,
                atr_value=atr_value,
                direction=direction,
                sl_coef=p.get("sl_coef", 1.5),
                rr_ratio=p.get("rr_ratio", 2.0),
                sl_floor=p.get("sl_floor", 2.50),  # بالدولار (إصلاح مشكلة التك)
            )
        else:  # fixed
            sl_dist = p.get("sl_fixed", 5.0)  # بالدولار
            tp_dist = p.get("tp_fixed", 7.5)  # بالدولار
            if direction == 1:
                return {
                    "sl_distance": sl_dist,
                    "tp_distance": tp_dist,
                    "sl_price": entry_price - sl_dist,
                    "tp_price": entry_price + tp_dist,
                }
            else:
                return {
                    "sl_distance": sl_dist,
                    "tp_distance": tp_dist,
                    "sl_price": entry_price + sl_dist,
                    "tp_price": entry_price - tp_dist,
                }

    def get_auto_profile(self, timeframe_minutes: int) -> dict[str, Any]:
        """إرجاع بروفايل Auto حسب الفريم.

        الفئات الفرعية تُعيد تعريفه لتوفير بروفايلات مخصصة.
        """
        return self.default_params()

    # ─── تغذية راجعة اختيارية من المحرك (حالات مثل SRB regime pause) ──────
    # الافتراضي: لا أثر — استراتيجيات بلا حالة (مثل MFS) لا تحتاج تجاوزهما.
    # الاستراتيجيات ذات الحالة (مثل SRB: توقّف بعد صفقة خاسرة حتى محور جديد)
    # تُخزّن حالتها الداخلية في generate_signals() ثم تستخدمها هنا.

    def on_trade_closed(self, trade: Any) -> None:
        """يستدعيه المحرك فور إغلاق كل صفقة (Trade من backtesting.engine)."""
        return None

    def signal_override(self, bar_index: int, raw_signal: int) -> int:
        """فرصة أخيرة لتعديل/إلغاء إشارة قبل أن ينفّذها المحرك عند الشمعة التالية.

        Args:
            bar_index: فهرس الشمعة التي وُلِّدت عندها raw_signal (0-based، df الأصلي).
            raw_signal: الإشارة الخام من عمود 'signal' في generate_signals().
        Returns:
            الإشارة النهائية (افتراضياً: raw_signal بلا تعديل).
        """
        return raw_signal

    def trailing_sl_update(
        self, trade: Any, bar_high: float, bar_low: float, bar_close: float, atr_value: float
    ) -> Optional[float]:
        """فرصة تحديث SL لصفقة مفتوحة — يُستدعى بعد فحص ضرب SL/TP لكل شمعة (بيانات هذه الشمعة
        بعد أن أُغلقت فعلياً — لا lookahead، نفس انضباط "إشارة على الإغلاق، تنفيذ بالتالي").

        المحرك يفرض ratchet دفاعياً (تشديد الوقف فقط، لا تخفيفه) بغضّ النظر عمّا يُعاد هنا.

        Returns:
            سعر SL جديد مقترح، أو None لعدم التغيير. الافتراضي: بلا ملاحقة (استراتيجيات بلا حالة
            مثل MFS لا تحتاج تجاوزه — تماماً كـ on_trade_closed/signal_override).
        """
        return None

    def __repr__(self) -> str:
        meta = self.metadata()
        return f"{meta.name} v{meta.version} ({meta.strategy_type.value})"
