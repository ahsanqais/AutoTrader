"""
EMA — المتوسط المتحرك الأسي
==============================
يُستخدم كفلتر اتجاه في MFS (EMA 50/200 crossover).

المحرك: core.ema (alpha=2/(len+1)، بذرة أول قيمة — مطابقة Pine) — لا pandas-ta.
"""
from __future__ import annotations

import pandas as pd

from src.strategies.indicators import core


def calculate_ema(df: pd.DataFrame, length: int = 50) -> pd.Series:
    """حساب EMA لطول محدد.

    Args:
        df: DataFrame بأعمدة OHLCV (lowercase).
        length: طول المتوسط (افتراضي 50).

    Returns:
        pd.Series بقيم EMA.
    """
    return core.ema(df["close"], length)


def calculate_ema_crossover(
    df: pd.DataFrame,
    fast_length: int = 50,
    slow_length: int = 200,
) -> pd.DataFrame:
    """كشف تقاطع EMA السريع/البطيء.

    Args:
        df: DataFrame بأعمدة OHLCV.
        fast_length: طول EMA السريع (50).
        slow_length: طول EMA البطيء (200).

    Returns:
        DataFrame بأعمدة:
            ema_fast, ema_slow, ema_bullish (bool),
            ema_cross_up (bool), ema_cross_down (bool)
    """
    ema_fast = core.ema(df["close"], fast_length)
    ema_slow = core.ema(df["close"], slow_length)

    result = pd.DataFrame(index=df.index)
    result["ema_fast"] = ema_fast
    result["ema_slow"] = ema_slow
    result["ema_bullish"] = ema_fast > ema_slow
    result["ema_cross_up"] = core.crossover(ema_fast, ema_slow)
    result["ema_cross_down"] = core.crossunder(ema_fast, ema_slow)

    return result
