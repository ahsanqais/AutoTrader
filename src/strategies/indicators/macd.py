"""
MACD — زناد الدخول
===================
يُستخدم كزناد أساسي في MFS. التقاطع الصعودي = فرصة Long، الهبوطي = فرصة Short.

المحرك: core.macd (ema بمطابقة Pine) — لا pandas-ta.
"""
from __future__ import annotations

import pandas as pd

from src.strategies.indicators import core


def calculate_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """حساب MACD مع خطوط التقاطع.

    Args:
        df: DataFrame بأعمدة OHLCV.
        fast: طول EMA السريع (12).
        slow: طول EMA البطيء (26).
        signal: طول خط الإشارة (9).

    Returns:
        DataFrame بأعمدة:
            macd_line, macd_signal, macd_hist,
            macd_cross_up (bool), macd_cross_down (bool)
    """
    # core.macd يعيد (line, signal, hist) بهذا الترتيب — انتبه لعدم خلط signal/hist.
    macd_line, macd_signal, macd_hist = core.macd(
        df["close"], fast=fast, slow=slow, signal=signal
    )

    result = pd.DataFrame(index=df.index)
    result["macd_line"] = macd_line
    result["macd_signal"] = macd_signal
    result["macd_hist"] = macd_hist

    # تقاطع MACD مع خط الإشارة (بدلالات Pine ta.crossover/crossunder)
    result["macd_cross_up"] = core.crossover(macd_line, macd_signal)
    result["macd_cross_down"] = core.crossunder(macd_line, macd_signal)

    return result
