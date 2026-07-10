"""
ADX — مؤشر الاتجاه المتوسط
============================
صمّام الأمان في MRS:
  - ADX > 25: سوق يترند (trending) → لا تدخل عكس الاتجاه!
  - ADX < 20: سوق عرضي (ranging) → بيئة مناسبة للارتداد

المحرك: core.adx (DMI بترميج Wilder) — لا pandas-ta.
⚠ مبدئي: مطابقة أرقام TradingView لم تُثبَّت بعد (تُختبر في مرحلة MRS عند
   توفّر بيانات TV مرجعية).
"""
from __future__ import annotations

import pandas as pd

from src.strategies.indicators import core


def calculate_adx(
    df: pd.DataFrame,
    length: int = 14,
) -> pd.DataFrame:
    """حساب ADX مع خطوط DI+ و DI-.

    Args:
        df: DataFrame بأعمدة OHLCV.
        length: طول ADX (افتراضي 14).

    Returns:
        DataFrame بأعمدة: adx, di_plus, di_minus, is_trending, is_ranging
    """
    adx_line, di_plus, di_minus = core.adx(
        df["high"], df["low"], df["close"], length
    )

    result = pd.DataFrame(index=df.index)
    result["adx"] = adx_line
    result["di_plus"] = di_plus
    result["di_minus"] = di_minus

    # حالة السوق
    result["is_trending"] = result["adx"] > 25
    result["is_ranging"] = result["adx"] < 20

    return result
