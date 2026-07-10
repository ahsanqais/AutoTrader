"""
Bollinger Bands — نطاقات بولينجر
==================================
مرجع الدخول لاستراتيجية MRS (Mean-Reversion):
  - Long عندما close يكسر النطاق السفلي
  - Short عندما close يكسر النطاق العلوي
  - الهدف: العودة إلى المتوسط (النطاق الأوسط)

المحرك: core.bollinger (sma ± mult·stdev بمطابقة Pine ta.bb) — لا pandas-ta.
⚠ مبدئي: مطابقة أرقام TradingView (%B، bandwidth) لم تُثبَّت بعد.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.strategies.indicators import core


def calculate_bollinger(
    df: pd.DataFrame,
    length: int = 20,
    std_dev: float = 2.0,
) -> pd.DataFrame:
    """حساب نطاقات بولينجر.

    Args:
        df: DataFrame بأعمدة OHLCV.
        length: طول المتوسط (افتراضي 20).
        std_dev: مُضاعف الانحراف المعياري (افتراضي 2.0).

    Returns:
        DataFrame بأعمدة:
            bb_lower, bb_mid, bb_upper,
            bb_width (عرض النطاق = (upper-lower)/mid),
            bb_pct_b (%B — موقع السعر داخل النطاق)
    """
    lower, mid, upper = core.bollinger(df["close"], length=length, mult=std_dev)

    result = pd.DataFrame(index=df.index)
    result["bb_lower"] = lower
    result["bb_mid"] = mid
    result["bb_upper"] = upper
    result["bb_width"] = (upper - lower) / mid
    band = (upper - lower).replace(0.0, np.nan)
    result["bb_pct_b"] = (df["close"] - lower) / band

    return result
