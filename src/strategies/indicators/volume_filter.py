"""
Volume Filter — فلتر حجم التداول
==================================
يُستخدم لتأكيد قوة الإشارة:
  - حجم أعلى من المتوسط × المضاعف = إشارة أقوى
  - حجم منخفض = إشارة ضعيفة

يُستخدم في MFS (تأكيد) وفي استراتيجية الاختراق (Breakout).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_volume_filter(
    df: pd.DataFrame,
    length: int = 20,
    multiplier: float = 1.3,
) -> pd.DataFrame:
    """فلتر حجم التداول.

    Args:
        df: DataFrame بأعمدة OHLCV.
        length: طول متوسط الحجم (افتراضي 20).
        multiplier: مضاعف المتوسط لتعريف "حجم مرتفع" (افتراضي 1.3).

    Returns:
        DataFrame بأعمدة:
            volume_sma: متوسط الحجم
            volume_ratio: الحجم الحالي ÷ المتوسط
            volume_spike: True إن كان الحجم أعلى من المتوسط × المضاعف
    """
    vol = df["volume"].astype(float)
    vol_sma = vol.rolling(window=length).mean()

    # في MFS: المقارنة مع متوسط الشموع السابقة (volume[1] في Pine)
    # لذلك نستخدم shift(1) للمتوسط لاستبعاد الشمعة الحالية
    vol_sma_prev = vol_sma.shift(1)

    result = pd.DataFrame(index=df.index)
    result["volume_sma"] = vol_sma
    result["volume_sma_prev"] = vol_sma_prev
    result["volume_ratio"] = np.where(
        vol_sma_prev > 0, vol / vol_sma_prev, np.nan
    )
    result["volume_spike"] = vol > (vol_sma_prev * multiplier)

    return result
