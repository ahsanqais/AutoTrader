"""
RSI — مؤشر القوة النسبية
=========================
يُستخدم كفلتر/تأكيد:
  - في MFS: Long عندما RSI < 40، Short عندما RSI > 60
  - في MRS: Long عندما RSI < 35 (تشبع بيعي)، Short عندما RSI > 65
"""
from __future__ import annotations

import pandas as pd

from src.strategies.indicators import core


def calculate_rsi(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """حساب RSI.

    Args:
        df: DataFrame بأعمدة OHLCV.
        length: طول RSI (افتراضي 14).

    Returns:
        pd.Series بقيم RSI (0-100).
    """
    return core.rsi(df["close"], length)


def calculate_rsi_conditions(
    df: pd.DataFrame,
    length: int = 14,
    oversold: float = 30.0,
    overbought: float = 70.0,
) -> pd.DataFrame:
    """حساب RSI مع شروط التشبع.

    Returns:
        DataFrame بأعمدة: rsi, rsi_oversold (bool), rsi_overbought (bool)
    """
    rsi = core.rsi(df["close"], length)

    result = pd.DataFrame(index=df.index)
    result["rsi"] = rsi
    result["rsi_oversold"] = rsi < oversold
    result["rsi_overbought"] = rsi > overbought

    return result
