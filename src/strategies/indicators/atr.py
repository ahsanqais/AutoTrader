"""
ATR — متوسط المدى الحقيقي
===========================
يُستخدم لحساب SL/TP ديناميكياً:
    SL = max(coef × ATR, أرضية السبريد)
    TP = SL × R:R

⚠ قاعدة معمارية: ATR يُجمَّد عند الدخول ولا يتغيّر طوال عمر الصفقة.
"""
from __future__ import annotations

import pandas as pd

from src.strategies.indicators import core


def calculate_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """حساب ATR.

    Args:
        df: DataFrame بأعمدة OHLCV (يجب أن يحتوي high, low, close).
        length: طول ATR (افتراضي 14).

    Returns:
        pd.Series بقيم ATR.
    """
    return core.atr(df["high"], df["low"], df["close"], length)


def calculate_sl_tp(
    entry_price: float,
    atr_value: float,
    direction: int,
    sl_coef: float = 1.5,
    rr_ratio: float = 2.0,
    sl_floor: float = 0.0,
) -> dict:
    """حساب SL/TP بناءً على ATR مجمّد عند الدخول.

    Args:
        entry_price: سعر الدخول.
        atr_value: قيمة ATR المجمّدة عند لحظة الدخول.
        direction: 1 = Long, -1 = Short.
        sl_coef: مُعامل ATR لحساب SL (افتراضي 1.5).
        rr_ratio: نسبة المخاطرة/المكافأة (افتراضي 2.0).
        sl_floor: أرضية SL بالدولار (حماية من ATR المنكمش).

    Returns:
        dict بمفاتيح: sl_distance, tp_distance, sl_price, tp_price
    """
    # SL = max(coef × ATR, أرضية)
    sl_distance = max(sl_coef * atr_value, sl_floor)
    tp_distance = sl_distance * rr_ratio

    if direction == 1:  # Long
        sl_price = entry_price - sl_distance
        tp_price = entry_price + tp_distance
    else:  # Short
        sl_price = entry_price + sl_distance
        tp_price = entry_price - tp_distance

    return {
        "sl_distance": sl_distance,
        "tp_distance": tp_distance,
        "sl_price": sl_price,
        "tp_price": tp_price,
    }
