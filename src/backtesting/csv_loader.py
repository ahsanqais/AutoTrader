"""csv_loader — يحمّل تصدير TradingView CSV إلى نفس صيغة copy_rates() القياسية.

يُستخدم حين لا يوجد مرجع Pine سابق للمقارنة (بوابة صفر لا تنطبق — لا PF TradingView
موجود أصلاً للاستراتيجية الجديدة كي نطابقه)، فسحب البيانات يدوياً من TradingView
مباشرة (بدل MT5) منطقي هنا؛ الفحص الحقيقي لاحقاً هو بوابات §2.1 (PF/DD/عيّنة/متانة
الجوار) على البيانات نفسها، لا مطابقة TradingView.

يتجاهل أي أعمدة مؤشرات مصدَّرة مع الملف (EMA/RSI/ATR إلخ من الشارت وقت التصدير) —
معاملاتها غير معروفة هنا، وكل استراتيجية تحسب مؤشراتها بمعاملات محدَّدة صراحة.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_tradingview_csv(path: str | Path, fill_missing_volume: bool = True) -> pd.DataFrame:
    """يقرأ تصدير TradingView (time,open,high,low,close[,...أعمدة تُتجاهَل]).

    Args:
        path: مسار ملف CSV.
        fill_missing_volume: إن غاب عمود volume (شائع لفوركس OANDA — لا حجم مركزي
            حقيقي)، يُضاف عمود volume=0.0 صراحة (لا NaN) للتوافق البنيوي مع
            BacktestEngine/الاستراتيجيات التي تتوقّع العمود موجوداً حتى إن use_vol=False.

    Returns:
        DataFrame بفهرس DatetimeIndex (UTC) تصاعدي، أعمدة: open, high, low, close, volume.
    """
    df = pd.read_csv(path)
    required = {"time", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"أعمدة إلزامية غائبة في {path}: {missing}")

    df = df[["time", "open", "high", "low", "close"] + (["volume"] if "volume" in df.columns else [])].copy()
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.set_index("time").sort_index()

    if df.index.duplicated().any():
        raise ValueError(f"طوابع زمنية مكرَّرة في {path} — تحقّق من التصدير")

    if "volume" not in df.columns:
        if not fill_missing_volume:
            raise ValueError(f"لا عمود volume في {path} وfill_missing_volume=False")
        df["volume"] = 0.0

    return df[["open", "high", "low", "close", "volume"]]
