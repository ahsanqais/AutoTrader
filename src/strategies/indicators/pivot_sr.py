"""
Pivot S/R + ZigZag — مستويات الدعم والمقاومة
===============================================
منطق مخصص (لا يتوفر جاهزاً في pandas-ta).
يحاكي سلوك Pine Script:
    ta.pivothigh(length, length) / ta.pivotlow(length, length)

⚠ مهم: المحور (pivot) يتأكّد بعد `length` شمعة من ظهوره.
   لذلك القيمة تظهر بتأخير = length شمعة. هذا ليس إعادة رسم (repaint)
   — إنما تأكيد طبيعي. الدخول بعد التأكيد سليم.

الإصدارات:
    calculate_pivots      → بسيط (مثل SRB v1)
    calculate_zigzag      → مع تناوب إجباري (مثل SRB v3)
    calculate_dual_pivots → نظام ثنائي: رئيسي + ثانوي مع اتجاه هيكلي
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ─── 1. Pivot Detection (بسيط) ─────────────────────────────────────────

def calculate_pivots(
    df: pd.DataFrame,
    length: int = 10,
) -> pd.DataFrame:
    """كشف المحاور (pivot high / pivot low) — نسخة بسيطة.

    المحور العلوي يتأكّد عندما يكون high[i] هو الأعلى في النافذة
    [i - length, i + length]. بما أننا لا نعرف المستقبل، النتيجة
    تظهر بتأخير = length شمعة (لحظة التأكيد).

    Args:
        df: DataFrame بأعمدة OHLCV (يجب أن يحتوي high, low).
        length: عدد الشموع على كل جانب (افتراضي 10).

    Returns:
        DataFrame بأعمدة:
            pivot_high: سعر المحور العلوي (NaN إن لم يوجد)
            pivot_low: سعر المحور السفلي (NaN إن لم يوجد)
    """
    highs = df["high"].values
    lows = df["low"].values
    n = len(df)

    ph = np.full(n, np.nan)
    pl = np.full(n, np.nan)

    for i in range(length, n - length):
        # المحور العلوي: high[i] هو الأعلى في [i-length, i+length]
        window_high = highs[i - length : i + length + 1]
        if highs[i] == np.max(window_high) and np.sum(window_high == highs[i]) == 1:
            # التأكيد يظهر عند i + length (لحظة التأكيد — ليس repainting)
            confirm_bar = i + length
            if confirm_bar < n:
                ph[confirm_bar] = highs[i]

        # المحور السفلي: low[i] هو الأدنى في [i-length, i+length]
        window_low = lows[i - length : i + length + 1]
        if lows[i] == np.min(window_low) and np.sum(window_low == lows[i]) == 1:
            confirm_bar = i + length
            if confirm_bar < n:
                pl[confirm_bar] = lows[i]

    result = pd.DataFrame(index=df.index)
    result["pivot_high"] = ph
    result["pivot_low"] = pl

    return result


# ─── 2. ZigZag مع تناوب إجباري ────────────────────────────────────────

def calculate_zigzag(
    df: pd.DataFrame,
    pivot_length: int = 10,
) -> pd.DataFrame:
    """ZigZag مع تناوب إجباري — مثل SRB v3.

    القواعد:
        - بعد محور علوي، ينتظر محوراً سفلياً (والعكس).
        - إن ظهر نفس النوع متتالياً: يُحتفظ بالأكثر تطرفاً.

    Returns:
        DataFrame بأعمدة:
            zigzag_high, zigzag_low, sup_level, res_level,
            new_zigzag_high (bool), new_zigzag_low (bool)
    """
    pivots = calculate_pivots(df, length=pivot_length)
    n = len(df)

    zz_high = np.full(n, np.nan)
    zz_low = np.full(n, np.nan)
    sup_level = np.full(n, np.nan)
    res_level = np.full(n, np.nan)
    new_zz_high = np.zeros(n, dtype=bool)
    new_zz_low = np.zeros(n, dtype=bool)

    # last_type: 0=none, 1=high, -1=low
    last_type = 0
    last_high_val = np.nan
    last_low_val = np.nan
    current_sup = np.nan
    current_res = np.nan

    raw_ph = pivots["pivot_high"].values
    raw_pl = pivots["pivot_low"].values

    for i in range(n):
        got_high = not np.isnan(raw_ph[i])
        got_low = not np.isnan(raw_pl[i])

        if got_high:
            if last_type == 1:
                # محور علوي متتالي → احتفظ بالأعلى
                if raw_ph[i] > last_high_val:
                    last_high_val = raw_ph[i]
                    current_res = last_high_val
                    new_zz_high[i] = True
            else:
                # تناوب سليم (أو أول محور)
                last_type = 1
                last_high_val = raw_ph[i]
                current_res = last_high_val
                zz_high[i] = raw_ph[i]
                new_zz_high[i] = True

        if got_low:
            if last_type == -1:
                # محور سفلي متتالي → احتفظ بالأدنى
                if raw_pl[i] < last_low_val:
                    last_low_val = raw_pl[i]
                    current_sup = last_low_val
                    new_zz_low[i] = True
            else:
                last_type = -1
                last_low_val = raw_pl[i]
                current_sup = last_low_val
                zz_low[i] = raw_pl[i]
                new_zz_low[i] = True

        sup_level[i] = current_sup
        res_level[i] = current_res

    result = pd.DataFrame(index=df.index)
    result["zigzag_high"] = zz_high
    result["zigzag_low"] = zz_low
    result["sup_level"] = sup_level
    result["res_level"] = res_level
    result["new_zigzag_high"] = new_zz_high
    result["new_zigzag_low"] = new_zz_low

    return result


# ─── 3. نظام المحاور الثنائي (رئيسي + ثانوي) ─────────────────────

def calculate_dual_pivots(
    df: pd.DataFrame,
    major_length: int = 10,
    minor_length: int = 3,
) -> pd.DataFrame:
    """نظام ثنائي: محاور رئيسية للتداول + ثانوية للاتجاه الهيكلي.

    الاتجاه الهيكلي (من المحاور الثانوية):
        UP:   HH + HL (قمم أعلى + قيعان أعلى)
        DOWN: LH + LL (قمم أدنى + قيعان أدنى)
        RANGE: خلاف ذلك
    """
    # المحاور الرئيسية (ZigZag)
    major = calculate_zigzag(df, pivot_length=major_length)

    # المحاور الثانوية (بسيطة)
    minor = calculate_pivots(df, length=minor_length)
    n = len(df)

    # تتبّع آخر محورين ثانويين
    m_high_1 = np.nan  # الأحدث
    m_high_2 = np.nan  # السابق
    m_low_1 = np.nan
    m_low_2 = np.nan

    minor_highs = minor["pivot_high"].values
    minor_lows = minor["pivot_low"].values

    structural_trend = ["range"] * n
    s_minor_h = np.full(n, np.nan)
    s_minor_l = np.full(n, np.nan)

    for i in range(n):
        if not np.isnan(minor_highs[i]):
            m_high_2 = m_high_1
            m_high_1 = minor_highs[i]

        if not np.isnan(minor_lows[i]):
            m_low_2 = m_low_1
            m_low_1 = minor_lows[i]

        s_minor_h[i] = m_high_1
        s_minor_l[i] = m_low_1

        # تحديد الاتجاه الهيكلي
        if (
            not np.isnan(m_high_1) and not np.isnan(m_high_2)
            and not np.isnan(m_low_1) and not np.isnan(m_low_2)
        ):
            if m_high_1 > m_high_2 and m_low_1 > m_low_2:
                structural_trend[i] = "up"
            elif m_high_1 < m_high_2 and m_low_1 < m_low_2:
                structural_trend[i] = "down"
            else:
                structural_trend[i] = "range"

    # تجميع النتائج
    result = major.copy()
    result["minor_high"] = s_minor_h
    result["minor_low"] = s_minor_l
    result["structural_trend"] = structural_trend

    return result
