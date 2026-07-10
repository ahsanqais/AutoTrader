"""core — بدائيات مؤشرات بمطابقة دلالات Pine Script v6 (TradingView).

لماذا مكتوبة يدوياً وليست pandas-ta؟
    (1) مطابقة TradingView هي «بوابة الأمانة» في المشروع. مكتبات المؤشرات
        الجاهزة تختلف في التمهيد (seeding) وفي تعريف RSI/ATR (بعضها EMA عادية
        بدل Wilder/RMA)، فتُفسد مطابقة أرقام الباكتست.
    (2) pandas-ta 0.3.x معطّل مع numpy ≥ 2.0 (يستورد `from numpy import NaN`
        المحذوف)، فلا يستورد أصلاً في هذه البيئة.

الطبقات:
    core.py (هذا الملف)  → دوال على pd.Series تُطابق ta.* في Pine.
    rsi.py / ema.py / …  → واجهات calculate_* تُعيد DataFrame، تفوّض إلى core.

الدلالات المطبَّقة (مطابِقة لـ Pine):
    sma  : na لأول (length-1) شمعة، ثم المتوسط البسيط.
    ema  : alpha = 2/(length+1)، البذرة = أول قيمة (ewm adjust=False).
    rma  : Wilder، alpha = 1/length، البذرة = sma لأول length قيمة صالحة.
    rsi  : rs = rma(gain)/rma(loss) ثم 100 - 100/(1+rs).
    atr  : rma(true_range).
    macd : ema(fast) - ema(slow) ، signal = ema(macd) ، hist = macd - signal.
    adx  : DMI بترميج Wilder (rma) — «مبدئي»، لم تُثبَّت مطابقته مقابل TV بعد.
    bollinger : sma ± mult·stdev(population) — «مبدئي»، بانتظار مطابقة TV.
    crossover/crossunder : تعريف TradingView (السابقة + الحالية).
    pivot_high/low : بدائيات محاور (strict) لأدوات SRB لاحقاً.

كل الدوال تستقبل pd.Series وتُعيد pd.Series بنفس الفهرس. na في Pine = NaN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────
# المتوسطات
# ─────────────────────────────────────────────────────────────────────────
def sma(src: pd.Series, length: int) -> pd.Series:
    """ta.sma — na لأول (length-1) شمعة، ثم المتوسط المتحرك البسيط."""
    return src.rolling(window=length, min_periods=length).mean()


def ema(src: pd.Series, length: int) -> pd.Series:
    """ta.ema — alpha = 2/(length+1)، البذرة = أول قيمة (adjust=False).

    Pine يبدأ فوراً بالبذرة (لا فترة إحماء na)، وهو ما يفعله ewm(adjust=False).
    """
    alpha = 2.0 / (length + 1.0)
    return src.ewm(alpha=alpha, adjust=False, min_periods=1).mean()


def rma(src: pd.Series, length: int) -> pd.Series:
    """ta.rma (Wilder / RMA) — alpha = 1/length، البذرة = sma لأول length قيمة صالحة.

    مطابقة Pine:
        rma := na(rma[1]) ? ta.sma(src, length) : alpha*src + (1-alpha)*rma[1]
    نتعامل مع NaN المتصدِّرة (مثل gain/loss عند أول شمعة في RSI) بإيجاد أول
    نافذة length قيمة صالحة كبذرة، ثم تطبيق تكرار Wilder.
    """
    values = src.to_numpy(dtype="float64")
    n = values.size
    out = np.full(n, np.nan, dtype="float64")
    alpha = 1.0 / length

    valid = np.where(~np.isnan(values))[0]
    if valid.size < length:
        return pd.Series(out, index=src.index)

    first = int(valid[0])
    seed_end = first + length  # فهرس أول شمعة بعد نافذة البذرة
    window = values[first:seed_end]
    if np.isnan(window).any():
        # نافذة البذرة تحوي NaN (غير متتالية) — نادر مع أسعار نظيفة.
        return pd.Series(out, index=src.index)

    prev = window.mean()
    out[seed_end - 1] = prev
    for i in range(seed_end, n):
        x = values[i]
        if np.isnan(x):
            out[i] = prev  # Pine يمرّر القيمة السابقة عند na في المصدر
            continue
        prev = alpha * x + (1.0 - alpha) * prev
        out[i] = prev
    return pd.Series(out, index=src.index)


def wma(src: pd.Series, length: int) -> pd.Series:
    """ta.wma — متوسط مرجّح خطياً."""
    weights = np.arange(1, length + 1, dtype="float64")
    return src.rolling(window=length, min_periods=length).apply(
        lambda w: np.dot(w, weights) / weights.sum(), raw=True
    )


def stdev(src: pd.Series, length: int) -> pd.Series:
    """ta.stdev — انحراف معياري للمجتمع (ddof=0)، na لأول length-1 شمعة."""
    return src.rolling(window=length, min_periods=length).std(ddof=0)


# ─────────────────────────────────────────────────────────────────────────
# التذبذب والزخم
# ─────────────────────────────────────────────────────────────────────────
def rsi(src: pd.Series, length: int) -> pd.Series:
    """ta.rsi — يعتمد rma (Wilder) للربح والخسارة.

    u = max(change, 0) ، d = max(-change, 0) ، rs = rma(u)/rma(d).
    عند rma(d)=0 يكون rsi=100 ؛ عند rma(u)=0 يكون rsi=0 (مطابقة Pine).
    """
    change = src.diff()
    gain = change.clip(lower=0.0)
    loss = (-change).clip(lower=0.0)
    avg_gain = rma(gain, length)
    avg_loss = rma(loss, length)

    rs = avg_gain / avg_loss
    out = 100.0 - (100.0 / (1.0 + rs))
    out = out.where(avg_loss != 0.0, 100.0)                          # لا خسائر → 100
    out = out.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)  # كلاهما صفر → محايد
    out = out.where(avg_gain != 0.0, 0.0)                            # لا أرباح → 0
    out[avg_gain.isna() | avg_loss.isna()] = np.nan                  # فترة الإحماء
    return out


def macd(
    src: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """ta.macd — يعيد (macd_line, signal_line, hist)."""
    macd_line = ema(src, fast) - ema(src, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


# ─────────────────────────────────────────────────────────────────────────
# التذبذب السعري (المدى الحقيقي، ATR)
# ─────────────────────────────────────────────────────────────────────────
def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """ta.tr — max(h-l, |h-c[1]|, |l-c[1]|). أول شمعة = h-l (close[1] na)."""
    prev_close = close.shift(1)
    hl = high - low
    hc = (high - prev_close).abs()
    lc = (low - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    tr.iloc[0] = high.iloc[0] - low.iloc[0]  # لا close سابق على أول شمعة
    return tr


def atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    """ta.atr — rma(true_range, length)."""
    return rma(true_range(high, low, close), length)


# ─────────────────────────────────────────────────────────────────────────
# ADX / DMI (مبدئي — مطابقة TV غير مثبّتة، لأدوات MRS لاحقاً)
# ─────────────────────────────────────────────────────────────────────────
def adx(
    high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """ta.dmi/adx بترميج Wilder — يعيد (adx, di_plus, di_minus).

    ⚠ مبدئي: منطق DMI صحيح بنيوياً (rma على DM و TR)، لكن مطابقته الدقيقة
       لأرقام TradingView لم تُثبَّت بعد (تُختبر عند توفّر بيانات TV لأدوات MRS).
    """
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0.0), 0.0)
    minus_dm = down.where((down > up) & (down > 0.0), 0.0)
    plus_dm.iloc[0] = np.nan  # أول تغيّر na في Pine
    minus_dm.iloc[0] = np.nan

    trur = rma(true_range(high, low, close), length)
    plus = 100.0 * rma(plus_dm, length) / trur
    minus = 100.0 * rma(minus_dm, length) / trur
    denom = (plus + minus).replace(0.0, np.nan)
    dx = 100.0 * (plus - minus).abs() / denom
    adx_line = rma(dx.fillna(0.0), length)
    return adx_line, plus, minus


# ─────────────────────────────────────────────────────────────────────────
# Bollinger Bands (مبدئي — مطابقة TV غير مثبّتة، لأدوات MRS لاحقاً)
# ─────────────────────────────────────────────────────────────────────────
def bollinger(
    src: pd.Series, length: int = 20, mult: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """نطاقات بولينجر — يعيد (lower, basis, upper).

    basis = sma(src, length) ، dev = mult · stdev(src, length) [population].
    ⚠ مبدئي: يطابق تعريف Pine ta.bb، لكن لم يُقارن بأرقام TV بعد.
    """
    basis = sma(src, length)
    dev = mult * stdev(src, length)
    return basis - dev, basis, basis + dev


# ─────────────────────────────────────────────────────────────────────────
# التقاطعات
# ─────────────────────────────────────────────────────────────────────────
def crossover(a: pd.Series, b: pd.Series) -> pd.Series:
    """ta.crossover(a, b) — a يعبر فوق b: a[1] <= b[1] و a > b."""
    a_prev, b_prev = a.shift(1), b.shift(1)
    out = (a_prev <= b_prev) & (a > b)
    out[a_prev.isna() | b_prev.isna()] = False
    return out.fillna(False).astype(bool)


def crossunder(a: pd.Series, b: pd.Series) -> pd.Series:
    """ta.crossunder(a, b) — a يعبر تحت b: a[1] >= b[1] و a < b."""
    a_prev, b_prev = a.shift(1), b.shift(1)
    out = (a_prev >= b_prev) & (a < b)
    out[a_prev.isna() | b_prev.isna()] = False
    return out.fillna(False).astype(bool)


# ─────────────────────────────────────────────────────────────────────────
# المحاور (بدائيات strict — تُستخدم/تُشدَّد في مرحلة SRB)
# ─────────────────────────────────────────────────────────────────────────
def pivot_high(src: pd.Series, left: int, right: int) -> pd.Series:
    """ta.pivothigh(left, right) — القيمة تظهر على شمعة التأكيد (بعد right شمعة)."""
    values = src.to_numpy(dtype="float64")
    n = values.size
    out = np.full(n, np.nan, dtype="float64")
    for i in range(left + right, n):
        center = i - right
        pivot_val = values[center]
        if np.isnan(pivot_val):
            continue
        left_slice = values[center - left:center]
        right_slice = values[center + 1:center + 1 + right]
        if (pivot_val > left_slice).all() and (pivot_val > right_slice).all():
            out[i] = pivot_val
    return pd.Series(out, index=src.index)


def pivot_low(src: pd.Series, left: int, right: int) -> pd.Series:
    """ta.pivotlow(left, right) — نظير pivot_high بالأدنى (strict)."""
    values = src.to_numpy(dtype="float64")
    n = values.size
    out = np.full(n, np.nan, dtype="float64")
    for i in range(left + right, n):
        center = i - right
        pivot_val = values[center]
        if np.isnan(pivot_val):
            continue
        left_slice = values[center - left:center]
        right_slice = values[center + 1:center + 1 + right]
        if (pivot_val < left_slice).all() and (pivot_val < right_slice).all():
            out[i] = pivot_val
    return pd.Series(out, index=src.index)
