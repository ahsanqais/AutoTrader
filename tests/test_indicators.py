"""اختبار مؤشرات core بمطابقة Pine + اختبار تفويض الواجهات calculate_*.

ثلاث طبقات:
  1) core مقابل تطبيق مرجعي مستقل (حلقات Wilder صريحة) — صحة الرياضيات.
  2) تفويض: calculate_rsi(df) == core.rsi(df["close"]) — صحة التوصيل (wiring).
  3) اختياري: مقابل بيانات TradingView حقيقية إن وُضع
     tests/fixtures/tv_reference.csv (أعمدة: time,open,high,low,close,volume + rsi14,
     atr14,ema50,ema200 …). يُتخطّى إن غاب — هذا مسار المطابقة النهائية (بوابة الأمانة).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.strategies.indicators import core
from src.strategies.indicators.rsi import calculate_rsi
from src.strategies.indicators.ema import calculate_ema, calculate_ema_crossover
from src.strategies.indicators.atr import calculate_atr
from src.strategies.indicators.macd import calculate_macd

FIXTURES = Path(__file__).parent / "fixtures"


# ─────────────────────────────────────────────────────────────────────────
# بيانات اختبار deterministic
# ─────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def ohlc() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 1000
    close = 2000 + rng.normal(0, 1.5, n).cumsum()
    high = close + np.abs(rng.normal(0, 0.8, n))
    low = close - np.abs(rng.normal(0, 0.8, n))
    open_ = close + rng.normal(0, 0.5, n)
    vol = rng.integers(100, 1000, n).astype(float)
    idx = pd.date_range("2025-01-01", periods=n, freq="5min")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


# ─────────────────────────────────────────────────────────────────────────
# مراجع مستقلة (حلقات صريحة)
# ─────────────────────────────────────────────────────────────────────────
def ref_rma(values: np.ndarray, length: int) -> np.ndarray:
    out = np.full(values.size, np.nan)
    alpha = 1.0 / length
    valid = np.where(~np.isnan(values))[0]
    if valid.size < length:
        return out
    first = int(valid[0])
    seed_end = first + length
    out[seed_end - 1] = values[first:seed_end].mean()
    prev = out[seed_end - 1]
    for i in range(seed_end, values.size):
        x = values[i]
        prev = prev if np.isnan(x) else alpha * x + (1 - alpha) * prev
        out[i] = prev
    return out


def ref_rsi(close: np.ndarray, length: int) -> np.ndarray:
    change = np.diff(close, prepend=np.nan)
    gain = np.where(change > 0, change, 0.0)
    loss = np.where(change < 0, -change, 0.0)
    gain[0] = np.nan
    loss[0] = np.nan
    return 100.0 - 100.0 / (1.0 + ref_rma(gain, length) / ref_rma(loss, length))


def ref_atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, length: int) -> np.ndarray:
    n = c.size
    tr = np.empty(n)
    tr[0] = h[0] - l[0]
    for i in range(1, n):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
    return ref_rma(tr, length)


# ─────────────────────────────────────────────────────────────────────────
# 1) core مقابل المرجع المستقل
# ─────────────────────────────────────────────────────────────────────────
def test_sma_warmup(ohlc):
    s = core.sma(ohlc["close"], 20)
    assert s.iloc[:19].isna().all()
    assert s.iloc[19] == pytest.approx(ohlc["close"].iloc[:20].mean())


def test_ema_seed(ohlc):
    e = core.ema(ohlc["close"], 50)
    assert not e.isna().any()
    assert e.iloc[0] == pytest.approx(ohlc["close"].iloc[0])


def test_rma_matches_ref(ohlc):
    _close(core.rma(ohlc["close"], 14).to_numpy(), ref_rma(ohlc["close"].to_numpy(), 14))


def test_rsi_matches_ref(ohlc):
    got = core.rsi(ohlc["close"], 14).to_numpy()
    _close(got, ref_rsi(ohlc["close"].to_numpy(), 14))
    valid = got[~np.isnan(got)]
    assert (valid >= 0).all() and (valid <= 100).all()


def test_atr_matches_ref(ohlc):
    got = core.atr(ohlc["high"], ohlc["low"], ohlc["close"], 14).to_numpy()
    exp = ref_atr(ohlc["high"].to_numpy(), ohlc["low"].to_numpy(), ohlc["close"].to_numpy(), 14)
    _close(got, exp)


def test_macd_structure(ohlc):
    line, signal, hist = core.macd(ohlc["close"], 12, 26, 9)
    assert np.allclose((line - signal).dropna(), hist.dropna())
    assert np.allclose(line, core.ema(ohlc["close"], 12) - core.ema(ohlc["close"], 26), equal_nan=True)


def test_crossover_semantics():
    a = pd.Series([1.0, 2.0, 3.0, 2.0, 4.0])
    b = pd.Series([2.0, 2.0, 2.0, 3.0, 3.0])
    assert list(core.crossover(a, b)) == [False, False, True, False, True]
    assert list(core.crossunder(a, b)) == [False, False, False, True, False]


def test_pivots_known():
    s = pd.Series([5, 6, 8, 10, 7, 4, 2, 1, 3, 5, 6], dtype="float64")
    ph = core.pivot_high(s, 2, 2)
    assert ph.iloc[5] == pytest.approx(10.0)
    assert ph.drop(index=5).isna().all()
    assert core.pivot_low(s, 2, 2).iloc[9] == pytest.approx(1.0)


# ─────────────────────────────────────────────────────────────────────────
# 2) تفويض الواجهات calculate_* إلى core (صحة التوصيل)
# ─────────────────────────────────────────────────────────────────────────
def test_calculate_rsi_delegates(ohlc):
    assert np.allclose(calculate_rsi(ohlc, 14), core.rsi(ohlc["close"], 14), equal_nan=True)


def test_calculate_ema_delegates(ohlc):
    assert np.allclose(calculate_ema(ohlc, 50), core.ema(ohlc["close"], 50), equal_nan=True)


def test_calculate_atr_delegates(ohlc):
    got = calculate_atr(ohlc, 14)
    exp = core.atr(ohlc["high"], ohlc["low"], ohlc["close"], 14)
    assert np.allclose(got, exp, equal_nan=True)


def test_calculate_macd_columns(ohlc):
    """يتحقق أن macd_signal و macd_hist لم يُخلطا (فخّ ترتيب أعمدة pandas-ta السابق)."""
    df = calculate_macd(ohlc, 12, 26, 9)
    line, signal, hist = core.macd(ohlc["close"], 12, 26, 9)
    assert np.allclose(df["macd_line"], line, equal_nan=True)
    assert np.allclose(df["macd_signal"], signal, equal_nan=True)
    assert np.allclose(df["macd_hist"], hist, equal_nan=True)
    # hist = line - signal (لو انخلط signal/hist لفشل هذا)
    assert np.allclose((df["macd_line"] - df["macd_signal"]).dropna(), df["macd_hist"].dropna())


def test_ema_crossover_wiring(ohlc):
    res = calculate_ema_crossover(ohlc, 50, 200)
    assert {"ema_fast", "ema_slow", "ema_bullish", "ema_cross_up", "ema_cross_down"} <= set(res.columns)
    # cross_up و cross_down لا يقعان معاً على نفس الشمعة
    assert not (res["ema_cross_up"] & res["ema_cross_down"]).any()


# ─────────────────────────────────────────────────────────────────────────
# 3) مطابقة TradingView النهائية (اختياري)
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.skipif(
    not (FIXTURES / "tv_reference.csv").exists(),
    reason="ضع tests/fixtures/tv_reference.csv من TradingView لتفعيل المطابقة النهائية",
)
def test_against_tradingview():
    """مصدر tv_reference.csv: تصدير TradingView حقيقي (PEPPERSTONE:XAUUSD 5m، 2026-06-26
    إلى 2026-07-07، 2006 شمعة). النتيجة عند بناء هذا الاختبار: RSI(14) وATR(14) طابقا
    TradingView **تماماً** (فرق صفري). EMA(50) طابق فوراً تقريباً (فرق ~0.0001).

    EMA(200) يحتاج فترة إحماء أطول (warmup=1200 لا 300): بيانات CSV تبدأ من منتصف
    تاريخ الرمز (لا من أول شمعة)، فـ EMA200 عندنا يُبذَر من أول صف في الملف بينما
    TradingView محسوب على تاريخ أطول بكثير. الفرق يتناقص أُسّياً (28.66 عند الشمعة 0 ←
    0.000176 عند 1200 ← 6×10⁻⁸ عند 1900) — إثبات تقارب البذرة لا خطأ في الصيغة.
    """
    df = pd.read_csv(FIXTURES / "tv_reference.csv", parse_dates=["time"]).set_index("time")
    tol = 1e-3
    checks = {
        "rsi14": (lambda: core.rsi(df["close"], 14), 300),
        "atr14": (lambda: core.atr(df["high"], df["low"], df["close"], 14), 300),
        "ema50": (lambda: core.ema(df["close"], 50), 300),
        "ema200": (lambda: core.ema(df["close"], 200), 1200),  # بذرة أبطأ — راجع docstring
    }
    for col, (fn, warmup) in checks.items():
        if col not in df:
            continue
        g = fn().to_numpy()[warmup:]
        e = df[col].to_numpy()[warmup:]
        mask = ~np.isnan(g) & ~np.isnan(e)
        assert np.abs(g[mask] - e[mask]).max() < tol, f"{col}: انحراف عن TradingView"


# ─────────────────────────────────────────────────────────────────────────
def _close(got: np.ndarray, exp: np.ndarray, tol: float = 1e-9):
    assert (np.isnan(got) == np.isnan(exp)).all(), "اختلاف مواضع NaN"
    diff = np.abs(np.nan_to_num(got) - np.nan_to_num(exp))
    assert diff.max() < tol, f"أقصى فرق {diff.max()}"
