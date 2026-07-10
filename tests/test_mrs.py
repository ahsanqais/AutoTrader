"""اختبار MRS (منفذ فحص Fixed R:R فقط — راجع رأس src/strategies/mrs.py): دخان الأنبوب

+ التحقّق من اتجاه الزناد (بولينجر) وأن كل فلتر يُقيّد لا يُوسّع الإشارات أبداً.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.strategies.mrs import MRSStrategy


def _ranging_df(n: int = 300, seed: int = 7) -> pd.DataFrame:
    """سلسلة عرضية صناعية (لا اتجاه صافٍ) — مناسبة لملاحظة ADX منخفض غالباً."""
    rng = np.random.default_rng(seed)
    close = 1.1000 + rng.normal(0, 0.0006, n)  # بلا cumsum ⟵ عرضي حول 1.10 صراحة
    high = close + np.abs(rng.normal(0, 0.0003, n))
    low = close - np.abs(rng.normal(0, 0.0003, n))
    open_ = close + rng.normal(0, 0.0002, n)
    vol = rng.integers(50, 500, n).astype(float)
    idx = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


def test_generate_signals_smoke_and_structure():
    df = _ranging_df()
    strat = MRSStrategy({"use_session": False})
    sig = strat.generate_signals(df)

    assert set(sig.columns) >= {"signal", "atr"}
    assert set(sig["signal"].unique()) <= {-1, 0, 1}
    valid_atr = sig["atr"].dropna()
    assert (valid_atr >= 0).all()


def test_disabling_adx_filter_never_reduces_signal_count():
    """ADX يمنع فقط (صمّام أمان) — تعطيله يجب أن يزيد أو يساوي عدد الإشارات، لا يُنقصها أبداً."""
    df = _ranging_df()
    with_adx = MRSStrategy({"use_adx": True, "adx_max": 25.0}).generate_signals(df)
    without_adx = MRSStrategy({"use_adx": False}).generate_signals(df)
    assert (without_adx["signal"] != 0).sum() >= (with_adx["signal"] != 0).sum()


def test_disabling_rsi_confirmation_never_reduces_signal_count():
    df = _ranging_df()
    with_rsi = MRSStrategy({"use_rsi": True}).generate_signals(df)
    without_rsi = MRSStrategy({"use_rsi": False}).generate_signals(df)
    assert (without_rsi["signal"] != 0).sum() >= (with_rsi["signal"] != 0).sum()


def test_bollinger_lower_break_triggers_long_not_short():
    """كسر الحدّ السفلي بحدّة (مع تعطيل RSI/ADX لعزل زناد بولينجر وحده) ⟵ لونغ لا شورت."""
    n = 60
    close = np.full(n, 1.1000)
    close[-1] = 1.0800  # كسر حادّ للأسفل في الشمعة الأخيرة
    high = close + 0.0005
    low = close - 0.0005
    open_ = close.copy()
    idx = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": np.full(n, 100.0)}, index=idx
    )
    strat = MRSStrategy({"use_rsi": False, "use_adx": False, "use_session": False})
    sig = strat.generate_signals(df)
    assert sig["signal"].iloc[-1] == 1
    assert (sig["signal"] == -1).sum() == 0


def test_bollinger_upper_break_triggers_short_not_long():
    n = 60
    close = np.full(n, 1.1000)
    close[-1] = 1.1200  # كسر حادّ للأعلى
    high = close + 0.0005
    low = close - 0.0005
    open_ = close.copy()
    idx = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": np.full(n, 100.0)}, index=idx
    )
    strat = MRSStrategy({"use_rsi": False, "use_adx": False, "use_session": False})
    sig = strat.generate_signals(df)
    assert sig["signal"].iloc[-1] == -1
    assert (sig["signal"] == 1).sum() == 0


def _bb_break_with_moderate_rsi() -> pd.DataFrame:
    """59 شمعة تذبذب طفيف واقعي + كسر واضح (لا متطرّف) في الأخيرة — يُنتج
    crossunder حقيقياً (تحقّق تجريبياً: RSI(14)≈34.6 عند الكسر، لا 0 ولا 100،
    يسمح باختبار عتبة RSI من الجهتين بلا تخمين)."""
    n = 60
    rng = np.random.default_rng(3)
    close = 1.1000 + rng.normal(0, 0.0003, n - 1)
    close = np.append(close, close[-1] - 0.0025)
    high, low, open_ = close + 0.0005, close - 0.0005, close.copy()
    idx = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": np.full(n, 100.0)}, index=idx
    )


def test_rsi_confirmation_blocks_contradicting_signal():
    """كسر بولينجر حقيقي (RSI≈34.6 عنده) لكن عتبة RSI أصرم من القيمة الفعلية ⟵ يُمنع اللونغ."""
    df = _bb_break_with_moderate_rsi()
    strat = MRSStrategy({"use_rsi": True, "rsi_long": 30.0, "use_adx": False,
                          "use_session": False, "bb_mult": 1.0})
    sig = strat.generate_signals(df)
    assert sig["signal"].iloc[-1] == 0  # 34.6 <= 30.0 False ⟵ RSI يمنع رغم اختراق بولينجر


def test_rsi_confirmation_allows_when_threshold_looser_than_actual():
    """نفس الكسر بالضبط، لكن عتبة RSI أوسع من القيمة الفعلية ⟵ يُسمح اللونغ."""
    df = _bb_break_with_moderate_rsi()
    strat = MRSStrategy({"use_rsi": True, "rsi_long": 40.0, "use_adx": False,
                          "use_session": False, "bb_mult": 1.0})
    sig = strat.generate_signals(df)
    assert sig["signal"].iloc[-1] == 1  # 34.6 <= 40.0 True ⟵ RSI يسمح، وبولينجر اخترق فعلاً


def test_default_params_are_fixed_rr_only():
    """تأكيد نطاق المنفذ (راجع رأس mrs.py): risk_mode=atr، rr_ratio معرَّف، لا مفاتيح mean/time_stop."""
    p = MRSStrategy().default_params()
    assert p["risk_mode"] == "atr"
    assert "rr_ratio" in p
    assert "exit_mode" not in p  # لا وضع mean الديناميكي في هذا المنفذ
    assert "max_bars" not in p   # لا وقف زمني في هذا المنفذ
