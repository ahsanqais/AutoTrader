"""اختبار Breakout (منفذ فحص Fixed R:R فقط — راجع رأس src/strategies/breakout.py):

دخان الأنبوب + اتجاه الزناد (Donchian) + تأكيد ATR + خاصية عدم lookahead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.strategies.breakout import BreakoutStrategy


def _trending_df(n: int = 300, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 1.1000 + rng.normal(0.00004, 0.0006, n).cumsum()  # انحياز صعودي طفيف تراكمي
    high = close + np.abs(rng.normal(0, 0.0003, n))
    low = close - np.abs(rng.normal(0, 0.0003, n))
    open_ = close + rng.normal(0, 0.0002, n)
    vol = rng.integers(50, 500, n).astype(float)
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


def test_generate_signals_smoke_and_structure():
    df = _trending_df()
    strat = BreakoutStrategy({"use_session": False})
    sig = strat.generate_signals(df)
    assert set(sig.columns) >= {"signal", "atr"}
    assert set(sig["signal"].unique()) <= {-1, 0, 1}
    valid_atr = sig["atr"].dropna()
    assert (valid_atr >= 0).all()


def _flat_then_break(n: int = 60, direction: int = 1) -> pd.DataFrame:
    """قاعدة مسطّحة ثم كسر واضح (2×ATR تقريباً) في الشمعة الأخيرة فقط."""
    close = np.full(n, 1.1000)
    high = close + 0.0004
    low = close - 0.0004
    if direction == 1:
        close[-1] = 1.1030  # كسر واضح للأعلى
        high[-1] = 1.1032
        low[-1] = 1.1000
    else:
        close[-1] = 1.0970
        high[-1] = 1.1000
        low[-1] = 1.0968
    open_ = close.copy()
    open_[-1] = 1.1000
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": np.full(n, 100.0)}, index=idx
    )


def test_upper_donchian_break_triggers_long_not_short():
    df = _flat_then_break(direction=1)
    strat = BreakoutStrategy({"use_atr_confirm": False, "use_trend_filter": False, "use_session": False,
                               "donchian_len": 20})
    sig = strat.generate_signals(df)
    assert sig["signal"].iloc[-1] == 1
    assert (sig["signal"] == -1).sum() == 0


def test_lower_donchian_break_triggers_short_not_long():
    df = _flat_then_break(direction=-1)
    strat = BreakoutStrategy({"use_atr_confirm": False, "use_trend_filter": False, "use_session": False,
                               "donchian_len": 20})
    sig = strat.generate_signals(df)
    assert sig["signal"].iloc[-1] == -1
    assert (sig["signal"] == 1).sum() == 0


def test_donchian_channel_excludes_current_bar_no_lookahead():
    """كسر الشمعة الأخيرة لا يُقاس مقابل قناة تتضمّن الشمعة نفسها (shift(1) إلزامي)."""
    n = 60
    close = np.full(n, 1.1000)
    close[-1] = 1.2000  # قفزة ضخمة — قناة بلا lookahead يجب أن تراها كسراً واضحاً فوق تاريخ مسطّح
    high, low, open_ = close.copy(), close.copy(), close.copy()
    high[-1], low[-1] = 1.2005, 1.1995
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": np.full(n, 100.0)}, index=idx
    )
    strat = BreakoutStrategy({"use_atr_confirm": False, "use_trend_filter": False, "use_session": False})
    sig = strat.generate_signals(df)
    assert sig["signal"].iloc[-1] == 1  # لولا shift(1)، القناة نفسها كانت ستتضمّن القفزة فتُلغي الكسر


def test_atr_confirm_blocks_marginal_break_but_allows_clear_one():
    """كسر هامشي (أقل من نصف ATR فوق الحافة) يُرفض؛ كسر واضح (فوق العتبة) يُقبل."""
    n = 60
    close = np.full(n, 1.1000)
    high = close + 0.0003
    low = close - 0.0003
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")

    # donchian_upper الذي سيراه المحرّك فعلياً للشمعة الأخيرة = أعلى high لِـ58 شمعة سابقة
    # مطابقة تماماً (كلّها 1.1003) — نُبقي كل الشموع السابقة كما هي، ونُعدّل الأخيرة فقط.
    donchian_upper_at_last = high[:-1].max()

    def _df_with_last_close(last_close: float) -> pd.DataFrame:
        c, h, l, o = close.copy(), high.copy(), low.copy(), close.copy()
        c[-1] = h[-1] = l[-1] = o[-1] = last_close  # شمعة أخيرة دوجي عند سعر الإغلاق المطلوب بدقّة
        return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": np.full(n, 100.0)}, index=idx)

    strat = BreakoutStrategy({"use_atr_confirm": True, "atr_confirm_mult": 0.5,
                               "use_trend_filter": False, "use_session": False})

    # كسر هامشي جداً (0.00005 فوق الحافة — أقل بكثير من نصف ATR)
    sig_marginal = strat.generate_signals(_df_with_last_close(donchian_upper_at_last + 0.00005))
    assert sig_marginal["signal"].iloc[-1] == 0

    # كسر واضح (0.0015 فوق الحافة — أكبر بكثير من نصف ATR النموذجي هنا)
    sig_clear = strat.generate_signals(_df_with_last_close(donchian_upper_at_last + 0.0015))
    assert sig_clear["signal"].iloc[-1] == 1


def test_disabling_atr_confirm_never_reduces_signal_count():
    df = _trending_df()
    with_confirm = BreakoutStrategy({"use_atr_confirm": True}).generate_signals(df)
    without_confirm = BreakoutStrategy({"use_atr_confirm": False}).generate_signals(df)
    assert (without_confirm["signal"] != 0).sum() >= (with_confirm["signal"] != 0).sum()


def test_disabling_trend_filter_never_reduces_signal_count():
    df = _trending_df()
    with_filter = BreakoutStrategy({"use_trend_filter": True}).generate_signals(df)
    without_filter = BreakoutStrategy({"use_trend_filter": False}).generate_signals(df)
    assert (without_filter["signal"] != 0).sum() >= (with_filter["signal"] != 0).sum()


def test_default_params_are_fixed_rr_only_and_no_volume():
    """تأكيد الافتراضي (راجع رأس breakout.py): Fixed R:R + بلا حجم + بلا ملاحقة/فلتر نظام،
    رغم أن القدرتين الأخيرتين باتتا موجودتين (اختياريتين، معطّلتين افتراضياً)."""
    p = BreakoutStrategy().default_params()
    assert p["risk_mode"] == "atr"
    assert p["use_vol"] is False
    assert "rr_ratio" in p
    assert p["use_trailing_stop"] is False
    assert p["use_regime_filter"] is False


def test_regime_filter_never_increases_signal_count():
    df = _trending_df()
    with_filter = BreakoutStrategy({"use_regime_filter": True}).generate_signals(df)
    without_filter = BreakoutStrategy({"use_regime_filter": False}).generate_signals(df)
    assert (without_filter["signal"] != 0).sum() >= (with_filter["signal"] != 0).sum()


def _calm_then_spike_then_breakout(n_calm: int = 150) -> pd.DataFrame:
    """فترة هادئة طويلة → شمعة قفزة تقلّب حادة واحدة → كسر Donchian واضح بعدها بقليل.

    ATR (Wilder RMA) يبقى مرتفعاً لعدّة شموع بعد القفزة بينما متوسطه الطويل (100 شمعة،
    مُهيمَن عليه بالتاريخ الهادئ) بالكاد يتحرّك — بالضبط سيناريو "قفزة تقلّب شبيهة بأزمة".
    """
    close = np.full(n_calm, 1.1000)
    high = close + 0.0003
    low = close - 0.0003
    open_ = close.copy()

    spike_open = np.array([1.1000])
    spike_high = np.array([1.1300])   # مدى ~500× المعتاد
    spike_low = np.array([1.0700])
    spike_close = np.array([1.1000])  # تُغلق حيث بدأت — لا كسر Donchian من القفزة نفسها

    n_after = 5
    after_open = np.full(n_after, 1.1000)
    after_high = after_open + 0.0003
    after_low = after_open - 0.0003
    after_close = after_open.copy()
    after_high[-1] = after_close[-1] = 1.1400  # كسر هائل وواضح — فوق كل شيء بما فيه القفزة نفسها

    all_open = np.concatenate([open_, spike_open, after_open])
    all_high = np.concatenate([high, spike_high, after_high])
    all_low = np.concatenate([low, spike_low, after_low])
    all_close = np.concatenate([close, spike_close, after_close])
    n_total = n_calm + 1 + n_after
    idx = pd.date_range("2025-01-01", periods=n_total, freq="1h", tz="UTC")
    return pd.DataFrame(
        {"open": all_open, "high": all_high, "low": all_low, "close": all_close,
         "volume": np.full(n_total, 100.0)},
        index=idx,
    )


def test_regime_filter_blocks_breakout_shortly_after_atr_spike():
    df = _calm_then_spike_then_breakout()
    params = {"use_atr_confirm": False, "use_trend_filter": False, "use_session": False,
              "use_vol": False, "donchian_len": 20}

    without_filter = BreakoutStrategy({**params, "use_regime_filter": False}).generate_signals(df)
    assert without_filter["signal"].iloc[-1] == 1  # الكسر يُطلق إشارة بلا الفلتر

    with_filter = BreakoutStrategy(
        {**params, "use_regime_filter": True, "regime_atr_spike_mult": 2.0}
    ).generate_signals(df)
    assert with_filter["signal"].iloc[-1] == 0  # نفس الكسر يُحجَب — ATR الحالي ما زال مرتفعاً بعد القفزة


def test_trailing_stop_disables_fixed_tp_via_compute_sl_tp():
    # sl_floor=0.0 صراحة — نعزل أثر sl_coef×ATR وحده، بلا أرضية السبريد الافتراضية (2.50) تهيمن
    strat = BreakoutStrategy({"use_trailing_stop": True, "sl_coef": 1.5, "rr_ratio": 2.0, "sl_floor": 0.0})
    long_sl_tp = strat.compute_sl_tp(entry_price=100.0, atr_value=1.0, direction=1)
    assert long_sl_tp["tp_price"] == float("inf")
    assert long_sl_tp["sl_price"] == pytest.approx(98.5)  # SL الأولي يبقى طبيعياً (1.5×ATR)

    short_sl_tp = strat.compute_sl_tp(entry_price=100.0, atr_value=1.0, direction=-1)
    assert short_sl_tp["tp_price"] == float("-inf")

    fixed_rr_strat = BreakoutStrategy({"use_trailing_stop": False, "sl_coef": 1.5, "rr_ratio": 2.0, "sl_floor": 0.0})
    fixed_sl_tp = fixed_rr_strat.compute_sl_tp(entry_price=100.0, atr_value=1.0, direction=1)
    assert fixed_sl_tp["tp_price"] == pytest.approx(103.0)  # TP عادي حين الملاحقة معطّلة


class _FakeTrade:
    """كائن بسيط بديل عن engine.Trade — يكفي لاختبار trailing_sl_update دون تشغيل المحرك كاملاً."""

    def __init__(self, direction: int, entry_price: float):
        self.direction = direction
        self.entry_price = entry_price
        self.trail_extremum = None


def test_chandelier_trailing_ratchets_up_for_long_and_never_down():
    strat = BreakoutStrategy({"use_trailing_stop": True, "trail_atr_mult": 2.0})
    trade = _FakeTrade(direction=1, entry_price=100.0)

    sl1 = strat.trailing_sl_update(trade, bar_high=101.0, bar_low=100.5, bar_close=100.8, atr_value=1.0)
    assert sl1 == pytest.approx(99.0)  # 101(أعلى منذ الدخول) - 2×1.0
    assert trade.trail_extremum == pytest.approx(101.0)

    # شمعة تالية بأعلى أدنى — SL المقترح يجب أن يرتفع
    sl2 = strat.trailing_sl_update(trade, bar_high=103.0, bar_low=101.5, bar_close=102.5, atr_value=1.0)
    assert sl2 == pytest.approx(101.0)  # 103 - 2×1.0
    assert trade.trail_extremum == pytest.approx(103.0)

    # شمعة تالية بأعلى أدنى من السابقة — extremum لا يتراجع، والمقترح لا ينخفض
    sl3 = strat.trailing_sl_update(trade, bar_high=102.0, bar_low=101.0, bar_close=101.5, atr_value=1.0)
    assert sl3 == pytest.approx(101.0)  # 103(أعلى ما زال) - 2×1.0 — لم يتراجع رغم انخفاض هذه الشمعة
    assert trade.trail_extremum == pytest.approx(103.0)


def test_trailing_sl_update_returns_none_when_disabled():
    strat = BreakoutStrategy({"use_trailing_stop": False})
    trade = _FakeTrade(direction=1, entry_price=100.0)
    assert strat.trailing_sl_update(trade, 101.0, 100.5, 100.8, 1.0) is None
