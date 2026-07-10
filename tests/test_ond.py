"""اختبار OND — المرساة الجلسية، الخروج الزمني، تعطيل TP، وسلامة التكامل مع المحرك."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtesting.engine import BacktestConfig, BacktestEngine
from src.strategies.ond import ONDStrategy


def _index_df(days: int = 30, seed: int = 11) -> pd.DataFrame:
    """سلسلة H1 بفجوة يومية ساعة 00 (كما مؤشرات الوسيط فعلياً) وانجراف ليلي مزروع."""
    rng = np.random.default_rng(seed)
    idx = []
    day = pd.Timestamp("2025-03-03", tz="UTC")  # اثنين
    for _ in range(days):
        if day.dayofweek < 5:  # أيام تداول فقط
            for h in range(1, 24):  # ساعة 00 غائبة (انقطاع يومي مُقاس)
                idx.append(day + pd.Timedelta(hours=h))
        day += pd.Timedelta(days=1)
    idx = pd.DatetimeIndex(idx)
    n = len(idx)
    steps = rng.normal(0, 5.0, n)
    steps[idx.hour == 23] += 8.0  # انجراف ليلي مزروع في أول شمعة بعد إغلاق النقد
    close = 20000 + np.cumsum(steps)
    high = close + np.abs(rng.normal(0, 3.0, n))
    low = close - np.abs(rng.normal(0, 3.0, n))
    open_ = np.roll(close, 1); open_[0] = close[0]
    vol = rng.integers(1000, 5000, n).astype(float)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


def test_signals_only_at_anchor_hour():
    df = _index_df()
    sig = ONDStrategy().generate_signals(df)
    fired = sig[sig["signal"] == 1]
    assert len(fired) > 0
    assert (fired.index.hour == 22).all()
    assert (sig["signal"] != -1).all()  # شراء فقط — لا شورت في هذه الفرضية


def test_force_exit_only_at_exit_hour():
    df = _index_df()
    sig = ONDStrategy().generate_signals(df)
    forced = sig[sig["force_exit"]]
    assert len(forced) > 0
    assert (forced.index.hour == 16).all()


def test_tp_disabled_by_default_and_enabled_on_request():
    stop_only = ONDStrategy()  # use_tp=False افتراضياً
    sl_tp = stop_only.compute_sl_tp(entry_price=20000.0, atr_value=50.0, direction=1)
    assert sl_tp["tp_price"] == float("inf")
    assert sl_tp["sl_price"] == pytest.approx(20000.0 - 3.0 * 50.0)

    with_tp = ONDStrategy({"use_tp": True, "sl_coef": 2.0, "rr_ratio": 1.5})
    sl_tp2 = with_tp.compute_sl_tp(entry_price=20000.0, atr_value=50.0, direction=1)
    assert sl_tp2["tp_price"] == pytest.approx(20000.0 + 2.0 * 50.0 * 1.5)


def test_engine_integration_entry_next_bar_and_time_exit():
    """إشارة عند إغلاق شمعة 22 ⟵ دخول بافتتاح شمعة 23 ⟵ خروج بإغلاق شمعة 16 التالية."""
    df = _index_df(days=10)
    strat = ONDStrategy({"sl_coef": 50.0})  # وقف بعيد جداً — نعزل مسار الخروج الزمني
    cfg = BacktestConfig(initial_capital=10_000, qty=0.1, contract_multiplier=1.0,
                          commission_per_trade=0.0, slippage_price=0.0)
    result = BacktestEngine(cfg).run(df, strat)
    assert len(result.trades) >= 5
    for t in result.trades:
        if t.exit_reason == "end_of_data":
            continue
        assert t.entry_time.hour == 23          # افتتاح الشمعة التالية للمرساة
        assert t.exit_reason == "force_exit"    # الخروج الزمني لا SL/TP
        assert t.exit_time.hour == 16


def test_engine_integration_planted_drift_is_profitable_gross():
    """الانجراف المزروع (+8/ليلة في شمعة 23) يجب أن يظهر ربحاً إجمالياً — فحص أنبوب لا حكم."""
    df = _index_df(days=40)
    strat = ONDStrategy({"sl_coef": 50.0})
    cfg = BacktestConfig(initial_capital=10_000, qty=0.1, contract_multiplier=1.0,
                          commission_per_trade=0.0, slippage_price=0.0)
    result = BacktestEngine(cfg).run(df, strat)
    pnl = sum(t.pnl for t in result.trades)
    assert pnl > 0


def test_no_lookahead_prefix_property():
    df = _index_df()
    strat = ONDStrategy()
    full = strat.generate_signals(df)
    truncated = strat.generate_signals(df.iloc[:-30])
    overlap = truncated.index
    pd.testing.assert_series_equal(full.loc[overlap, "signal"], truncated["signal"])


def test_anchor_and_exit_hours_are_structural_defaults():
    p = ONDStrategy().default_params()
    assert p["anchor_hour"] == 22 and p["exit_hour"] == 16
    assert p["use_tp"] is False
