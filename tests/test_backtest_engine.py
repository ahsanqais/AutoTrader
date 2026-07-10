"""اختبار محرك الباكتست — سيناريوهات مضبوطة يدوياً (deterministic) لكل قاعدة معمارية:

    - الدخول عند افتتاح الشمعة التالية للإشارة (لا سعر الإغلاق نفسه).
    - SL/TP مجمّدان من ATR شمعة الإشارة، معاد ربطهما بسعر الدخول الفعلي.
    - OCO: ضرب واضح (شمعة واحدة فقط)، ضرب متزامن مع M1 (يحسم الترتيب)،
      وضرب متزامن بلا M1 (يفترض الأسوأ صراحة).
    - العمولة والانزلاق يخفضان الـ pnl كما هو متوقع.
    - force_exit يُغلق عند الإغلاق.
    - صفقة Short بنفس المنطق معكوساً.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.backtesting.engine import BacktestConfig, BacktestEngine
from src.strategies.base import BaseStrategy, StrategyMetadata, StrategyType


class ScriptedStrategy(BaseStrategy):
    """استراتيجية اختبار: تُعيد بالضبط ما نمليه عبر signals/atr/force_exit المُمرَّرة."""

    def __init__(self, signals: list[int], atr: list[float], force_exit: list[bool] | None = None,
                 params: dict[str, Any] | None = None, trailing_fn=None):
        super().__init__(params)
        self._signals = signals
        self._atr = atr
        self._force_exit = force_exit
        self._trailing_fn = trailing_fn

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        out["signal"] = self._signals
        out["atr"] = self._atr
        if self._force_exit is not None:
            out["force_exit"] = self._force_exit
        return out

    def trailing_sl_update(self, trade, bar_high, bar_low, bar_close, atr_value):
        if self._trailing_fn is None:
            return None
        return self._trailing_fn(trade, bar_high, bar_low, bar_close, atr_value)

    def metadata(self) -> StrategyMetadata:
        return StrategyMetadata(
            name="Scripted", version="test", strategy_type=StrategyType.TREND_FOLLOWING,
            description="test-only",
        )

    def default_params(self) -> dict[str, Any]:
        return {"risk_mode": "atr", "sl_coef": 1.0, "rr_ratio": 2.0, "sl_floor": 0.0}


def _bars(n: int, freq: str = "5min", start: str = "2025-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq=freq)


def _df(rows: list[dict]) -> pd.DataFrame:
    idx = _bars(len(rows))
    return pd.DataFrame(rows, index=idx)[["open", "high", "low", "close", "volume"]]


def test_entry_at_next_bar_open_and_tp_hit_unambiguous():
    # إشارة عند إغلاق bar0 → دخول عند افتتاح bar1 (=100). ATR=1 → SL=99, TP=102.
    df = _df([
        {"open": 99, "high": 100.2, "low": 98.8, "close": 100, "volume": 10},   # bar0: إشارة هنا
        {"open": 100, "high": 100.5, "low": 99.8, "close": 100.3, "volume": 10},  # bar1: دخول هنا
        {"open": 100.3, "high": 103, "low": 99.5, "close": 102.5, "volume": 10}, # bar2: TP فقط (103>=102، 99.5>99=لا SL)
        {"open": 102.5, "high": 103, "low": 102, "close": 102.8, "volume": 10},
    ])
    strat = ScriptedStrategy(signals=[1, 0, 0, 0], atr=[1.0, 1.0, 1.0, 1.0])
    cfg = BacktestConfig(initial_capital=10_000, qty=1.0, contract_multiplier=1.0,
                          commission_per_trade=0.0, slippage_price=0.0)
    result = BacktestEngine(cfg).run(df, strat)

    assert len(result.trades) == 1
    t = result.trades[0]
    assert t.entry_time == df.index[1]
    assert t.entry_price == pytest.approx(100.0)   # سعر افتتاح bar1، لا إغلاق bar0
    assert t.sl_price == pytest.approx(99.0)
    assert t.tp_price == pytest.approx(102.0)
    assert t.exit_reason == "TP"
    assert t.fill_model == "ohlc_unambiguous"
    assert t.exit_price == pytest.approx(102.0)
    assert t.pnl == pytest.approx(2.0)


def test_both_hit_same_bar_without_m1_assumes_worst_case_sl():
    df = _df([
        {"open": 99, "high": 100.2, "low": 98.8, "close": 100, "volume": 10},
        {"open": 100, "high": 100.5, "low": 99.8, "close": 100.3, "volume": 10},  # دخول: SL=99 TP=102
        {"open": 100.3, "high": 103, "low": 98, "close": 101, "volume": 10},      # كلاهما داخل النطاق!
        {"open": 101, "high": 101.5, "low": 100.5, "close": 101, "volume": 10},
    ])
    strat = ScriptedStrategy(signals=[1, 0, 0, 0], atr=[1.0, 1.0, 1.0, 1.0])
    cfg = BacktestConfig(commission_per_trade=0.0, slippage_price=0.0)
    result = BacktestEngine(cfg).run(df, strat, m1_df=None)  # بلا M1

    t = result.trades[0]
    assert t.exit_reason == "SL"                       # الافتراض المتشائم الصريح
    assert t.fill_model == "pessimistic_no_m1"
    assert t.exit_price == pytest.approx(99.0)
    assert result.pessimistic_count == 1
    assert result.used_m1_count == 0


def test_both_hit_same_bar_m1_resolves_tp_first():
    df = _df([
        {"open": 99, "high": 100.2, "low": 98.8, "close": 100, "volume": 10},
        {"open": 100, "high": 100.5, "low": 99.8, "close": 100.3, "volume": 10},  # دخول: SL=99 TP=102
        {"open": 100.3, "high": 103, "low": 98, "close": 101, "volume": 10},      # bar2: كلاهما محتمل
        {"open": 101, "high": 101.5, "low": 100.5, "close": 101, "volume": 10},
    ])
    # M1 داخل نطاق bar2 (100.3 → 100.35): أول دقيقة تضرب TP، ثم لاحقاً SL — يجب اختيار TP أولاً.
    bar2_start = df.index[2]
    m1_idx = pd.date_range(bar2_start, periods=5, freq="1min")
    m1_df = pd.DataFrame({
        "open":  [100.3, 102.5, 101.0, 100.0, 99.0],
        "high":  [100.4, 103.0, 101.2, 100.1, 99.2],
        "low":   [100.2, 102.0, 100.5, 98.0, 98.0],
        "close": [100.35, 102.8, 100.6, 98.5, 98.5],
        "volume": [1, 1, 1, 1, 1],
    }, index=m1_idx)

    strat = ScriptedStrategy(signals=[1, 0, 0, 0], atr=[1.0, 1.0, 1.0, 1.0])
    cfg = BacktestConfig(commission_per_trade=0.0, slippage_price=0.0)
    result = BacktestEngine(cfg).run(df, strat, m1_df=m1_df, bar_seconds=300)

    t = result.trades[0]
    assert t.exit_reason == "TP"
    assert t.fill_model == "m1"
    assert t.exit_price == pytest.approx(102.0)
    assert result.used_m1_count == 1


def test_commission_and_slippage_reduce_pnl():
    df = _df([
        {"open": 99, "high": 100.2, "low": 98.8, "close": 100, "volume": 10},
        {"open": 100, "high": 100.5, "low": 99.8, "close": 100.3, "volume": 10},
        {"open": 100.3, "high": 103, "low": 99.5, "close": 102.5, "volume": 10},
        {"open": 102.5, "high": 103, "low": 102, "close": 102.8, "volume": 10},
    ])
    strat = ScriptedStrategy(signals=[1, 0, 0, 0], atr=[1.0, 1.0, 1.0, 1.0])
    cfg = BacktestConfig(commission_per_trade=0.30, slippage_price=0.05)
    result = BacktestEngine(cfg).run(df, strat)

    t = result.trades[0]
    # دخول: 100 + 0.05 (انزلاق ضد اللونغ) = 100.05
    assert t.entry_price == pytest.approx(100.05)
    # SL/TP يُعاد حسابهما من سعر الدخول الفعلي (100.05)، لا الخام (100) —
    # مطابقة لقاعدة الدستور: "SL/TP يُعاد ربطه بسعر التنفيذ الفعلي لا close".
    # tp_distance = 1.0*2.0=2.0 → tp_price=102.05 ؛ خروج: 102.05 - 0.05 (انزلاق) = 102.00
    assert t.sl_price == pytest.approx(99.05)
    assert t.tp_price == pytest.approx(102.05)
    assert t.exit_price == pytest.approx(102.00)
    expected_pnl = (102.00 - 100.05) * 1.0 - 0.30
    assert t.pnl == pytest.approx(expected_pnl)


def test_force_exit_closes_at_close_price():
    df = _df([
        {"open": 99, "high": 100.2, "low": 98.8, "close": 100, "volume": 10},
        {"open": 100, "high": 100.5, "low": 99.8, "close": 100.3, "volume": 10},  # دخول
        {"open": 100.3, "high": 100.6, "low": 100.0, "close": 100.4, "volume": 10},  # force_exit هنا
        {"open": 100.4, "high": 105, "low": 95, "close": 100, "volume": 10},
    ])
    strat = ScriptedStrategy(
        signals=[1, 0, 0, 0], atr=[1.0, 1.0, 1.0, 1.0],
        force_exit=[False, False, True, False],
    )
    cfg = BacktestConfig(commission_per_trade=0.0, slippage_price=0.0)
    result = BacktestEngine(cfg).run(df, strat)

    t = result.trades[0]
    assert t.exit_reason == "force_exit"
    assert t.exit_price == pytest.approx(100.4)   # إغلاق شمعة force_exit، لا SL/TP
    assert t.exit_time == df.index[2]


def test_short_trade_mirrors_long_logic():
    # دخول قصير عند 100 (bar1 open). ATR=1 → SL=101 (فوق)، TP=98 (تحت).
    df = _df([
        {"open": 99, "high": 100.2, "low": 98.8, "close": 100, "volume": 10},
        {"open": 100, "high": 100.5, "low": 99.8, "close": 100.3, "volume": 10},
        {"open": 100.3, "high": 100.5, "low": 97.5, "close": 98, "volume": 10},  # TP فقط (97.5<=98، high<101=لا SL)
        {"open": 98, "high": 98.5, "low": 97, "close": 97.5, "volume": 10},
    ])
    strat = ScriptedStrategy(signals=[-1, 0, 0, 0], atr=[1.0, 1.0, 1.0, 1.0])
    cfg = BacktestConfig(commission_per_trade=0.0, slippage_price=0.0)
    result = BacktestEngine(cfg).run(df, strat)

    t = result.trades[0]
    assert t.direction == -1
    assert t.sl_price == pytest.approx(101.0)
    assert t.tp_price == pytest.approx(98.0)
    assert t.exit_reason == "TP"
    assert t.pnl == pytest.approx(2.0)  # ربح short: (entry-exit) = 100-98=2


def test_no_signal_on_last_bar_no_lookahead_entry():
    """إشارة على آخر شمعة لا يمكن تنفيذها (لا شمعة تالية) — يجب تجاهلها بلا خطأ."""
    df = _df([
        {"open": 99, "high": 100.2, "low": 98.8, "close": 100, "volume": 10},
        {"open": 100, "high": 100.5, "low": 99.8, "close": 100.3, "volume": 10},
        {"open": 100.3, "high": 100.6, "low": 100.0, "close": 100.4, "volume": 10},
    ])
    strat = ScriptedStrategy(signals=[0, 0, 1], atr=[1.0, 1.0, 1.0])
    result = BacktestEngine().run(df, strat)
    assert len(result.trades) == 0


def test_end_of_data_marks_open_position_closed():
    df = _df([
        {"open": 99, "high": 100.2, "low": 98.8, "close": 100, "volume": 10},
        {"open": 100, "high": 100.5, "low": 99.8, "close": 100.3, "volume": 10},  # دخول: SL=99 TP=102
        {"open": 100.3, "high": 100.6, "low": 100.0, "close": 100.4, "volume": 10},  # لا SL ولا TP
    ])
    strat = ScriptedStrategy(signals=[1, 0, 0], atr=[1.0, 1.0, 1.0])
    result = BacktestEngine(BacktestConfig(commission_per_trade=0.0, slippage_price=0.0)).run(df, strat)

    assert len(result.trades) == 1
    t = result.trades[0]
    assert t.exit_reason == "end_of_data"
    assert t.exit_price == pytest.approx(100.4)  # إغلاق آخر شمعة


def test_metrics_integration_smoke():
    from src.backtesting.metrics import compute_metrics

    df = _df([
        {"open": 99, "high": 100.2, "low": 98.8, "close": 100, "volume": 10},
        {"open": 100, "high": 100.5, "low": 99.8, "close": 100.3, "volume": 10},
        {"open": 100.3, "high": 103, "low": 99.5, "close": 102.5, "volume": 10},
        {"open": 102.5, "high": 103, "low": 102, "close": 102.8, "volume": 10},
    ])
    strat = ScriptedStrategy(signals=[1, 0, 0, 0], atr=[1.0, 1.0, 1.0, 1.0])
    result = BacktestEngine(BacktestConfig(commission_per_trade=0.0, slippage_price=0.0)).run(df, strat)
    m = compute_metrics(result.trades_frame(), initial_capital=10_000)
    assert m.num_trades == 1
    assert m.net_profit == pytest.approx(2.0)
    assert m.profit_factor == float("inf")  # لا خسائر
    assert m.small_sample is True


def test_trailing_sl_update_default_noop_leaves_sl_frozen():
    """استراتيجية بلا تجاوز لـ trailing_sl_update (مثل MFS) — SL يبقى مجمّداً رغم صعود السعر."""
    df = _df([
        {"open": 99, "high": 100.2, "low": 98.8, "close": 100, "volume": 10},
        {"open": 100, "high": 100.5, "low": 99.8, "close": 100.3, "volume": 10},  # دخول: SL=99 TP=102
        {"open": 100.3, "high": 100.6, "low": 100.0, "close": 100.4, "volume": 10},  # يرتفع، لا ضرب
        {"open": 100.4, "high": 100.6, "low": 98.5, "close": 99, "volume": 10},  # ينخفض لـSL الأصلي=99 بالضبط
    ])
    strat = ScriptedStrategy(signals=[1, 0, 0, 0], atr=[1.0, 1.0, 1.0, 1.0])  # trailing_fn=None (افتراضي)
    result = BacktestEngine(BacktestConfig(commission_per_trade=0.0, slippage_price=0.0)).run(df, strat)
    t = result.trades[0]
    assert t.sl_price == pytest.approx(99.0)  # لم يتغيّر رغم ارتفاع السعر إلى 100.6
    assert t.exit_reason == "SL"
    assert t.exit_price == pytest.approx(99.0)


def test_engine_enforces_sl_ratchet_ignores_loosening_suggestion():
    """حتى لو اقترحت trailing_sl_update تخفيف الوقف، المحرك يتجاهل الاقتراح (ratchet تشديد فقط)."""
    df = _df([
        {"open": 99, "high": 100.2, "low": 98.8, "close": 100, "volume": 10},
        {"open": 100, "high": 100.5, "low": 99.8, "close": 100.3, "volume": 10},  # دخول: SL=99 TP=102
        {"open": 100.3, "high": 100.6, "low": 100.0, "close": 100.4, "volume": 10},  # لا ضرب
        {"open": 100.4, "high": 100.6, "low": 98.2, "close": 99, "volume": 10},  # دون 99 الأصلي (لكن فوق 98 "المُخفَّف")
    ])
    strat = ScriptedStrategy(
        signals=[1, 0, 0, 0], atr=[1.0, 1.0, 1.0, 1.0],
        trailing_fn=lambda trade, bh, bl, bc, atr: 98.0,  # اقتراح تخفيف خاطئ (أسوأ من 99 الأصلي لصفقة Long)
    )
    result = BacktestEngine(BacktestConfig(commission_per_trade=0.0, slippage_price=0.0)).run(df, strat)
    t = result.trades[0]
    assert t.sl_price == pytest.approx(99.0)  # المحرك رفض التخفيف إلى 98
    assert t.exit_reason == "SL"
    assert t.exit_price == pytest.approx(99.0)


def test_trailing_sl_update_tightens_and_causes_earlier_exit_than_frozen_sl_would():
    """SL يُشدَّد تدريجياً مع صعود السعر؛ الخروج يحدث عند المستوى الجديد الأضيق — لولا الملاحقة،
    low=99.5 في الشمعة الأخيرة ما كان ليضرب SL الأصلي المجمّد (99) إطلاقاً."""
    df = _df([
        {"open": 99, "high": 100.2, "low": 98.8, "close": 100, "volume": 10},
        {"open": 100, "high": 100.5, "low": 99.8, "close": 100.3, "volume": 10},  # دخول: SL=99 TP=102
        {"open": 100.3, "high": 101.0, "low": 100.0, "close": 100.8, "volume": 10},  # صعود — يُشدَّد SL إلى 100
        {"open": 100.8, "high": 100.9, "low": 99.5, "close": 100, "volume": 10},  # يضرب SL المُشدَّد=100
    ])
    strat = ScriptedStrategy(
        signals=[1, 0, 0, 0], atr=[1.0, 1.0, 1.0, 1.0],
        trailing_fn=lambda trade, bh, bl, bc, atr: bh - 1.0,  # ملاحقة: 1.0 تحت أعلى الشمعة
    )
    result = BacktestEngine(BacktestConfig(commission_per_trade=0.0, slippage_price=0.0)).run(df, strat)
    t = result.trades[0]
    assert t.exit_reason == "SL"
    assert t.sl_price == pytest.approx(100.0)     # 101.0(أعلى high حتى الآن) - 1.0، وليس 99 الأصلي
    assert t.exit_price == pytest.approx(100.0)   # خرج عند المستوى المُشدَّد لا الأصلي
