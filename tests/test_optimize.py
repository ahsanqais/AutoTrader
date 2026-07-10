"""اختبار محرك الأمثلة الآلية: منطق حتمي (تقسيم، تصنيف، اضطراب الجوار) + دخان شامل لخط الأنابيب."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtesting.engine import BacktestConfig
from src.backtesting.metrics import BacktestMetrics
from src.backtesting.optimize import (
    ParamSpec,
    classify_verdict,
    run_optimization,
    split_in_out_sample,
)
from src.strategies.mfs import MFSStrategy


def _metrics(pf: float, max_dd_pct: float, num_trades: int = 150) -> BacktestMetrics:
    return BacktestMetrics(
        num_trades=num_trades, net_profit=100.0, profit_factor=pf,
        max_drawdown_pct=max_dd_pct, max_drawdown_dollars=100.0, expectancy=1.0,
        win_rate=0.5, avg_win=10.0, avg_loss=-5.0, recovery_factor=1.0,
        sharpe=1.0, sortino=1.0,
    )


def test_split_in_out_sample_preserves_order_and_ratio():
    idx = pd.date_range("2025-01-01", periods=100, freq="1h")
    df = pd.DataFrame({"close": range(100)}, index=idx)
    in_df, out_df = split_in_out_sample(df, in_sample_ratio=0.70)
    assert len(in_df) == 70
    assert len(out_df) == 30
    assert in_df.index[-1] < out_df.index[0]  # لا خلط زمني


def test_classify_verdict_accept():
    assert classify_verdict(_metrics(pf=1.5, max_dd_pct=0.10)) == "accept"


def test_classify_verdict_archive():
    assert classify_verdict(_metrics(pf=0.8, max_dd_pct=0.05)) == "archive"


def test_classify_verdict_inconclusive_between():
    assert classify_verdict(_metrics(pf=1.05, max_dd_pct=0.10)) == "inconclusive"


def test_classify_verdict_high_pf_but_dd_too_big_is_inconclusive():
    # PF ممتاز لكن DD يتجاوز العتبة — لا قبول رغم PF الجيد (كلا الشرطين إلزاميان)
    assert classify_verdict(_metrics(pf=2.0, max_dd_pct=0.25)) == "inconclusive"


def test_paramspec_perturb_respects_bounds_and_int_type():
    spec_float = ParamSpec("x", low=1.0, high=2.0, step=0.1)
    assert spec_float.perturb(1.9, 0.20) == pytest.approx(2.0)  # يُقصّ عند الحد الأعلى

    spec_int = ParamSpec("n", low=10, high=100, is_int=True)
    val = spec_int.perturb(50, 0.20)
    assert isinstance(val, int)
    assert val == 60


def test_run_optimization_pipeline_smoke():
    """لا نطلب حافة حقيقية من بيانات عشوائية — فقط أن خط الأنابيب يعمل بلا استثناءات
    ويُنتج بنية نتيجة صحيحة (in/out metrics، تقرير جوار، سجلّ تجارب)."""
    rng = np.random.default_rng(7)
    n = 800
    close = 2000 + rng.normal(0, 1.5, n).cumsum()
    high = close + np.abs(rng.normal(0, 0.8, n))
    low = close - np.abs(rng.normal(0, 0.8, n))
    open_ = close + rng.normal(0, 0.5, n)
    vol = rng.integers(100, 1000, n).astype(float)
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)

    fixed = {
        "use_rsi": False, "use_ma": True, "use_macd": True, "use_vol": False,
        "use_sr": False, "risk_mode": "atr", "atr_len": 14, "sl_floor": 2.50,
        "use_session": False,  # نعطّل الجلسة هنا لضمان عدد صفقات كافٍ للدخان
    }
    param_space = [
        ParamSpec("sl_coef", low=1.0, high=2.0, step=0.1),
        ParamSpec("rr_ratio", low=1.0, high=2.5, step=0.25),
    ]
    cfg = BacktestConfig(commission_per_trade=0.0, slippage_price=0.0)

    result = run_optimization(
        df, MFSStrategy, param_space, fixed, cfg,
        n_trials=5, min_trades=1, seed=1,
    )

    assert result.verdict in ("accept", "archive", "inconclusive")
    assert isinstance(result.neighborhood_robust, bool)
    assert set(result.neighborhood_report.keys()) == {"sl_coef", "rr_ratio"}
    assert len(result.trials_frame) == 5
    assert {"sl_coef", "rr_ratio", "score", "pf", "num_trades"} <= set(result.trials_frame.columns)
    # المعاملات الفائزة يجب أن تقع ضمن مدى البحث المحدَّد
    assert 1.0 <= result.best_params["sl_coef"] <= 2.0
    assert 1.0 <= result.best_params["rr_ratio"] <= 2.5
