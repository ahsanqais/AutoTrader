"""اختبار سجل الاستراتيجيات/الرموز — يتحقّق أن YAML يبني كوداً فعلياً يعمل، لا وثائق زخرفية."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.strategies.mfs import MFSStrategy
from src.strategies.registry import build_strategy, deployable_pairs, load_strategies, load_symbols


def test_load_strategies_has_expected_entries():
    reg = load_strategies()
    assert set(reg.keys()) >= {"MFS", "SRB_v3", "MRS"}


def test_mfs_is_deployable_on_xauusd():
    reg = load_strategies()
    mfs = reg["MFS"]
    assert mfs.verdict == "accept"
    assert mfs.is_deployable()
    assert "XAUUSD.sd" in mfs.assigned_symbols  # الرمز القابل للتداول فعلياً — لا "XAUUSD" الخام


def test_srb_v3_is_archived_not_deployable():
    reg = load_strategies()
    srb = reg["SRB_v3"]
    assert srb.status == "archived"
    assert srb.verdict == "archive"
    assert not srb.is_deployable()
    assert srb.assigned_symbols == []


def test_mrs_screened_and_archived_not_deployable():
    """MRS مُنفَّذ ومُختبَر (فحص Fixed R:R فقط) لكن أُرشِف — لا زوج تجاوز عتبة PF 1.2."""
    reg = load_strategies()
    mrs = reg["MRS"]
    assert mrs.module is not None
    assert mrs.status == "screened"
    assert mrs.verdict == "archive"
    assert not mrs.is_deployable()
    assert mrs.assigned_symbols == []
    build_strategy(mrs)  # يجب أن تُبنى بلا خطأ (module صالح فعلياً، خلافاً لحالة not_ported)


def test_deployable_pairs_only_returns_mfs_xauusd():
    pairs = deployable_pairs()
    assert ("MFS", "XAUUSD.sd") in pairs
    assert not any(key == "SRB_v3" for key, _ in pairs)


def test_load_symbols_has_market_character():
    symbols = load_symbols()
    assert symbols["XAUUSD.sd"].market_character == "trending"
    assert symbols["EURGBP"].market_character == "ranging"


def test_build_strategy_from_registry_matches_direct_construction():
    """YAML يبني MFSStrategy فعلياً — إشاراته على بيانات موحّدة تطابق نسخة مبنية يدوياً بنفس المعاملات."""
    reg = load_strategies()
    built = build_strategy(reg["MFS"])
    assert isinstance(built, MFSStrategy)

    rng = np.random.default_rng(11)
    n = 1500
    close = 2000 + rng.normal(0, 1.5, n).cumsum()
    high = close + np.abs(rng.normal(0, 0.8, n))
    low = close - np.abs(rng.normal(0, 0.8, n))
    open_ = close + rng.normal(0, 0.5, n)
    vol = rng.integers(100, 1000, n).astype(float)
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)

    direct = MFSStrategy(dict(reg["MFS"].params))
    sig_built = built.generate_signals(df)
    sig_direct = direct.generate_signals(df)

    assert (sig_built["signal"] == sig_direct["signal"]).all()
    assert np.allclose(sig_built["atr"], sig_direct["atr"], equal_nan=True)


def test_build_strategy_overrides_apply():
    reg = load_strategies()
    built = build_strategy(reg["MFS"], overrides={"sl_coef": 99.0})
    assert built.params["sl_coef"] == 99.0
