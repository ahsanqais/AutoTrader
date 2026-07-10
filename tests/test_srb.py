"""اختبار SRB v3: آلية توقّف النظام (الجزء الجديد المضاف لعقد BaseStrategy) + دخان الأنبوب."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtesting.engine import Trade
from src.strategies.srb import SRBv3Strategy


def _trade(pnl: float) -> Trade:
    return Trade(
        direction=1, entry_time=pd.Timestamp("2025-01-01"), entry_price=100.0,
        sl_price=99.0, tp_price=102.0, sl_distance=1.0, tp_distance=2.0,
        atr_at_entry=1.0, sl_source="atr", pnl=pnl,
    )


def test_pause_triggers_on_loss_and_suppresses_signal():
    strat = SRBv3Strategy({"use_pause": True})
    strat._new_pivot_mask = np.array([False, False, True, False, False])
    strat._paused = False

    assert strat.signal_override(0, 1) == 1   # لا توقّف بعد — يمرّ كما هو

    strat.on_trade_closed(_trade(pnl=-5.0))   # صفقة خاسرة ⟵ توقّف
    assert strat._paused is True

    # لا محور جديد عند index=1 ⟵ الإشارة تُقمع رغم أنها صحيحة
    assert strat.signal_override(1, 1) == 0
    assert strat.signal_override(1, -1) == 0

    # محور جديد عند index=2 ⟵ التوقّف يُلغى والإشارة تمرّ
    assert strat.signal_override(2, 1) == 1
    assert strat._paused is False


def test_winning_trade_does_not_trigger_pause():
    strat = SRBv3Strategy({"use_pause": True})
    strat._new_pivot_mask = np.array([False])
    strat._paused = False
    strat.on_trade_closed(_trade(pnl=5.0))
    assert strat._paused is False
    assert strat.signal_override(0, 1) == 1


def test_use_pause_false_disables_mechanism_entirely():
    strat = SRBv3Strategy({"use_pause": False})
    strat._new_pivot_mask = np.array([False])
    strat._paused = True  # حتى لو مُفعَّل يدوياً، use_pause=False يتجاوزه
    assert strat.signal_override(0, 1) == 1
    assert strat.signal_override(0, -1) == -1


def test_hold_signal_passes_through_without_calling_pivot_mask():
    """raw_signal=0 لا يستدعي فحص pause على الإطلاق (المحرك لا يستدعي signal_override أصلاً لـ sig=0،
    لكن حتى لو استُدعيت، القيمة 0 يجب أن تبقى 0)."""
    strat = SRBv3Strategy({"use_pause": True})
    strat._new_pivot_mask = np.array([False])
    strat._paused = True
    assert strat.signal_override(0, 0) == 0


def test_generate_signals_smoke_and_structure():
    rng = np.random.default_rng(3)
    n = 2000
    close = 1.10 + rng.normal(0, 0.0008, n).cumsum()  # يحاكي زوج فوركس هادئ
    high = close + np.abs(rng.normal(0, 0.0004, n))
    low = close - np.abs(rng.normal(0, 0.0004, n))
    open_ = close + rng.normal(0, 0.0002, n)
    vol = rng.integers(50, 500, n).astype(float)
    idx = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)

    strat = SRBv3Strategy({"use_session": False})
    sig = strat.generate_signals(df)

    assert set(sig.columns) >= {"signal", "atr"}
    assert set(sig["signal"].unique()) <= {-1, 0, 1}
    assert hasattr(strat, "_new_pivot_mask")
    assert len(strat._new_pivot_mask) == n
    assert strat._paused is False
    valid_atr = sig["atr"].dropna()
    assert (valid_atr >= 0).all()
