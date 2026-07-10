"""اختبار orchestrator: evaluate_pair (صرف) + execute_decision (dry-run/فعلي مع broker وهمي)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.ai_engine.context import MarketContext
from src.execution.failsafe import KillSwitch, KillSwitchConfig
from src.execution.mt5_broker import OrderResult
from src.execution.mt5_client import SymbolSpec
from src.orchestrator import apply_ai_veto, evaluate_pair, execute_decision
from src.strategies.base import BaseStrategy, StrategyMetadata, StrategyType

XAUUSD_SPEC = SymbolSpec(
    name="XAUUSD", point=0.01, digits=2, trade_tick_size=0.01, trade_tick_value=1.0,
    trade_contract_size=100.0, spread=25, volume_min=0.01, volume_max=100.0, volume_step=0.01,
)


class ScriptedStrategy(BaseStrategy):
    """يُعيد نفس الإشارة/ATR على كل شمعة — للتحكّم الكامل في سلوك آخر شمعة."""

    def __init__(self, last_signal: int, last_atr: float = 1.0, override_to: int | None = None,
                 params: dict[str, Any] | None = None):
        super().__init__(params)
        self._last_signal = last_signal
        self._last_atr = last_atr
        self._override_to = override_to  # إن مُحدَّدة: signal_override يُعيدها دوماً

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        out["signal"] = [0] * (len(df) - 1) + [self._last_signal]
        out["atr"] = [1.0] * (len(df) - 1) + [self._last_atr]
        return out

    def signal_override(self, bar_index: int, raw_signal: int) -> int:
        if self._override_to is not None:
            return self._override_to
        return raw_signal

    def metadata(self) -> StrategyMetadata:
        return StrategyMetadata(name="Scripted", version="t", strategy_type=StrategyType.TREND_FOLLOWING, description="")

    def default_params(self) -> dict[str, Any]:
        return {"risk_mode": "atr", "sl_coef": 1.0, "rr_ratio": 2.0, "sl_floor": 0.0}


def _df(n: int = 5) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {"open": [100.0] * n, "high": [101.0] * n, "low": [99.0] * n, "close": [100.0] * n, "volume": [10.0] * n},
        index=idx,
    )


def _fresh_kill_switch() -> KillSwitch:
    return KillSwitch(KillSwitchConfig(max_open_positions=1), initial_equity=10_000)


def test_no_signal_means_no_open():
    strat = ScriptedStrategy(last_signal=0)
    decision = evaluate_pair(_df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), 0)
    assert decision.would_open is False
    assert decision.raw_signal == 0


def test_valid_long_signal_computes_size_and_sl_tp():
    strat = ScriptedStrategy(last_signal=1, last_atr=1.0)
    decision = evaluate_pair(_df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), 0)
    assert decision.would_open is True
    assert decision.direction == 1
    # sl_distance = 1.0×ATR(1.0)=1.0 (بلا floor) → dollar_risk_per_lot=1×100=100
    # مخاطرة=10000×0.02=200 → lots=200/100=2.0
    assert decision.lots == pytest.approx(2.0)
    assert decision.sl_price == pytest.approx(99.0)   # entry_estimate(100) - 1.0
    assert decision.tp_price == pytest.approx(102.0)  # entry_estimate(100) + 1.0×2.0


def test_max_lots_caps_computed_size():
    strat = ScriptedStrategy(last_signal=1, last_atr=1.0)
    decision = evaluate_pair(
        _df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), 0,
        max_lots=0.01,
    )
    assert decision.would_open is True
    assert decision.lots == pytest.approx(0.01)  # كان سيكون 2.0 بلا سقف (راجع الاختبار أعلاه)


def test_kill_switch_triggered_blocks_entry():
    ks = _fresh_kill_switch()
    ks.on_equity_update(1_000)  # هبوط حاد يُطلق kill switch
    strat = ScriptedStrategy(last_signal=1)
    decision = evaluate_pair(_df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, ks, 0)
    assert decision.would_open is False
    assert "kill switch" in decision.reason


def test_max_open_positions_blocks_entry():
    strat = ScriptedStrategy(last_signal=1)
    decision = evaluate_pair(_df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), current_open_count=1)
    assert decision.would_open is False
    assert "الحد الأقصى" in decision.reason


def test_signal_override_cancellation_blocks_entry():
    strat = ScriptedStrategy(last_signal=1, override_to=0)  # مثال: SRB pause
    decision = evaluate_pair(_df(), strat, "SRB_v3", "EURGBP", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), 0)
    assert decision.would_open is False
    assert "signal_override" in decision.reason


def test_nan_atr_blocks_entry():
    strat = ScriptedStrategy(last_signal=1, last_atr=float("nan"))
    decision = evaluate_pair(_df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), 0)
    assert decision.would_open is False
    assert "إحماء" in decision.reason


def test_execute_decision_dry_run_does_not_call_broker():
    strat = ScriptedStrategy(last_signal=1)
    decision = evaluate_pair(_df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), 0)

    class ExplodingBroker:
        def market_order(self, *a, **kw):
            raise AssertionError("لا يجب استدعاء broker في dry_run")

    result = execute_decision(decision, ExplodingBroker(), dry_run=True)
    assert result.order_result is None
    assert "DRY-RUN" in result.reason


def test_execute_decision_live_calls_broker_with_correct_args():
    strat = ScriptedStrategy(last_signal=1)
    decision = evaluate_pair(_df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), 0)

    calls = {}

    class FakeBroker:
        def market_order(self, symbol, direction, volume, sl_price, tp_price, magic, comment):
            calls.update(symbol=symbol, direction=direction, volume=volume, sl_price=sl_price,
                         tp_price=tp_price, magic=magic, comment=comment)
            return OrderResult(success=True, ticket=42, fill_price=100.1, volume=volume, retcode=10009, comment="ok")

    result = execute_decision(decision, FakeBroker(), dry_run=False)
    assert calls["symbol"] == "XAUUSD"
    assert calls["direction"] == 1
    assert calls["volume"] == pytest.approx(2.0)
    assert calls["magic"] == 100_001  # MAGIC_NUMBERS["MFS"]
    assert result.order_result.success is True
    assert result.order_result.ticket == 42


def test_execute_decision_live_failure_appends_reason():
    strat = ScriptedStrategy(last_signal=1)
    decision = evaluate_pair(_df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), 0)

    class FailingBroker:
        def market_order(self, **kw):
            return OrderResult(success=False, ticket=None, fill_price=None, volume=0, retcode=10017, comment="Trade disabled")

    result = execute_decision(decision, FailingBroker(), dry_run=False)
    assert result.order_result.success is False
    assert "فشل order_send" in result.reason


def test_execute_decision_noop_when_would_not_open():
    strat = ScriptedStrategy(last_signal=0)
    decision = evaluate_pair(_df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), 0)

    class ExplodingBroker:
        def market_order(self, *a, **kw):
            raise AssertionError("لا يجب استدعاء broker إن would_open=False")

    result = execute_decision(decision, ExplodingBroker(), dry_run=False)
    assert result.order_result is None


# ─────────────────────────────────────────────────────────────────────────
# apply_ai_veto — فيتو فقط، لا يفتح صفقة أبداً، قابل للفصل تماماً
# ─────────────────────────────────────────────────────────────────────────
def _context(**overrides) -> MarketContext:
    from datetime import datetime, timezone
    defaults = dict(
        symbol="XAUUSD.sd", generated_at=datetime(2026, 7, 8, tzinfo=timezone.utc),
        trend_regime="neutral", volatility_regime="normal", directional_bias="neutral",
        event_risk_high=False, event_reason="", reasoning="",
    )
    defaults.update(overrides)
    return MarketContext(**defaults)


def test_ai_veto_none_context_passes_through_unchanged():
    strat = ScriptedStrategy(last_signal=1)
    decision = evaluate_pair(_df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), 0)
    original_reason = decision.reason
    result = apply_ai_veto(decision, None)
    assert result.would_open is True
    assert result.reason == original_reason


def test_ai_veto_neutral_context_does_not_block():
    strat = ScriptedStrategy(last_signal=1)
    decision = evaluate_pair(_df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), 0)
    result = apply_ai_veto(decision, _context())
    assert result.would_open is True


def test_ai_veto_event_risk_blocks_regardless_of_direction():
    strat = ScriptedStrategy(last_signal=1)
    decision = evaluate_pair(_df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), 0)
    result = apply_ai_veto(decision, _context(event_risk_high=True, event_reason="FOMC"))
    assert result.would_open is False
    assert "حدث اقتصادي" in result.reason


def test_ai_veto_blocks_short_against_bullish_bias():
    strat = ScriptedStrategy(last_signal=-1)
    decision = evaluate_pair(_df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), 0)
    result = apply_ai_veto(decision, _context(directional_bias="bullish"))
    assert result.would_open is False
    assert "انحياز صعودي" in result.reason


def test_ai_veto_allows_long_with_bullish_bias():
    strat = ScriptedStrategy(last_signal=1)
    decision = evaluate_pair(_df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), 0)
    result = apply_ai_veto(decision, _context(directional_bias="bullish"))
    assert result.would_open is True  # الفيتو يمنع المعاكس فقط، لا يمنع الموافق للانحياز


def test_ai_veto_blocks_long_against_bearish_bias():
    strat = ScriptedStrategy(last_signal=1)
    decision = evaluate_pair(_df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), 0)
    result = apply_ai_veto(decision, _context(directional_bias="bearish"))
    assert result.would_open is False
    assert "انحياز هبوطي" in result.reason


def test_ai_veto_never_opens_a_position_that_was_not_already_would_open():
    """الفيتو لا يمكنه فتح صفقة — لو would_open=False أصلاً يبقى كذلك."""
    strat = ScriptedStrategy(last_signal=0)
    decision = evaluate_pair(_df(), strat, "MFS", "XAUUSD", XAUUSD_SPEC, 10_000, 0.02, _fresh_kill_switch(), 0)
    result = apply_ai_veto(decision, _context(directional_bias="bullish"))
    assert result.would_open is False
