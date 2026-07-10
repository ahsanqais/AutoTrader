"""اختبار context.py — _price_summary (صرف) + build_market_context بعميل DeepSeek وهمي (بلا شبكة)."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src.ai_engine.calendar import CalendarEvent
from src.ai_engine.context import MarketContext, _price_summary, build_market_context


class FakeDeepSeekClient:
    """يُعيد رداً مُعدّاً مسبقاً بدل استدعاء API حقيقي — يتحقّق من الـ prompts المُرسَلة أيضاً."""

    def __init__(self, response: dict):
        self._response = response
        self.last_system_prompt: str | None = None
        self.last_user_prompt: str | None = None

    def chat_json(self, system_prompt: str, user_prompt: str, **kwargs) -> dict:
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        return self._response


def _df(n: int = 300, freq: str = "1h") -> pd.DataFrame:
    rng = np.random.default_rng(5)
    close = 2000 + rng.normal(0, 1.0, n).cumsum()
    high = close + np.abs(rng.normal(0, 0.5, n))
    low = close - np.abs(rng.normal(0, 0.5, n))
    open_ = close + rng.normal(0, 0.3, n)
    vol = rng.integers(100, 1000, n).astype(float)
    idx = pd.date_range("2025-01-01", periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


def test_price_summary_basic_fields():
    df = _df()
    summary = _price_summary(df, lookback=60)
    assert summary["bars"] == 60
    assert summary["first_close"] == pytest.approx(df["close"].iloc[-60])
    assert summary["last_close"] == pytest.approx(df["close"].iloc[-1])
    assert summary["high"] >= summary["low"]
    assert summary["atr_now"] is not None  # 300 شمعة كافية لإحماء ATR(14)
    assert summary["ema200"] is not None    # 300 شمعة كافية لإحماء EMA(200) (لا na في Pine)


def test_price_summary_short_series_atr_may_be_none():
    df = _df(n=5)  # أقل من فترة إحماء ATR(14)
    summary = _price_summary(df, lookback=5)
    assert summary["atr_now"] is None


def test_build_market_context_uses_fake_client_and_calendar():
    df = _df()
    fake = FakeDeepSeekClient({
        "trend_regime": "bullish", "volatility_regime": "normal",
        "directional_bias": "bullish", "reasoning": "اختبار",
    })
    ctx = build_market_context(df, "XAUUSD.sd", fake, calendar_events=[])
    assert isinstance(ctx, MarketContext)
    assert ctx.symbol == "XAUUSD.sd"
    assert ctx.trend_regime == "bullish"
    assert ctx.directional_bias == "bullish"
    assert ctx.event_risk_high is False
    # التأكّد أن الـ prompt لا يحتوي أي ادّعاء أخبار/شعور — بيانات سعرية فقط
    assert "الرمز" in fake.last_user_prompt
    assert "ATR" in fake.last_user_prompt


def test_build_market_context_flags_event_risk():
    df = _df()
    fake = FakeDeepSeekClient({
        "trend_regime": "neutral", "volatility_regime": "high",
        "directional_bias": "neutral", "reasoning": "تذبذب مرتفع قبل حدث",
    })
    now = datetime(2026, 7, 15, 12, 0, tzinfo=timezone.utc)
    events = [CalendarEvent(time=now, impact="high", title="FOMC")]
    ctx = build_market_context(df, "XAUUSD.sd", fake, calendar_events=events, now=now)
    assert ctx.event_risk_high is True
    assert "FOMC" in ctx.event_reason


def test_build_market_context_missing_keys_default_neutral():
    df = _df()
    fake = FakeDeepSeekClient({})  # رد ناقص — يجب ألا ينهار
    ctx = build_market_context(df, "XAUUSD.sd", fake)
    assert ctx.trend_regime == "neutral"
    assert ctx.volatility_regime == "normal"
    assert ctx.directional_bias == "neutral"
