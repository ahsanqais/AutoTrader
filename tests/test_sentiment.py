"""اختبار sentiment.py — الدوال الصرفة فقط (بلا شبكة/subprocess): دلالات التأكيد،
تحويل قرار TradingAgents، التقاط JSON الحارس، والتصنيف السعري بعميل وهمي."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src.ai_engine.sentiment import (
    MT5_TO_TA_TICKER,
    NewsSentimentSignal,
    _map_ta_decision_to_direction,
    apply_sentiment_confirmation,
    classify_move_price_only,
    parse_runner_output,
)


def _signal(direction: str, source: str = "tradingagents") -> NewsSentimentSignal:
    return NewsSentimentSignal(
        symbol="XAUUSD.sd", generated_at=datetime.now(timezone.utc),
        direction=direction, conviction=0.5, rationale="تفسير اختباري", source=source,
    )


# ── دلالات التأكيد (الدالة الصرفة الأهم — ستحكم صفقات عواصف حقيقية يوماً ما) ──
def test_confirmation_agreeing_sentiment_allows():
    allowed, reason = apply_sentiment_confirmation(1, _signal("bullish"))
    assert allowed
    assert "تؤكد" in reason


def test_confirmation_opposing_sentiment_blocks():
    allowed, reason = apply_sentiment_confirmation(1, _signal("bearish"))
    assert not allowed
    assert "تعارض" in reason


def test_confirmation_short_direction_mirrors():
    assert apply_sentiment_confirmation(-1, _signal("bearish"))[0] is True
    assert apply_sentiment_confirmation(-1, _signal("bullish"))[0] is False


def test_confirmation_unclear_blocks_by_default_for_storm_trades():
    allowed, _ = apply_sentiment_confirmation(1, _signal("unclear"))
    assert not allowed  # صفقات العواصف تحتاج تأكيداً إيجابياً — عكس دلالات الفيتو العادية عمداً


def test_confirmation_unclear_allows_when_configured():
    allowed, _ = apply_sentiment_confirmation(1, _signal("unclear"), block_on_unclear=False)
    assert allowed


def test_confirmation_none_sentiment_passes_through_full_separability():
    allowed, reason = apply_sentiment_confirmation(1, None)
    assert allowed
    assert "قابلية فصل" in reason


# ── تحويل قرار TradingAgents ──
def test_map_ta_decision_variants():
    assert _map_ta_decision_to_direction("BUY") == "bullish"
    assert _map_ta_decision_to_direction("Strong Buy") == "bullish"
    assert _map_ta_decision_to_direction("SELL") == "bearish"
    assert _map_ta_decision_to_direction("HOLD") == "unclear"
    assert _map_ta_decision_to_direction("") == "unclear"
    assert _map_ta_decision_to_direction(None) == "unclear"


# ── التقاط JSON بعد السطر الحارس ──
def test_parse_runner_output_extracts_json_after_sentinel():
    stdout = (
        "ضجيج تشخيصي من TradingAgents\nمزيد من الضجيج\n"
        "===TA_SENTIMENT_JSON===\n"
        '{"processed_signal": "BUY", "final_trade_decision": "شراء لأسباب"}\n'
    )
    payload = parse_runner_output(stdout)
    assert payload["processed_signal"] == "BUY"


def test_parse_runner_output_missing_sentinel_raises():
    with pytest.raises(ValueError):
        parse_runner_output("مخرجات بلا سطر حارس إطلاقاً\n")


# ── التصنيف السعري بعميل وهمي (نمط test_context.py) ──
class FakeDeepSeekClient:
    def __init__(self, response: dict):
        self._response = response
        self.last_user_prompt: str | None = None
        self.last_system_prompt: str | None = None

    def chat_json(self, system_prompt: str, user_prompt: str, **kwargs) -> dict:
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        return self._response


def _expansion_df(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    close = 2000 + rng.normal(0, 1.0, n).cumsum()
    high = close + np.abs(rng.normal(0, 0.5, n))
    low = close - np.abs(rng.normal(0, 0.5, n))
    open_ = close + rng.normal(0, 0.3, n)
    vol = rng.integers(100, 300, n).astype(float)
    # الشمعة الأخيرة: انفجار مدى + حجم (بصمة الحدث التي ستُستدعى الطبقة عندها فعلياً)
    close[-1] = close[-2] + 15.0
    high[-1] = close[-1] + 2.0
    low[-1] = close[-2] - 1.0
    open_[-1] = close[-2]
    vol[-1] = 3000.0
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


def test_classify_move_price_only_maps_response_and_prompt_is_honest():
    df = _expansion_df()
    fake = FakeDeepSeekClient({"direction": "bullish", "conviction": 0.8, "rationale": "انفجار صاعد نظيف"})
    sig = classify_move_price_only(df, "XAUUSD.sd", fake)
    assert sig.direction == "bullish"
    assert sig.conviction == pytest.approx(0.8)
    assert sig.source == "deepseek_price_only"
    # أمانة الـ prompt: يقول للنموذج صراحة أنه لا يرى أخباراً
    assert "لا ترى أي أخبار" in fake.last_system_prompt
    # الـ prompt يتضمّن مضاعف الانفجار الفعلي (بصمة الحدث)
    assert "من متوسط ATR" in fake.last_user_prompt


def test_classify_move_price_only_sanitizes_bad_response():
    df = _expansion_df()
    fake = FakeDeepSeekClient({"direction": "TO_THE_MOON", "conviction": "خمسة", "rationale": ""})
    sig = classify_move_price_only(df, "XAUUSD.sd", fake)
    assert sig.direction == "unclear"
    assert sig.conviction == 0.0


def test_symbol_map_covers_all_lab_symbols():
    for sym in ("XAUUSD.sd", "XAGUSD.sd", "EURUSD.sd", "USDCAD.sd"):
        assert sym in MT5_TO_TA_TICKER
