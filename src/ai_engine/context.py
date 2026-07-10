"""context — طبقة السياق/الفيتو البطيئة (مرة كل جلسة/يوم، لا كل شمعة).

تُنتج MarketContext فقط — لا صفقات، لا إشارات دخول. الاستراتيجيات الميكانيكية
تولّد الإشارة؛ هذا السياق فيتو محتمل فقط لاحقاً في orchestrator.apply_ai_veto
(دستور: أي منطق "استخدم الأداة X وقت Y" = hindsight bias — الذكاء الاصطناعي
هنا طبقة أمان تمنع، لا عرّاف يقرّر).

⚠ أمانة عن حدود المدخل: البيانات المُعطاة لـ DeepSeek هنا **إحصائيات سعرية
موضوعية فقط** — لا أخبار، لا تقويم اقتصادي داخل الاستدعاء نفسه (event_risk_high
يُحسب منفصلاً من calendar.py)، لا شعور سوق. لا اشتراك بيانات أخبار في هذا
المشروع بعد؛ لا نتظاهر بغير ذلك في الـ prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal, Optional

import pandas as pd

from src.ai_engine.calendar import CalendarEvent, is_event_risk_high
from src.ai_engine.deepseek_client import DeepSeekClient
from src.strategies.indicators import core

Regime = Literal["bullish", "bearish", "neutral"]
Volatility = Literal["low", "normal", "high"]


@dataclass(frozen=True)
class MarketContext:
    symbol: str
    generated_at: datetime
    trend_regime: Regime
    volatility_regime: Volatility
    directional_bias: Regime      # فيتو فقط: orchestrator.apply_ai_veto يمنع الاتجاه المعاكس، لا يفرض دخولاً
    event_risk_high: bool
    event_reason: str
    reasoning: str                 # تفسير DeepSeek بالعربية — شفافية القرار، ليس أمراً


_SYSTEM_PROMPT = """أنت محلّل سياق سوق، لا مولّد إشارات تداول. مهمتك الوحيدة:
تلخيص حالة السوق العامة (اتجاه، تذبذب) من إحصائيات سعرية موضوعية تُعطى لك،
لتُستخدم كـ **فيتو اختياري** فوق إشارات استراتيجية ميكانيكية منفصلة تماماً —
لا كأمر شراء/بيع مباشر أبداً، ولا كتوصية دخول.

قواعد صارمة:
- بياناتك محدودة لإحصائيات سعرية فقط (لا أخبار، لا تقويم اقتصادي، لا شعور سوق).
  لا تدّعِ معرفة أحداث إخبارية أو بيانات اقتصادية لم تُعطَ لك صراحة في الرسالة.
- كن متحفّظاً: bullish/bearish فقط عند دليل سعري واضح ومباشر، وإلا neutral.
- أعد JSON فقط، بالمخطّط بالضبط، بلا أي نص خارجه:
  {"trend_regime": "bullish"|"bearish"|"neutral",
   "volatility_regime": "low"|"normal"|"high",
   "directional_bias": "bullish"|"bearish"|"neutral",
   "reasoning": "جملتان بالعربية توضّحان السبب"}
"""


def _price_summary(df: pd.DataFrame, lookback: int = 60) -> dict:
    """يلخّص آخر lookback شمعة إلى إحصائيات موضوعية صرفة — بلا تفسير.

    هذا بالضبط كل ما "يرى" DeepSeek من السوق في هذا الاستدعاء.
    """
    window = df.tail(lookback)
    close = window["close"]
    atr_series = core.atr(window["high"], window["low"], window["close"], 14)
    ema_fast = core.ema(df["close"], 50).iloc[-1]
    ema_slow = core.ema(df["close"], 200).iloc[-1]

    atr_now = atr_series.iloc[-1]
    atr_avg = atr_series.mean()

    return {
        "bars": len(window),
        "first_close": float(close.iloc[0]),
        "last_close": float(close.iloc[-1]),
        "pct_change": float((close.iloc[-1] / close.iloc[0] - 1) * 100),
        "high": float(window["high"].max()),
        "low": float(window["low"].min()),
        "atr_now": None if pd.isna(atr_now) else float(atr_now),
        "atr_avg": None if pd.isna(atr_avg) else float(atr_avg),
        "ema50": None if pd.isna(ema_fast) else float(ema_fast),
        "ema200": None if pd.isna(ema_slow) else float(ema_slow),
        "ema50_above_ema200": (
            None if (pd.isna(ema_fast) or pd.isna(ema_slow)) else bool(ema_fast > ema_slow)
        ),
    }


def _build_user_prompt(symbol: str, summary: dict) -> str:
    return (
        f"الرمز: {symbol}\n"
        f"إحصائيات آخر {summary['bars']} شمعة:\n"
        f"- الإغلاق: من {summary['first_close']:.2f} إلى {summary['last_close']:.2f} "
        f"({summary['pct_change']:+.2f}%)\n"
        f"- المدى: {summary['low']:.2f} .. {summary['high']:.2f}\n"
        f"- ATR الحالي: {summary['atr_now']}  متوسط ATR الفترة: {summary['atr_avg']}\n"
        f"- EMA50: {summary['ema50']}  EMA200: {summary['ema200']}  "
        f"EMA50>EMA200: {summary['ema50_above_ema200']}\n"
    )


def build_market_context(
    df: pd.DataFrame,
    symbol: str,
    ai_client: DeepSeekClient,
    calendar_events: Optional[list[CalendarEvent]] = None,
    lookback: int = 60,
    now: Optional[datetime] = None,
) -> MarketContext:
    """يبني سياق السوق — استدعاء بطيء (يُستحسَن مرة كل جلسة/يوم، لا كل شمعة).

    Args:
        df: شموع حديثة (يُفضَّل H4/D1 — أفق أبطأ من إشارة الاستراتيجية الميكانيكية
            نفسها، تفادياً لعدم تطابق الأفق — دستور المرحلة 3).
        ai_client: عميل DeepSeek (يُحقَن — يسمح باختبار بعميل وهمي بلا API حقيقي).
        calendar_events: أحداث اقتصادية معروفة مسبقاً (راجع calendar.py)؛ [] افتراضياً.
    """
    now = now or datetime.now(timezone.utc)
    summary = _price_summary(df, lookback)
    raw = ai_client.chat_json(_SYSTEM_PROMPT, _build_user_prompt(symbol, summary))
    event_flag, event_reason = is_event_risk_high(calendar_events or [], now)

    return MarketContext(
        symbol=symbol,
        generated_at=now,
        trend_regime=raw.get("trend_regime", "neutral"),
        volatility_regime=raw.get("volatility_regime", "normal"),
        directional_bias=raw.get("directional_bias", "neutral"),
        event_risk_high=event_flag,
        event_reason=event_reason,
        reasoning=raw.get("reasoning", ""),
    )
