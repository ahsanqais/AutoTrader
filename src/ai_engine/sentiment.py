"""sentiment — طبقة تحليل المشاعر/الأخبار الهجومية (نموذج أولي مختبري — المرحلة 3 الموسّعة).

الدور المصمَّم (خطة توسيع الفريمات 2026-07-08، جزء 2-ب): حين تُصدر استراتيجية "عواصف"
ميكانيكية إشارة أثناء حدث انفجار، تُستدعى هذه الطبقة **لحظتها فقط** (أحداث نادرة —
الكلفة والكمون مقبولان) لتأكيد الاتجاه أو حجب الإشارة الوهمية. **AI لا يفتح صفقة
وحده أبداً** — تأكيد/حجب فقط فوق إشارة ميكانيكية سابقة الوجود (دستور المرحلة 3).

⚠ حالة هذا الملف: **نموذج أولي مختبري غير مربوط بأي مسار حي.** لا يستورده
   orchestrator.py ولا run_live.py — الربط يحدث فقط بعد أن تتخرّج استراتيجية
   عواصف من بوابات المختبر (لم يحدث بعد: فحص NES المُسبَق 2026-07-08 أوقفها).

⚠ مصادر المعلومات — بأمانة context.py نفسها:
   - TradingAgentsAdapter: المصدر الوحيد المتاح **بوصول أخبار حقيقي** (نسخة مستقلة
     من مستودع TradingAgents — موقعها عبر متغير البيئة TRADINGAGENTS_REPO — موصولة
     بموصّلات أخبار yfinance/reddit وبمفتاح DeepSeek). تعمل عبر subprocess
     في بيئتها الافتراضية هي (.venv) — أفقها الأصلي يومي، تُستدعى بتاريخ اليوم فقط.
   - classify_move_price_only: تراجع احتياطي عبر DeepSeek مباشرة بإحصائيات سعرية
     صرفة — **لا يرى أخباراً** ويُقال له ذلك صراحة في الـ prompt (لا تظاهر).
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import os

import pandas as pd

from src.ai_engine.deepseek_client import DeepSeekClient
from src.strategies.indicators import core

Direction = Literal["bullish", "bearish", "unclear"]

# مسار نسخة TradingAgents المحلية — اضبطه عبر متغير البيئة TRADINGAGENTS_REPO
TA_REPO = Path(os.environ.get("TRADINGAGENTS_REPO", str(Path.home() / "TradingAgents")))
TA_PYTHON = TA_REPO / ".venv" / "Scripts" / "python.exe"
_RUNNER = Path(__file__).resolve().parent.parent.parent / "scripts" / "ta_sentiment_runner.py"
_JSON_SENTINEL = "===TA_SENTIMENT_JSON==="

# رموز MT5 لدينا ⟵ تيكرات yfinance التي تفهمها TradingAgents (لا تعرف رموز الوسيط .sd)
MT5_TO_TA_TICKER = {
    "XAUUSD.sd": "GC=F",
    "XAGUSD.sd": "SI=F",
    "EURUSD.sd": "EURUSD=X",
    "USDCAD.sd": "USDCAD=X",
    "NZDUSD.sd": "NZDUSD=X",
}


@dataclass(frozen=True)
class NewsSentimentSignal:
    """ناتج طبقة المشاعر — تأكيد/حجب فقط، ليس إشارة دخول."""

    symbol: str
    generated_at: datetime
    direction: Direction
    conviction: float              # 0..1 — ثقة المصدر بقراءته (وصفية، لا احتمال معايَر)
    rationale: str                 # تفسير قابل للتدقيق (عربي/إنجليزي حسب المصدر)
    source: Literal["tradingagents", "deepseek_price_only"]


def apply_sentiment_confirmation(
    mechanical_direction: int,
    sentiment: Optional[NewsSentimentSignal],
    block_on_unclear: bool = True,
) -> tuple[bool, str]:
    """قرار التأكيد — دالة صرفة (بلا شبكة/حالة) قابلة للاختبار الكامل.

    Args:
        mechanical_direction: اتجاه الإشارة الميكانيكية (1 شراء / -1 بيع) — موجودة مسبقاً.
        sentiment: قراءة المشاعر، أو None (طبقة معطّلة/فشل مصدر) ⟵ تمرير بلا تغيير
            (قابلية فصل تامة، نفس عقد apply_ai_veto).
        block_on_unclear: افتراضياً يحجب عند الغموض — صفقات العواصف تحتاج تأكيداً
            إيجابياً لا مجرد غياب اعتراض (عكس دلالات الفيتو العادية عمداً).

    Returns:
        (allowed, reason)
    """
    if sentiment is None:
        return True, "طبقة المشاعر غير متاحة — تمرير ميكانيكي صرف (قابلية فصل)"

    wanted: Direction = "bullish" if mechanical_direction == 1 else "bearish"
    opposite: Direction = "bearish" if mechanical_direction == 1 else "bullish"

    if sentiment.direction == wanted:
        return True, f"مشاعر {sentiment.source} تؤكد الاتجاه ({sentiment.rationale[:120]})"
    if sentiment.direction == opposite:
        return False, f"مشاعر {sentiment.source} تعارض الاتجاه ({sentiment.rationale[:120]})"
    if block_on_unclear:
        return False, f"مشاعر غامضة وصفقة عاصفة تحتاج تأكيداً إيجابياً ({sentiment.source})"
    return True, f"مشاعر غامضة — مسموح (block_on_unclear=False)"


# ─────────────────────────────────────────────────────────────────────────
# المصدر الأساسي: TradingAgents (أخبار حقيقية) عبر subprocess في بيئتها هي
# ─────────────────────────────────────────────────────────────────────────
def _map_ta_decision_to_direction(processed_signal: str) -> Direction:
    s = (processed_signal or "").strip().upper()
    if "BUY" in s:
        return "bullish"
    if "SELL" in s:
        return "bearish"
    return "unclear"  # HOLD أو أي شيء آخر


def parse_runner_output(stdout: str) -> dict:
    """يلتقط سطر JSON بعد السطر الحارس — مخرجات TradingAgents التشخيصية تسبقه بكثافة."""
    lines = stdout.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == _JSON_SENTINEL and i + 1 < len(lines):
            return json.loads(lines[i + 1])
    raise ValueError("لم يُعثر على سطر JSON الحارس في مخرجات TradingAgents runner")


def fetch_tradingagents_sentiment(
    mt5_symbol: str,
    trade_date: Optional[str] = None,
    timeout_seconds: int = 900,
    quick_model: str = "deepseek-v4-flash",
) -> NewsSentimentSignal:
    """يشغّل TradingAgents كاملة (subprocess في بيئتها) ويحوّل قرارها لقراءة مشاعر.

    ⚠ الكمون: دقائق (تعدد وكلاء + استرجاع أخبار) — يناسب H1/H4، ضيّق على M15.
    ⚠ الأفق: TradingAgents يومية بطبيعتها — القراءة "انحياز اليوم" لا "انحياز الشمعة".
    """
    ticker = MT5_TO_TA_TICKER.get(mt5_symbol)
    if ticker is None:
        raise ValueError(f"لا يوجد تيكر TradingAgents معروف للرمز {mt5_symbol}")
    if not TA_PYTHON.exists():
        raise FileNotFoundError(f"بيئة TradingAgents غير موجودة: {TA_PYTHON}")

    trade_date = trade_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    result = subprocess.run(
        [str(TA_PYTHON), str(_RUNNER), ticker, trade_date, quick_model],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=str(TA_REPO), timeout=timeout_seconds,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"TradingAgents runner فشل (رمز {result.returncode}): {result.stderr[-500:]}"
        )
    payload = parse_runner_output(result.stdout)
    return NewsSentimentSignal(
        symbol=mt5_symbol,
        generated_at=datetime.now(timezone.utc),
        direction=_map_ta_decision_to_direction(payload.get("processed_signal", "")),
        conviction=0.5,  # TradingAgents لا يعطي احتمالاً معايَراً — قيمة وصفية ثابتة
        rationale=(payload.get("final_trade_decision", "") or "")[:500],
        source="tradingagents",
    )


# ─────────────────────────────────────────────────────────────────────────
# التراجع الاحتياطي: DeepSeek مباشر — إحصائيات سعرية صرفة، بلا أخبار (ويُقال له ذلك)
# ─────────────────────────────────────────────────────────────────────────
_PRICE_ONLY_SYSTEM_PROMPT = """أنت مصنّف طبيعة حركة سعرية، لا محلّل أخبار ولا مولّد إشارات.
بياناتك محدودة بإحصائيات سعرية موضوعية تُعطى لك — **لا ترى أي أخبار أو أحداث اقتصادية،
فلا تدّعِ معرفتها أبداً**. مهمتك: هل شكل الحركة الحالية (انفجار مدى/حجم) يتسق مع
استمرار اتجاهي واضح، أم غامض؟ كن متحفّظاً: bullish/bearish فقط عند وضوح صارخ.
أعد JSON فقط: {"direction": "bullish"|"bearish"|"unclear",
"conviction": 0.0-1.0, "rationale": "جملة بالعربية"}"""


def classify_move_price_only(
    df: pd.DataFrame, mt5_symbol: str, ai_client: DeepSeekClient
) -> NewsSentimentSignal:
    """تصنيف شكل الحركة من السعر وحده — بديل صادق حين TradingAgents غير متاحة."""
    last = df.iloc[-1]
    atr_series = core.atr(df["high"], df["low"], df["close"], 14)
    atr_base = atr_series.iloc[-100:].mean()
    tr_last = core.true_range(df["high"], df["low"], df["close"]).iloc[-1]
    vol_base = df["volume"].iloc[-100:].mean()

    user_prompt = (
        f"الرمز: {mt5_symbol}\n"
        f"الشمعة الأخيرة: open={last['open']:.5f} close={last['close']:.5f} "
        f"high={last['high']:.5f} low={last['low']:.5f}\n"
        f"مداها الحقيقي = {tr_last:.5f} (× {tr_last / atr_base:.1f} من متوسط ATR)\n"
        f"حجم التيك = {last['volume']:.0f} (× {last['volume'] / vol_base:.1f} من متوسطه)\n"
        f"إغلاقها {'فوق' if last['close'] > last['open'] else 'تحت'} افتتاحها، "
        f"وموضع الإغلاق داخل المدى: {(last['close'] - last['low']) / max(last['high'] - last['low'], 1e-12):.0%}\n"
    )
    raw = ai_client.chat_json(_PRICE_ONLY_SYSTEM_PROMPT, user_prompt)
    direction = raw.get("direction", "unclear")
    if direction not in ("bullish", "bearish", "unclear"):
        direction = "unclear"
    try:
        conviction = min(1.0, max(0.0, float(raw.get("conviction", 0.0))))
    except (TypeError, ValueError):
        conviction = 0.0
    return NewsSentimentSignal(
        symbol=mt5_symbol,
        generated_at=datetime.now(timezone.utc),
        direction=direction,
        conviction=conviction,
        rationale=str(raw.get("rationale", ""))[:500],
        source="deepseek_price_only",
    )
