"""ta_sentiment_runner — يُنفَّذ داخل بيئة TradingAgents الافتراضية (.venv خاصتها)، لا بيئتنا.

يُستدعى من src/ai_engine/sentiment.py عبر subprocess:
    <path-to-TradingAgents>/.venv/Scripts/python.exe ta_sentiment_runner.py TICKER DATE [MODEL]

يطبع سطراً حارساً ثم JSON واحداً — كل ما قبل الحارس مخرجات TradingAgents التشخيصية وتُتجاهَل.
مزوَّد LLM يُثبَّت على deepseek عبر متغيرات البيئة (المفتاح في .env خاصتهم، يُحمَّل تلقائياً
عند استيراد الحزمة — tradingagents/__init__.py يستدعي load_dotenv).
"""

from __future__ import annotations

import json
import os
import sys

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

_JSON_SENTINEL = "===TA_SENTIMENT_JSON==="


def main() -> None:
    if len(sys.argv) < 3:
        print("usage: ta_sentiment_runner.py TICKER YYYY-MM-DD [MODEL]", file=sys.stderr)
        raise SystemExit(2)
    ticker, trade_date = sys.argv[1], sys.argv[2]
    model = sys.argv[3] if len(sys.argv) > 3 else "deepseek-v4-flash"

    # تثبيت المزوّد قبل استيراد الحزمة (DEFAULT_CONFIG يقرأ البيئة عند الاستيراد)
    os.environ.setdefault("TRADINGAGENTS_LLM_PROVIDER", "deepseek")
    os.environ.setdefault("TRADINGAGENTS_DEEP_THINK_LLM", model)
    os.environ.setdefault("TRADINGAGENTS_QUICK_THINK_LLM", model)
    os.environ.setdefault("TRADINGAGENTS_MAX_DEBATE_ROUNDS", "1")   # أقصر نقاش — قراءة مشاعر لا قرار محفظة
    os.environ.setdefault("TRADINGAGENTS_MAX_RISK_ROUNDS", "1")

    from tradingagents.default_config import DEFAULT_CONFIG  # noqa: E402 — بعد ضبط البيئة عمداً
    from tradingagents.graph.trading_graph import TradingAgentsGraph  # noqa: E402

    graph = TradingAgentsGraph(debug=False, config=DEFAULT_CONFIG.copy())
    final_state, processed_signal = graph.propagate(ticker, trade_date)

    payload = {
        "ticker": ticker,
        "trade_date": trade_date,
        "processed_signal": str(processed_signal),
        "final_trade_decision": str(final_state.get("final_trade_decision", ""))[:2000],
        "news_report": str(final_state.get("news_report", ""))[:2000],
        "sentiment_report": str(final_state.get("sentiment_report", ""))[:2000],
    }
    print(_JSON_SENTINEL)
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
