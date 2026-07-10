# AutoTrader — XAUUSD Algorithmic Trading System (MT5)

A complete, research-driven algorithmic trading system for MetaTrader 5: a custom event-driven backtest engine with Pine-Script-parity indicators, a **pre-registered edge-precheck methodology** (the project's most valuable idea), an AI veto layer (DeepSeek), restart-safe live execution, and full Telegram + Streamlit monitoring.

**Honest headline result:** out of ~90 pre-registered statistical gates across 8 strategy families, exactly **one** strategy (MFS, trend-following on gold H1) survived with a profit factor near 1.9. Everything else is archived *with the evidence included* — the research reports in this repository document every failure honestly. If you are here to learn how to kill bad strategy ideas cheaply before building them, start with `scripts/edge_precheck*.py` and the `*_report.md` files.

📖 **Full guide: [tutorial.md](tutorial.md)** (English + العربية)

## Quick start

```bash
python -m venv venv
venv\Scripts\pip install -r requirements.txt
copy .env.example .env   # then fill in your own keys
venv\Scripts\python scripts\gate_zero.py --months 12   # run the backtest gate
```

Requires Python 3.12 and a MetaTrader 5 terminal on Windows.

## ⚠ Disclaimer

This software is provided for research and education. It is **not investment advice**. Trading leveraged instruments (CFDs, forex, metals) carries a substantial risk of losing your entire capital. Always start on a **demo account**; the live runner defaults to dry-run mode by design. The authors accept no liability for any financial losses. See [LICENSE](LICENSE).

---

## بالعربية

نظام تداول خوارزمي متكامل للذهب (XAUUSD) على MetaTrader 5: محرك باكتست مخصص بمطابقة مؤشرات TradingView، منهجية «فحص الحافة المسبق» المُسجَّل قبل رؤية النتائج، طبقة فيتو ذكاء اصطناعي، تنفيذ حي آمن لإعادة التشغيل، ومراقبة كاملة عبر Telegram. النتيجة البحثية بصدق: استراتيجية واحدة فقط نجت من ~90 بوابة إحصائية — وكل تقارير الفشل مضمَّنة عمداً لأن قيمة المشروع الحقيقية في منهجيته. الدليل الكامل في [tutorial.md](tutorial.md). **تنويه: ليس نصيحة استثمارية — التداول بالرافعة قد يُفقدك كامل رأس مالك؛ ابدأ دائماً بحساب تجريبي.**
