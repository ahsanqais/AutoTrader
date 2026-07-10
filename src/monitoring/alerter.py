"""alerter — تنبيهات Telegram فورية (بُني لأداة القنص شبه الآلية؛ عام لأي مستخدم لاحق).

⚠ عقد صلب: **لا يرفع استثناءً أبداً** — فشل تنبيه (شبكة/توكن خاطئ) يجب ألا يُسقط
   حلقة خدمة تعمل بلا مراقبة. الفشل يُطبع ويُعاد False فقط.
⚠ المفاتيح من settings (telegram_bot_token/telegram_chat_id في .env) — غيابها
   يجعل الدالة لا-عملية بتحذير واحد، لا خطأ.
"""

from __future__ import annotations

import requests

from src.config import settings

_TIMEOUT_S = 10


def send_telegram(text: str) -> bool:
    """يرسل رسالة نصية (HTML) — يعيد True عند تأكيد Telegram فقط."""
    token = settings.telegram_bot_token
    chat_id = settings.telegram_chat_id
    if not token or not chat_id:
        missing = " و ".join(
            name for name, val in (("TELEGRAM_BOT_TOKEN", token), ("TELEGRAM_CHAT_ID", chat_id)) if not val
        )
        print(f"[alerter] {missing} غير مضبوط في .env — تنبيه غير مُرسَل (لا-عملية). "
              "شغّل scripts/telegram_setup.py لاستخراج chat_id تلقائياً.")
        return False
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
            timeout=_TIMEOUT_S,
        )
        ok = resp.ok and bool(resp.json().get("ok", False))
        if not ok:
            print(f"[alerter] رفض Telegram: {resp.status_code} {resp.text[:200]}")
        return ok
    except Exception as exc:  # noqa: BLE001 — عقد الملف: لا استثناء يتسرب أبداً
        print(f"[alerter] فشل إرسال التنبيه (يُتجاهَل): {exc}")
        return False


def format_open_alert(
    symbol: str, direction: int, lots: float, entry: float,
    sl: float, tp: float, reason: str, dry_run: bool, sentiment_note: str = "",
) -> str:
    side = "شراء 🟢" if direction == 1 else "بيع 🔴"
    tag = "⚠ [DRY-RUN — لم يُفتح فعلياً]\n" if dry_run else ""
    note = f"\n🧠 {sentiment_note}" if sentiment_note else ""
    return (
        f"{tag}🎯 <b>قنّاص: {side} {symbol}</b>\n"
        f"اللوت: {lots}\n"
        f"الدخول≈ {entry:.5g} | SL: {sl:.5g} | TP: {tp:.5g}\n"
        f"السبب: {reason}{note}\n"
        f"— الملاحقة آلية، والإغلاق قرارك."
    )


def format_close_alert(ticket: int, symbol: str, pnl: float | None, exit_reason: str) -> str:
    pnl_txt = f"{pnl:+.2f}$" if pnl is not None else "غير معروف"
    emoji = "✅" if (pnl or 0) >= 0 else "🔻"
    return (
        f"{emoji} <b>قنّاص: أُغلق مركز {symbol}</b> (تذكرة {ticket})\n"
        f"النتيجة: {pnl_txt} | آلية الإغلاق: {exit_reason}"
    )
