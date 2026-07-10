"""telegram_setup — إكمال ضبط Telegram بخطوة واحدة (اكتشاف chat_id وكتابته في .env).

الاستخدام (بعد أن ترسل أي رسالة لبوتك @YourBotName على Telegram):
    venv\\Scripts\\python.exe scripts\\telegram_setup.py

يفعل: getUpdates ⟵ يكتشف chat_id ⟵ يكتبه في .env ⟵ يرسل رسالة تأكيد حقيقية لك.
آمن للتكرار (idempotent) — لا يلمس أي مفتاح آخر في .env.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests  # noqa: E402

from src.config import settings  # noqa: E402

ENV_PATH = _ROOT / ".env"


def main() -> None:
    token = settings.telegram_bot_token
    if not token:
        print("❌ TELEGRAM_BOT_TOKEN غير موجود في .env — أضِفه أولاً.")
        raise SystemExit(1)

    me = requests.get(f"https://api.telegram.org/bot{token}/getMe", timeout=10).json()
    if not me.get("ok"):
        print(f"❌ التوكن مرفوض من Telegram: {me}")
        raise SystemExit(1)
    bot_name = me["result"]["username"]
    print(f"✅ البوت: @{bot_name}")

    updates = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", timeout=10).json()
    chats: dict[int, str] = {}
    for upd in updates.get("result", []):
        msg = upd.get("message") or upd.get("edited_message") or {}
        chat = msg.get("chat", {})
        if chat.get("id"):
            chats[chat["id"]] = chat.get("first_name") or chat.get("title") or "?"

    if not chats:
        print(f"⚠ لا رسائل بعد — افتح Telegram، ابحث عن @{bot_name}، اضغط Start (أو أرسل أي رسالة)،")
        print("  ثم أعد تشغيل هذا السكربت.")
        raise SystemExit(2)

    chat_id = list(chats.keys())[-1]  # الأحدث
    print(f"✅ chat_id مكتشف: {chat_id} ({chats[chat_id]})")

    env_text = ENV_PATH.read_text(encoding="utf-8")
    new_text, n_subs = re.subn(r"(?m)^TELEGRAM_CHAT_ID=.*$", f"TELEGRAM_CHAT_ID={chat_id}", env_text)
    if n_subs == 0:
        new_text = env_text.rstrip("\n") + f"\nTELEGRAM_CHAT_ID={chat_id}\n"
    ENV_PATH.write_text(new_text, encoding="utf-8")
    print("✅ كُتب في .env")

    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id,
              "text": "🎯 <b>قنّاص Auto Trader متصل بنجاح!</b>\nستصلك هنا تنبيهات فتح/إغلاق الصفقات وتحوّلات ACTIVE/PAUSED.",
              "parse_mode": "HTML"},
        timeout=10,
    ).json()
    print("✅ أُرسلت رسالة تأكيد — تفقد هاتفك." if resp.get("ok") else f"⚠ فشل إرسال التأكيد: {resp}")


if __name__ == "__main__":
    main()
