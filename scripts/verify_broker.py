"""verify_broker — تحقّق حيّ من mt5_broker.py: يفتح أصغر صفقة ممكنة على XAUUSD
ثم يُغلقها فوراً، للتأكّد أن order_send/close_position/open_positions تعمل فعلياً
على حساب MT5 الحقيقي (ديمو) — لا مجرّد اختبار وحدة معزول.

⚠ يفتح ويغلق صفقة حقيقية بأصغر حجم (volume_min) على الحساب المتّصل. شغّله فقط
على حساب Demo (تحقّق من account_summary()['trade_mode'] أولاً — الكود يرفض التشغيل
على حساب حقيقي تلقائياً).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# طرفية ويندوز الافتراضية غالباً cp1252/cp437 — لا تدعم النصوص العربية وتُسقِط
# السكربت عند أول print. راجع نفس الإصلاح في scripts/run_live.py.
if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.execution.mt5_broker import MAGIC_NUMBERS, MT5Broker  # noqa: E402
from src.execution.mt5_client import MT5Client  # noqa: E402

SYMBOL = "XAUUSD.sd"  # الرمز القابل للتداول فعلياً — "XAUUSD" الخام trade_mode=0 (Trade disabled)


def main() -> None:
    with MT5Client() as client:
        account = client.account_summary()
        print(f"[account] login={account['login']} server={account['server']} "
              f"trade_mode={account['trade_mode']} balance={account['balance']} equity={account['equity']}")

        # trade_mode: 0=demo, 1=contest, 2=real (ثوابت MT5) — رفض صريح إن لم يكن ديمو
        if account["trade_mode"] != 0:
            print("[abort] هذا ليس حساب Demo (trade_mode != 0) — رفض التشغيل حماية للحساب الحقيقي.")
            sys.exit(1)

        spec = client.symbol_spec(SYMBOL)
        print(f"[symbol] {spec.name}: point={spec.point} volume_min={spec.volume_min} "
              f"contract_size={spec.trade_contract_size}")

        broker = MT5Broker(client)
        magic = MAGIC_NUMBERS["MFS"]

        existing = broker.open_positions(magic=magic)
        print(f"[before] مواقع مفتوحة بنفس magic ({magic}): {len(existing)}")

        # SL/TP بعيدان بما يكفي (10×ATR تقريبي كافتراض آمن) لتجنّب ضربهما فوراً أثناء الاختبار
        tick_price = spec.trade_tick_value  # غير مستخدم مباشرة؛ نجلب السعر الفعلي عبر الأمر نفسه
        print("\n[action] فتح أصغر صفقة ممكنة (Buy) على", SYMBOL, "...")
        open_result = broker.market_order(
            symbol=SYMBOL, direction=1, volume=spec.volume_min,
            sl_price=0.0, tp_price=0.0,  # بلا SL/TP لهذا الاختبار الفوري (يُغلَق يدوياً خلال ثوانٍ)
            magic=magic, comment="verify_broker test",
        )
        print(f"[result] success={open_result.success} ticket={open_result.ticket} "
              f"fill_price={open_result.fill_price} retcode={open_result.retcode} comment={open_result.comment!r}")

        if not open_result.success:
            print("[abort] فشل فتح الصفقة — توقّف هنا.")
            sys.exit(1)

        time.sleep(1)  # مهلة قصيرة قبل الإغلاق للتأكد من استقرار المركز في النظام

        positions = broker.open_positions(magic=magic)
        print(f"\n[check] مواقع مفتوحة الآن بنفس magic: {len(positions)}")
        found = any(p.ticket == open_result.ticket for p in positions)
        print(f"[check] التذكرة {open_result.ticket} موجودة فعلياً: {found}")

        print("\n[action] إغلاق الصفقة فوراً ...")
        close_result = broker.close_position(open_result.ticket)
        print(f"[result] success={close_result.success} fill_price={close_result.fill_price} "
              f"retcode={close_result.retcode} comment={close_result.comment!r}")

        remaining = broker.open_positions(magic=magic)
        print(f"\n[after] مواقع مفتوحة متبقّية بنفس magic: {len(remaining)}")

        if open_result.success and close_result.success and len(remaining) == len(existing):
            print("\n[VERDICT] mt5_broker.py يعمل بنجاح: فتح ← تحقّق ← إغلاق، بلا أثر متبقٍّ.")
        else:
            print("\n[VERDICT] هناك مشكلة — راجع الأرقام أعلاه يدوياً قبل الاعتماد على الجسر.")


if __name__ == "__main__":
    main()
