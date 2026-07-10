"""system_check — فحص صحّة النظام الكامل بأمر واحد (قراءة فقط، بلا أي صفقة حقيقية).

يتحقّق من كل مكوّن حيّ ويطبع ✅/❌ مع تفصيل، ثم يرسل ملخّصاً على Telegram.
لا يُرسل أي أمر تداول (order_send) — آمن للتشغيل في أي وقت بجانب البوتات العاملة.

الاستخدام:
    venv\\Scripts\\python.exe scripts\\system_check.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.config import settings  # noqa: E402

SYMBOL = "XAUUSD.sd"
_results: list[tuple[str, bool, str]] = []


def check(name: str):
    """مُزخرِف: يشغّل الفحص معزولاً، يسجّل النتيجة، ولا يُسقط بقية الفحوص."""
    def deco(fn):
        def run():
            try:
                ok, detail = fn()
            except Exception as exc:  # noqa: BLE001
                ok, detail = False, f"استثناء: {exc}"
            _results.append((name, ok, detail))
            print(f"{'✅' if ok else '❌'} {name}: {detail}")
        return run
    return deco


@check("الإعدادات (.env)")
def _c_config():
    missing = [k for k, v in (
        ("DEEPSEEK_API_KEY", settings.deepseek_api_key),
        ("TELEGRAM_BOT_TOKEN", settings.telegram_bot_token),
        ("TELEGRAM_CHAT_ID", settings.telegram_chat_id),
    ) if not v]
    if missing:
        return False, f"مفاتيح ناقصة: {missing}"
    return True, f"كل المفاتيح مضبوطة (سقف اللوت {settings.max_lot_size}, مخاطرة {settings.max_risk_per_trade:.0%})"


@check("اتصال MT5 + الحساب")
def _c_mt5_account():
    from src.execution.mt5_client import MT5Client
    with MT5Client() as c:
        acc = c.account_summary()
    return True, f"Equity={acc['equity']:.2f} Balance={acc['balance']:.2f} عائم={acc['profit']:+.2f}"


@check("مواصفات الرمز XAUUSD.sd")
def _c_symbol():
    from src.execution.mt5_client import MT5Client
    with MT5Client() as c:
        s = c.symbol_spec(SYMBOL)
    return True, f"point={s.point} contract={s.trade_contract_size:g} spread={s.spread}pt vol_min={s.volume_min}"


@check("سحب بيانات H1 (حداثة الشمعة)")
def _c_data():
    from src.execution.mt5_client import MT5Client
    end = datetime.now(timezone.utc)
    with MT5Client() as c:
        df = c.copy_rates(SYMBOL, "H1", end - timedelta(days=5), end + timedelta(hours=12))
    df = df.iloc[:-1]
    last = df.index[-1]
    age_h = (end - last.tz_convert("UTC")).total_seconds() / 3600
    # ساعة الخادم تسبق UTC بـ3 — آخر شمعة مغلقة قد تبدو "بعد" الآن-UTC؛ نقبل هامشاً
    fresh = -4 <= age_h <= 6
    return fresh, f"{len(df)} شمعة، آخرها {last.strftime('%m-%d %H:%M')} (عمر ظاهري {age_h:.1f}h)"


@check("استراتيجية MFS (توليد إشارة)")
def _c_mfs():
    from src.execution.mt5_client import MT5Client
    from src.strategies.registry import build_strategy, load_strategies
    end = datetime.now(timezone.utc)
    with MT5Client() as c:
        df = c.copy_rates(SYMBOL, "H1", end - timedelta(days=90), end + timedelta(hours=12))
    strat = build_strategy(load_strategies()["MFS"])
    sig = strat.generate_signals(df.iloc[:-1])
    return set(sig["signal"].unique()) <= {-1, 0, 1}, f"أنتجت إشارات صالحة على {len(df)} شمعة"


@check("استراتيجية القنّاص (H1+M15)")
def _c_sniper():
    from src.execution.mt5_client import MT5Client
    from src.strategies.semi_auto_sniper import SemiAutoSniperStrategy
    end = datetime.now(timezone.utc)
    with MT5Client() as c:
        m5 = c.copy_rates(SYMBOL, "M5", end - timedelta(days=20), end + timedelta(hours=12)).iloc[:-1]
    sig = SemiAutoSniperStrategy().generate_signals(m5)
    n = int((sig["signal"] != 0).sum())
    return True, f"{n} إشارة على 20 يوماً ({len(m5)} شمعة M5) — الاتجاه H1+M15 يعمل"


@check("قواعد التتبع (قراءة فقط)")
def _c_tracker():
    from src.monitoring.tracker import LiveTracker
    out = []
    for name, db in (("MFS", settings.results_dir / "live_trades.db"),
                     ("قنّاص", settings.results_dir / "sniper_trades.db")):
        if db.exists():
            t = LiveTracker(db, read_only=True)
            out.append(f"{name}: {len(t.open_tickets())} مفتوحة")
        else:
            out.append(f"{name}: لا قاعدة بعد")
    return True, " | ".join(out)


@check("Kill Switch (تسلسل الحالة)")
def _c_killswitch():
    import json
    from src.execution.failsafe import KillSwitch, KillSwitchConfig
    ks = KillSwitch(KillSwitchConfig(), initial_equity=1000.0)
    ks.on_equity_update(995.0)  # هبوط 0.5% اصطناعي (دون عتبة الإطلاق — اختبار تسلسل فقط)
    restored = KillSwitch.from_dict(KillSwitchConfig(), json.loads(json.dumps(ks.to_dict())))
    ok = restored.state.last_equity == 995.0 and not restored.state.triggered
    return ok, f"حفظ/استرجاع سليم (اختبار اصطناعي، triggered={restored.state.triggered})"


@check("مفتاح تحكّم القنّاص")
def _c_control():
    p = _ROOT / "sniper_control.txt"
    if not p.exists():
        return True, "لا ملف (= ACTIVE افتراضاً)"
    state = p.read_text(encoding="utf-8").strip().upper()
    return True, f"الحالة الحالية: {'PAUSED' if state.startswith('PAUSED') else 'ACTIVE'}"


@check("بوت Telegram (getMe)")
def _c_telegram_bot():
    import requests
    r = requests.get(f"https://api.telegram.org/bot{settings.telegram_bot_token}/getMe", timeout=10).json()
    if not r.get("ok"):
        return False, str(r)[:120]
    return True, f"@{r['result']['username']} صالح"


@check("إرسال Telegram فعلي")
def _c_telegram_send():
    from src.monitoring.alerter import send_telegram
    ok = send_telegram("🩺 <b>فحص النظام</b>: هذه رسالة اختبار من system_check — إن وصلتك فقناة التنبيهات تعمل.")
    return ok, "أُرسلت رسالة اختبار (تفقّد هاتفك)" if ok else "فشل الإرسال"


@check("أداة TradingAgents")
def _c_tradingagents():
    from src.ai_engine.sentiment import TA_PYTHON
    return TA_PYTHON.exists(), f"{'موجودة' if TA_PYTHON.exists() else 'غير موجودة'}: {TA_PYTHON}"


@check("مجموعة الاختبارات (pytest)")
def _c_pytest():
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], cwd=str(_ROOT),
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    tail = (res.stdout or "").strip().splitlines()[-1] if res.stdout else ""
    return res.returncode == 0, tail or "لا مخرجات"


def main() -> None:
    print("=" * 60)
    print("🩺 فحص صحّة النظام الكامل — Auto Trader")
    print("=" * 60)
    t0 = time.perf_counter()
    for fn in (_c_config, _c_mt5_account, _c_symbol, _c_data, _c_mfs, _c_sniper,
               _c_tracker, _c_killswitch, _c_control, _c_telegram_bot,
               _c_telegram_send, _c_tradingagents, _c_pytest):
        fn()

    passed = sum(1 for _, ok, _ in _results if ok)
    total = len(_results)
    elapsed = time.perf_counter() - t0
    print("=" * 60)
    verdict = "✅ النظام سليم بالكامل" if passed == total else f"⚠ {total - passed} فحص فشل — راجع أعلاه"
    print(f"النتيجة: {passed}/{total} — {verdict}  ({elapsed:.0f}s)")

    # ملخّص على Telegram
    try:
        from src.monitoring.alerter import send_telegram
        fails = [f"❌ {n}" for n, ok, _ in _results if not ok]
        body = (f"🩺 <b>فحص النظام: {passed}/{total}</b>\n"
                + ("✅ كل المكوّنات سليمة." if not fails else "⚠ فشل:\n" + "\n".join(fails)))
        send_telegram(body)
    except Exception:  # noqa: BLE001
        pass

    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
