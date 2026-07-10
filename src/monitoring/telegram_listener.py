"""telegram_listener — بوت Telegram تفاعلي ثنائي الاتجاه (خدمة polling مستقلة).

⚠ خدمة منفصلة تماماً: لا تستورد ولا تُعدّل run_live.py أو run_sniper.py، ولا تشارك
   حلقتهما. تتفاعل مع النظام عبر نفس القنوات التي يقرؤها البشر/اللوحة فقط:
   قراءة MT5 (سوق/حساب)، قراءة قواعد التتبع، كتابة sniper_control.txt، وإدارة
   العمليات على مستوى نظام التشغيل عند /kill.

🔒 أمان: كل رسالة من chat_id لا يطابق settings.telegram_chat_id **تُتجاهَل**
   (وتُسجَّل محاولة التطفّل + تنبيه للمالك). عند الإقلاع تُهمَل كل الرسائل السابقة
   (backlog) كي لا يُنفَّذ أمر خطير أُرسل قبل ساعات.

🛎 مهام دورية تلقائية (بين نبضات الاستطلاع، بلا طلب منك):
   - تنبيه استباقي حين يقترب التراجع اليومي من حدّ Kill Switch (قبل انطلاقه).
   - تقرير يومي مجدول الساعة 20:00 بتوقيت القدس (صفقات اليوم + PF + حالة البوتات).

🛑 /kill بتأكيد من خطوتين (/kill ثم /kill_confirm خلال 60ث). /close أخفّ لصفقة واحدة.

الاستخدام:
    venv\\Scripts\\python.exe -m src.monitoring.telegram_listener
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import requests  # noqa: E402

from src.config import settings  # noqa: E402
from src.monitoring.alerter import send_telegram  # noqa: E402

SNIPER_CONTROL_PATH = _ROOT / "sniper_control.txt"
LIVE_DB_PATH = settings.results_dir / "live_trades.db"
SNIPER_DB_PATH = settings.results_dir / "sniper_trades.db"
SYMBOL = "XAUUSD.sd"
BOT_MAGICS = {100001: "MFS", 100010: "قنّاص"}
KILL_CONFIRM_WINDOW_S = 60
_API = "https://api.telegram.org/bot{token}/{method}"
_POLL_TIMEOUT_S = 25

# ── المهام الدورية ──
LOCAL_TZ = ZoneInfo("Asia/Jerusalem")     # توقيت المستخدم (نفس session_tz لـ MFS)
REPORT_HOUR = 20                          # التقرير اليومي 8 مساءً
DD_WARN_RATIO = 0.80                      # نبّه عند بلوغ 80% من حدّ الخسارة اليومي
PERIODIC_CHECK_EVERY_S = 60               # لا تفحص DD/التقرير/EMA أكثر من مرة/دقيقة

# ── مراقب تقاطع EMA (تنبيه تحوّل الاتجاه) — أزواج متعددة (سريع، بطيء) ──
EMA_PAIRS = [(9, 50), (20, 50), (50, 200)]  # قصير/متوسط/طويل الأمد
EMA_TF = "H1"                             # فريم المراقبة (H1 = تحوّل اتجاه ذو معنى)
EMA_IMMINENT_ATR_MULT = 0.5               # "وشيك" = الفجوة < نصف ATR (اقتراب حقيقي)
SNIPER_DIRECTION_PATH = _ROOT / "sniper_direction.txt"  # BOTH/BUY/SELL — يقرؤه run_sniper

HELP_TEXT = (
    "🤖 <b>مساعد Auto Trader — الأوامر المتاحة</b>\n\n"
    "📊 <b>/status</b> — حالة سوق الذهب: الاتجاه (EMA50/200)، التقلب (ATR)، وتقييم DeepSeek.\n"
    "📰 <b>/news</b> — أخبار/مشاعر مؤثرة اليوم (عبر TradingAgents — قد يأخذ دقائق).\n"
    "💰 <b>/report</b> — رصيد الحساب (Equity) والصفقات المفتوحة الآن.\n"
    "✂️ <b>/close &lt;ticket&gt;</b> — إغلاق صفقة واحدة برقم تذكرتها (أخفّ من /kill).\n"
    "🛑 <b>/kill</b> — طوارئ: يوقف البوتات <b>ويغلق كل صفقاتها</b> (يتطلب /kill_confirm خلال 60ث).\n"
    "🔔 <b>/alerts</b> — عرض حالة التنبيهات · <b>/alerts ema|dd|report on|off</b> — تشغيل/إيقاف.\n"
    "❓ <b>/help</b> — هذه القائمة.\n\n"
    "🛎 تلقائياً (قابلة للإيقاف عبر /alerts): تقاطعات EMA (9/50، 20/50، 50/200 — وشيك/حصل) "
    "على H1 + تنبيه قرب حدّ الخسارة اليومي + تقرير يومي 8 مساءً.\n"
    "📡 رادار مراقبة فقط — لا تداول آلي إطلاقاً (القنّاص أُرشِف 2026-07-10).\n"
    "🔒 لن يستجيب البوت إلا لك (chat_id موثّق)."
)


@dataclass
class ListenerState:
    """حالة قابلة للاختبار بمعزل عن الشبكة."""

    offset: int = 0
    pending_kill_at: datetime | None = None
    intrusion_alerted: bool = False
    # مهام دورية (self-contained — لا تعتمد على قاعدة run_live)
    day_start_equity: float | None = None
    day_start_date: date | None = None
    dd_warned_today: bool = False
    last_report_date: date | None = None
    last_periodic_check: float = 0.0
    # مراقب تقاطع EMA — حالة لكل زوج على حدة (المفتاح "fast/slow")
    ema_last_sign: dict = field(default_factory=dict)       # زوج ⟶ +1/-1
    ema_imminent_alerted: dict = field(default_factory=dict)  # زوج ⟶ bool
    # مفاتيح تشغيل/إيقاف التنبيهات (في الذاكرة — تعود True عند إعادة التشغيل)
    alerts_ema: bool = True
    alerts_dd: bool = True
    alerts_report: bool = True


# ─────────────────────────────────────────────────────────────────────────
# طبقة Telegram الدنيا (تُستبدل بـ mock في الاختبار)
# ─────────────────────────────────────────────────────────────────────────
def _get_updates(token: str, offset: int, timeout: int = _POLL_TIMEOUT_S) -> list[dict]:
    resp = requests.get(
        _API.format(token=token, method="getUpdates"),
        params={"offset": offset, "timeout": timeout},
        timeout=timeout + 10,
    )
    data = resp.json()
    return data.get("result", []) if data.get("ok") else []


def _reply(text: str) -> None:
    """رد للمالك — يعيد استخدام alerter (يرسل دائماً إلى chat_id الموثّق)."""
    send_telegram(text)


# ─────────────────────────────────────────────────────────────────────────
# منطق التصريح والتصريف (صرف — قابل للاختبار الكامل)
# ─────────────────────────────────────────────────────────────────────────
def is_authorized(message_chat_id, owner_chat_id: str) -> bool:
    if not owner_chat_id:
        return False
    try:
        return int(message_chat_id) == int(owner_chat_id)
    except (TypeError, ValueError):
        return False


def parse_command(text: str) -> tuple[str | None, list[str]]:
    """يعيد (الأمر, الوسائط). /close 123 ⟵ ('close', ['123'])؛ غير الأوامر ⟵ (None, [])."""
    if not text or not text.startswith("/"):
        return None, []
    parts = text.split()
    cmd = parts[0].split("@")[0].lstrip("/").lower()
    return cmd, parts[1:]


def drain_backlog(token: str) -> int:
    """يُهمِل كل التحديثات المتراكمة ويعيد offset التالي — أمان: لا تنفيذ أوامر قديمة."""
    updates = _get_updates(token, offset=0, timeout=0)
    if not updates:
        return 0
    return max(u["update_id"] for u in updates) + 1


# ─────────────────────────────────────────────────────────────────────────
# مساعدو الحساب/السوق
# ─────────────────────────────────────────────────────────────────────────
def _account_and_positions():
    """(account_dict, positions_list) من MT5 — أو يرفع الاستثناء للمستدعي المعزول."""
    from src.execution.mt5_broker import MT5Broker
    from src.execution.mt5_client import MT5Client

    with MT5Client() as client:
        acc = client.account_summary()
        positions = MT5Broker(client).open_positions()
    return acc, positions


# ─────────────────────────────────────────────────────────────────────────
# منفّذو الأوامر
# ─────────────────────────────────────────────────────────────────────────
def _write_sniper_control(state: str) -> None:
    SNIPER_CONTROL_PATH.write_text(state + "\n", encoding="utf-8")


def cmd_help() -> str:
    return HELP_TEXT


def cmd_sniper_pause() -> str:
    return "📁 القنّاص أُرشِف نهائياً 2026-07-10 (لا عملية حيّة تقرأ هذا الأمر بعد الآن)."


def cmd_sniper_start() -> str:
    return "📁 القنّاص أُرشِف نهائياً 2026-07-10 (لا عملية حيّة تقرأ هذا الأمر بعد الآن)."


def cmd_status() -> str:
    from datetime import timedelta as _td

    from src.ai_engine.context import build_market_context
    from src.ai_engine.deepseek_client import DeepSeekClient
    from src.execution.mt5_client import MT5Client
    from src.strategies.indicators import core

    end = datetime.now(timezone.utc)
    with MT5Client() as client:
        df = client.copy_rates(SYMBOL, "H1", end - _td(days=60), end + _td(hours=12))
    df = df.iloc[:-1]
    close = df["close"]
    ema50 = core.ema(close, 50).iloc[-1]
    ema200 = core.ema(close, 200).iloc[-1]
    K = 120
    er = abs(close.iloc[-1] - close.iloc[-1 - K]) / close.diff().abs().iloc[-K:].sum()
    atr_series = core.atr(df["high"], df["low"], close, 14)
    atr_now, atr_base = atr_series.iloc[-1], core.sma(atr_series, 100).iloc[-1]

    if er >= 0.10 and ema50 > ema200:
        trend = "📈 صاعد"
    elif er >= 0.10 and ema50 < ema200:
        trend = "📉 هابط"
    else:
        trend = "↔ عرضي/متذبذب"
    vol = "⚡ عاصف" if atr_now >= 2.0 * atr_base else ("🌊 نشط" if atr_now >= 1.3 * atr_base else "😴 هادئ")

    try:
        ctx = build_market_context(df, SYMBOL, DeepSeekClient())
        ai_line = f"\n🧠 <b>DeepSeek:</b> اتجاه={ctx.trend_regime} انحياز={ctx.directional_bias}\n{ctx.reasoning[:300]}"
    except Exception as exc:  # noqa: BLE001
        ai_line = f"\n🧠 (تعذّر تقييم DeepSeek: {exc})"

    return (
        f"📊 <b>حالة {SYMBOL}</b>\n"
        f"السعر: {close.iloc[-1]:.2f} | EMA50: {ema50:.2f} | EMA200: {ema200:.2f}\n"
        f"الاتجاه: <b>{trend}</b> (ER={er:.2f}) | التقلب: {vol} (ATR {atr_now:.2f} مقابل {atr_base:.2f})\n"
        f"آخر شمعة: {df.index[-1].strftime('%m-%d %H:%M')} (توقيت الخادم){ai_line}"
    )


def _format_positions(positions) -> list[str]:
    lines = []
    for p in positions[:15]:
        side = "شراء" if p.type == 0 else "بيع"
        tag = BOT_MAGICS.get(p.magic, f"يدوي/magic {p.magic}")
        lines.append(f"• [{tag}] {side} {p.volume} {p.symbol} @ {p.price_open:.2f} "
                     f"(تذكرة {p.ticket}، عائم {p.profit:+.2f})")
    return lines


def cmd_report() -> str:
    acc, positions = _account_and_positions()
    lines = [
        "💰 <b>تقرير الحساب</b>",
        f"Equity: <b>{acc['equity']:.2f}</b> | Balance: {acc['balance']:.2f} | "
        f"ربح عائم: {acc['profit']:+.2f}",
        f"مراكز مفتوحة: <b>{len(positions)}</b>",
    ]
    lines.extend(_format_positions(positions))
    return "\n".join(lines)


def _set_direction(mode: str) -> str:
    return "📁 القنّاص أُرشِف نهائياً 2026-07-10 (لا عملية حيّة تقرأ هذا الأمر بعد الآن)."


def cmd_alerts(args: list[str], state: ListenerState) -> str:
    """عرض/تبديل حالة التنبيهات: /alerts | /alerts ema|dd|report on|off."""
    flags = {"ema": "alerts_ema", "dd": "alerts_dd", "report": "alerts_report"}
    if len(args) >= 2 and args[0].lower() in flags and args[1].lower() in ("on", "off"):
        attr, val = flags[args[0].lower()], args[1].lower() == "on"
        setattr(state, attr, val)
        return f"تم — تنبيهات <b>{args[0].lower()}</b> الآن {'مُفعّلة ✅' if val else 'متوقّفة ⏸'}."
    st = lambda b: "✅ مُفعّل" if b else "⏸ متوقّف"
    return (
        "🔔 <b>حالة التنبيهات:</b>\n"
        f"• تقاطعات EMA (ema): {st(state.alerts_ema)}\n"
        f"• تنبيه الخسارة اليومية (dd): {st(state.alerts_dd)}\n"
        f"• التقرير اليومي (report): {st(state.alerts_report)}\n\n"
        "للتبديل: <code>/alerts ema off</code> أو <code>/alerts dd on</code>."
    )


def cmd_close(args: list[str]) -> str:
    """إغلاق صفقة واحدة برقم تذكرتها — أداة يدوية دقيقة (أخفّ من /kill الشامل)."""
    if not args or not args[0].lstrip("-").isdigit():
        return "الاستخدام: <code>/close &lt;رقم التذكرة&gt;</code> — مثال: /close 123456. أرسل /report لرؤية التذاكر."
    ticket = int(args[0])
    from src.execution.mt5_broker import MT5Broker
    from src.execution.mt5_client import MT5Client

    with MT5Client() as client:
        broker = MT5Broker(client)
        open_tickets = {p.ticket for p in broker.open_positions()}
        if ticket not in open_tickets:
            return f"⚠ لا توجد صفقة مفتوحة بالتذكرة {ticket}. أرسل /report للتذاكر الحالية."
        result = broker.close_position(ticket)
    if result.success:
        return f"✂️ تم إغلاق التذكرة <b>{ticket}</b> @ {result.fill_price} (حجم {result.volume})."
    return f"⚠ فشل إغلاق التذكرة {ticket}: {result.comment}"


def cmd_news_async() -> None:
    try:
        from src.ai_engine.sentiment import fetch_tradingagents_sentiment

        sig = fetch_tradingagents_sentiment(SYMBOL, timeout_seconds=900)
        _reply(
            f"📰 <b>تحليل الأخبار/المشاعر — {SYMBOL}</b>\n"
            f"الاتجاه العام: <b>{sig.direction}</b> (المصدر: {sig.source})\n\n{sig.rationale[:1500]}"
        )
    except Exception as exc:  # noqa: BLE001
        _reply(
            f"📰 تعذّر تحليل الأخبار عبر TradingAgents ({exc}).\n"
            "⚠ تنبيه أمانة: DeepSeek المباشر لا يملك تغذية أخبار حيّة — تحقّق من تقويم اقتصادي موثوق."
        )


def _kill_summary(open_count: int) -> str:
    return (
        "🛑 <b>أمر الطوارئ /kill</b>\nسيؤدي هذا إلى:\n"
        "1. إيقاف القنّاص (PAUSED) وإنهاء عمليتَي MFS والقنّاص.\n"
        "2. إيقاف المهمة المجدولة كي لا يُعاد التشغيل تلقائياً.\n"
        f"3. <b>إغلاق كل صفقات البوتات المفتوحة فوراً</b> ({open_count} صفقة — MFS+قنّاص فقط، لا اليدوية).\n\n"
        f"⚠ هارد-ريست: ستعيد التشغيل يدوياً بعده.\n"
        f"للتأكيد أرسل <b>/kill_confirm</b> خلال {KILL_CONFIRM_WINDOW_S} ثانية."
    )


def _kill_bot_processes() -> int:
    import os

    import psutil

    me = os.getpid()
    killed = 0
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            if proc.info["pid"] == me:
                continue
            cmd = " ".join(proc.info.get("cmdline") or [])
            if any(k in cmd for k in ("run_live.py", "run_sniper.py", "run_live_service.bat")):
                proc.kill()
                killed += 1
        except Exception:  # noqa: BLE001
            continue
    return killed


def execute_kill() -> str:
    import subprocess

    report = ["🛑 <b>تنفيذ الطوارئ:</b>"]
    try:
        _write_sniper_control("PAUSED")
        report.append("✅ القنّاص ⟵ PAUSED")
    except Exception as exc:  # noqa: BLE001
        report.append(f"⚠ فشل ضبط sniper_control: {exc}")

    try:
        from src.execution.mt5_broker import MT5Broker
        from src.execution.mt5_client import MT5Client

        closed = failed = 0
        with MT5Client() as client:
            broker = MT5Broker(client)
            for magic in BOT_MAGICS:
                for pos in broker.open_positions(magic=magic):
                    try:
                        res = broker.close_position(pos.ticket)
                        closed += 1 if res.success else 0
                        failed += 0 if res.success else 1
                    except Exception:  # noqa: BLE001
                        failed += 1
        report.append(f"✅ إغلاق صفقات البوتات: {closed} نجحت، {failed} فشلت")
    except Exception as exc:  # noqa: BLE001
        report.append(f"⚠ تعذّر الاتصال بـ MT5 لإغلاق الصفقات: {exc}")

    try:
        subprocess.run(["schtasks", "/end", "/tn", "AutoTraderLive"], capture_output=True, timeout=30)
        subprocess.run(["schtasks", "/change", "/tn", "AutoTraderLive", "/disable"], capture_output=True, timeout=30)
        report.append("✅ أُوقفت المهمة المجدولة AutoTraderLive (عُطّلت مؤقتاً)")
    except Exception as exc:  # noqa: BLE001
        report.append(f"⚠ تعذّر إيقاف المهمة المجدولة: {exc}")

    try:
        report.append(f"✅ أُنهيت {_kill_bot_processes()} عملية بوت/غلاف")
    except Exception as exc:  # noqa: BLE001
        report.append(f"⚠ تعذّر إنهاء العمليات: {exc}")

    report.append("\n🔻 اكتمل. أعد التفعيل يدوياً عند الاطمئنان "
                  "(schtasks /change /tn AutoTraderLive /enable).")
    return "\n".join(report)


# ─────────────────────────────────────────────────────────────────────────
# مراقب تقاطع EMA (منطق صرف قابل للاختبار — يُحقن e50/e200/atr)
# ─────────────────────────────────────────────────────────────────────────
def check_ema_cross(state: ListenerState, key: str, fast_prev: float, slow_prev: float,
                    fast_now: float, slow_now: float, atr_now: float,
                    imminent_mult: float = EMA_IMMINENT_ATR_MULT) -> str | None:
    """يعيد 'golden' / 'death' (تقاطع حصل) أو 'imminent' (وشيك) أو None — لزوج EMA واحد (key).

    منع التكرار per-key: التقاطع الفعلي يُنبَّه مرة عند انقلاب الإشارة؛ "الوشيك" مرة
    واحدة حتى يتقاطعا أو يتباعدا ثم يقتربا. أول استدعاء لكل زوج يهيّئ إشارته بلا تنبيه.
    """
    diff_prev = fast_prev - slow_prev
    diff_now = fast_now - slow_now
    sign_now = 1 if diff_now >= 0 else -1
    last_sign = state.ema_last_sign.get(key)

    if last_sign is None:                # أول قراءة لهذا الزوج — تهيئة بلا تنبيه
        state.ema_last_sign[key] = sign_now
        return None

    if sign_now != last_sign:            # انقلبت الإشارة = تقاطع فعلي
        state.ema_last_sign[key] = sign_now
        state.ema_imminent_alerted[key] = False
        return "golden" if sign_now == 1 else "death"

    if atr_now and atr_now == atr_now:   # atr صالح
        near = abs(diff_now) < imminent_mult * atr_now
        converging = abs(diff_now) < abs(diff_prev)
        if near and converging and not state.ema_imminent_alerted.get(key, False):
            state.ema_imminent_alerted[key] = True
            return "imminent"
        if abs(diff_now) > imminent_mult * atr_now * 1.5:  # تباعدا ⟵ أعِد التسليح
            state.ema_imminent_alerted[key] = False
    return None


def _run_ema_cross_check(state: ListenerState) -> None:
    from datetime import timedelta as _td

    from src.execution.mt5_client import MT5Client
    from src.strategies.indicators import core

    max_slow = max(s for _, s in EMA_PAIRS)
    end = datetime.now(timezone.utc)
    with MT5Client() as client:
        df = client.copy_rates(SYMBOL, EMA_TF, end - _td(days=60), end + _td(hours=12))
    df = df.iloc[:-1]  # إسقاط الشمعة قيد التكوين
    if len(df) < max_slow + 2:
        return
    atr_now = core.atr(df["high"], df["low"], df["close"], 14).iloc[-1]
    for fast, slow in EMA_PAIRS:
        key = f"{fast}/{slow}"
        ef = core.ema(df["close"], fast)
        es = core.ema(df["close"], slow)
        kind = check_ema_cross(state, key, ef.iloc[-2], es.iloc[-2], ef.iloc[-1], es.iloc[-1], atr_now)
        if kind is None:
            continue
        gap = ef.iloc[-1] - es.iloc[-1]
        base = f"EMA{fast}={ef.iloc[-1]:.2f} | EMA{slow}={es.iloc[-1]:.2f} | الفجوة={gap:+.2f} | {SYMBOL} {EMA_TF}"
        if kind == "golden":
            _reply(f"🟢 <b>تقاطع ذهبي {key}!</b> EMA{fast} عبرت <b>فوق</b> EMA{slow} — تحوّل صعودي.\n{base}")
        elif kind == "death":
            _reply(f"🔴 <b>تقاطع الموت {key}!</b> EMA{fast} عبرت <b>تحت</b> EMA{slow} — تحوّل هبوطي.\n{base}")
        else:  # imminent
            side = "صعودي (يقترب من فوق)" if gap < 0 else "هبوطي (يقترب من تحت)"
            _reply(f"⚠️ <b>تقاطع EMA {key} وشيك</b> — المتوسطان يقتربان (احتمال {side}).\n{base}\nراقب.")


# ─────────────────────────────────────────────────────────────────────────
# المهام الدورية التلقائية (منطق صرف قابل للاختبار بحقن الوقت/الحساب)
# ─────────────────────────────────────────────────────────────────────────
def dd_warning_check(state: ListenerState, equity: float, today: date,
                     max_daily_loss: float, warn_ratio: float = DD_WARN_RATIO) -> str | None:
    """يتتبّع بداية اليوم ذاتياً ويعيد نص تحذير مرة واحدة عند بلوغ warn_ratio من الحدّ.

    self-contained: لا يعتمد على قاعدة run_live — يلتقط أول equity في اليوم كمرجع.
    """
    if state.day_start_date != today:  # يوم جديد ⟵ أعِد الضبط
        state.day_start_date = today
        state.day_start_equity = equity
        state.dd_warned_today = False
        return None
    if state.day_start_equity is None or state.day_start_equity <= 0:
        state.day_start_equity = equity
        return None
    dd = (state.day_start_equity - equity) / state.day_start_equity
    if dd >= warn_ratio * max_daily_loss and not state.dd_warned_today:
        state.dd_warned_today = True
        return (
            f"⚠️ <b>تنبيه استباقي: تراجع يومي مقترب من الحدّ</b>\n"
            f"التراجع الآن: <b>{dd * 100:.2f}%</b> من بداية اليوم "
            f"({state.day_start_equity:.2f} ⟵ {equity:.2f}).\n"
            f"حدّ Kill Switch اليومي: {max_daily_loss * 100:.1f}%. "
            f"بلغتَ {dd / max_daily_loss * 100:.0f}% منه — راقب أو استخدم /kill إن لزم."
        )
    return None


def daily_report_due(state: ListenerState, now_local: datetime) -> bool:
    """صحيح مرة واحدة يومياً عند بلوغ ساعة التقرير أو تجاوزها ولم يُرسَل اليوم بعد."""
    if now_local.hour < REPORT_HOUR:
        return False
    return state.last_report_date != now_local.date()


def build_daily_report(acc: dict, positions, closed_today: int, pf_today) -> str:
    sniper_state = "?"
    try:
        content = SNIPER_CONTROL_PATH.read_text(encoding="utf-8").strip().upper()
        sniper_state = "PAUSED" if content.startswith("PAUSED") else "ACTIVE"
    except Exception:  # noqa: BLE001
        sniper_state = "ACTIVE (لا ملف)"
    pf_txt = f"{pf_today:.2f}" if isinstance(pf_today, (int, float)) and pf_today == pf_today else "—"
    lines = [
        f"🗓 <b>التقرير اليومي — {datetime.now(LOCAL_TZ).strftime('%Y-%m-%d')} 20:00</b>",
        f"Equity: <b>{acc['equity']:.2f}</b> | Balance: {acc['balance']:.2f} | عائم: {acc['profit']:+.2f}",
        f"صفقات أُغلقت اليوم: {closed_today} | PF اليوم: {pf_txt}",
        f"مراكز مفتوحة الآن: {len(positions)} | القنّاص: {sniper_state}",
    ]
    lines.extend(_format_positions(positions))
    lines.append("— تقرير تلقائي. أرسل /report لأي وقت آخر.")
    return "\n".join(lines)


def _run_daily_report(state: ListenerState, now_local: datetime) -> None:
    try:
        acc, positions = _account_and_positions()
        closed_today, pf_today = _today_closed_stats(now_local.date())
        _reply(build_daily_report(acc, positions, closed_today, pf_today))
        state.last_report_date = now_local.date()
    except Exception as exc:  # noqa: BLE001
        print(f"[listener] فشل التقرير اليومي (يُتجاهَل): {exc}")
        state.last_report_date = now_local.date()  # لا تُعِد المحاولة في حلقة سريعة


def _today_closed_stats(today: date):
    """(عدد الصفقات المُغلقة اليوم عبر البوتين, PF اليوم) — من قاعدتَي التتبع."""
    import pandas as pd

    from src.monitoring.tracker import LiveTracker

    frames = []
    for db, key in ((LIVE_DB_PATH, "MFS"), (SNIPER_DB_PATH, "SNIPER")):
        if db.exists():
            try:
                frames.append(LiveTracker(db, read_only=True).closed_trades_frame(strategy_key=key))
            except Exception:  # noqa: BLE001
                continue
    if not frames:
        return 0, float("nan")
    allt = pd.concat(frames, ignore_index=True)
    if allt.empty or "actual_exit_time" not in allt:
        return 0, float("nan")
    exit_dt = pd.to_datetime(allt["actual_exit_time"], errors="coerce", utc=True)
    mask = exit_dt.dt.tz_convert(LOCAL_TZ).dt.date == today
    day = allt[mask]
    if day.empty:
        return 0, float("nan")
    pnl = day["pnl"].to_numpy()
    gains = pnl[pnl > 0].sum()
    losses = -pnl[pnl < 0].sum()
    pf = gains / losses if losses > 0 else float("inf")
    return len(day), pf


def run_periodic_tasks(state: ListenerState) -> None:
    """يُستدعى بين نبضات الاستطلاع — معزول: أي فشل يُطبع ولا يُسقط المستمع."""
    now_mono = time.monotonic()
    if now_mono - state.last_periodic_check < PERIODIC_CHECK_EVERY_S:
        return
    state.last_periodic_check = now_mono
    now_local = datetime.now(LOCAL_TZ)
    if state.alerts_dd:
        try:
            acc, _ = _account_and_positions()
            warning = dd_warning_check(state, acc["equity"], now_local.date(), settings.max_daily_loss)
            if warning:
                _reply(warning)
        except Exception as exc:  # noqa: BLE001
            print(f"[listener] فحص DD الدوري فشل (يُتجاهَل): {exc}")
    if state.alerts_ema:
        try:
            _run_ema_cross_check(state)
        except Exception as exc:  # noqa: BLE001
            print(f"[listener] فحص تقاطع EMA فشل (يُتجاهَل): {exc}")
    if state.alerts_report and daily_report_due(state, now_local):
        _run_daily_report(state, now_local)


# ─────────────────────────────────────────────────────────────────────────
# التصريف
# ─────────────────────────────────────────────────────────────────────────
def handle_command(cmd: str, args: list[str], state: ListenerState) -> str | None:
    now = datetime.now(timezone.utc)
    if cmd in ("help", "start"):
        return cmd_help()
    if cmd == "sniper_pause":
        return cmd_sniper_pause()
    if cmd == "sniper_start":
        return cmd_sniper_start()
    if cmd == "buy_only":
        return _set_direction("BUY")
    if cmd == "sell_only":
        return _set_direction("SELL")
    if cmd == "both":
        return _set_direction("BOTH")
    if cmd == "alerts":
        return cmd_alerts(args, state)
    if cmd == "status":
        return cmd_status()
    if cmd == "report":
        return cmd_report()
    if cmd == "close":
        return cmd_close(args)
    if cmd == "news":
        threading.Thread(target=cmd_news_async, daemon=True).start()
        return "📰 جارٍ البحث عن الأخبار/المشاعر عبر TradingAgents… (قد يستغرق دقائق، سأرسل النتيجة)."
    if cmd == "kill":
        state.pending_kill_at = now
        try:
            _, positions = _account_and_positions()
            n = sum(1 for p in positions if p.magic in BOT_MAGICS)
        except Exception:  # noqa: BLE001
            n = 0
        return _kill_summary(n)
    if cmd == "kill_confirm":
        if state.pending_kill_at is None:
            return "لا يوجد أمر /kill معلّق. أرسل /kill أولاً."
        if (now - state.pending_kill_at) > timedelta(seconds=KILL_CONFIRM_WINDOW_S):
            state.pending_kill_at = None
            return f"⌛ انتهت مهلة التأكيد ({KILL_CONFIRM_WINDOW_S}ث). أرسل /kill من جديد إن أردت."
        state.pending_kill_at = None
        return execute_kill()
    return "أمر غير معروف. أرسل /help للقائمة."


def process_update(update: dict, state: ListenerState, owner_chat_id: str) -> None:
    try:
        msg = update.get("message") or update.get("edited_message") or {}
        chat_id = (msg.get("chat") or {}).get("id")
        text = msg.get("text", "")
        if not is_authorized(chat_id, owner_chat_id):
            print(f"[listener] 🔒 رُفضت رسالة من chat_id غير موثّق: {chat_id}")
            if not state.intrusion_alerted:
                _reply(f"🔒 تحذير: محاولة وصول من chat_id غير موثّق ({chat_id}) — رُفضت.")
                state.intrusion_alerted = True
            return
        cmd, args = parse_command(text)
        if cmd is None:
            return
        print(f"[listener] أمر: /{cmd} {args}")
        reply = handle_command(cmd, args, state)
        if reply is not None:
            _reply(reply)
    except Exception as exc:  # noqa: BLE001
        print(f"[listener] استثناء في معالجة تحديث (يُتجاهَل): {exc}")
        try:
            _reply(f"⚠ خطأ داخلي أثناء تنفيذ الأمر: {exc}")
        except Exception:  # noqa: BLE001
            pass


def main() -> None:
    token = settings.telegram_bot_token
    owner = settings.telegram_chat_id
    if not token or not owner:
        print("[listener] ❌ TELEGRAM_BOT_TOKEN و/أو TELEGRAM_CHAT_ID غير مضبوطين — "
              "شغّل scripts/telegram_setup.py أولاً.")
        raise SystemExit(1)

    state = ListenerState(offset=drain_backlog(token))
    print(f"[listener] 🤖 يعمل. offset={state.offset}. تقرير يومي {REPORT_HOUR}:00 القدس، "
          f"تنبيه DD عند {DD_WARN_RATIO:.0%} من {settings.max_daily_loss:.0%}. /help")
    _reply("🤖 مساعد Auto Trader متصل وجاهز. أرسل /help للقائمة.")

    while True:
        try:
            updates = _get_updates(token, state.offset)
            for upd in updates:
                state.offset = upd["update_id"] + 1
                process_update(upd, state, owner)
            run_periodic_tasks(state)
        except KeyboardInterrupt:
            print("\n[listener] أُوقف يدوياً.")
            break
        except Exception as exc:  # noqa: BLE001
            print(f"[listener] خطأ شبكة (يُعاد بعد 5ث): {exc}")
            time.sleep(5)


if __name__ == "__main__":
    main()
