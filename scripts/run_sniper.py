"""run_sniper — خدمة القنّاص شبه الآلي المستقلة (أمر إداري استثنائي 2026-07-08، مواصفة v2).

⚠ منفصلة كلياً عن خدمة MFS الحية: قاعدة تتبع خاصة (sniper_trades.db)، magic خاص
   (100_010 — محلي هنا عمداً: MAGIC_NUMBERS يقيم في ملف مسار حي محظور التعديل)،
   kill switch خاص. تشغيل نسختين على نفس الحساب آمن بفضل فصل الـ magic.

⚠ شبه آلي: يفتح ويلاحق SL فقط — الإغلاق التقديري قرار المستخدم يدوياً بعد تنبيه
   Telegram الفوري.

معمارية الفريمات (مواصفة المستخدم المصحّحة): زناد M5، واتجاه من H1 و M15 معاً —
كلاهما أخشن من M5 فتشتقّهما الاستراتيجية داخلياً بإعادة تجميع M5 بلا lookahead.
لا حقن M1 (كان خطأً في نسخة سابقة — M1 متذبذب يخنق التداول).

مفتاح الإيقاف اليدوي — sniper_control.txt في جذر المشروع:
    ACTIVE  ⟵ عمل كامل (بحث + فتح + ملاحقة).
    PAUSED  ⟵ **لا صفقات جديدة**، لكن الملاحقة (Trailing) والتسوية وkill switch
              تستمر كلها لحماية المفتوح — "نَم مطمئناً". غياب الملف = ACTIVE.

⚠ درس التوقيت مطبَّق (ساعة الخادم تسبق UTC بـ3): سحب بهامش أمامي ثم إسقاط الشمعة
   قيد التكوين صراحة (عقد evaluate_pair).

الاستخدام:
    venv\\Scripts\\python.exe scripts\\run_sniper.py                     # dry-run (تنبيهات موسومة DRY)
    venv\\Scripts\\python.exe scripts\\run_sniper.py --live              # تنفيذ فعلي — قرار تسليح المستخدم
    venv\\Scripts\\python.exe scripts\\run_sniper.py --with-sentiment    # + قراءة DeepSeek داخل التنبيه
    venv\\Scripts\\python.exe scripts\\run_sniper.py --max-iterations 3  # فحص قصير
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import MetaTrader5 as mt5  # noqa: E402 — لتعديل SL الحي (TRADE_ACTION_SLTP) محلياً فقط
import pandas as pd  # noqa: E402

from src.config import settings  # noqa: E402
from src.execution.failsafe import KillSwitch, KillSwitchConfig  # noqa: E402
from src.execution.mt5_broker import MT5Broker  # noqa: E402
from src.execution.mt5_client import MT5Client  # noqa: E402
from src.monitoring.alerter import format_close_alert, format_open_alert, send_telegram  # noqa: E402
from src.monitoring.tracker import LiveTracker  # noqa: E402
from src.orchestrator import evaluate_pair  # noqa: E402
from src.strategies.indicators import core  # noqa: E402
from src.strategies.semi_auto_sniper import SemiAutoSniperStrategy  # noqa: E402

STRATEGY_KEY = "SNIPER"
MAGIC_SNIPER = 100_010  # محلي عمداً — راجع رأس الملف
TIMEFRAME = "M5"
DB_PATH = settings.results_dir / "sniper_trades.db"
CONTROL_PATH = _ROOT / "sniper_control.txt"
DIRECTION_PATH = _ROOT / "sniper_direction.txt"  # BOTH/BUY/SELL — يكتبه بوت التلغرام
MIN_TRAIL_IMPROVEMENT_POINTS = 3  # لا تعديل SL لتحسّن أقل من هذا (تفادي spam للوسيط)


def read_control() -> str:
    """ACTIVE (الافتراضي، وغياب الملف = ACTIVE) أو PAUSED — قراءة متسامحة مع الأخطاء."""
    try:
        content = CONTROL_PATH.read_text(encoding="utf-8").strip().upper()
        return "PAUSED" if content.startswith("PAUSED") else "ACTIVE"
    except FileNotFoundError:
        return "ACTIVE"
    except Exception as exc:  # noqa: BLE001 — ملف تحكم معطوب يجب ألا يُسقط الخدمة
        print(f"[control] تعذّرت قراءة {CONTROL_PATH.name} ({exc}) — اعتُبر ACTIVE")
        return "ACTIVE"


def read_direction() -> str:
    """BOTH (افتراضي/غياب الملف) أو BUY أو SELL — يقيّد اتجاه فتح الصفقات."""
    try:
        content = DIRECTION_PATH.read_text(encoding="utf-8").strip().upper()
        return content if content in ("BUY", "SELL", "BOTH") else "BOTH"
    except FileNotFoundError:
        return "BOTH"
    except Exception:  # noqa: BLE001
        return "BOTH"


def _modify_sl(symbol: str, ticket: int, new_sl: float, tp: float) -> bool:
    """تعديل وقف مركز مفتوح (TRADE_ACTION_SLTP) — محلي هنا، mt5_broker.py محظور اللمس."""
    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": ticket,
        "symbol": symbol,
        "sl": new_sl,
        "tp": tp,
    }
    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        code = getattr(result, "retcode", "None")
        print(f"[trail] رفض تعديل SL للتذكرة {ticket}: retcode={code}")
        return False
    return True


def _trail_open_positions(broker: MT5Broker, symbol: str, df: pd.DataFrame, trail_mult: float, point: float) -> None:
    """ملاحقة Chandelier حية عديمة الحالة — تُعاد من بيانات السوق كل دورة (آمنة لإعادة التشغيل).

    ⚠ تعمل حتى في وضع PAUSED — حماية المفتوح لا تتوقف أبداً (مواصفة "نَم مطمئناً").
    """
    atr_last = core.atr(df["high"], df["low"], df["close"], 14).iloc[-1]
    if pd.isna(atr_last):
        return
    for pos in broker.open_positions(magic=MAGIC_SNIPER):
        entry_time = pd.Timestamp(pos.time, unit="s", tz="UTC")  # بنفس اتفاقية تسمية الشموع
        window = df[df.index >= entry_time.floor("5min")]
        if window.empty:
            continue
        if pos.type == mt5.POSITION_TYPE_BUY:
            new_sl = float(window["high"].max() - trail_mult * atr_last)
            improved = new_sl > pos.sl + MIN_TRAIL_IMPROVEMENT_POINTS * point
        else:
            new_sl = float(window["low"].min() + trail_mult * atr_last)
            improved = (pos.sl == 0.0) or (new_sl < pos.sl - MIN_TRAIL_IMPROVEMENT_POINTS * point)
        if improved:
            if _modify_sl(symbol, pos.ticket, new_sl, pos.tp):
                print(f"[trail] تذكرة {pos.ticket}: SL ⟵ {new_sl:.5g} (ratchet)")


def main() -> None:
    parser = argparse.ArgumentParser(description="القنّاص شبه الآلي — فتح + ملاحقة + تنبيه؛ الإغلاق يدوي")
    parser.add_argument("--symbol", default="XAUUSD.sd")
    parser.add_argument("--live", action="store_true", help="يرسل أوامر فعلية (افتراضياً dry-run)")
    parser.add_argument("--with-sentiment", action="store_true",
                        help="يرفق قراءة DeepSeek السعرية بنص التنبيه (استشاري — لا يحجب)")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--max-iterations", type=int, default=0)
    # ── مقابض التردد (لضبط عدد الصفقات — راجع تحليل الكثافة) ──
    parser.add_argument("--pivot-len", type=int, default=None, help="طول المحور (أصغر=تردد أعلى؛ افتراضي 5)")
    parser.add_argument("--min-rr", type=float, default=None, help="أدنى مكافأة/مخاطرة (0=بلا فلتر)")
    parser.add_argument("--no-regime", action="store_true", help="تعطيل فلتر قفزة ATR (وضع الفوضى)")
    parser.add_argument("--no-trend", action="store_true",
                        help="تعطيل فلتر اتجاه H1+M15 كلياً — تداول كل محور بالاتجاهين (أقصى تردد/إجهاد)")
    args = parser.parse_args()
    dry_run = not args.live
    symbol = args.symbol

    # بناء تجاوزات المعاملات من الأعلام (غير المذكورة تبقى على افتراضي الاستراتيجية)
    overrides: dict = {}
    if args.pivot_len is not None:
        overrides["pivot_len"] = args.pivot_len
    if args.min_rr is not None:
        overrides["min_rr"] = args.min_rr
    if args.no_regime:
        overrides["use_regime_filter"] = False
    if args.no_trend:
        overrides["use_mtf_trend"] = False

    tracker = LiveTracker(DB_PATH)
    strategy = SemiAutoSniperStrategy(overrides)
    trail_mult = strategy.params["trail_atr_mult"]
    if overrides:
        print(f"[params] تجاوزات: {overrides}")

    ai_client = None
    if args.with_sentiment:
        from src.ai_engine.deepseek_client import DeepSeekClient
        from src.ai_engine.sentiment import classify_move_price_only
        ai_client = DeepSeekClient()

    ks_config = KillSwitchConfig(
        max_daily_loss_pct=settings.max_daily_loss,
        max_total_drawdown_pct=settings.max_drawdown,
        max_consecutive_losses=settings.max_consecutive_losses,
        max_open_positions=1,
    )
    ks_key = f"kill_switch:{STRATEGY_KEY}:{symbol}"
    bar_key = f"last_bar:{STRATEGY_KEY}:{symbol}"

    if not CONTROL_PATH.exists():
        CONTROL_PATH.write_text("ACTIVE\n", encoding="utf-8")

    print(f"[start] {STRATEGY_KEY}/{symbol} {TIMEFRAME}  dry_run={dry_run} "
          f"sentiment={args.with_sentiment}  magic={MAGIC_SNIPER}  control={CONTROL_PATH.name}  db={DB_PATH}")
    if not dry_run:
        print("[live] تحذير: سيفتح صفقات فعلية على الحساب المتّصل (الإغلاق التقديري لك).")

    iteration = 0
    ks_was_triggered = False
    last_control = read_control()
    print(f"[control] الحالة الابتدائية: {last_control}")

    try:
        with MT5Client() as client:
            broker = MT5Broker(client)
            spec = client.symbol_spec(symbol)
            account = client.account_summary()
            raw_ks = tracker.get_state(ks_key)
            kill_switch = (
                KillSwitch.from_dict(ks_config, json.loads(raw_ks)) if raw_ks
                else KillSwitch(ks_config, initial_equity=account["equity"])
            )

            while True:
                iteration += 1
                try:
                    control = read_control()
                    if control != last_control:
                        send_telegram(f"🎛 قنّاص {symbol}: الحالة ⟵ <b>{control}</b>"
                                      + (" — لا فتح جديد، الملاحقة مستمرة لحماية المفتوح." if control == "PAUSED" else " — استئناف البحث عن الفرص."))
                        print(f"[control] تحوّل الحالة: {last_control} ⟵ {control}")
                        last_control = control

                    account = client.account_summary()
                    closed = tracker.reconcile(broker.position_deals, kill_switch)
                    for ticket in closed or []:
                        deals = broker.position_deals(ticket)
                        pnl = sum(d.get("profit", 0.0) for d in deals if d.get("entry") in (1, 3)) or None
                        send_telegram(format_close_alert(ticket, symbol, pnl, "SL/TP/يدوي — راجع MT5"))
                        print(f"[reconcile] أُغلقت تذكرة {ticket} (pnl={pnl})")
                    kill_switch.on_equity_update(account["equity"])
                    tracker.set_state(ks_key, json.dumps(kill_switch.to_dict()))

                    if kill_switch.state.triggered and not ks_was_triggered:
                        ks_was_triggered = True
                        send_telegram(f"🛑 <b>قنّاص {symbol}: kill switch مُطلَق</b> — {kill_switch.state.reason}")

                    end = datetime.now(timezone.utc)
                    # مدى واسع: EMA200 على H1 المُعاد تجميعه يحتاج ≥200 ساعة ≈ 9 أيام تداول —
                    # 20 يوماً تقويمياً تضمن إحماءً مريحاً مع عطل نهايات الأسبوع.
                    start = end - timedelta(days=20)
                    df = client.copy_rates(symbol, TIMEFRAME, start, end + timedelta(hours=12))
                    df = df.iloc[:-1]  # إسقاط الشمعة قيد التكوين — عقد evaluate_pair
                    last_bar_time = df.index[-1].isoformat()

                    # الملاحقة أولاً ودائماً — حتى في PAUSED (حماية المفتوح لا تتوقف)
                    if not dry_run:
                        _trail_open_positions(broker, symbol, df, trail_mult, spec.point)

                    if control == "PAUSED":
                        if iteration % 20 == 0:
                            print(f"[{iteration}] PAUSED — لا بحث عن فرص؛ الملاحقة/التسوية مستمرتان.")
                    elif tracker.get_state(bar_key) == last_bar_time:
                        if iteration % 20 == 0:
                            print(f"[{iteration}] لا شمعة جديدة (آخر مُعالَجة: {last_bar_time})")
                    else:
                        open_now = broker.open_positions(magic=MAGIC_SNIPER)
                        decision = evaluate_pair(
                            df, strategy, STRATEGY_KEY, symbol, spec,
                            account_balance=account["balance"],
                            risk_per_trade=settings.max_risk_per_trade,
                            kill_switch=kill_switch, current_open_count=len(open_now),
                            max_lots=settings.max_lot_size,
                        )
                        # فلتر الاتجاه (يتحكّم به بوت التلغرام عبر sniper_direction.txt)
                        direction_mode = read_direction()
                        if decision.would_open and (
                            (direction_mode == "BUY" and decision.direction == -1)
                            or (direction_mode == "SELL" and decision.direction == 1)
                        ):
                            decision.would_open = False
                            decision.reason += f"  [محجوب: وضع {direction_mode} فقط]"

                        print(f"[{last_bar_time}] dir={direction_mode} would_open={decision.would_open}  reason={decision.reason}")

                        if decision.would_open:
                            sentiment_note = ""
                            if ai_client is not None:
                                try:
                                    sig = classify_move_price_only(df, symbol, ai_client)
                                    sentiment_note = f"DeepSeek: {sig.direction} — {sig.rationale[:120]}"
                                except Exception as exc:  # noqa: BLE001 — استشاري، لا يعطّل
                                    sentiment_note = f"(تعذّرت قراءة المشاعر: {exc})"

                            if dry_run:
                                send_telegram(format_open_alert(
                                    symbol, decision.direction, decision.lots, decision.predicted_entry,
                                    decision.sl_price, decision.tp_price, decision.reason,
                                    dry_run=True, sentiment_note=sentiment_note,
                                ))
                            else:
                                result = broker.market_order(
                                    symbol=symbol, direction=decision.direction, volume=decision.lots,
                                    sl_price=decision.sl_price, tp_price=decision.tp_price,
                                    magic=MAGIC_SNIPER, comment="SNIPER semi-auto",
                                )
                                if result.success:
                                    tracker.record_open(
                                        ticket=result.ticket, strategy_key=STRATEGY_KEY, symbol=symbol,
                                        direction=decision.direction, lots=decision.lots,
                                        predicted_entry=decision.predicted_entry,
                                        predicted_sl=decision.sl_price, predicted_tp=decision.tp_price,
                                        actual_entry_price=result.fill_price,
                                    )
                                    send_telegram(format_open_alert(
                                        symbol, decision.direction, decision.lots, result.fill_price,
                                        decision.sl_price, decision.tp_price, decision.reason,
                                        dry_run=False, sentiment_note=sentiment_note,
                                    ))
                                    print(f"  [فُتحت] تذكرة {result.ticket} @ {result.fill_price}")
                                else:
                                    send_telegram(f"⚠ قنّاص {symbol}: فشل order_send — {result.comment}")
                                    print(f"  [فشل] {result.comment}")

                        tracker.set_state(bar_key, last_bar_time)

                except Exception:  # noqa: BLE001 — مرونة: الخطأ يُسجَّل والحلقة تستمر
                    print("[error] استثناء أثناء التكرار — يُسجَّل والحلقة تستمر:")
                    traceback.print_exc()

                if args.max_iterations and iteration >= args.max_iterations:
                    print(f"[stop] بلغ حدّ التكرارات ({args.max_iterations})")
                    break
                time.sleep(args.poll_seconds)

    except KeyboardInterrupt:
        print("\n[stop] أُوقف يدوياً (Ctrl+C).")


if __name__ == "__main__":
    main()
