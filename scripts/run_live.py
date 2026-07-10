"""run_live — حلقة تشغيل مستمرة، آمنة لإعادة التشغيل (المرحلة 5: الاختبار المستقبلي).

⚠ الافتراضي dry_run=True (وضع آمن). لتنفيذ أوامر فعلية على الحساب المتّصل: --live
   (اختبار مستقبلي حقيقي يعني تنفيذاً فعلياً على Demo — بلا ذلك لا تُجمَع أي بيانات).
⚠ سياق AI (--with-ai) يُبنى مرة كل --ai-refresh-hours (افتراضي 12) لا كل شمعة —
   استدعاء DeepSeek بطيء/مكلف بالتصميم (دستور المرحلة 3، src/ai_engine/context.py).
⚠ آمنة لإعادة التشغيل: آخر شمعة مُعالَجة وحالة kill switch تُحفظان في SQLite
   (src/monitoring/tracker.py) لا الذاكرة — إعادة تشغيل الجهاز أثناء اختبار يمتدّ
   أشهر أمر متوقَّع، لا استثناء. الحماية من أمر مزدوج بعد إعادة تشغيل لا تعتمد على
   توقيت الحفظ فقط، بل على أن current_open_count يُقرأ من MT5 الحقيقي في كل
   تكرار (لا من الذاكرة) — فصفقة فُتحت قبل انقطاع تمنع أمراً مزدوجاً تلقائياً
   (max_open_positions=1 من config/كل الاستراتيجيات الحالية).

الاستخدام:
    venv\\Scripts\\python.exe scripts\\run_live.py                       # dry-run, بلا AI
    venv\\Scripts\\python.exe scripts\\run_live.py --with-ai             # dry-run + فيتو AI
    venv\\Scripts\\python.exe scripts\\run_live.py --live --with-ai      # تنفيذ فعلي (Demo)
    venv\\Scripts\\python.exe scripts\\run_live.py --max-iterations 3    # اختبار قصير، لا حلقة أبدية
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# خدمة تعمل بلا مراقبة لأشهر — يجب ألا يُسقِطها ترميز طرفية غير UTF-8 (شائع على
# Windows: cp1252/cp437 لا يدعمان النصوص العربية) عند طباعة سبب قرار أو خطأ.
if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.ai_engine.calendar import load_manual_calendar  # noqa: E402
from src.ai_engine.context import MarketContext, build_market_context  # noqa: E402
from src.ai_engine.deepseek_client import DeepSeekClient  # noqa: E402
from src.config import settings  # noqa: E402
from src.execution.failsafe import KillSwitch, KillSwitchConfig  # noqa: E402
from src.execution.mt5_broker import MAGIC_NUMBERS, MT5Broker  # noqa: E402
from src.execution.mt5_client import MT5Client  # noqa: E402
from src.monitoring.tracker import LiveTracker, deviation_warning  # noqa: E402
from src.orchestrator import apply_ai_veto, evaluate_pair, execute_decision  # noqa: E402
from src.strategies.registry import build_strategy, load_strategies  # noqa: E402

STRATEGY_KEY = "MFS"
SYMBOL = "XAUUSD.sd"
CALENDAR_PATH = Path(__file__).resolve().parent.parent / "config" / "economic_calendar.yaml"
DB_PATH = settings.results_dir / "live_trades.db"
KILL_SWITCH_STATE_KEY = f"kill_switch:{STRATEGY_KEY}:{SYMBOL}"
LAST_BAR_STATE_KEY = f"last_bar:{STRATEGY_KEY}:{SYMBOL}"


def _load_kill_switch(tracker: LiveTracker, config: KillSwitchConfig, current_equity: float) -> KillSwitch:
    raw = tracker.get_state(KILL_SWITCH_STATE_KEY)
    if raw is None:
        return KillSwitch(config, initial_equity=current_equity)
    return KillSwitch.from_dict(config, json.loads(raw))


def _save_kill_switch(tracker: LiveTracker, kill_switch: KillSwitch) -> None:
    tracker.set_state(KILL_SWITCH_STATE_KEY, json.dumps(kill_switch.to_dict()))


def main() -> None:
    parser = argparse.ArgumentParser(description="حلقة تشغيل مستمرة — المرحلة 5 (forward testing)")
    parser.add_argument("--live", action="store_true", help="يرسل أوامر فعلية (افتراضياً dry-run)")
    parser.add_argument("--with-ai", action="store_true", help="يبني سياق DeepSeek ويطبّقه كفيتو")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--ai-refresh-hours", type=float, default=12.0)
    parser.add_argument(
        "--max-iterations", type=int, default=0,
        help="0=بلا حدّ (خدمة مستمرة). استخدم رقماً صغيراً لاختبار قصير فقط.",
    )
    args = parser.parse_args()
    dry_run = not args.live

    tracker = LiveTracker(DB_PATH)
    strategies = load_strategies()
    entry = strategies[STRATEGY_KEY]
    strategy = build_strategy(entry)
    # مرجع الباكتست من config/strategies.yaml (gate_zero) لا رقم ثابت مكرَّر —
    # لو أُعيد قياس البوابة لاحقاً يتحدّث هنا تلقائياً بلا لمس هذا الملف.
    reference_pf = entry.raw.get("gate_zero", {}).get("python_pf_at_max_lookback")

    ai_client = DeepSeekClient() if args.with_ai else None
    calendar_events = load_manual_calendar(CALENDAR_PATH) if args.with_ai else []
    cached_context: MarketContext | None = None
    context_built_at: datetime | None = None

    ks_config = KillSwitchConfig(
        max_daily_loss_pct=settings.max_daily_loss,
        max_total_drawdown_pct=settings.max_drawdown,
        max_consecutive_losses=settings.max_consecutive_losses,
        max_open_positions=1,
    )

    print(f"[start] {STRATEGY_KEY}/{SYMBOL}  dry_run={dry_run}  with_ai={args.with_ai}  "
          f"poll={args.poll_seconds}s  db={DB_PATH}")
    if not dry_run:
        print("[live] تحذير: سيُرسل أوامر فعلية على الحساب المتّصل.")

    iteration = 0
    try:
        with MT5Client() as client:
            broker = MT5Broker(client)
            spec = client.symbol_spec(SYMBOL)
            magic = MAGIC_NUMBERS[STRATEGY_KEY]

            account = client.account_summary()
            kill_switch = _load_kill_switch(tracker, ks_config, account["equity"])
            _save_kill_switch(tracker, kill_switch)

            while True:
                iteration += 1
                try:
                    account = client.account_summary()

                    closed = tracker.reconcile(broker.position_deals, kill_switch)
                    if closed:
                        print(f"[reconcile] أُغلقت {len(closed)} صفقة فعلياً على الوسيط: {closed}")
                    _save_kill_switch(tracker, kill_switch)

                    kill_switch.on_equity_update(account["equity"])
                    _save_kill_switch(tracker, kill_switch)

                    if kill_switch.state.triggered:
                        print(f"[kill-switch] مُطلَق: {kill_switch.state.reason} — لا تقييم إشارات جديدة.")

                    end = datetime.now(timezone.utc)
                    start = end - timedelta(days=90)  # كافٍ لإحماء EMA200 على H1
                    # ساعة خادم MT5 تسبق UTC الحقيقي (+3h مقاسة تجريبياً 2026-07-08، راجع الذاكرة):
                    # طلب المدى حتى "الآن UTC" كان يُخفي أحدث الشموع (طوابعها بتوقيت الخادم الأعلى)
                    # فتتأخر الأوامر ~ساعتين عن دلالات الباكتست. الهامش الأمامي يكشفها كلها، ثم
                    # نُسقط الشمعة قيد التكوين صراحة — evaluate_pair يشترط "آخر شمعة مُغلقة" نصاً.
                    df = client.copy_rates(SYMBOL, entry.timeframe, start, end + timedelta(hours=12))
                    df = df.iloc[:-1]  # إسقاط الشمعة قيد التكوين (أثناء توقف السوق: تُسقط شمعة مغلقة
                    #                    قديمة عولجت أصلاً — dedup أدناه يجعلها لا-عملية، بلا ضرر)
                    last_bar_time = df.index[-1].isoformat()
                    already_processed = tracker.get_state(LAST_BAR_STATE_KEY)

                    if already_processed == last_bar_time:
                        print(f"[{iteration}] لا شمعة جديدة (آخر شمعة مُعالَجة: {last_bar_time})")
                    else:
                        open_now = broker.open_positions(magic=magic)
                        decision = evaluate_pair(
                            df, strategy, STRATEGY_KEY, SYMBOL, spec,
                            account_balance=account["balance"], risk_per_trade=settings.max_risk_per_trade,
                            kill_switch=kill_switch, current_open_count=len(open_now),
                            max_lots=settings.max_lot_size,
                        )

                        if args.with_ai:
                            stale = (
                                cached_context is None or context_built_at is None
                                or (end - context_built_at) > timedelta(hours=args.ai_refresh_hours)
                            )
                            if stale:
                                daily_start = end - timedelta(days=180)
                                df_daily = client.copy_rates(SYMBOL, "D1", daily_start, end)
                                cached_context = build_market_context(
                                    df_daily, SYMBOL, ai_client, calendar_events
                                )
                                context_built_at = end
                                print(f"[ai] سياق جديد: trend={cached_context.trend_regime} "
                                      f"bias={cached_context.directional_bias} "
                                      f"event_risk={cached_context.event_risk_high}")
                            decision = apply_ai_veto(decision, cached_context)

                        decision = execute_decision(decision, broker, dry_run=dry_run)
                        print(f"[{last_bar_time}] would_open={decision.would_open}  reason={decision.reason}")

                        # ثغرة معروفة (احتمال منخفض، غير مُعالَجة عمداً): إن انهارت العملية
                        # *بعد* نجاح order_send هنا لكن *قبل* record_open أدناه، والمركز فُتح
                        # وأُغلق بالكامل أثناء التعطّل — تبقى تلك الصفقة غائبة عن السجل للأبد
                        # (لا تذكرة محفوظة لتُسوّى لاحقاً). تقوية اختيارية لاحقاً: عند بدء
                        # التشغيل، مسح المراكز المفتوحة الحقيقية بنفس magic غير المسجَّلة محلياً.
                        if (
                            decision.would_open
                            and decision.order_result is not None
                            and decision.order_result.success
                        ):
                            tracker.record_open(
                                ticket=decision.order_result.ticket, strategy_key=STRATEGY_KEY, symbol=SYMBOL,
                                direction=decision.direction, lots=decision.lots,
                                predicted_entry=decision.predicted_entry, predicted_sl=decision.sl_price,
                                predicted_tp=decision.tp_price, actual_entry_price=decision.order_result.fill_price,
                            )
                            print(f"  [tracker] سُجِّلت صفقة — تذكرة {decision.order_result.ticket}")

                        # يُحفَظ بعد اكتمال الدورة كاملة (لا قبلها): إن انهارت العملية أثناء
                        # AI/التنفيذ، إعادة التشغيل تعيد تقييم نفس الشمعة بأمان — راجع تحذير الملف أعلاه.
                        tracker.set_state(LAST_BAR_STATE_KEY, last_bar_time)

                    if iteration % 20 == 0:
                        live_metrics = tracker.compute_live_metrics(account["balance"], strategy_key=STRATEGY_KEY)
                        if live_metrics.num_trades > 0:
                            print(f"[metrics] {live_metrics.summary()}")
                            if reference_pf is not None:
                                warning = deviation_warning(live_metrics, reference_pf)
                                if warning:
                                    print(warning)

                except Exception:
                    print("[error] استثناء أثناء التكرار — يُسجَّل والحلقة تستمر:")
                    traceback.print_exc()

                if args.max_iterations and iteration >= args.max_iterations:
                    print(f"[stop] بلغ الحدّ الأقصى للتكرارات ({args.max_iterations})")
                    break

                time.sleep(args.poll_seconds)

    except KeyboardInterrupt:
        print("\n[stop] أُوقِف يدوياً (Ctrl+C).")


if __name__ == "__main__":
    main()
