"""run_dry — يشغّل orchestrator كاملاً (ميكانيكي + فيتو AI اختياري) على بيانات MT5
حقيقية، دائماً dry-run (لا يرسل أوامر فعلية بغضّ النظر عن --live).

الاستخدام:
    venv\\Scripts\\python.exe scripts\\run_dry.py               # ميكانيكي فقط
    venv\\Scripts\\python.exe scripts\\run_dry.py --with-ai      # + سياق DeepSeek كفيتو
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# طرفية ويندوز الافتراضية غالباً cp1252/cp437 — لا تدعم النصوص العربية وتُسقِط
# السكربت عند أول print. راجع نفس الإصلاح في scripts/run_live.py.
if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.ai_engine.calendar import load_manual_calendar  # noqa: E402
from src.ai_engine.context import build_market_context  # noqa: E402
from src.ai_engine.deepseek_client import DeepSeekClient  # noqa: E402
from src.config import settings  # noqa: E402
from src.execution.failsafe import KillSwitch, KillSwitchConfig  # noqa: E402
from src.execution.mt5_broker import MT5Broker  # noqa: E402
from src.execution.mt5_client import MT5Client  # noqa: E402
from src.orchestrator import apply_ai_veto, evaluate_pair, execute_decision  # noqa: E402
from src.strategies.registry import build_strategy, deployable_pairs, load_strategies  # noqa: E402

CALENDAR_PATH = Path(__file__).resolve().parent.parent / "config" / "economic_calendar.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="orchestrator dry-run على بيانات MT5 حقيقية")
    parser.add_argument("--with-ai", action="store_true", help="يبني سياق DeepSeek ويطبّقه كفيتو")
    args = parser.parse_args()

    pairs = deployable_pairs()
    print(f"[registry] أزواج جاهزة للتشغيل (verdict=accept): {pairs}")
    if not pairs:
        print("[abort] لا أزواج جاهزة — راجع config/strategies.yaml")
        return

    strategies = load_strategies()
    ai_client = DeepSeekClient() if args.with_ai else None
    calendar_events = load_manual_calendar(CALENDAR_PATH) if args.with_ai else []

    with MT5Client() as client:
        account = client.account_summary()
        print(f"[account] equity={account['equity']} balance={account['balance']}")
        broker = MT5Broker(client)

        for strategy_key, symbol in pairs:
            entry = strategies[strategy_key]
            spec = client.symbol_spec(symbol)
            strategy = build_strategy(entry)

            end = datetime.now(timezone.utc)
            start = end - timedelta(days=90)  # كافٍ لإحماء EMA200 على H1
            df = client.copy_rates(symbol, entry.timeframe, start, end)
            print(f"\n[{strategy_key}/{symbol}] {len(df)} {entry.timeframe} bars, "
                  f"آخر شمعة مُغلقة: {df.index[-1]}")

            ks = KillSwitch(KillSwitchConfig(), initial_equity=account["equity"])
            open_now = broker.open_positions()  # كل الصفقات المفتوحة على الحساب (أي magic)

            decision = evaluate_pair(
                df, strategy, strategy_key, symbol, spec,
                account_balance=account["balance"], risk_per_trade=0.02,
                kill_switch=ks, current_open_count=len(open_now),
                max_lots=settings.max_lot_size,
            )

            if args.with_ai:
                # سياق AI بطيء عمداً — يُبنى مرة هنا من بيانات يومية، لا كل شمعة إشارة.
                daily_start = end - timedelta(days=180)
                df_daily = client.copy_rates(symbol, "D1", daily_start, end)
                context = build_market_context(df_daily, symbol, ai_client, calendar_events)
                print(f"  [AI context] trend={context.trend_regime} vol={context.volatility_regime} "
                      f"bias={context.directional_bias} event_risk={context.event_risk_high}")
                print(f"  [AI reasoning] {context.reasoning}")
                decision = apply_ai_veto(decision, context)

            decision = execute_decision(decision, broker, dry_run=True)

            print(f"  raw_signal={decision.raw_signal}  would_open={decision.would_open}")
            print(f"  reason: {decision.reason}")
            if decision.would_open:
                print(f"  direction={decision.direction}  lots={decision.lots}  "
                      f"sl={decision.sl_price}  tp={decision.tp_price}")


if __name__ == "__main__":
    main()
