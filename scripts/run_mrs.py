"""run_mrs — فحص أولي لحافة دخول MRS (بولينجر+RSI+ADX) على فوركس عرضي.

⚠ فحص Fixed R:R فقط (راجع رأس src/strategies/mrs.py) — لا هدف mean ديناميكي
   ولا وقف زمني بعد. الغاية: يستحقّ منطق الدخول بناء الهوكين الإضافيين أم لا؟

الاستخدام:
    venv\\Scripts\\python.exe scripts\\run_mrs.py [--symbol EURNOK] [--timeframe H1] [--months 12]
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

from src.backtesting.engine import BacktestConfig, BacktestEngine  # noqa: E402
from src.backtesting.metrics import compute_metrics  # noqa: E402
from src.execution.mt5_client import MT5Client  # noqa: E402
from src.strategies.mrs import MRSStrategy  # noqa: E402

SLIPPAGE_TICKS = 15
SL_FLOOR_POINTS = 250


def main() -> None:
    parser = argparse.ArgumentParser(description="MRS Fixed-R:R screen على فوركس عرضي")
    parser.add_argument("--symbol", default="EURNOK")
    parser.add_argument("--timeframe", default="H1")
    parser.add_argument("--months", type=int, default=12)
    parser.add_argument("--use-adx", action="store_true", default=True)
    parser.add_argument("--no-adx", dest="use_adx", action="store_false")
    args = parser.parse_args()

    with MT5Client() as client:
        spec = client.symbol_spec(args.symbol)
        print(
            f"[symbol] {spec.name}: point={spec.point} digits={spec.digits} "
            f"tick_size={spec.trade_tick_size} contract_size={spec.trade_contract_size} "
            f"spread_now={spec.spread}pt (${spec.spread_dollars:.5f})"
        )
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=30 * args.months)
        df = client.copy_rates(args.symbol, args.timeframe, start, end)
        print(f"[data] {len(df)} {args.timeframe} bars: {df.index[0]} .. {df.index[-1]}")

    params = {
        "bb_len": 20, "bb_mult": 2.0,
        "use_rsi": True, "rsi_len": 14, "rsi_long": 35.0, "rsi_short": 65.0,
        "use_adx": args.use_adx, "adx_len": 14, "adx_max": 25.0,
        "risk_mode": "atr", "atr_len": 14, "sl_coef": 1.8, "rr_ratio": 1.0,
        "sl_floor": SL_FLOOR_POINTS * spec.point,
        "use_session": False,
    }
    slippage_price = SLIPPAGE_TICKS * spec.point

    # نفس تصحيح تحجيم اللوت من جلسة SRB — فرق سعري خام فوركس بلا تحجيم يُصغّر pnl
    # دون العمولة، فيُشوّه القرار (راجع srb-v3-forex-result في الذاكرة).
    qty = 0.1
    contract_multiplier = spec.trade_contract_size

    print(f"\n[params] use_adx={args.use_adx} sl_floor=${params['sl_floor']:.5f} "
          f"slippage=${slippage_price:.5f} qty={qty} lot (contract_size={contract_multiplier})")

    print(f"\n=== MRS Fixed-R:R screen: {args.symbol} {args.timeframe} ===")
    for commission in (0.0, 0.30):
        strategy = MRSStrategy(params)
        cfg = BacktestConfig(
            initial_capital=10_000, qty=qty, contract_multiplier=contract_multiplier,
            commission_per_trade=commission, slippage_price=slippage_price,
            pessimistic_intrabar=True,
        )
        result = BacktestEngine(cfg).run(df, strategy)
        metrics = compute_metrics(result.trades_frame(), initial_capital=10_000)
        print(f"\n-- commission=${commission:.2f} --")
        print(metrics.summary())
        print(
            f"   fill models: unambiguous={result.unambiguous_count} "
            f"m1={result.used_m1_count} pessimistic_no_m1={result.pessimistic_count}"
        )

    print("\n[gate] PF >= 1.2 و MaxDD < 20% و >100 صفقة ⟵ يستحقّ بناء هدف mean الديناميكي ووقف زمني.")
    print("[reference] SRB v3 (استراتيجية ارتداد أخرى) على EURGBP: PF≈1.10 — مرجع مقارنة، ليس حكماً على MRS.")


if __name__ == "__main__":
    main()
