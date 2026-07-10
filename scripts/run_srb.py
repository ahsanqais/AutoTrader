"""run_srb — يشغّل SRB v3 على بيانات MT5 حقيقية لزوج فوركس عرضي.

الغرض (SRB_manual.md §7): إثبات أن SRB أداة سليمة على الرمز الصحيح — الذهب كان
الرمز الخطأ لمنطق الارتداد (PF≈1.09 على الحافة)، فوركس عرضي هو الاختبار الحقيقي.

الاستخدام:
    venv\\Scripts\\python.exe scripts\\run_srb.py [--symbol EURGBP] [--timeframe M15] [--months 12]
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
from src.strategies.srb import SRBv3Strategy  # noqa: E402

SLIPPAGE_TICKS = 15
SL_FLOOR_POINTS = 250


def main() -> None:
    parser = argparse.ArgumentParser(description="SRB v3 backtest على فوركس عرضي")
    parser.add_argument("--symbol", default="EURGBP")
    parser.add_argument("--timeframe", default="M15")
    parser.add_argument("--months", type=int, default=12)
    parser.add_argument("--use-trend", action="store_true", default=True)
    parser.add_argument("--no-trend", dest="use_trend", action="store_false")
    parser.add_argument("--use-pause", action="store_true", default=True)
    parser.add_argument("--no-pause", dest="use_pause", action="store_false")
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
        "pivot_len": 10, "minor_len": 3,
        "use_trend": args.use_trend,
        "x_mode": "atr", "x_atr_coef": 0.5,
        "use_pause": args.use_pause,
        "risk_mode": "atr", "atr_len": 14, "sl_coef": 1.5, "rr_ratio": 1.5,
        "sl_floor": SL_FLOOR_POINTS * spec.point,
        "use_session": False,
    }
    slippage_price = SLIPPAGE_TICKS * spec.point

    # معايرة الحجم: 0.1 لوت (mini lot) بمقياس MT5 الحقيقي (contract_size)، لا "1 وحدة" اعتباطية —
    # فرق سعري خام على فوركس (~0.0001-0.0025) بلا تحجيم لوت يُنتج pnl أصغر من العمولة نفسها،
    # فيقلب صفقات رابحة هامشياً إلى "خاسرة" بعد العمولة ويُشوّه توقّف النظام (regime pause).
    qty = 0.1
    contract_multiplier = spec.trade_contract_size

    print(f"\n[params] trend_filter={args.use_trend} regime_pause={args.use_pause} "
          f"sl_floor=${params['sl_floor']:.5f} slippage=${slippage_price:.5f} "
          f"qty={qty} lot (contract_size={contract_multiplier})")

    print(f"\n=== SRB v3 backtest: {args.symbol} {args.timeframe} ===")
    for commission in (0.0, 0.30):
        strategy = SRBv3Strategy(params)  # نسخة جديدة لكل تشغيلة — لا حالة متسرّبة بين الجولتين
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

    print("\n[reference] SRB_manual.md على XAUUSD: PF v3≈1.09 (على الحافة — الذهب يترند بقوة)")
    print("[gate] PF ≥ 1.2 و MaxDD < 20% هنا يعني: SRB سليمة، الذهب كان الرمز الخطأ فقط.")


if __name__ == "__main__":
    main()
