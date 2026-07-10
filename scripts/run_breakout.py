"""run_breakout — فحص أولي لحافة دخول Breakout (Donchian+ATR) من تصدير TradingView CSV.

⚠ فحص Fixed R:R فقط (راجع رأس src/strategies/breakout.py) — لا trailing stop بعد.
⚠ لا مرجع Pine/TradingView سابق لهذه الاستراتيجية (بوابة صفر لا تنطبق) — الحكم عبر
   بوابات §2.1 وحدها: PF>=1.2, MaxDD<20%, >100 صفقة، متانة جوار ±20%.

الاستخدام:
    venv\\Scripts\\python.exe scripts\\run_breakout.py --csv "C:\\...\\OANDA_USDCAD, 60_xxxxx.csv" --point 0.00001
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.backtesting.csv_loader import load_tradingview_csv  # noqa: E402
from src.backtesting.engine import BacktestConfig, BacktestEngine  # noqa: E402
from src.backtesting.metrics import compute_metrics  # noqa: E402
from src.config import settings  # noqa: E402
from src.strategies.breakout import BreakoutStrategy  # noqa: E402

SLIPPAGE_TICKS = 15
SL_FLOOR_POINTS = 250
MIN_TRADES_FOR_VERDICT = settings.min_trades_for_judgment
MIN_MONTHS_FOR_VERDICT = settings.min_months_for_judgment


def main() -> None:
    parser = argparse.ArgumentParser(description="Breakout Fixed-R:R screen من CSV TradingView")
    parser.add_argument("--csv", required=True, help="مسار ملف CSV المُصدَّر من TradingView")
    parser.add_argument("--point", type=float, required=True, help="حجم النقطة (mintick) — من مواصفات الرمز")
    parser.add_argument("--contract-multiplier", type=float, default=100_000.0,
                         help="$ لكل وحدة سعر لكل 1.0 qty (100000 لفوركس قياسي، 100 لِـXAUUSD)")
    parser.add_argument("--donchian-len", type=int, default=20)
    parser.add_argument("--use-atr-confirm", action="store_true", default=True)
    parser.add_argument("--no-atr-confirm", dest="use_atr_confirm", action="store_false")
    parser.add_argument("--use-trend-filter", action="store_true", default=False)
    args = parser.parse_args()

    df = load_tradingview_csv(args.csv)
    span_days = (df.index[-1] - df.index[0]).total_seconds() / 86400
    print(f"[data] {args.csv}")
    print(f"[data] {len(df)} bars: {df.index[0]} .. {df.index[-1]}  ({span_days:.1f} يوم)")
    if span_days < MIN_MONTHS_FOR_VERDICT * 30:
        print(
            f"[warn] المدى ({span_days:.1f} يوم) أقل من عتبة الحكم "
            f"({MIN_MONTHS_FOR_VERDICT * 30:.0f} يوم ≈ {MIN_MONTHS_FOR_VERDICT} أشهر) — "
            f"أي PF هنا فحص بنيوي فقط، ليس حكماً نهائياً (دستور §2.1)."
        )

    params = {
        "donchian_len": args.donchian_len,
        "use_atr_confirm": args.use_atr_confirm, "atr_confirm_mult": 0.5,
        "use_trend_filter": args.use_trend_filter, "trend_ema_len": 200,
        "use_vol": False,
        "risk_mode": "atr", "atr_len": 14, "sl_coef": 2.0, "rr_ratio": 1.5,
        "sl_floor": SL_FLOOR_POINTS * args.point,
        "use_session": False,
    }
    slippage_price = SLIPPAGE_TICKS * args.point
    qty = 0.1  # نفس تصحيح تحجيم اللوت من جلسة SRB/MRS — راجع الذاكرة

    print(f"\n[params] donchian_len={args.donchian_len} atr_confirm={args.use_atr_confirm} "
          f"trend_filter={args.use_trend_filter} sl_floor=${params['sl_floor']:.5f} "
          f"slippage=${slippage_price:.5f} qty={qty} lot")

    print(f"\n=== Breakout Fixed-R:R screen: {Path(args.csv).name} ===")
    for commission in (0.0, 0.30):
        strategy = BreakoutStrategy(params)
        cfg = BacktestConfig(
            initial_capital=10_000, qty=qty, contract_multiplier=args.contract_multiplier,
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
        if metrics.num_trades < MIN_TRADES_FOR_VERDICT:
            print(f"   [warn] {metrics.num_trades} صفقة < عتبة {MIN_TRADES_FOR_VERDICT} — عيّنة صغيرة، لا حكم.")

    print("\n[gate] PF>=1.2 و MaxDD<20% و >100 صفقة و>=6 أشهر ⟵ يستحقّ فحص متانة الجوار عبر optimize.py.")


if __name__ == "__main__":
    main()
