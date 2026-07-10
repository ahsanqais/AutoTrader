"""gate_zero — بوابة صفر: يشغّل MFS على بيانات MT5 الفعلية ويحضّر أرقاماً للمقارنة
   مع TradingView (Net Profit، Profit Factor، Max Drawdown، عدد الصفقات).

بدون اجتياز هذه المقارنة، كل رقم لاحق في المشروع مشكوك فيه (خطة المشروع، بوابة صفر).

الإعدادات مطابِقة لـ tools/first/settings.txt (القياس الذي أنتج PF=1.94 على TradingView):
    Manual · RSI OFF · EMA 50/200 · MACD 12/26/9 · Vol×1.3 · Risk ATR · فريم 1h

الاستخدام:
    venv\\Scripts\\python.exe scripts\\gate_zero.py [--months 12] [--use-m1]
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
from src.strategies.mfs import MFSStrategy  # noqa: E402

MFS_GATE_ZERO_PARAMS = {
    "use_rsi": False,
    "use_ma": True, "fast_len": 50, "slow_len": 200,
    "use_macd": True, "macd_fast": 12, "macd_slow": 26, "macd_sig": 9,
    "use_vol": True, "vol_len": 20, "vol_mult": 1.3,
    "use_sr": False,
    "risk_mode": "atr", "atr_len": 14, "sl_coef": 1.6, "rr_ratio": 1.75,
    "use_session": True, "session_start": "15:00", "session_end": "19:00",
    "session_tz": "Asia/Jerusalem", "close_eos": False,
}
SLIPPAGE_TICKS = 15   # مدمج في كود mfs_v2.pine (strategy(..., slippage=15))
SL_FLOOR_POINTS = 250  # floorPts الافتراضي في mfs_v2.pine


def main() -> None:
    parser = argparse.ArgumentParser(description="MFS gate-zero backtest vs TradingView")
    parser.add_argument("--symbol", default="XAUUSD.sd")  # الرمز القابل للتداول فعلياً — "XAUUSD" الخام trade_mode=0
    parser.add_argument("--timeframe", default="H1")
    parser.add_argument("--months", type=int, default=12)
    parser.add_argument("--use-m1", action="store_true", help="سحب M1 لحلّ ترتيب SL/TP بدقة (أبطأ)")
    args = parser.parse_args()

    with MT5Client() as client:
        spec = client.symbol_spec(args.symbol)
        print(
            f"[symbol] {spec.name}: point={spec.point} digits={spec.digits} "
            f"tick_size={spec.trade_tick_size} contract_size={spec.trade_contract_size} "
            f"spread_now={spec.spread}pt (${spec.spread_dollars:.4f})"
        )

        end = datetime.now(timezone.utc)
        start = end - timedelta(days=30 * args.months)
        df = client.copy_rates(args.symbol, args.timeframe, start, end)
        print(f"[data] {len(df)} {args.timeframe} bars: {df.index[0]} .. {df.index[-1]}")

        m1_df = None
        if args.use_m1:
            print("[data] pulling M1 for intrabar resolution (may take a while)...")
            m1_df = client.copy_rates(args.symbol, "M1", start, end)
            print(f"[data] {len(m1_df)} M1 bars pulled")

    params = dict(MFS_GATE_ZERO_PARAMS)
    params["sl_floor"] = SL_FLOOR_POINTS * spec.point  # بالدولار الصريح — لا "نقاط" (تفادي فخّ التِك)
    strategy = MFSStrategy(params)
    slippage_price = SLIPPAGE_TICKS * spec.point

    print(f"\n[params] sl_floor=${params['sl_floor']:.2f}  slippage=${slippage_price:.4f} "
          f"(={SLIPPAGE_TICKS}tick x point {spec.point})")
    print("[note] contract_multiplier=1.0 (يطابق قاعدة Pine 'qty=1 وحدة' الشائعة على فيود CFD "
          "— قد تختلف عن لوت MT5 القياسي 100oz. قارن Net Profit بحذر؛ PF/MaxDD/عدد الصفقات أوثق للمقارنة.)")

    print("\n=== Gate-zero: MFS backtest (Python) vs TradingView PF=1.94 ===")
    for commission in (0.0, 0.30):
        cfg = BacktestConfig(
            initial_capital=10_000, qty=1.0, contract_multiplier=1.0,
            commission_per_trade=commission, slippage_price=slippage_price,
            pessimistic_intrabar=True,
        )
        result = BacktestEngine(cfg).run(df, strategy, m1_df=m1_df)
        metrics = compute_metrics(result.trades_frame(), initial_capital=10_000)
        print(f"\n-- commission=${commission:.2f} --")
        print(metrics.summary())
        print(
            f"   fill models: unambiguous={result.unambiguous_count} "
            f"m1={result.used_m1_count} pessimistic_no_m1={result.pessimistic_count}"
        )

    print("\n[reference] TradingView (tools/first/settings.txt): PF=1.94 (Auto/Manual profile وفق المانيوال)")
    print("[gate] القبول: PF ضمن هامش معقول من 1.94 + عدد صفقات متقارب => الأمانة مثبتة.")
    print("[gate] إن انحرف الرقم بشدة: راجع نطاق التاريخ/الإعدادات الدقيقة المستخدمة على TradingView، "
          "أو فعّل --use-m1 لدقة أعلى في حسم SL/TP المتزامن.")


if __name__ == "__main__":
    main()
