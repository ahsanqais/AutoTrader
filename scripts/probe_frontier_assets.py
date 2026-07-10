"""probe_frontier_assets — جدوى الأصول الجديدة (جولة الحدود، خطة 2026-07-08). قراءة فقط.

يقيس لكل مرشّح: عمق H1/H4 الفعلي، السبريد الحي (عدة قراءات متباعدة)، السواب ووضعه
(swap_mode) محوَّلاً لوحدات سعر، وساعات الانقطاع اليومي (لتثبيت مرساة OND من غياب
الشموع، لا من افتراض). **قصّ القائمة هنا بمعايير غير شرطية فقط** (عمق/تكلفة) —
قبل حساب أي عائد شرطي، حفاظاً على نظافة التسجيل المسبق.

معايير الاستبعاد المُعلنة (من الخطة): عمق H1 < 3 سنوات، أو تكلفة شاذة
(hurdle > 25% من ATR(100) على H1 — صفقة لا يمكن أن تربح بعد تكاليفها بنيوياً).
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import MetaTrader5 as mt5  # noqa: E402

from src.execution.mt5_client import MT5Client, MT5ConnectionError  # noqa: E402
from src.strategies.indicators import core  # noqa: E402

REPORT_PATH = Path(__file__).resolve().parent.parent / "frontier_feasibility.md"

# قوائم الخطة كما سُجِّلت (ترتيب أولوية معلن مسبقاً)
IRF_CANDIDATES = ["US500Roll", "UT100Roll", "US30Roll", "USOILRoll", "BTCUSD.lv", "DE40Roll"]
OND_CANDIDATES = ["US500Roll", "US30Roll", "UT100Roll"]
SPREAD_SAMPLES = 6
SPREAD_SAMPLE_GAP_S = 2.0
QTY_COMMISSION = 0.30  # نفس معايرة المشروع

_STAGED_STARTS = [
    datetime(2005, 1, 1, tzinfo=timezone.utc),
    datetime(2015, 1, 1, tzinfo=timezone.utc),
    datetime(2020, 9, 1, tzinfo=timezone.utc),
    datetime(2023, 1, 1, tzinfo=timezone.utc),
    datetime(2024, 7, 1, tzinfo=timezone.utc),
]


def deepest_pull(client: MT5Client, symbol: str, tf: str, now: datetime):
    for start in _STAGED_STARTS:
        try:
            return client.copy_rates(symbol, tf, start, now)
        except MT5ConnectionError:
            continue
    return None


def swap_to_price_units(info) -> tuple[float, str]:
    """يحوّل swap_long إلى وحدات سعر لليلة واحدة لكل 1.0 لوت — حسب swap_mode.

    الوضعان الشائعان: 1 = نقاط (× point)، 2/5/6 = عملة لكل لوت (÷ contract_size).
    غير المعروف يُعاد كـ nan مع الوضع للخام — لا تخمين صامت.
    """
    mode = info.swap_mode
    if mode == 0:
        return 0.0, "disabled"
    if mode == 1:
        return abs(info.swap_long) * info.point, f"points(mode=1)"
    if mode in (2, 5, 6):
        return abs(info.swap_long) / info.trade_contract_size, f"currency/lot(mode={mode})"
    return float("nan"), f"UNKNOWN(mode={mode}) raw_swap_long={info.swap_long}"


def main() -> None:
    now = datetime.now(timezone.utc)
    lines = [
        "# جدوى الأصول الجديدة — جولة الحدود (Frontier)\n\n",
        f"تم القياس: {now.isoformat()} UTC. معايير الاستبعاد (غير شرطية، معلنة مسبقاً): "
        "عمق H1 < 3y، أو hurdle > 25% من ATR(100)@H1.\n\n",
    ]
    feasible_irf: list[str] = []
    anchors: dict[str, dict] = {}

    with MT5Client() as client:
        for sym in IRF_CANDIDATES:
            print(f"\n=== {sym} ===")
            if not mt5.symbol_select(sym, True):
                lines.append(f"## {sym}: ❌ تعذّر التفعيل\n\n")
                continue
            time.sleep(1.0)
            info = mt5.symbol_info(sym)

            spreads = []
            for _ in range(SPREAD_SAMPLES):
                tick = mt5.symbol_info_tick(sym)
                if tick and tick.ask > 0 and tick.bid > 0:
                    spreads.append(tick.ask - tick.bid)
                time.sleep(SPREAD_SAMPLE_GAP_S)
            spread_price = float(sorted(spreads)[len(spreads) // 2]) if spreads else float("nan")

            df_h1 = deepest_pull(client, sym, "H1", now)
            df_h4 = deepest_pull(client, sym, "H4", now)
            if df_h1 is None:
                lines.append(f"## {sym}: ❌ لا بيانات H1\n\n")
                continue
            years_h1 = (df_h1.index[-1] - df_h1.index[0]).days / 365.25
            years_h4 = (df_h4.index[-1] - df_h4.index[0]).days / 365.25 if df_h4 is not None else 0.0

            atr100 = core.atr(df_h1["high"], df_h1["low"], df_h1["close"], 14)
            atr_typical = float(core.sma(atr100, 100).iloc[-500:].median())

            swap_price, swap_desc = swap_to_price_units(info)
            hurdle = 2 * (spread_price + 15 * info.point) + QTY_COMMISSION / (info.volume_min * info.trade_contract_size)
            hurdle_pct_atr = 100 * hurdle / atr_typical if atr_typical > 0 else float("nan")

            # ساعات غياب الشموع (الانقطاع اليومي) — من البيانات لا الافتراض
            hours_present = set(df_h1.index[-2000:].hour)
            missing_hours = sorted(set(range(24)) - hours_present)

            ok_depth = years_h1 >= 3.0
            ok_cost = hurdle_pct_atr <= 25.0
            verdict = "✅ مؤهَّل" if (ok_depth and ok_cost) else "❌ مستبعد"
            if ok_depth and ok_cost:
                feasible_irf.append(sym)
            anchors[sym] = {"missing_hours": missing_hours, "point": info.point,
                            "spread_price": spread_price, "hurdle": hurdle, "swap_price": swap_price}

            print(f"H1 depth={years_h1:.2f}y  H4={years_h4:.2f}y  spread={spread_price:.5g}  "
                  f"hurdle={hurdle:.5g} ({hurdle_pct_atr:.1f}% من ATR)  swap={swap_price:.5g} [{swap_desc}]  {verdict}")
            lines.append(
                f"## {sym}: {verdict}\n\n"
                f"- عمق H1: **{years_h1:.2f}y** ({len(df_h1)} شمعة، من {df_h1.index[0].date()})؛ H4: {years_h4:.2f}y\n"
                f"- سبريد حي (وسيط {len(spreads)} قراءات): {spread_price:.5g} | point={info.point} | "
                f"vol_min={info.volume_min} | contract={info.trade_contract_size:g}\n"
                f"- **حاجز التكلفة = {hurdle:.5g} وحدة سعر = {hurdle_pct_atr:.1f}% من ATR النموذجي** ({atr_typical:.5g})\n"
                f"- سواب/ليلة/لوت بوحدات سعر: {swap_price:.5g} [{swap_desc}]\n"
                f"- ساعات بلا شموع (تسمية الخادم): {missing_hours}\n\n"
            )

    lines.append("\n---\n\n## القوائم النهائية للفحص المسبق\n\n")
    lines.append(f"**IRF (مؤهَّلون بالترتيب):** {feasible_irf}\n\n")
    ond_feasible = [s for s in OND_CANDIDATES if s in feasible_irf]
    lines.append(f"**OND:** {ond_feasible}\n\n")
    lines.append(
        "**مرساة OND:** الجلسة النقدية الأمريكية: الإغلاق 16:00 ET، الافتتاح 09:30 ET. "
        "بتوقيت الخادم (+3 عن UTC، ET صيفي = UTC−4): الإغلاق = تسمية 23:00 (الحدث = الشمعة "
        "التي *تنتهي* عندها أي الشمعة المُسمّاة 22:00)، الافتتاح = داخل الشمعة المُسمّاة 16:00 "
        "لليوم التالي ⟵ h الأولي ≈ 18 شمعة H1 (يُطرح منه ساعات الانقطاع المقاسة أعلاه إن "
        "تقاطعت مع النافذة — العدّ بالشموع الفعلية في السلسلة يعالج هذا تلقائياً).\n"
    )
    REPORT_PATH.write_text("".join(lines), encoding="utf-8")
    print(f"\n[done] {REPORT_PATH}")
    print(f"[feasible IRF] {feasible_irf}")


if __name__ == "__main__":
    main()
