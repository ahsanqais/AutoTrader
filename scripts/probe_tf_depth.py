"""probe_tf_depth — مجسّ عمق البيانات التاريخية لكل (رمز × فريم) لدى الوسيط. قراءة فقط.

لماذا: قبل توسيع الفحوص لعموم الفريمات (خطة توسيع الفريمات 2026-07-08)، يجب معرفة
العمق الفعلي المتاح — لا افتراضه. M1 حاسم تحديداً: الدستور §2 يُلزم Bar Magnifier
على الفريمات ≤M15، وعمق M1 لدى الوسطاء عادة أقصر بكثير من بقية الفريمات.

الناتج: tf_depth_matrix.md — يُرفَق بكل تقرير فحص لاحق.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.execution.mt5_client import MT5Client, MT5ConnectionError  # noqa: E402

REPORT_PATH = Path(__file__).resolve().parent.parent / "tf_depth_matrix.md"
SYMBOLS = ["XAUUSD.sd", "EURUSD.sd", "USDCAD.sd", "XAGUSD.sd"]
TIMEFRAMES = ["M1", "M15", "M30", "H1", "H4", "D1"]

# copy_rates_range يفشل بـ"Invalid params" إذا تجاوز العدّ النظري للمدى حدّ المحطة —
# لا يقتطع بأمان. الحل: بدايات مُدرَّجة من الأعمق للأضحل، أول نجاح يفوز.
# (اكتشاف القياس الأول: تاريخ رموز .sd كلها يبدأ 2020-09-09 — يوم إنشائها لدى الوسيط.)
_STAGED_STARTS = [
    datetime(2005, 1, 1, tzinfo=timezone.utc),
    datetime(2015, 1, 1, tzinfo=timezone.utc),
    datetime(2020, 9, 1, tzinfo=timezone.utc),
    datetime(2023, 1, 1, tzinfo=timezone.utc),
    datetime(2024, 7, 1, tzinfo=timezone.utc),
    datetime(2025, 7, 1, tzinfo=timezone.utc),
    datetime(2026, 4, 1, tzinfo=timezone.utc),
    datetime(2026, 6, 20, tzinfo=timezone.utc),
]


def _deepest_pull(client: MT5Client, symbol: str, tf: str, now: datetime):
    """يجرّب البدايات من الأعمق للأضحل — يعيد (df, start_used) أو (None, None)."""
    for start in _STAGED_STARTS:
        try:
            return client.copy_rates(symbol, tf, start, now), start
        except MT5ConnectionError:
            continue
    return None, None


def main() -> None:
    now = datetime.now(timezone.utc)
    lines = [
        "# مصفوفة عمق البيانات التاريخية (رمز × فريم)\n\n",
        f"تم القياس: {now.isoformat()} UTC — بدايات مُدرَّجة (أعمق بداية ينجح طلبها تُعتمد؛ "
        "copy_rates_range يرفض المدى الأكبر من حدّ المحطة بدل اقتطاعه).\n\n",
        "| الرمز | الفريم | عدد الشموع | أول شمعة | آخر شمعة | العمق (سنوات) |\n",
        "|---|---|---|---|---|---|\n",
    ]
    with MT5Client() as client:
        for symbol in SYMBOLS:
            for tf in TIMEFRAMES:
                df, start_used = _deepest_pull(client, symbol, tf, now)
                if df is None:
                    lines.append(f"| {symbol} | {tf} | — | فشل كل المدرَّجات | — | — |\n")
                    print(f"{symbol:11s} {tf:3s}: FAILED all staged starts")
                    continue
                years = (df.index[-1] - df.index[0]).days / 365.25
                lines.append(f"| {symbol} | {tf} | {len(df)} | {df.index[0].date()} | {df.index[-1].date()} | {years:.2f} |\n")
                print(f"{symbol:11s} {tf:3s}: {len(df):7d} bars  {df.index[0].date()} .. {df.index[-1].date()}  ({years:.2f}y)  [start={start_used.date()}]")

    lines.append(
        "\n**قراءة المصفوفة للفحوص القادمة:**\n"
        "- فحوص M15/M30 تحتاج Bar Magnifier (دستور §2) — مداها الفعلي مقيّد بعمق M1 أعلاه، "
        "أو تُشغَّل بالتراجع المتشائم مع نشر نسبة pessimistic_count صراحة.\n"
        "- فحوص D1/H4 تستخدم أقصى العمق المتاح — وعدد صفقات D1 سيبقى غالباً تحت عتبة الحكم "
        "(≈250 شمعة/سنة) فتُقرأ أحكامه بحذر العيّنة الصغيرة المعتاد.\n"
    )
    REPORT_PATH.write_text("".join(lines), encoding="utf-8")
    print(f"\n[done] {REPORT_PATH}")


if __name__ == "__main__":
    main()
