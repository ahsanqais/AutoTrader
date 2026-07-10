"""edge_precheck_ond_swapfree — إعادة فحص OND بنموذج تكلفة الحساب الإسلامي (سواب = 0).

⚠ طبيعة هذه الإعادة (شفافية كاملة): هذا **تصحيح مدخل واقعي في نموذج التكلفة**، لا اختباراً
   مستقلاً جديداً — المستخدم أكد أن حسابه Islamic/Swap-Free فتكلفة التبييت صفر فعلياً،
   بينما فحص الحدود احتسب سواب المواصفات القياسية (-3.4$/ليلة). تعريف الحدث والخلايا
   والبوابات **مطابقة حرفياً** لما سُجِّل في خطة الحدود؛ الثابت الوحيد المتغيّر هو السواب.
   البيانات الشرطية شوهدت مرة في فحص الحدود — لذلك يبقى الحكم الحقيقي النهائي للـ
   out-of-sample في الفحص الكامل (لم يُلمس قط)، وهذا الفحص مجرد بوابة عبور للبناء.

⚠ ملاحظة تحقق: symbol_info يُظهر سواب المواصفات القياسية حتى على الحسابات الإسلامية
   (الإعفاء يُطبَّق على مستوى الحساب لا الرمز) — لا يمكن التحقق برمجياً بشكل قاطع؛
   نعتمد إفادة المستخدم عن حسابه، والتحقق التجريبي القاطع سيأتي من حقل swap في أول
   صفقة تبييت فعلية بالاختبار الأمامي. رسوم إدارية لبعض الحسابات الإسلامية تبدأ عادة
   بعد 3+ ليالٍ — OND تحمل ليلة واحدة (2-3 نهاية الأسبوع) فالأثر المتوقع محدود، يُذكر.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from edge_precheck import MIN_EVENTS, evaluate_cell, deepest_pull  # noqa: E402
from edge_precheck_frontier import (  # noqa: E402 — نفس البوابات والثوابت حرفياً
    MEASURED_HURDLE,
    OND_ANCHOR_HOUR,
    OND_H_BARS,
    ond_gates,
)
from src.execution.mt5_client import MT5Client  # noqa: E402

REPORT_PATH = _ROOT / "ond_swapfree_precheck_report.md"
SYMBOLS = ["US500Roll", "US30Roll", "UT100Roll"]
IN_SAMPLE_RATIO = 0.70

PRIMARY = {"anchor_hour": OND_ANCHOR_HOUR, "h_bars": OND_H_BARS}
NEIGHBORS = [{"anchor_hour": OND_ANCHOR_HOUR - 1}, {"anchor_hour": OND_ANCHOR_HOUR + 1},
             {"h_bars": OND_H_BARS + 6}]


def main() -> None:
    now = datetime.now(timezone.utc)
    lines = [
        "# فحص OND المُصحَّح — حساب إسلامي (سواب = 0)\n\n",
        f"تم التوليد: {now.isoformat()} UTC\n\n",
        "**طبيعة الفحص:** تصحيح مدخل تكلفة (سواب المواصفات لا ينطبق على حساب المستخدم "
        "الإسلامي) — الخلايا والبوابات مطابقة حرفياً لفحص الحدود؛ الحاجز الآن = "
        "سبريد×2 + انزلاق + عمولة فقط. البيانات شوهدت مرة سابقاً ⟵ الحكم النهائي "
        "يبقى للـ out-of-sample في الفحص الكامل حصراً.\n\n"
        "| الرمز | hurdle (بلا سواب) |\n|---|---|\n",
    ]
    for s in SYMBOLS:
        lines.append(f"| {s} | {MEASURED_HURDLE[s]:.4g} |\n")
    lines.append("\n---\n\n")

    passes: list[str] = []
    with MT5Client() as client:
        for sym in SYMBOLS:
            df = deepest_pull(client, sym, "H1", now)
            if df is None:
                lines.append(f"## {sym}: ❌ لا بيانات\n\n")
                continue
            cut = int(len(df) * IN_SAMPLE_RATIO)
            hurdle = MEASURED_HURDLE[sym]  # بلا أي سواب — هذا هو التصحيح كله

            r = evaluate_cell(df, ond_gates, PRIMARY, PRIMARY["h_bars"], cut, hurdle)
            passed = r["n"] >= MIN_EVENTS and r["mean_net"] > 0 and r["ci_low"] > 0
            if passed:
                passes.append(sym)
            mark = "✅ **مرّت**" if passed else "❌"
            lines.append(
                f"## {sym}: {mark}\n\n"
                f"- أولية (anchor={PRIMARY['anchor_hour']}, h={PRIMARY['h_bars']}): "
                f"n={r['n']} | صافي={r['mean_net']:.4g} | "
                f"CI90=[{r['ci_low']:.4g}, {r['ci_high']:.4g}] | إصابة={r['hit_rate']:.1%}\n\n"
            )
            print(f"[OND-swapfree] {sym}: n={r['n']} net={r['mean_net']:.4g} "
                  f"CI=[{r['ci_low']:.4g},{r['ci_high']:.4g}] -> {'PASS' if passed else 'fail'}")
            rows = []
            for delta in NEIGHBORS:
                cell = {**PRIMARY, **delta}
                rn = evaluate_cell(df, ond_gates, cell, cell["h_bars"], cut, hurdle)
                label = ", ".join(f"{k}={v}" for k, v in delta.items())
                rows.append(f"| {label} | {rn['n']} | {rn['mean_net']:.4g} | "
                            f"[{rn['ci_low']:.4g}, {rn['ci_high']:.4g}] | {rn['hit_rate']:.1%} |")
            lines.append("**الجيران:**\n\n| الخلية | n | صافي | CI90 | إصابة |\n|---|---|---|---|---|\n"
                         + "\n".join(rows) + "\n\n")

    verdict = "PROCEED" if passes else "STOP"
    lines.append(f"\n---\n\n## القرار: **{verdict}**\n\n")
    lines.append(f"عابرون: {passes or 'لا أحد'} — البناء والفحص الكامل (Optuna + OOS) "
                 "للعابرين؛ غير العابرين يدخلون الفحص الكامل كسياق استكشافي فقط إن دخلوا.\n")
    REPORT_PATH.write_text("".join(lines), encoding="utf-8")
    print(f"\n[done] {verdict} — passes: {passes}")


if __name__ == "__main__":
    main()
