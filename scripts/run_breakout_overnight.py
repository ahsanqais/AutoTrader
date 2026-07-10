"""run_breakout_overnight — تشغيل غير مراقَب: يسحب تاريخاً عميقاً من MT5 (بديل تصدير
TradingView المتاح فقط لأيام معدودة)، يُحسّن Breakout بـ Optuna على in-sample، يحكم
مرة واحدة على out-of-sample، ويكتب تقريراً يصمد حتى لو فشل رمز واحد في المنتصف.

⚠ صلاحية استثنائية من المستخدم (بديل بيانات MT5 بدل CSV TradingView، لا مرجع Pine
   لمقارنته أصلاً بخلاف MFS — راجع رأس src/strategies/breakout.py). لا يلمس شيئاً من
   مسار التشغيل الحيّ (قراءة تاريخية فقط عبر MT5Client، لا order_send إطلاقاً).

⚠ انضباط علمي صارم: كل رمز يُختبَر **مرة واحدة فقط** بنفس مساحة البحث المُلتزَم بها
   هنا — لا نظر لنتيجة out-of-sample ثم توسيع البحث/تعديل الفلاتر وإعادة المحاولة
   (هذا يحوّل out-of-sample فعلياً لعيّنة بحث، ويُنتج نتيجة إيجابية كاذبة — دستور §2.2/§3).
   أي حكم "archive"/"inconclusive" هنا نتيجة كاملة تُقال بصراحة، لا فشلاً يُصلَح بإعادة المحاولة.

⚠ تحيّز معروف: SL/TP ثابتان (Fixed R:R) يحدّان بالضبط الأرباح الممتدة التي تُبرّر
   استراتيجية اختراق أصلاً (حافتها الحقيقية في الذيل الطويل). نتيجة سلبية هنا **لا تعني
   فشل فكرة الاختراق** — تعني فقط أن هذا الخروج الثابت لا يكفي؛ نتيجة إيجابية هنا واعدة
   رغم هذا العائق. راجع قسم "قراءة النتائج" في التقرير الناتج.
"""

from __future__ import annotations

import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.backtesting.engine import BacktestConfig  # noqa: E402
from src.backtesting.optimize import ParamSpec, run_optimization  # noqa: E402
from src.config import settings  # noqa: E402
from src.execution.mt5_client import MT5Client  # noqa: E402
from src.strategies.breakout import BreakoutStrategy  # noqa: E402

REPORT_PATH = Path(__file__).resolve().parent.parent / "breakout_morning_report.md"
SYMBOLS = ["XAUUSD.sd", "USDCAD", "NZDUSD"]
TIMEFRAME = "H1"
REQUESTED_YEARS = 3
SLIPPAGE_TICKS = 15
SL_FLOOR_POINTS = 250
N_TRIALS = 500
SEED = 42

PARAM_SPACE = [
    ParamSpec("donchian_len", low=10, high=60, step=5, is_int=True),
    ParamSpec("atr_confirm_mult", low=0.0, high=1.5, step=0.1),
    ParamSpec("sl_coef", low=1.0, high=3.0, step=0.1),
    ParamSpec("rr_ratio", low=1.0, high=3.0, step=0.1),
    ParamSpec("vol_mult", low=1.0, high=2.5, step=0.1),
]


def _strategy_factory(params: dict) -> BreakoutStrategy:
    return BreakoutStrategy(params)


def _methodology_section() -> str:
    now = datetime.now(timezone.utc).isoformat()
    return f"""# تقرير Breakout الصباحي

تم التوليد: {now} UTC — تشغيل غير مراقَب (fire-and-forget) بصلاحية استثنائية من المستخدم.

## المنهجية (اقرأ قبل الأرقام)

- **مصدر البيانات: MT5 مباشرة** (لا CSV TradingView — الملفات المُصدَّرة يدوياً كانت
  محدودة لـ6-8 أيام فقط بسبب سقف تصدير TradingView، غير كافية إطلاقاً). لا مرجع Pine
  لهذه الاستراتيجية أصلاً (تصميم أصلي، دستور §4.1) فلا حاجة لمطابقة TradingView هنا —
  الحكم عبر بوابات §2.1 وحدها.
- **Tick Volume بديل حجم حقيقي.** فوركس بلا حجم مركزي؛ Tick Volume (عدد التحديثات لا
  حجم فعلي بالعقود) هو ما استُخدم في فلتر `use_vol`.
- **Fixed R:R فقط، بلا M1/Bar Magnifier.** انزلاق داخل الشمعة غير محسوم صراحة (المحرك
  يفترض الأسوأ — SL أولاً — بلا بيانات M1، بالتصميم لا كسلاً؛ راجع engine.py). سحب M1
  لمدى 2-3 سنوات غير عملي هنا زمنياً.
- **تقسيم زمني 70% in-sample / 30% out-of-sample** (لا خلط عشوائي). بحث Optuna
  ({N_TRIALS} تجربة، TPE sampler، seed={SEED} — تسلسلي عمداً لا `n_jobs=-1`: القفل
  العام لبايثون (GIL) يُلغي فائدة التوازي الخيطي لحلقة محرك باكتست CPU-bound نقية،
  ويُفقِد إعادة الإنتاجية القابلة للتدقيق. عوّضت بزيادة عدد التجارب بدل التوازي.)
  على in-sample فقط، حكم نهائي واحد على out-of-sample، ثم فحص متانة الجوار (±20% لكل
  معامل قابل للبحث).
- **مساحة البحث** (الفلاتر مثبَّتة مفعَّلة كما طلبت — Donchian+ATR+Volume — البحث في
  عتباتها فقط، لا تشغيل/تعطيلها):
  {", ".join(f"{p.name}∈[{p.low},{p.high}]" for p in PARAM_SPACE)}
- **بوابات القبول**: PF ≥ {settings.pf_threshold}, MaxDD < {settings.max_dd_threshold:.0%},
  ≥ {settings.min_trades_for_judgment} صفقة (على out-of-sample تحديداً).
- **انضباط**: كل رمز اختبار واحد بمساحة البحث هذه بالضبط. لا إعادة محاولة بعد رؤية
  out-of-sample.

## ⚠ تحيّز معروف مهم لقراءة النتائج

Fixed R:R يحدّ بالضبط الأرباح الممتدة التي يُفترض أن تكون حافة استراتيجية الاختراق
(تربح من عدد قليل من الصفقات التي تجري بعيداً). **نتيجة سلبية هنا لا تعني فشل فكرة
الاختراق نفسها — تعني أن هذا الخروج الثابت تحديداً لا يكفي.** الخطوة التالية المنطقية
لو ظهرت حافة دخول واعدة رغم هذا القيد: trailing stop (يحتاج هوكاً جديداً في
BacktestEngine، لم يُبنَ هنا لنفس سبب MRS — لا نبني بنية إضافية قبل إثبات الحافة).

**نتيجة "accept" هنا مرشّح للمراجعة، لا حافة مُثبَتة** — تمريرة عمياء واحدة على
out-of-sample عبر 3 رموز و{N_TRIALS} تجربة بحث لكل منها = دليل ضعيف نسبياً (multiple
comparisons)، حتى مع فحص متانة الجوار. PF مرتفع بشكل لافت (>1.6) على out-of-sample
علامة تستحقّ تدقيقاً إضافياً، لا احتفالاً.

---

"""


def _symbol_section(symbol: str, spec_info: dict, span_note: str, result_or_error) -> str:
    header = f"## {symbol}\n\n"
    header += f"**البيانات الفعلية المسحوبة:** {span_note}\n\n"
    header += (
        f"**مواصفات الرمز:** point={spec_info['point']} contract_size={spec_info['contract_size']} "
        f"volume_min={spec_info['volume_min']}\n\n"
    )
    if isinstance(result_or_error, Exception):
        return header + (
            f"### ❌ فشل التشغيل على هذا الرمز\n\n```\n{result_or_error}\n```\n\n"
            "لم يُكمَل الفحص لهذا الرمز — الرمزان الآخران غير متأثَّرين (كل رمز مُعزول).\n\n---\n\n"
        )

    r = result_or_error
    oos_trades = r.out_of_sample_metrics.num_trades
    min_trades = settings.min_trades_for_judgment
    effective_verdict = r.verdict
    gate_note = ""
    if r.verdict == "accept" and oos_trades < min_trades:
        effective_verdict = "inconclusive"
        gate_note = (
            f"\n> ⚠ **حُكم مُخفَّض يدوياً من accept إلى inconclusive**: عيّنة out-of-sample "
            f"({oos_trades} صفقة) دون عتبة الشرط الثالث الصريح ({min_trades} صفقة — "
            f"'عينة الصفقات كافية للاعتماد عليها'). `classify_verdict()` لا يفحص عدد "
            f"الصفقات على out-of-sample تحديداً (يفحصه فقط أثناء بحث in-sample)، لذا هذا "
            f"الفحص مُضاف هنا صراحة تطبيقاً لشرطك الثالث حرفياً.\n"
        )

    body = header
    body += f"### الحكم: **{effective_verdict.upper()}**"
    if effective_verdict != r.verdict:
        body += f"  (الحكم الخام من optimize.py: {r.verdict})"
    body += f"  (متانة الجوار: {'✅ نعم' if r.neighborhood_robust else '❌ لا'})\n"
    body += gate_note + "\n"
    body += "**أفضل معاملات (من in-sample):**\n\n```\n"
    body += "\n".join(f"{k} = {v}" for k, v in r.best_params.items() if k in {p.name for p in PARAM_SPACE})
    body += "\n```\n\n"
    body += f"**In-sample:**  {r.in_sample_metrics.summary()}\n\n"
    body += f"**Out-of-sample (الحكم الحقيقي):**  {r.out_of_sample_metrics.summary()}\n\n"
    body += "**فحص متانة الجوار (±20%، on in-sample):**\n\n"
    for name, row in r.neighborhood_report.items():
        body += f"- {name}: base={r.best_params[name]}  -20%→PF={row['minus20']:.3f}  +20%→PF={row['plus20']:.3f}\n"
    body += "\n---\n\n"
    return body


def main() -> None:
    REPORT_PATH.write_text(_methodology_section(), encoding="utf-8")
    print(f"[start] تقرير: {REPORT_PATH}")

    sections: list[str] = []
    for symbol in SYMBOLS:
        print(f"\n[{symbol}] بدء...")
        t0 = time.perf_counter()
        try:
            with MT5Client() as client:
                spec = client.symbol_spec(symbol)
                end = datetime.now(timezone.utc)
                start = end - timedelta(days=365 * REQUESTED_YEARS)
                df = client.copy_rates(symbol, TIMEFRAME, start, end)
                actual_years = (df.index[-1] - df.index[0]).days / 365.25
                span_note = (
                    f"{len(df)} شمعة {TIMEFRAME}، {df.index[0].date()} .. {df.index[-1].date()} "
                    f"(≈{actual_years:.2f} سنة — طُلِب {REQUESTED_YEARS}، الفعلي حسب توفّر الوسيط)"
                )
            print(f"[{symbol}] {span_note}")

            fixed_params = {
                "use_atr_confirm": True, "use_vol": True, "use_trend_filter": False,
                "vol_len": 20, "atr_len": 14, "risk_mode": "atr",
                "sl_floor": SL_FLOOR_POINTS * spec.point,
                "use_session": False,
            }
            engine_cfg = BacktestConfig(
                initial_capital=10_000, qty=0.1, contract_multiplier=spec.trade_contract_size,
                commission_per_trade=0.30, slippage_price=SLIPPAGE_TICKS * spec.point,
                pessimistic_intrabar=True,
            )

            print(f"[{symbol}] تشغيل Optuna ({N_TRIALS} تجربة)...")
            result = run_optimization(
                df, _strategy_factory, PARAM_SPACE, fixed_params, engine_cfg,
                n_trials=N_TRIALS, in_sample_ratio=0.70,
                min_trades=settings.min_trades_for_judgment,
                pf_threshold=settings.pf_threshold, max_dd_threshold=settings.max_dd_threshold,
                seed=SEED,
            )
            elapsed = time.perf_counter() - t0
            print(f"[{symbol}] النتيجة: {result.verdict}  OOS_PF={result.out_of_sample_metrics.profit_factor:.3f}"
                  f"  ({elapsed:.0f}s)")

            spec_info = {"point": spec.point, "contract_size": spec.trade_contract_size,
                         "volume_min": spec.volume_min}
            span_note += f" — زمن التشغيل: {elapsed:.0f} ثانية ({N_TRIALS} تجربة Optuna)"
            sections.append(_symbol_section(symbol, spec_info, span_note, result))

        except Exception as exc:  # noqa: BLE001 — يجب ألا يوقف رمز فاشل بقية الرموز/التقرير
            elapsed = time.perf_counter() - t0
            print(f"[{symbol}] فشل بعد {elapsed:.0f}s: {exc}")
            traceback.print_exc()
            sections.append(_symbol_section(
                symbol, {"point": "?", "contract_size": "?", "volume_min": "?"}, "فشل السحب/التشغيل", exc,
            ))

        # يُكتَب بعد كل رمز — انهيار منتصف الطريق يترك نتائج جزئية حقيقية لا تقريراً فارغاً
        REPORT_PATH.write_text(_methodology_section() + "".join(sections), encoding="utf-8")
        print(f"[{symbol}] تم تحديث التقرير.")

    verdicts = []
    for symbol, section in zip(SYMBOLS, sections):
        for line in section.splitlines():
            if line.startswith("### الحكم:"):
                verdicts.append(f"- {symbol}: {line.split('**')[1]}")
                break
        else:
            verdicts.append(f"- {symbol}: فشل التشغيل")

    summary = "## الخلاصة النهائية\n\n" + "\n".join(verdicts) + "\n"
    REPORT_PATH.write_text(_methodology_section() + "".join(sections) + "\n---\n\n" + summary, encoding="utf-8")
    print(f"\n[done] التقرير النهائي: {REPORT_PATH}")


if __name__ == "__main__":
    main()
