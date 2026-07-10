"""run_breakout_regime_trailing — الجولة الثانية على Breakout: فلتر نظام سوق (محاكاة AI veto)
+ ملاحقة ربح (Chandelier trailing stop)، بطلب صريح من المستخدم بعد مراجعة التقرير الليلي.

⚠ انضباط منهجي حاسم (راجع نقاش المستشار قبل هذا التشغيل):
   - USDCAD.sd و XAUUSD.sd: out-of-sample الخاص بهما **سبق فحصه ليلة أمس** (بتصميم Fixed R:R).
     إعادة اختبارهما هنا بتصميم جديد (فلتر+ملاحقة) شرعية كنموذج جديد، لكنها **استكشافية لا
     تأكيدية** — لذلك تُستخدم walk_forward() (نوافذ متعددة) بدل إعادة استخدام نفس التقسيم 70/30
     مرة ثانية. لا نظر لنتيجة نافذة ثم توسيع مساحة البحث وإعادة المحاولة.
   - EURUSD.sd و XAGUSD.sd: out-of-sample نظيف تماماً (أول فحص) — الدليل الحقيقي/التأكيدي
     هذه الجولة. run_optimization() بتقسيم 70/30 عادي، تماماً كمنهجية الليلة الماضية.
   - regime_atr_spike_mult **مُثبَّت يدوياً (2.0)، لا يُبحث بـ Optuna أبداً** — البحث فيه يعادل
     حذف أسوأ الفترات تاريخياً من العيّنة (فلتر يصبح selector بأثر رجعي لا محاكاة فيتو حقيقية).
   - n_jobs=-1 بطلب صريح من المستخدم (مرتين). التوازي هنا خيطي (threading) لا عمليات —
     GIL يحدّ من الفائدة الحقيقية لحلقة المحرك (CPU-bound نقية)، والكلفة الحقيقية هي فقدان
     الحتمية (ترتيب التجارب قد يختلف بين تشغيلتين بنفس seed) — best_params/verdict الفعليان
     هما الدليل الدائم، لا افتراض إعادة إنتاج حرفية للـ trials_frame.

⚠ اكتشاف هذه الجولة: EURUSD/XAGUSD **وUSDCAD/NZDUSD المُستخدمان ليلة أمس** جميعاً كانت
   بأسمائهم الخام (trade_mode=0، غير قابل للتداول، بيانات مختلفة قليلاً عن النسخة الحقيقية)
   — نفس مشكلة XAUUSD الأصلية بالضبط، لكن على نطاق الوسيط كله. كل شيء هنا يستخدم .sd.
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
from src.backtesting.optimize import ParamSpec, run_optimization, walk_forward  # noqa: E402
from src.config import settings  # noqa: E402
from src.execution.mt5_client import MT5Client  # noqa: E402
from src.strategies.breakout import BreakoutStrategy  # noqa: E402

REPORT_PATH = Path(__file__).resolve().parent.parent / "breakout_regime_trailing_report.md"

# استكشافي (OOS سبق فحصه ليلة أمس بتصميم مختلف) — walk_forward، لا يُقال "accept" نهائي
WALK_FORWARD_SYMBOLS = ["XAUUSD.sd", "USDCAD.sd"]
N_WINDOWS = 4
N_TRIALS_PER_WINDOW = 200

# تأكيدي (OOS نظيف تماماً، أول فحص) — run_optimization عادي، هذا هو الدليل الحقيقي هذه الجولة
FRESH_SYMBOLS = ["EURUSD.sd", "XAGUSD.sd"]
N_TRIALS_FRESH = 500

TIMEFRAME = "H1"
REQUESTED_YEARS = 3
SLIPPAGE_TICKS = 15
SL_FLOOR_POINTS = 250
SEED = 42
N_JOBS = -1  # بطلب صريح من المستخدم — راجع تحذير الحتمية في رأس الملف

REGIME_ATR_SPIKE_MULT_FIXED = 2.0  # مُثبَّت دائماً — لا يدخل PARAM_SPACE إطلاقاً (راجع رأس الملف)

PARAM_SPACE = [
    ParamSpec("donchian_len", low=10, high=60, step=5, is_int=True),
    ParamSpec("atr_confirm_mult", low=0.0, high=1.5, step=0.1),
    ParamSpec("vol_mult", low=1.0, high=2.5, step=0.1),
    ParamSpec("sl_coef", low=1.0, high=3.0, step=0.1),
    ParamSpec("trail_atr_mult", low=1.0, high=4.0, step=0.1),
    # لا rr_ratio: معامل ميت تحت use_trailing_stop=True (TP يُعطَّل لـ inf عبر compute_sl_tp)
    # لا regime_atr_spike_mult: مُثبَّت عمداً، راجع رأس الملف
]


def _strategy_factory(params: dict) -> BreakoutStrategy:
    return BreakoutStrategy(params)


def _fixed_params(spec) -> dict:
    return {
        "use_atr_confirm": True, "use_vol": True, "use_trend_filter": False, "use_session": False,
        "use_regime_filter": True, "regime_atr_baseline_len": 100,
        "regime_atr_spike_mult": REGIME_ATR_SPIKE_MULT_FIXED,
        "use_trailing_stop": True,
        "vol_len": 20, "atr_len": 14, "risk_mode": "atr",
        "sl_floor": SL_FLOOR_POINTS * spec.point,
    }


def _engine_cfg(spec) -> BacktestConfig:
    return BacktestConfig(
        initial_capital=10_000, qty=0.1, contract_multiplier=spec.trade_contract_size,
        commission_per_trade=0.30, slippage_price=SLIPPAGE_TICKS * spec.point,
        pessimistic_intrabar=True,
    )


def _methodology_section() -> str:
    now = datetime.now(timezone.utc).isoformat()
    return f"""# تقرير Breakout — الجولة الثانية (فلتر نظام سوق + ملاحقة ربح)

تم التوليد: {now} UTC — بطلب صريح من المستخدم بعد مراجعة breakout_morning_report.md.

## ما تغيّر منذ الجولة الأولى

1. **فلتر نظام السوق (محاكاة AI veto)**: يمنع دخولاً جديداً حين ATR الحالي > متوسطه على
   {100} شمعة × **{REGIME_ATR_SPIKE_MULT_FIXED} (مُثبَّت يدوياً، لا يُبحث بـ Optuna أبداً)**.
   البحث في هذه العتبة كان سيعادل حذف أسوأ الفترات تاريخياً من العيّنة بأثر رجعي — وهذا
   بالضبط ما لا يجب فعله عند محاكاة فيتو حقيقي. الفيتو يمنع **فتح** صفقة جديدة فقط، لا يُغلق
   مفتوحة (مطابقة لدلالات apply_ai_veto الحيّ).
2. **ملاحقة ربح (Chandelier Exit)**: SL يتبع أعلى high (Long)/أدنى low (Short) منذ الدخول
   ∓ trail_atr_mult×ATR، يُحدَّث كل شمعة (ratchet — تشديد فقط، يفرضه المحرك دفاعياً — راجع
   `src/backtesting/engine.py`). TP الثابت يُعطَّل (∞) حين مفعَّلة — لا سقف على الربح.
   **قبل بناء هذا فوق المحرك المشترك**: تم إثبات عدم تأثيره على MFS تجريبياً (PF={1.643}/
   {1.573} مطابق تماماً بوجود/غياب الكود الجديد، تشغيلتان متتاليتان بنفس اللحظة، راجع الذاكرة).
3. **اكتشاف جانبي مهم**: USDCAD وNZDUSD المُستخدمان ليلة أمس كانا بأسمائهم **الخام**
   (trade_mode=0 — غير قابل للتداول، بيانات مختلفة قليلاً بضع نقاط عن usdcad.sd الفعلي
   — نفس مشكلة XAUUSD الأصلية بالضبط لكن على نطاق الوسيط كله). كل رمز هنا الآن `.sd`.

## انضباط منهجي — اقرأ قبل الأرقام

- **USDCAD.sd وXAUUSD.sd = استكشافي، ليس تأكيدياً.** out-of-sample الخاص بهما فُحص ليلة أمس
  (بتصميم مختلف تماماً). إعادة اختبارهما بتصميم جديد شرعية، لكن اختيارهما لهذه الجولة
  تحديداً كان *بسبب* قربهما من العتبة ليلة أمس — تحيّز اختيار حقيقي (selection-on-the-outcome).
  لذلك: **walk_forward() (نوافذ متعددة {N_WINDOWS}) بدل إعادة استخدام نفس تقسيم 70/30 مرة ثانية.**
  اتساق الحكم *عبر* النوافذ هو الدليل، لا حكم نافذة واحدة.
- **EURUSD.sd وXAGUSD.sd = تأكيدي.** out-of-sample نظيف تماماً — الدليل الحقيقي لهذه الجولة.
  run_optimization() عادي (تقسيم 70/30، {N_TRIALS_FRESH} تجربة)، طبق منهجية الليلة الماضية حرفياً.
- **كل رمز/نافذة تُختبَر مرة واحدة فقط بمساحة البحث المُلتزَم بها هنا.** لا نظر لنتيجة
  out-of-sample (أو نافذة) ثم توسيع البحث/تعديل الفلاتر وإعادة المحاولة.
- **n_jobs=-1** (بطلب صريح): توازٍ خيطي، فائدته الحقيقية محدودة (GIL) لحلقة محرك CPU-bound
  نقية، وكلفته فقدان الحتمية الكاملة لترتيب التجارب. best_params/verdict الفعليان محفوظان
  كدليل تدقيق دائم بغضّ النظر.
- **مساحة البحث**: {", ".join(f"{p.name}∈[{p.low},{p.high}]" for p in PARAM_SPACE)}.
  لا rr_ratio (ميت تحت trailing)، لا regime_atr_spike_mult (مُثبَّت، راجع أعلاه).
- **بوابات القبول**: PF ≥ {settings.pf_threshold}, MaxDD < {settings.max_dd_threshold:.0%},
  ≥ {settings.min_trades_for_judgment} صفقة على out-of-sample (الرموز التأكيدية) — للنوافذ
  الاستكشافية، عيّنة كل نافذة أصغر بالضرورة (~1/{N_WINDOWS} من التاريخ)؛ اتساق الاتجاه عبر
  النوافذ يُقرأ جنباً إلى جنب مع رقم كل نافذة، لا بدلاً منه.

---

"""


def _gate_note(oos_trades: int, min_trades: int) -> str:
    if oos_trades < min_trades:
        return (
            f" ⚠ عيّنة OOS ({oos_trades}) دون عتبة {min_trades} صفقة — أي 'accept' هنا "
            f"غير موثوق، يُقرأ كإشارة اتجاه فقط لا حكماً."
        )
    return ""


def _fresh_symbol_section(symbol: str, spec_info: dict, span_note: str, result_or_error) -> str:
    header = f"## {symbol} (تأكيدي — OOS نظيف)\n\n**البيانات:** {span_note}\n\n"
    header += (
        f"**مواصفات الرمز:** point={spec_info['point']} contract_size={spec_info['contract_size']}\n\n"
    )
    if isinstance(result_or_error, Exception):
        return header + f"### ❌ فشل\n\n```\n{result_or_error}\n```\n\n---\n\n"

    r = result_or_error
    oos_trades = r.out_of_sample_metrics.num_trades
    min_trades = settings.min_trades_for_judgment
    effective_verdict = r.verdict
    note = _gate_note(oos_trades, min_trades)
    if r.verdict == "accept" and oos_trades < min_trades:
        effective_verdict = "inconclusive"

    body = header
    body += f"### الحكم: **{effective_verdict.upper()}**"
    if effective_verdict != r.verdict:
        body += f" (خام: {r.verdict})"
    body += f"  (متانة الجوار: {'✅' if r.neighborhood_robust else '❌'}){note}\n\n"
    body += "**أفضل معاملات:**\n```\n"
    body += "\n".join(f"{k} = {v}" for k, v in r.best_params.items() if k in {p.name for p in PARAM_SPACE})
    body += "\n```\n\n"
    body += f"**In-sample:**  {r.in_sample_metrics.summary()}\n\n"
    body += f"**Out-of-sample:**  {r.out_of_sample_metrics.summary()}\n\n"
    body += "**متانة الجوار (±20%):**\n"
    for name, row in r.neighborhood_report.items():
        body += f"- {name}: base={r.best_params[name]}  -20%→PF={row['minus20']:.3f}  +20%→PF={row['plus20']:.3f}\n"
    body += "\n---\n\n"
    return body


def _walk_forward_section(symbol: str, spec_info: dict, span_note: str, results_or_error) -> str:
    header = f"## {symbol} (استكشافي — walk-forward، {N_WINDOWS} نوافذ)\n\n**البيانات:** {span_note}\n\n"
    header += (
        f"**مواصفات الرمز:** point={spec_info['point']} contract_size={spec_info['contract_size']}\n\n"
    )
    if isinstance(results_or_error, Exception):
        return header + f"### ❌ فشل\n\n```\n{results_or_error}\n```\n\n---\n\n"

    results = results_or_error
    min_trades_window = max(15, settings.min_trades_for_judgment // N_WINDOWS)
    body = header
    accepts = 0
    for i, r in enumerate(results):
        oos_trades = r.out_of_sample_metrics.num_trades
        effective_verdict = r.verdict
        if r.verdict == "accept" and oos_trades < min_trades_window:
            effective_verdict = "inconclusive"
        if effective_verdict == "accept":
            accepts += 1
        line = f"- نافذة {i+1}/{len(results)}: **{effective_verdict.upper()}**"
        if effective_verdict != r.verdict:
            line += f" (خام: {r.verdict})"
        body += line
        body += (
            f"  OOS_PF={r.out_of_sample_metrics.profit_factor:.3f} trades={oos_trades} "
            f"MaxDD={r.out_of_sample_metrics.max_drawdown_pct*100:.1f}% robust={'✅' if r.neighborhood_robust else '❌'}"
        )
        if oos_trades < min_trades_window:
            body += f"  ⚠ عيّنة صغيرة (<{min_trades_window})"
        body += "\n"
    body += (
        f"\n**خلاصة النوافذ: {accepts}/{len(results)} accept.** عيّنة كل نافذة صغيرة بالضرورة "
        f"(~1/{N_WINDOWS} من التاريخ) — الاتساق عبر النوافذ (لا نافذة واحدة) هو الدليل الفعلي.\n\n"
    )
    body += "\n---\n\n"
    return body


def main() -> None:
    REPORT_PATH.write_text(_methodology_section(), encoding="utf-8")
    print(f"[start] تقرير: {REPORT_PATH}")
    sections: list[str] = []

    def _pull(symbol: str):
        with MT5Client() as client:
            spec = client.symbol_spec(symbol)
            end = datetime.now(timezone.utc)
            start = end - timedelta(days=365 * REQUESTED_YEARS)
            df = client.copy_rates(symbol, TIMEFRAME, start, end)
            actual_years = (df.index[-1] - df.index[0]).days / 365.25
            span_note = (
                f"{len(df)} شمعة {TIMEFRAME}، {df.index[0].date()} .. {df.index[-1].date()} "
                f"(≈{actual_years:.2f} سنة)"
            )
        return spec, df, span_note

    for symbol in WALK_FORWARD_SYMBOLS:
        print(f"\n[{symbol}] بدء (walk-forward, استكشافي)...")
        t0 = time.perf_counter()
        try:
            spec, df, span_note = _pull(symbol)
            print(f"[{symbol}] {span_note}")
            results = walk_forward(
                df, _strategy_factory, PARAM_SPACE, _fixed_params(spec), _engine_cfg(spec),
                n_windows=N_WINDOWS, n_trials_per_window=N_TRIALS_PER_WINDOW,
                pf_threshold=settings.pf_threshold, max_dd_threshold=settings.max_dd_threshold,
                seed=SEED, n_jobs=N_JOBS,
            )
            elapsed = time.perf_counter() - t0
            print(f"[{symbol}] {len(results)} نوافذ مكتملة ({elapsed:.0f}s)")
            spec_info = {"point": spec.point, "contract_size": spec.trade_contract_size}
            sections.append(_walk_forward_section(symbol, spec_info, span_note, results))
        except Exception as exc:  # noqa: BLE001
            print(f"[{symbol}] فشل: {exc}")
            traceback.print_exc()
            sections.append(_walk_forward_section(
                symbol, {"point": "?", "contract_size": "?"}, "فشل السحب/التشغيل", exc,
            ))
        REPORT_PATH.write_text(_methodology_section() + "".join(sections), encoding="utf-8")

    for symbol in FRESH_SYMBOLS:
        print(f"\n[{symbol}] بدء (run_optimization, تأكيدي)...")
        t0 = time.perf_counter()
        try:
            spec, df, span_note = _pull(symbol)
            print(f"[{symbol}] {span_note}")
            result = run_optimization(
                df, _strategy_factory, PARAM_SPACE, _fixed_params(spec), _engine_cfg(spec),
                n_trials=N_TRIALS_FRESH, in_sample_ratio=0.70,
                min_trades=settings.min_trades_for_judgment,
                pf_threshold=settings.pf_threshold, max_dd_threshold=settings.max_dd_threshold,
                seed=SEED, n_jobs=N_JOBS,
            )
            elapsed = time.perf_counter() - t0
            print(f"[{symbol}] {result.verdict}  OOS_PF={result.out_of_sample_metrics.profit_factor:.3f} ({elapsed:.0f}s)")
            spec_info = {"point": spec.point, "contract_size": spec.trade_contract_size}
            sections.append(_fresh_symbol_section(symbol, spec_info, span_note, result))
        except Exception as exc:  # noqa: BLE001
            print(f"[{symbol}] فشل: {exc}")
            traceback.print_exc()
            sections.append(_fresh_symbol_section(
                symbol, {"point": "?", "contract_size": "?"}, "فشل السحب/التشغيل", exc,
            ))
        REPORT_PATH.write_text(_methodology_section() + "".join(sections), encoding="utf-8")

    print(f"\n[done] التقرير النهائي: {REPORT_PATH}")


if __name__ == "__main__":
    main()
