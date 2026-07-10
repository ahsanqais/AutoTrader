"""run_ond_screen — الفحص الكامل لـ OND على حساب إسلامي (سواب=0): Optuna + حكم OOS.

النطاق المُلتزَم (بعد فحص swap-free المُسبَق، ond_swapfree_precheck_report.md):
    - **UT100Roll = التأكيدي الوحيد** (العابر الوحيد للبوابة المُسبَقة). قابل لِـ"accept".
    - US30Roll/US500Roll = سياق استكشافي فقط (فشلا بوابة CI المُسبَقة) — حكمهما
      يُسقَف عند "inconclusive" مهما كانت أرقامهما (خارج نطاق التسجيل المسبق).
    - نسختا خروج مُعلنتان معاً: V1 وقف+خروج زمني (بحث sl_coef فقط)،
      V2 وقف+هدف R:R (بحث sl_coef, rr_ratio). anchor/exit hours لا تُبحث أبداً.
    - نموذج التكلفة = نموذج الفحص المُسبَق حرفياً: انزلاق المحرك لكل جهة =
      (سبريد مقاس + 15×point)، عمولة 0.30$، qty=vol_min ⟵ يطابق hurdle الفحص تماماً.
    - بوابات الدستور على OOS: PF≥1.2، MaxDD<20%، ≥100 صفقة، متانة جوار ±20%،
      + walk-forward (4 نوافذ) كفحص اتساق تكميلي على أي "accept".
"""

from __future__ import annotations

import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from edge_precheck import deepest_pull  # noqa: E402
from src.backtesting.engine import BacktestConfig  # noqa: E402
from src.backtesting.optimize import ParamSpec, run_optimization, walk_forward  # noqa: E402
from src.config import settings  # noqa: E402
from src.execution.mt5_client import MT5Client  # noqa: E402
from src.strategies.ond import ONDStrategy  # noqa: E402

REPORT_PATH = _ROOT / "ond_screen_report.md"

CONFIRMATORY = ["UT100Roll"]
EXPLORATORY = ["US30Roll", "US500Roll"]
SPREADS = {"UT100Roll": 0.8, "US30Roll": 1.4, "US500Roll": 0.5}  # من frontier_feasibility.md

N_TRIALS = {"V1": 60, "V2": 150}   # مساحات صغيرة عمداً (1-2 معامل) — درع §3 ضد كثرة المعاملات
SEED = 42
N_JOBS = -1  # بطلب المستخدم — تحفّظات الحتمية المعروفة تنطبق (راجع optimize.py)

VARIANTS = {
    "V1_stop_time": {
        "fixed": {"use_tp": False, "anchor_hour": 22, "exit_hour": 16, "atr_len": 14,
                  "risk_mode": "atr", "sl_floor": 0.0, "rr_ratio": 2.0},
        "space": [ParamSpec("sl_coef", low=1.5, high=6.0, step=0.25)],
        "n_trials": 60,
    },
    "V2_stop_tp": {
        "fixed": {"use_tp": True, "anchor_hour": 22, "exit_hour": 16, "atr_len": 14,
                  "risk_mode": "atr", "sl_floor": 0.0},
        "space": [ParamSpec("sl_coef", low=1.5, high=6.0, step=0.25),
                  ParamSpec("rr_ratio", low=0.5, high=4.0, step=0.25)],
        "n_trials": 150,
    },
}


def _factory(params: dict) -> ONDStrategy:
    return ONDStrategy(params)


def _cfg(spec, symbol: str) -> BacktestConfig:
    return BacktestConfig(
        initial_capital=10_000, qty=spec.volume_min, contract_multiplier=spec.trade_contract_size,
        commission_per_trade=0.30, slippage_price=SPREADS[symbol] + 15 * spec.point,
        pessimistic_intrabar=True,
    )


def _header() -> str:
    now = datetime.now(timezone.utc).isoformat()
    return (
        "# تقرير الفحص الكامل — OND (حساب إسلامي، سواب=0)\n\n"
        f"تم التوليد: {now} UTC\n\n"
        "**النطاق:** UT100Roll تأكيدي (العابر الوحيد للفحص المُسبَق المُصحَّح)؛ "
        "US30Roll/US500Roll سياق استكشافي **مسقوف عند inconclusive بغضّ النظر عن أرقامه**. "
        "نسختا خروج معلنتان معاً (وقف+زمني / وقف+هدف). anchor=22/exit=16 مُثبَّتان بنيوياً. "
        "نموذج التكلفة = الفحص المُسبَق حرفياً (سبريد مقاس + 15pt لكل جهة + 0.30$). "
        "سواب=0 (إفادة المستخدم عن حسابه الإسلامي — التحقق التجريبي القاطع: حقل swap "
        "بأول تبييت في الاختبار الأمامي). مخاطرة فجوات نهاية الأسبوع مُنمذَجة طبيعياً "
        "(صفقة الجمعة تُحمل للاثنين). بوابات الحكم على OOS فقط.\n\n---\n\n"
    )


def _summary(m) -> str:
    return m.summary()


def main() -> None:
    REPORT_PATH.write_text(_header(), encoding="utf-8")
    sections: list[str] = []
    now = datetime.now(timezone.utc)

    with MT5Client() as client:
        specs, data = {}, {}
        for sym in CONFIRMATORY + EXPLORATORY:
            specs[sym] = client.symbol_spec(sym)
            df = deepest_pull(client, sym, "H1", now)
            data[sym] = df
            print(f"[data] {sym}: {len(df)} bars ({(df.index[-1]-df.index[0]).days/365.25:.2f}y)")

    for sym in CONFIRMATORY + EXPLORATORY:
        role = "تأكيدي" if sym in CONFIRMATORY else "استكشافي (مسقوف عند inconclusive)"
        df, spec = data[sym], specs[sym]
        sections.append(f"\n## {sym} — {role}\n\n")
        for vname, v in VARIANTS.items():
            t0 = time.perf_counter()
            try:
                result = run_optimization(
                    df, _factory, v["space"], v["fixed"], _cfg(spec, sym),
                    n_trials=v["n_trials"], in_sample_ratio=0.70,
                    min_trades=settings.min_trades_for_judgment,
                    pf_threshold=settings.pf_threshold, max_dd_threshold=settings.max_dd_threshold,
                    seed=SEED, n_jobs=N_JOBS,
                )
                oos = result.out_of_sample_metrics
                verdict = result.verdict
                notes = []
                if verdict == "accept" and oos.num_trades < settings.min_trades_for_judgment:
                    verdict = "inconclusive"
                    notes.append(f"خُفِّض: عيّنة OOS ({oos.num_trades}) دون عتبة 100")
                if verdict == "accept" and sym in EXPLORATORY:
                    verdict = "inconclusive"
                    notes.append("مسقوف: خارج نطاق التسجيل المسبق (فشل الفحص المُسبَق)")
                elapsed = time.perf_counter() - t0
                print(f"[{sym}/{vname}] {verdict} OOS_PF={oos.profit_factor:.3f} "
                      f"trades={oos.num_trades} ({elapsed:.0f}s)")

                sections.append(
                    f"### {vname}: **{verdict.upper()}**"
                    + (f" ({'؛ '.join(notes)})" if notes else "")
                    + f" (متانة: {'✅' if result.neighborhood_robust else '❌'})\n\n"
                    f"- أفضل معاملات: `{ {k: v2 for k, v2 in result.best_params.items() if k in {s.name for s in v['space']}} }`\n"
                    f"- In-sample: {_summary(result.in_sample_metrics)}\n"
                    f"- **Out-of-sample: {_summary(oos)}**\n"
                )
                for pname, row in result.neighborhood_report.items():
                    sections.append(f"- جوار {pname}: base={result.best_params[pname]} "
                                    f"-20%→PF={row['minus20']:.3f} +20%→PF={row['plus20']:.3f}\n")

                if verdict == "accept":
                    wf = walk_forward(
                        df, _factory, v["space"], v["fixed"], _cfg(spec, sym),
                        n_windows=4, n_trials_per_window=40,
                        pf_threshold=settings.pf_threshold,
                        max_dd_threshold=settings.max_dd_threshold, seed=SEED, n_jobs=N_JOBS,
                    )
                    wf_line = " | ".join(
                        f"ن{i+1}: {r.verdict} PF={r.out_of_sample_metrics.profit_factor:.2f}"
                        f"/{r.out_of_sample_metrics.num_trades}صفقة"
                        for i, r in enumerate(wf)
                    )
                    accepts = sum(1 for r in wf if r.verdict == "accept")
                    sections.append(f"- **walk-forward (اتساق):** {wf_line} ⟵ {accepts}/4 قبول\n")
                sections.append("\n")
            except Exception as exc:  # noqa: BLE001 — عزل كل خلية
                print(f"[{sym}/{vname}] فشل: {exc}")
                traceback.print_exc()
                sections.append(f"### {vname}: ❌ فشل تقني\n\n```\n{exc}\n```\n\n")
            REPORT_PATH.write_text(_header() + "".join(sections), encoding="utf-8")

    print(f"\n[done] {REPORT_PATH}")


if __name__ == "__main__":
    main()
