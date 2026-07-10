"""edge_precheck_frontier — الفحص المسبق لجولة الحدود: IRF + WGF + OND على أصول جديدة البنية.

الخلايا والبوابات مُسجَّلة مسبقاً في الخطة (adaptive-popping-papert.md) **قبل** حساب أي
عائد شرطي. الآلية كلها مستوردة من scripts/edge_precheck.py (صفر تكرار):
decluster_joint / block_bootstrap_ci / evaluate_cell / deepest_pull.

الفرضيات:
    IRF — تبهيت الاندفاع: نفس حدث NES حرفياً (TR≥E×ATR100 و vol≥V×volSMA100) لكن
          الدخول **ضد** جسد شمعة الانفجار. على أصول عذراء فقط (مؤشرات/نفط/كريبتو) —
          الرموز الأربعة القديمة مستبعدة نصاً (تحذير عدم قلب الإشارة على بيانات مرئية).
    WGF — تبهيت فجوة الأسبوع: أول شمعة بعد انقطاع >24h بفجوة ≥G×ATR — دخول عكس الفجوة.
    OND — انجراف الليل على مؤشرات أمريكا: شراء عند إغلاق النقد (تسمية 22:00 تُغلق 23:00
          = 16:00 ET صيفاً)، خروج عند الافتتاح النقدي (~18 شمعة). حاجزه يتضمن سواب ليلة.

حواجز التكلفة لكل أداة: مقاسة حياً في frontier_feasibility.md (سبريد وسيط 6 قراءات
+ 15×point انزلاقاً ×2 + عمولة 0.30$/(vol_min×contract))؛ منقولة هنا حرفياً كثوابت
قابلة للتدقيق. سواب OND من swap_mode المقاس (ملاحظة مقيَّدة: الأربعاء سواب ثلاثي —
غير مُنمذَج، انحياز متفائل طفيف ~2/7 من الأيام يُذكر في التقرير).
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from edge_precheck import (  # noqa: E402 — الآلية المشتركة، تُستورد كما هي
    MIN_EVENTS,
    decluster_joint,
    block_bootstrap_ci,
    evaluate_cell,
    deepest_pull,
)
from src.execution.mt5_client import MT5Client  # noqa: E402
from src.strategies.indicators import core  # noqa: E402

REPORT_PATH = _ROOT / "frontier_precheck_report.md"
IN_SAMPLE_RATIO = 0.70
CI_LEVEL = 0.90

# ─── مملوءة من frontier_feasibility.md (قياسات غير شرطية، 2026-07-08) ───
MEASURED_HURDLE: dict[str, float] = {       # وحدات سعر لكل round-trip
    "US500Roll": 4.3, "UT100Roll": 4.9, "US30Roll": 6.1,
    "USOILRoll": 0.096, "DE40Roll": 7.3,
    "XAUUSD.sd": 1.24, "EURUSD.sd": 0.00086,
}
MEASURED_SWAP_NIGHT: dict[str, float] = {   # وحدات سعر لليلة/لوت (لـ OND، mode=5 عملة/لوت÷عقد=1)
    "US500Roll": 3.4, "US30Roll": 3.4, "UT100Roll": 3.4,
}
# BTCUSD.lv مستبعد بالمعيار المُعلن (hurdle=77% من ATR — العمولة الثابتة تسحق العقد الصغير)
IRF_SYMBOLS: list[str] = ["US500Roll", "UT100Roll", "US30Roll", "USOILRoll", "DE40Roll"]
WGF_SYMBOLS: list[str] = ["XAUUSD.sd", "EURUSD.sd", "US500Roll", "US30Roll", "DE40Roll", "USOILRoll"]
OND_SYMBOLS: list[str] = ["US500Roll", "US30Roll", "UT100Roll"]
OND_ANCHOR_HOUR = 22   # الشمعة المُسمّاة 22 تُغلق 23:00 خادم = 16:00 ET صيفاً (إغلاق النقد) — مُثبَّت من الجدوى
OND_H_BARS = 17        # حتى داخل شمعة الافتتاح النقدي (16:30 ET داخل تسمية 16) — عدّ فعلي مع انقطاع الساعة 00


# ─────────────────────────────────────────────────────────────────────────
def irf_gates(df: pd.DataFrame, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """حدث NES حرفياً — الاتجاه معكوس (توفير سيولة ضد الاندفاع)."""
    close, high, low, open_, vol = df["close"], df["high"], df["low"], df["open"], df["volume"]
    tr = core.true_range(high, low, close)
    atr_base = core.sma(core.atr(high, low, close, 14), 100).shift(1)
    vol_base = core.sma(vol, 100).shift(1)
    expansion = (tr >= p["E"] * atr_base) & (vol >= p["V"] * vol_base)
    long_gate = (expansion & (close < open_)).fillna(False)    # انفجار هابط ⟵ شراء
    short_gate = (expansion & (close > open_)).fillna(False)   # انفجار صاعد ⟵ بيع
    return long_gate.to_numpy(), short_gate.to_numpy()


def wgf_gates(df: pd.DataFrame, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """أول شمعة بعد انقطاع >24h بفجوة ≥G×ATR — عكس اتجاه الفجوة."""
    close, high, low, open_ = df["close"], df["high"], df["low"], df["open"]
    time_gap = df.index.to_series().diff() > pd.Timedelta(hours=24)
    gap = open_ - close.shift(1)
    atr_base = core.sma(core.atr(high, low, close, 14), 100).shift(1)
    event = time_gap & (gap.abs() >= p["G"] * atr_base)
    long_gate = (event & (gap < 0)).fillna(False)
    short_gate = (event & (gap > 0)).fillna(False)
    return long_gate.to_numpy(), short_gate.to_numpy()


def ond_gates(df: pd.DataFrame, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """شراء دائماً عند شمعة إغلاق النقد الأمريكي (anomaly موثّقة خارجياً)."""
    hour = df.index.hour
    event = pd.Series(hour == p["anchor_hour"], index=df.index)
    return event.to_numpy(), np.zeros(len(df), dtype=bool)


# (الاسم، الدالة، الأولية، الجيران، نمط h، الفريمات، الرموز-مفتاح)
def build_ideas() -> list[tuple]:
    return [
        ("IRF", irf_gates,
         {"E": 3.0, "V": 2.0, "h_hours": 12},
         [{"E": 2.5}, {"E": 4.0}, {"V": 1.5}, {"V": 3.0}, {"h_hours": 6}, {"h_hours": 24}],
         "hours", ["H1", "H4"], IRF_SYMBOLS),
        ("WGF", wgf_gates,
         {"G": 1.0, "h_hours": 12},
         [{"G": 0.5}, {"G": 2.0}, {"h_hours": 6}, {"h_hours": 24}],
         "hours", ["H1"], WGF_SYMBOLS),
        ("OND", ond_gates,
         {"anchor_hour": OND_ANCHOR_HOUR, "h_bars": OND_H_BARS},
         [{"anchor_hour": OND_ANCHOR_HOUR - 1}, {"anchor_hour": OND_ANCHOR_HOUR + 1},
          {"h_bars": OND_H_BARS + 6}],  # كما سُجِّل: مرساة ±1h و"حتى الافتتاح +6h"
         "bars", ["H1"], OND_SYMBOLS),
    ]


_BARS_PER_HOUR = {"M15": 4, "M30": 2, "H1": 1, "H4": 0.25}


def _h_bars(cell: dict, h_mode: str, tf: str) -> int:
    if h_mode == "hours":
        return max(1, int(round(cell["h_hours"] * _BARS_PER_HOUR[tf])))
    return int(cell["h_bars"])


def main() -> None:
    now = datetime.now(timezone.utc)
    ideas = build_ideas()
    n_gates = sum(len(tfs) * len(syms) for _, _, _, _, _, tfs, syms in ideas)
    expected_fp = n_gates * (1 - CI_LEVEL) / 2

    lines = [
        "# تقرير الفحص المسبق — جولة الحدود (IRF / WGF / OND)\n\n",
        f"تم التوليد: {now.isoformat()} UTC\n\n",
        "**التسجيل المسبق:** الخلايا والبوابات في خطة adaptive-popping-papert.md قبل أي قياس شرطي. "
        f"البوابة لكل خلية أولية: n≥{MIN_EVENTS}، صافي>0، حدّ CI{int(CI_LEVEL*100)} الأدنى>0.\n\n",
        f"**⚠ الإيجابيات الكاذبة:** {n_gates} بوابة × {(1-CI_LEVEL)/2:.1%} ⟹ ≈{expected_fp:.2f} "
        "عبور كاذب متوقَّع بالصدفة.\n\n",
        "**حواجز التكلفة** (من frontier_feasibility.md — سبريد حي + 15tick×2 + عمولة؛ OND + سواب ليلة):\n\n"
        "| الرمز | hurdle | سواب/ليلة |\n|---|---|---|\n",
    ]
    for sym in sorted(MEASURED_HURDLE):
        lines.append(f"| {sym} | {MEASURED_HURDLE[sym]:.5g} | {MEASURED_SWAP_NIGHT.get(sym, 0.0):.5g} |\n")
    lines.append("\n---\n")

    all_passes: list[str] = []
    cache: dict[tuple[str, str], pd.DataFrame] = {}
    needed = {(s, tf) for _, _, _, _, _, tfs, syms in ideas for s in syms for tf in tfs}

    with MT5Client() as client:
        for sym, tf in sorted(needed):
            df = deepest_pull(client, sym, tf, now)
            if df is not None:
                cache[(sym, tf)] = df
                print(f"[data] {sym} {tf}: {len(df)} bars")
            else:
                print(f"[data] {sym} {tf}: FAILED")

    for idea, gate_fn, primary, neighbors, h_mode, tfs, syms in ideas:
        lines.append(f"\n## {idea} — أولية `{primary}`\n\n")
        for sym in syms:
            hurdle = MEASURED_HURDLE[sym]
            if idea == "OND":
                hurdle = hurdle + MEASURED_SWAP_NIGHT.get(sym, 0.0)
            for tf in tfs:
                df = cache.get((sym, tf))
                if df is None:
                    lines.append(f"### {idea} — {sym} × {tf}: ❌ لا بيانات\n\n")
                    continue
                cut = int(len(df) * IN_SAMPLE_RATIO)
                h = _h_bars(primary, h_mode, tf)
                r = evaluate_cell(df, gate_fn, primary, h, cut, hurdle)
                passed = r["n"] >= MIN_EVENTS and r["mean_net"] > 0 and r["ci_low"] > 0
                if passed:
                    all_passes.append(f"{idea} / {sym} / {tf}")
                mark = "✅ **مرّت**" if passed else "❌"
                lines.append(
                    f"### {idea} — {sym} × {tf}: {mark}\n"
                    f"- أولية (h={h}): n={r['n']} | صافي={r['mean_net']:.5g} | "
                    f"CI90=[{r['ci_low']:.5g}, {r['ci_high']:.5g}] | إصابة="
                    + (f"{r['hit_rate']:.1%}" if r["n"] else "—") + "\n"
                )
                print(f"[{idea}] {sym} {tf}: n={r['n']} net={r['mean_net']:.5g} "
                      f"CI_low={r['ci_low']:.5g} -> {'PASS' if passed else 'fail'}")
                rows = []
                for delta in neighbors:
                    cell = {**primary, **delta}
                    hn = _h_bars(cell, h_mode, tf)
                    rn = evaluate_cell(df, gate_fn, cell, hn, cut, hurdle)
                    label = ", ".join(f"{k}={v}" for k, v in delta.items())
                    hit = f"{rn['hit_rate']:.1%}" if rn["n"] else "—"
                    rows.append(f"| {label} | {rn['n']} | {rn['mean_net']:.5g} | "
                                f"[{rn['ci_low']:.5g}, {rn['ci_high']:.5g}] | {hit} |")
                lines.append("\n<details><summary>الجيران</summary>\n\n"
                             "| الخلية | n | صافي | CI90 | إصابة |\n|---|---|---|---|---|\n"
                             + "\n".join(rows) + "\n\n</details>\n\n")
                REPORT_PATH.write_text("".join(lines), encoding="utf-8")

    verdict = "PROCEED" if all_passes else "STOP"
    lines.append(f"\n---\n\n## القرار: **{verdict}**\n\n")
    if all_passes:
        lines.append(f"خلايا مرّت ({len(all_passes)}/{n_gates}؛ المتوقَّع كاذباً ≈{expected_fp:.2f}):\n\n"
                     + "\n".join(f"- {p}" for p in all_passes)
                     + "\n\nتترشّح للفحص الكامل (بناء/Optuna/OOS/walk-forward) بوعي المقارنات المتعددة.\n")
    else:
        lines.append("لا خلية مرّت — وفق قرار الإيقاف الصريح في الخطة: لا بناء ولا Optuna، "
                     "وتُوثَّق النتيجة كاملة. قيمتها: فرضية توفير السيولة (المدعومة بأثرين "
                     "سالبين مستقلين على فوركس/معادن) لا تعبر التكاليف حتى على بنى سوقية مختلفة.\n")
    REPORT_PATH.write_text("".join(lines), encoding="utf-8")
    print(f"\n[done] {verdict} — {len(all_passes)}/{n_gates} (FP~{expected_fp:.2f})")


if __name__ == "__main__":
    main()
