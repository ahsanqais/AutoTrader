"""edge_precheck_tpc — فحص الحافة المُسبَق لاستراتيجية TPC (Trend-Pullback Continuation).

الفكرة المنهجية (pre-registration): ادعاء TPC الجوهري هو توقّع شرطي قابل للقياس بلا أي
كود استراتيجية: E[عائد h شموع أمامية | ترند نظيف + تراجع عميق + استقرار + نظام هادئ] > التكاليف.
نقيسه هنا على **in-sample فقط** (أول 70%، والنوافذ الأمامية لا تتجاوز حدّها) — إن غاب
الأثر الخام، نتوقف ونؤرشف الفكرة فوراً ولا نسمح لـ Optuna بتصنيع حافة من الضجيج.

⚠ البوابة (مُعلنة قبل رؤية أي رقم — راجع خطة adaptive-popping-papert.md):
   عند الخلية الأولية، أحداث مفكوكة العنقدة (de-clustered، تباعد h شموع — يحاكي قيد
   الصفقة الواحدة في المحرك)، الجانبان مجمّعان (عوائد الشورت معكوسة الإشارة):
       يمرّ الرمز إذا: n ≥ 30 حدثاً  و  متوسط العائد الصافي بعد التكاليف > 0
                       و  الحد الأدنى لفترة ثقة 90% (block bootstrap) > 0.
       نُكمل بناء الاستراتيجية إذا مرّ رمز واحد على الأقل. وإلا: توقف وأرشفة.
   خلايا الجوار (بُعد واحد مُغيَّر عن الأولية، بنمط متانة الجوار §3) تُعرض للسياق فقط —
   ليست جزءاً من البوابة (تفادي المقارنات المتعددة).

⚠ سجل تدقيق — إصلاح مواصفة (2026-07-08، قبل حساب أي عائد شرطي):
   المواصفة الأصلية في الخطة (ER≥0.30 عند K=120، وبوابة سكين على نفس شمعة العمق θ=1.5)
   أنتجت **صفر أحداث على كل الرموز** — خطأ معايرة لا دليل سوق: عتبة كوفمان 0.30 تخصّ
   نافذة 10 شموع؛ عند K=120 توزيع ER كله تحت 0.45 (وسيط≈0.088 على الرموز الثلاثة).
   الإصلاح استند إلى **معدلات المرور غير الشرطية فقط** (لم يُحسب أي عائد شرطي قبله):
     - ER≥0.10 (فوق الوسيط تقريباً — المعنى المقصود أصلاً: "ترند أنظف من المعتاد").
     - بوابة السكين حُذفت من الفحص المسبق (تناقض بنيوي مع عمق z على نفس الشمعة؛
       تبقى تحسين توقيت على مستوى الاستراتيجية لاحقاً، مُعلنة من الآن).
     - θ الأولية 1.0 (كانت 1.5 — نادرة لدرجة إفراغ العيّنة؛ 1.5 بقيت خلية جوار).
   الجدوى بعد الإصلاح: ~100+ حدث مفكوك العنقدة لكل رمز (فوق عتبة 30 بوضوح).

⚠ التوقّع الشرطي هنا close→close (بلا نمذجة دخول الشمعة التالية أو SL/TP) — شرط لازم
   لا كافٍ: وجوده لا يضمن PF≥1.2، لكن غيابه يقتل الفكرة قبل صرف أي جهد عليها.

التكاليف بوحدات السعر: انزلاق 15 tick × نقطة الرمز × 2 (دخول+خروج) + عمولة 0.30$
محوَّلة لوحدات سعر عبر (0.30 / (qty=0.1 × contract_size)) — نفس معايرة المحرك.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.execution.mt5_client import MT5Client  # noqa: E402
from src.strategies.indicators import core  # noqa: E402

REPORT_PATH = Path(__file__).resolve().parent.parent / "tpc_edge_precheck_report.md"
SYMBOLS = ["XAUUSD.sd", "EURUSD.sd", "USDCAD.sd"]
REQUESTED_YEARS = 5
IN_SAMPLE_RATIO = 0.70
QTY = 0.1
SLIPPAGE_TICKS = 15
COMMISSION = 0.30

# الخلية الأولية المُسجَّلة مسبقاً + جيرانها (بُعد واحد فقط يتغيّر — نمط §3، لا مسح كارتيزي)
# ملاحظة: هذه المواصفة المُصلَحة (راجع سجل التدقيق أعلاه) — الأصلية أفرغت العيّنة.
PRIMARY = {"K": 120, "m": 5, "theta": 1.0, "h": 12}
NEIGHBOR_CELLS = [
    {"K": 60}, {"K": 240},
    {"m": 3}, {"m": 8},
    {"theta": 0.75}, {"theta": 1.5},
    {"h": 6}, {"h": 24},
]
ER_MIN = 0.10            # مُثبَّت — مُعايَر لِـK=120 من التوزيع غير الشرطي (راجع سجل التدقيق)
REGIME_BASELINE = 100    # مُثبَّت
REGIME_SPIKE_MULT = 2.0  # مُثبَّت — نفس فيتو Breakout v2
MIN_EVENTS = 30
CI_LEVEL = 0.90
N_BOOT = 10_000
BLOCK_LEN = 5
SEED = 42


def compute_gates(df: pd.DataFrame, K: int, m: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """يعيد (long_gate, short_gate) كمصفوفات bool — كل شيء من بيانات ≤ t (لا lookahead)."""
    close, high, low = df["close"], df["high"], df["low"]
    atr = core.atr(high, low, close, 14)

    net = (close - close.shift(K)).abs()
    path = close.diff().abs().rolling(K).sum()
    er = net / path

    z = (close - close.shift(m)) / (atr * np.sqrt(m))

    atr_baseline = core.sma(atr, REGIME_BASELINE).shift(1)
    regime_ok = atr < (atr_baseline * REGIME_SPIKE_MULT)

    trend_up = close > close.shift(K)
    trend_dn = close < close.shift(K)
    er_ok = er >= ER_MIN

    # بوابة السكين ليست هنا عمداً — راجع سجل التدقيق في رأس الملف (تحسين توقيت
    # على مستوى الاستراتيجية لاحقاً؛ الفحص المسبق يقيس الفرضية الخام وحدها).
    long_gate = (trend_up & er_ok & (z <= -theta) & regime_ok).fillna(False)
    short_gate = (trend_dn & er_ok & (z >= theta) & regime_ok).fillna(False)
    return long_gate.to_numpy(), short_gate.to_numpy()


def decluster_joint(long_gate: np.ndarray, short_gate: np.ndarray, h: int, limit: int) -> list[tuple[int, int]]:
    """أحداث (فهرس، جانب) مفكوكة العنقدة معاً بتباعد h — يحاكي قيد الصفقة الواحدة.
    limit = آخر فهرس مسموح (يضمن i+h داخل in-sample حصراً)."""
    events: list[tuple[int, int]] = []
    last = -(10**9)
    for i in range(len(long_gate)):
        if i + h >= limit:
            break
        if i < last + h:
            continue
        if long_gate[i]:
            events.append((i, 1))
            last = i
        elif short_gate[i]:
            events.append((i, -1))
            last = i
    return events


def block_bootstrap_ci(x: np.ndarray, n_boot: int, block_len: int, level: float, seed: int) -> tuple[float, float]:
    """moving-block bootstrap (دائري) لمتوسط x — أمتن من iid مع أي ارتباط تسلسلي متبقٍّ."""
    n = len(x)
    if n == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_len)[None, None, :]) % n
    samples = x[idx.reshape(n_boot, -1)[:, :n]]
    means = samples.mean(axis=1)
    alpha = 1.0 - level
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def evaluate_cell(df: pd.DataFrame, cut: int, cost_price: float, K: int, m: int, theta: float, h: int) -> dict:
    long_gate, short_gate = compute_gates(df, K, m, theta)
    events = decluster_joint(long_gate, short_gate, h, cut)
    close = df["close"].to_numpy()
    if not events:
        return {"n": 0, "mean_gross": float("nan"), "mean_net": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan"), "hit_rate": float("nan")}
    rets = np.array([side * (close[i + h] - close[i]) - cost_price for i, side in events])
    ci_low, ci_high = block_bootstrap_ci(rets, N_BOOT, BLOCK_LEN, CI_LEVEL, SEED)
    return {
        "n": len(rets),
        "mean_gross": float(rets.mean() + cost_price),
        "mean_net": float(rets.mean()),
        "ci_low": ci_low, "ci_high": ci_high,
        "hit_rate": float((rets > 0).mean()),
    }


def main() -> None:
    lines = [
        "# تقرير فحص الحافة المُسبَق — TPC (Trend-Pullback Continuation)\n",
        f"\nتم التوليد: {datetime.now(timezone.utc).isoformat()} UTC\n",
        "\n**البوابة المُسجَّلة مسبقاً** (قبل رؤية أي رقم): عند الخلية الأولية "
        f"(K={PRIMARY['K']}, m={PRIMARY['m']}, θ={PRIMARY['theta']}, h={PRIMARY['h']})، "
        f"يمرّ الرمز إذا n≥{MIN_EVENTS} و متوسط صافي>0 و حدّ CI{int(CI_LEVEL*100)} الأدنى>0. "
        "نُكمل إذا مرّ رمز واحد على الأقل. خلايا الجوار للسياق فقط.\n",
        "\n**القياس:** close→close بعد h شموع، أحداث مفكوكة العنقدة بتباعد h (يحاكي قيد "
        "الصفقة الواحدة)، الجانبان مجمّعان (شورت معكوس الإشارة)، على أول "
        f"{IN_SAMPLE_RATIO:.0%} من البيانات حصراً (النوافذ الأمامية لا تتجاوز الحد).\n",
        "\n**⚠ سجل تدقيق:** المواصفة الأصلية (ER≥0.30 عند K=120 + بوابة سكين على شمعة "
        "العمق نفسها + θ=1.5) أنتجت صفر أحداث على كل الرموز — خطأ معايرة (عتبة كوفمان 0.30 "
        "تخص نافذة 10 شموع لا 120؛ وسيط ER عند K=120 ≈ 0.088 على الرموز الثلاثة). أُصلحت "
        "المواصفة استناداً لمعدلات المرور غير الشرطية **فقط** (لم يُحسب أي عائد شرطي قبل "
        "الإصلاح): ER≥0.10، حذف بوابة السكين من الفحص (تبقى تحسيناً على مستوى الاستراتيجية)، "
        "θ أولية = 1.0. التفاصيل في رأس scripts/edge_precheck_tpc.py.\n",
        "\n---\n",
    ]
    gate_passed_symbols: list[str] = []

    for symbol in SYMBOLS:
        print(f"\n[{symbol}] سحب البيانات...")
        with MT5Client() as client:
            spec = client.symbol_spec(symbol)
            end = datetime.now(timezone.utc)
            start = end - timedelta(days=365 * REQUESTED_YEARS)
            df = client.copy_rates(symbol, "H1", start, end)

        cut = int(len(df) * IN_SAMPLE_RATIO)
        years = (df.index[-1] - df.index[0]).days / 365.25
        cost_price = 2 * SLIPPAGE_TICKS * spec.point + COMMISSION / (QTY * spec.trade_contract_size)
        print(f"[{symbol}] {len(df)} شمعة (≈{years:.2f} سنة)، in-sample حتى الفهرس {cut}، "
              f"حاجز التكلفة={cost_price:.5f} (وحدات سعر)")

        lines.append(f"\n## {symbol}\n\n")
        lines.append(f"{len(df)} شمعة H1 (≈{years:.2f} سنة، {df.index[0].date()} .. {df.index[-1].date()})، "
                     f"in-sample = أول {cut} شمعة، حاجز التكلفة = {cost_price:.5f} وحدة سعر "
                     f"(انزلاق {SLIPPAGE_TICKS}tick×2 + عمولة {COMMISSION}$/({QTY}×{spec.trade_contract_size:g}))\n\n")

        primary = evaluate_cell(df, cut, cost_price, **PRIMARY)
        passed = (primary["n"] >= MIN_EVENTS and primary["mean_net"] > 0 and primary["ci_low"] > 0)
        if passed:
            gate_passed_symbols.append(symbol)

        lines.append(f"### الخلية الأولية (البوابة): {'✅ مرّت' if passed else '❌ لم تمرّ'}\n\n")
        lines.append(f"- n={primary['n']} حدث | متوسط إجمالي={primary['mean_gross']:.5f} | "
                     f"**متوسط صافي بعد التكاليف={primary['mean_net']:.5f}** | "
                     f"CI{int(CI_LEVEL*100)}=[{primary['ci_low']:.5f}, {primary['ci_high']:.5f}] | "
                     f"نسبة إصابة={primary['hit_rate']:.1%}\n\n")
        print(f"[{symbol}] أولية: n={primary['n']} net={primary['mean_net']:.5f} "
              f"CI=[{primary['ci_low']:.5f},{primary['ci_high']:.5f}] ⟵ {'PASS' if passed else 'FAIL'}")

        lines.append("### خلايا الجوار (سياق فقط — ليست جزءاً من البوابة)\n\n")
        lines.append("| الخلية | n | متوسط صافي | CI90 | إصابة |\n|---|---|---|---|---|\n")
        for delta in NEIGHBOR_CELLS:
            cell = {**PRIMARY, **delta}
            r = evaluate_cell(df, cut, cost_price, **cell)
            label = ", ".join(f"{k}={v}" for k, v in delta.items())
            hit = f"{r['hit_rate']:.1%}" if r["n"] else "—"
            lines.append(f"| {label} | {r['n']} | {r['mean_net']:.5f} | "
                         f"[{r['ci_low']:.5f}, {r['ci_high']:.5f}] | {hit} |\n")
        lines.append("\n---\n")

    verdict = "PROCEED" if gate_passed_symbols else "STOP"
    lines.append(f"\n## القرار النهائي: **{verdict}**\n\n")
    if gate_passed_symbols:
        lines.append(f"رموز مرّت بالبوابة: {', '.join(gate_passed_symbols)} — "
                     "الأثر الخام موجود ويتجاوز التكاليف بثقة إحصائية؛ ننتقل لبناء الاستراتيجية "
                     "والفحص الكامل (الحكم النهائي يبقى للـ out-of-sample في الفحص الكامل، "
                     "هذا شرط لازم لا كافٍ).\n")
    else:
        lines.append("لا رمز مرّ بالبوابة — الأثر الشرطي الخام غير موجود أو لا يتجاوز التكاليف. "
                     "وفق البوابة المُسجَّلة مسبقاً: نتوقف هنا ونؤرشف فكرة TPC بلا بناء ولا Optuna. "
                     "هذه نتيجة كاملة مشروعة، لا فشلاً يُصلَح بإعادة المحاولة بمعاملات أخرى.\n")

    REPORT_PATH.write_text("".join(lines), encoding="utf-8")
    print(f"\n[done] {verdict} — التقرير: {REPORT_PATH}")
    print(f"[gate] رموز مرّت: {gate_passed_symbols or 'لا شيء'}")


if __name__ == "__main__":
    main()
