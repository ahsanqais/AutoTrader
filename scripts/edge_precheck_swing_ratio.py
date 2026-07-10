"""edge_precheck_swing_ratio — فحص الحافة المُسبَق لفكرة "نسبة الأرجل التاريخية + التكيّف مع النظام".

الفرضية (كما طرحها المستخدم حرفياً): بدل الحكم على آخر بضع شموع فقط، يرى البوت
القمم/القيعان المؤكَّدة السابقة والمسافات (بوحدات ATR) بينها، ويبني من ذلك توزيعاً
تاريخياً لحجم "الرجل" (swing leg). حين يتشكّل امتداد **غير مؤكَّد بعد** بحجم مشابه
لتوزيع الأرجل التاريخية، يُعتبر هذا "قاع/قمة محتملة" ويُفتح المركز **قبل** التأكيد
الرسمي لـ pivot_len شمعة — لا بديل عن قيد السببية (غير قابل للكسر، مُثبَت للمستخدم
سابقاً)، بل تقدير احتمالي مبكر يستغل معلومات حقيقية متاحة الآن (بلا lookahead).

بديل عن نسب فيبوناتشي الذاتية: العتبة هنا **مُشتقّة تجريبياً** من توزيع الأرجل
المؤكَّدة الفعلي لكل رمز (الوسيط = العتبة الأولية)، لا رقم سحري (0.618) بلا إثبات.

⚠ البوابة (مُسجَّلة قبل رؤية أي رقم شرطي):
    الخلية الأولية: K_pivot=5, hist_window=20, pctl=50 (وسيط الأرجل السببي),
    h=12, نظام=RANGE فقط (ER < وسيط ER الموجود ضمن in-sample — القرار المسبق:
    إشارات الارتداد تُختبر في نظام التذبذب حصراً، لأن نظام الترند مجال MFS
    ومجال الاستمرار لا الارتداد — نفس الدرس من TPC/SRB).
    أحداث مفكوكة العنقدة (تباعد h)، الجانبان مجمّعان (قاع محتمل=شراء، قمة محتملة=بيع،
    الشورت معكوس الإشارة)، على أول 70% من البيانات حصراً.
        يمرّ الرمز إذا: n≥30 و متوسط صافي بعد التكاليف > 0 و حد CI90 الأدنى (block
        bootstrap) > 0. نُكمل البناء إذا مرّ رمز واحد على الأقل. وإلا: توقف وتوثيق.
    خلايا الجوار (نظام=TREND للسياق المباشر على فرضية "التكيّف مع النظام"،
    + K_pivot/hist_window/pctl/h مُجاورة بُعد واحد) — سياق فقط، ليست جزءاً من البوابة.

القياس: close→close بعد h شموع من لحظة الإشارة المبكرة (لا من لحظة التأكيد الرسمي) —
يقيس مباشرة: هل المعلومة المبكرة نافعة قبل أن يعرف pivot_sr.calculate_zigzag رسمياً؟

التكاليف: نفس معايرة TPC (انزلاق 15 tick×2 + عمولة 0.30$/(0.1×contract_size)).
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
from src.strategies.indicators.pivot_sr import calculate_pivots  # noqa: E402

REPORT_PATH = Path(__file__).resolve().parent.parent / "swing_ratio_edge_precheck_report.md"
SYMBOLS = ["XAUUSD.sd", "EURUSD.sd", "USDCAD.sd"]
REQUESTED_YEARS = 5
IN_SAMPLE_RATIO = 0.70
QTY = 0.1
SLIPPAGE_TICKS = 15
COMMISSION = 0.30

PRIMARY = {"K_pivot": 5, "hist_window": 20, "pctl": 50.0, "h": 12, "regime": "range"}
NEIGHBOR_CELLS = [
    {"regime": "trend"},                    # السياق المباشر لفرضية "يتصرف مختلفاً بالترند"
    {"K_pivot": 3}, {"K_pivot": 8},
    {"hist_window": 10}, {"hist_window": 40},
    {"pctl": 40.0}, {"pctl": 60.0},
    {"h": 6}, {"h": 24},
]
ATR_LEN = 14
ER_K = 100          # نافذة كفاءة الاتجاه (Efficiency Ratio) لتصنيف النظام
MIN_LEGS = 3         # حد أدنى من الأرجل السببية قبل بدء توليد إشارات (تجنّب توزيع فارغ)
MIN_EVENTS = 30
CI_LEVEL = 0.90
N_BOOT = 10_000
BLOCK_LEN = 5
SEED = 42


def compute_early_signal_and_regime(
    df: pd.DataFrame, K_pivot: int, hist_window: int, pctl: float, er_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """يعيد (signal, er) — signal: +1 قاع محتمل (شراء)، -1 قمة محتملة (بيع)، 0 لا شيء.
    كل القيم عند الفهرس i مبنية حصراً على بيانات ≤ i (لا lookahead)."""
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    close = df["close"].to_numpy()
    n = len(df)
    atr = core.atr(df["high"], df["low"], df["close"], ATR_LEN).to_numpy()

    pivots = calculate_pivots(df, length=K_pivot)
    raw_ph = pivots["pivot_high"].to_numpy()
    raw_pl = pivots["pivot_low"].to_numpy()

    # Efficiency Ratio — قياس نظام سببي (نفس معايرة TPC)
    close_s = pd.Series(close)
    net = (close_s - close_s.shift(er_k)).abs()
    path = close_s.diff().abs().rolling(er_k).sum()
    er = (net / path).to_numpy()

    last_type = 0        # 0=لا شيء بعد، 1=آخر محور مؤكَّد قمة، -1=آخر محور مؤكَّد قاع
    pending_val = np.nan  # قيمة آخر محور مؤكَّد (تُحدَّث أيضاً عند امتداد نفس النوع)
    extreme_since = np.nan
    swing_amps: list[float] = []  # أرجل مكتملة (تناوب حقيقي) بوحدات ATR — سببي بحت

    signal = np.zeros(n, dtype=np.int8)

    for i in range(n):
        if last_type == 1:
            extreme_since = lows[i] if np.isnan(extreme_since) else min(extreme_since, lows[i])
        elif last_type == -1:
            extreme_since = highs[i] if np.isnan(extreme_since) else max(extreme_since, highs[i])

        if last_type != 0 and not np.isnan(extreme_since) and atr[i] > 0 and len(swing_amps) >= MIN_LEGS:
            cur_amp = abs(extreme_since - pending_val) / atr[i]
            thresh = np.percentile(swing_amps[-hist_window:], pctl)
            if cur_amp >= thresh:
                signal[i] = 1 if last_type == 1 else -1

        got_high = not np.isnan(raw_ph[i])
        got_low = not np.isnan(raw_pl[i])

        if got_high:
            if last_type == -1 and not np.isnan(pending_val) and atr[i] > 0:
                swing_amps.append(abs(raw_ph[i] - pending_val) / atr[i])
            if last_type != 1 or raw_ph[i] > pending_val:
                pending_val = raw_ph[i]
            if last_type != 1:
                last_type = 1
                extreme_since = np.nan

        if got_low:
            if last_type == 1 and not np.isnan(pending_val) and atr[i] > 0:
                swing_amps.append(abs(raw_pl[i] - pending_val) / atr[i])
            if last_type != -1 or raw_pl[i] < pending_val:
                pending_val = raw_pl[i]
            if last_type != -1:
                last_type = -1
                extreme_since = np.nan

    return signal, er


def decluster(signal: np.ndarray, h: int, limit: int) -> list[tuple[int, int]]:
    events: list[tuple[int, int]] = []
    last = -(10**9)
    for i in range(len(signal)):
        if i + h >= limit:
            break
        if i < last + h:
            continue
        if signal[i] != 0:
            events.append((i, int(signal[i])))
            last = i
    return events


def block_bootstrap_ci(x: np.ndarray, n_boot: int, block_len: int, level: float, seed: int) -> tuple[float, float]:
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


def evaluate_cell(
    df: pd.DataFrame, cut: int, cost_price: float, er_median: float,
    K_pivot: int, hist_window: int, pctl: float, h: int, regime: str,
) -> dict:
    signal, er = compute_early_signal_and_regime(df, K_pivot, hist_window, pctl, ER_K)
    regime_mask = (er < er_median) if regime == "range" else (er >= er_median)
    signal = np.where(np.nan_to_num(regime_mask, nan=False), signal, 0)

    events = decluster(signal, h, cut)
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
        "# تقرير فحص الحافة المُسبَق — نسبة الأرجل التاريخية + التكيّف مع النظام\n",
        f"\nتم التوليد: {datetime.now(timezone.utc).isoformat()} UTC\n",
        "\n**الفرضية:** إشارة ارتداد مبكرة (قبل تأكيد pivot_sr الرسمي) حين يبلغ الامتداد "
        "الجاري (بوحدات ATR) عتبة مُشتقّة من توزيع الأرجل التاريخية السببي (الوسيط)، "
        "مُختبرة في نظام التذبذب (ER منخفض) فقط.\n",
        f"\n**البوابة المُسجَّلة مسبقاً:** عند الخلية الأولية "
        f"(K_pivot={PRIMARY['K_pivot']}, hist_window={PRIMARY['hist_window']}, "
        f"pctl={PRIMARY['pctl']}, h={PRIMARY['h']}, نظام={PRIMARY['regime']})، "
        f"يمرّ الرمز إذا n≥{MIN_EVENTS} و متوسط صافي>0 و حدّ CI{int(CI_LEVEL*100)} الأدنى>0. "
        "نُكمل إذا مرّ رمز واحد على الأقل. خلايا الجوار (تتضمّن نظام=TREND) للسياق فقط.\n",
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

        # وسيط ER يُحسب فقط على in-sample (لا تسريب من OOS) — تقسيم غير منتقى بعد رؤية النتائج
        _, er_full = compute_early_signal_and_regime(df, **{k: v for k, v in PRIMARY.items() if k in
                                                              ("K_pivot", "hist_window", "pctl")}, er_k=ER_K)
        er_median = float(np.nanmedian(er_full[:cut]))
        print(f"[{symbol}] {len(df)} شمعة (≈{years:.2f} سنة)، in-sample حتى {cut}، "
              f"حاجز التكلفة={cost_price:.5f}، وسيط ER(in-sample)={er_median:.4f}")

        lines.append(f"\n## {symbol}\n\n")
        lines.append(f"{len(df)} شمعة H1 (≈{years:.2f} سنة، {df.index[0].date()} .. {df.index[-1].date()})، "
                     f"in-sample = أول {cut} شمعة، حاجز التكلفة = {cost_price:.5f} وحدة سعر، "
                     f"وسيط ER (in-sample، K={ER_K}) = {er_median:.4f}\n\n")

        primary = evaluate_cell(df, cut, cost_price, er_median, **PRIMARY)
        passed = (primary["n"] >= MIN_EVENTS and primary["mean_net"] > 0 and primary["ci_low"] > 0)
        if passed:
            gate_passed_symbols.append(symbol)

        lines.append(f"### الخلية الأولية — نظام={PRIMARY['regime']} (البوابة): "
                     f"{'✅ مرّت' if passed else '❌ لم تمرّ'}\n\n")
        lines.append(f"- n={primary['n']} حدث | متوسط إجمالي={primary['mean_gross']:.5f} | "
                     f"**متوسط صافي بعد التكاليف={primary['mean_net']:.5f}** | "
                     f"CI{int(CI_LEVEL*100)}=[{primary['ci_low']:.5f}, {primary['ci_high']:.5f}] | "
                     f"نسبة إصابة={primary['hit_rate']:.1%}\n\n")
        print(f"[{symbol}] أولية(range): n={primary['n']} net={primary['mean_net']:.5f} "
              f"CI=[{primary['ci_low']:.5f},{primary['ci_high']:.5f}] ⟵ {'PASS' if passed else 'FAIL'}")

        lines.append("### خلايا الجوار (سياق فقط — ليست جزءاً من البوابة)\n\n")
        lines.append("| الخلية | n | متوسط صافي | CI90 | إصابة |\n|---|---|---|---|---|\n")
        for delta in NEIGHBOR_CELLS:
            cell = {**PRIMARY, **delta}
            r = evaluate_cell(df, cut, cost_price, er_median, **cell)
            label = ", ".join(f"{k}={v}" for k, v in delta.items())
            hit = f"{r['hit_rate']:.1%}" if r["n"] else "—"
            lines.append(f"| {label} | {r['n']} | {r['mean_net']:.5f} | "
                         f"[{r['ci_low']:.5f}, {r['ci_high']:.5f}] | {hit} |\n")
            print(f"[{symbol}] جوار({label}): n={r['n']} net={r['mean_net']:.5f}")
        lines.append("\n---\n")

    verdict = "PROCEED" if gate_passed_symbols else "STOP"
    lines.append(f"\n## القرار النهائي: **{verdict}**\n\n")
    if gate_passed_symbols:
        lines.append(f"رموز مرّت بالبوابة: {', '.join(gate_passed_symbols)} — الأثر الخام موجود "
                     "ويتجاوز التكاليف بثقة إحصائية في نظام التذبذب؛ ننتقل لبناء الإشارة كاملة "
                     "(الحكم النهائي يبقى للـ out-of-sample في الفحص الكامل، هذا شرط لازم لا كافٍ).\n")
    else:
        lines.append("لا رمز مرّ بالبوابة — الأثر الشرطي الخام غير موجود أو لا يتجاوز التكاليف حتى "
                     "في نظام التذبذب المخصَّص له. وفق البوابة المُسجَّلة مسبقاً: نتوقف هنا ونؤرشف "
                     "الفكرة بلا بناء ولا Optuna. هذه نتيجة كاملة مشروعة، لا فشلاً يُصلَح بمعاملات أخرى.\n")

    REPORT_PATH.write_text("".join(lines), encoding="utf-8")
    print(f"\n[done] {verdict} — التقرير: {REPORT_PATH}")
    print(f"[gate] رموز مرّت: {gate_passed_symbols or 'لا شيء'}")


if __name__ == "__main__":
    main()
