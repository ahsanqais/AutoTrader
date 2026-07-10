"""edge_precheck — إطار فحص الحافة المُسبَق العام (pre-registration)، عبر أفكار × رموز × فريمات.

تعميم للنمط الذي أثبت نفسه في جولة TPC (scripts/edge_precheck_tpc.py): قياس التوقّع
الشرطي الخام E[عائد أمامي | حدث] صافي التكاليف على in-sample فقط، ببوابة مُعلنة قبل رؤية
أي رقم — **Optuna لا يعمل إلا على الخلايا التي تمرّ من هنا** (خطة توسيع الفريمات 2026-07-08).

الأفكار المُعرَّفة:
    NES      — حدث انفجار (مدى + tick volume معاً) بأفق **ساعات** (12h أولية) — وكيل الأخبار.
               فريمات: M15, M30, H1, H4 (D1 مستبعد منطقياً — صدمة الخبر ظاهرة ساعات).
    BREAKOUT — إشارات BreakoutStrategy المؤرشفة نفسها (فريمات جديدة فقط: M15, M30, H4, D1).
    TPC      — بوابات الارتداد-مع-الترند من جولة TPC (فريمات جديدة فقط: M15, M30, H4, D1).

⚠ البوابة (لكل خلية أولية): n ≥ 30 حدثاً مفكوك العنقدة، متوسط صافي > 0، حدّ CI90
   الأدنى > 0 (moving-block bootstrap). خلايا الجوار (±بُعد واحد) سياق فقط.

⚠ رياضيات الإيجابيات الكاذبة (تُنشر في التقرير): 48 بوابة أولية × 5% أحادي الجانب
   ⟹ ≈2.4 عبور كاذب متوقَّع بالصدفة وحدها. عبور واحد معزول ≠ حافة — الفحص الكامل
   (OOS + walk-forward) يبقى القاضي؛ هذا فلتر يوفّر الجهد، لا حكم نهائي.

⚠ M1 متاح لأسبوعين فقط لدى الوسيط (tf_depth_matrix.md) — لا Bar Magnifier تاريخي
   لفحوص M15/M30 اللاحقة؛ ستعمل بالتراجع المتشائم الصريح مع نشر نسبته.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.execution.mt5_client import MT5Client, MT5ConnectionError  # noqa: E402
from src.strategies.breakout import BreakoutStrategy  # noqa: E402
from src.strategies.indicators import core  # noqa: E402

REPORT_PATH = Path(__file__).resolve().parent.parent / "nes_edge_precheck_report.md"
SYMBOLS = ["XAUUSD.sd", "EURUSD.sd", "USDCAD.sd", "XAGUSD.sd"]
IN_SAMPLE_RATIO = 0.70
QTY = 0.1
SLIPPAGE_TICKS = 15
COMMISSION = 0.30
MIN_EVENTS = 30
CI_LEVEL = 0.90
N_BOOT = 10_000
BLOCK_LEN = 5
SEED = 42

_BARS_PER_HOUR = {"M15": 4, "M30": 2, "H1": 1, "H4": 0.25, "D1": 1 / 24}

_STAGED_STARTS = [
    datetime(2005, 1, 1, tzinfo=timezone.utc),
    datetime(2015, 1, 1, tzinfo=timezone.utc),
    datetime(2020, 9, 1, tzinfo=timezone.utc),
    datetime(2023, 1, 1, tzinfo=timezone.utc),
    datetime(2024, 7, 1, tzinfo=timezone.utc),
    datetime(2025, 7, 1, tzinfo=timezone.utc),
]


# ─────────────────────────────────────────────────────────────────────────
# تعريفات بوابات الأحداث (كلها من بيانات ≤ t — بلا lookahead)
# ─────────────────────────────────────────────────────────────────────────
def nes_gates(df: pd.DataFrame, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """انفجار مدى+حجم متزامن (بصمة الخبر) — الاتجاه من جسد شمعة الانفجار نفسها."""
    close, high, low, open_, vol = df["close"], df["high"], df["low"], df["open"], df["volume"]
    tr = core.true_range(high, low, close)
    atr_base = core.sma(core.atr(high, low, close, 14), 100).shift(1)
    vol_base = core.sma(vol, 100).shift(1)
    expansion = (tr >= p["E"] * atr_base) & (vol >= p["V"] * vol_base)
    long_gate = (expansion & (close > open_)).fillna(False)
    short_gate = (expansion & (close < open_)).fillna(False)
    return long_gate.to_numpy(), short_gate.to_numpy()


def breakout_gates(df: pd.DataFrame, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """إشارات BreakoutStrategy المؤرشفة حرفياً (زناد الموقع) — عبر الصنف نفسه."""
    strat = BreakoutStrategy({
        "donchian_len": p["donchian_len"],
        "use_atr_confirm": True, "atr_confirm_mult": p["atr_confirm_mult"],
        "use_vol": True, "vol_len": 20, "vol_mult": 1.2,
        "use_trend_filter": False, "use_regime_filter": False, "use_session": False,
    })
    sig = strat.generate_signals(df)["signal"].to_numpy()
    return sig == 1, sig == -1


def tpc_gates(df: pd.DataFrame, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """بوابات TPC كما في edge_precheck_tpc.py (ترند نظيف + تراجع عميق + نظام هادئ)."""
    close, high, low = df["close"], df["high"], df["low"]
    atr = core.atr(high, low, close, 14)
    K, m, theta = p["K"], p["m"], p["theta"]
    er = (close - close.shift(K)).abs() / close.diff().abs().rolling(K).sum()
    z = (close - close.shift(m)) / (atr * np.sqrt(m))
    regime_ok = atr < (core.sma(atr, 100).shift(1) * 2.0)
    er_ok = er >= 0.10
    long_gate = ((close > close.shift(K)) & er_ok & (z <= -theta) & regime_ok).fillna(False)
    short_gate = ((close < close.shift(K)) & er_ok & (z >= theta) & regime_ok).fillna(False)
    return long_gate.to_numpy(), short_gate.to_numpy()


# (الاسم، دالة البوابات، الخلية الأولية، جيران ±بُعد واحد، نمط الأفق، الفريمات)
IDEAS = [
    ("NES", nes_gates,
     {"E": 3.0, "V": 2.0, "h_hours": 12},
     [{"E": 2.5}, {"E": 4.0}, {"V": 1.5}, {"V": 3.0}, {"h_hours": 6}, {"h_hours": 24}],
     "hours", ["M15", "M30", "H1", "H4"]),
    ("BREAKOUT", breakout_gates,
     {"donchian_len": 20, "atr_confirm_mult": 0.5, "h_bars": 12},
     [{"donchian_len": 10}, {"donchian_len": 40}, {"atr_confirm_mult": 0.0},
      {"atr_confirm_mult": 1.0}, {"h_bars": 6}, {"h_bars": 24}],
     "bars", ["M15", "M30", "H4", "D1"]),
    ("TPC", tpc_gates,
     {"K": 120, "m": 5, "theta": 1.0, "h_bars": 12},
     [{"K": 60}, {"K": 240}, {"theta": 0.75}, {"theta": 1.5}, {"h_bars": 6}, {"h_bars": 24}],
     "bars", ["M15", "M30", "H4", "D1"]),
]


# ─────────────────────────────────────────────────────────────────────────
# محرك القياس (نفس منهجية edge_precheck_tpc.py حرفياً)
# ─────────────────────────────────────────────────────────────────────────
def _h_bars(cell: dict, h_mode: str, tf: str) -> int:
    if h_mode == "hours":
        return max(1, int(round(cell["h_hours"] * _BARS_PER_HOUR[tf])))
    return int(cell["h_bars"])


def decluster_joint(long_gate: np.ndarray, short_gate: np.ndarray, h: int, limit: int) -> list[tuple[int, int]]:
    events, last = [], -(10**9)
    for i in range(len(long_gate)):
        if i + h >= limit:
            break
        if i < last + h:
            continue
        if long_gate[i]:
            events.append((i, 1)); last = i
        elif short_gate[i]:
            events.append((i, -1)); last = i
    return events


def block_bootstrap_ci(x: np.ndarray, n_boot: int, block_len: int, level: float, seed: int) -> tuple[float, float]:
    n = len(x)
    if n == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_len)[None, None, :]) % n
    means = x[idx.reshape(n_boot, -1)[:, :n]].mean(axis=1)
    alpha = 1.0 - level
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def evaluate_cell(df: pd.DataFrame, gate_fn, cell: dict, h: int, cut: int, cost_price: float) -> dict:
    long_gate, short_gate = gate_fn(df, cell)
    events = decluster_joint(long_gate, short_gate, h, cut)
    close = df["close"].to_numpy()
    if not events:
        return {"n": 0, "mean_net": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "hit_rate": float("nan")}
    rets = np.array([side * (close[i + h] - close[i]) - cost_price for i, side in events])
    ci_low, ci_high = block_bootstrap_ci(rets, N_BOOT, BLOCK_LEN, CI_LEVEL, SEED)
    return {"n": len(rets), "mean_net": float(rets.mean()), "ci_low": ci_low,
            "ci_high": ci_high, "hit_rate": float((rets > 0).mean())}


def deepest_pull(client: MT5Client, symbol: str, tf: str, now: datetime) -> pd.DataFrame | None:
    for start in _STAGED_STARTS:
        try:
            return client.copy_rates(symbol, tf, start, now)
        except MT5ConnectionError:
            continue
    return None


def main() -> None:
    now = datetime.now(timezone.utc)
    n_primary_gates = sum(len(tfs) for _, _, _, _, _, tfs in IDEAS) * len(SYMBOLS)
    expected_fp = n_primary_gates * (1 - CI_LEVEL) / 2  # أحادي الجانب

    lines = [
        "# تقرير الفحص المُسبَق الشامل — NES + الأفكار المؤرشفة عبر الفريمات\n\n",
        f"تم التوليد: {now.isoformat()} UTC\n\n",
        f"**البوابة المُسجَّلة مسبقاً** (لكل خلية أولية): n≥{MIN_EVENTS} حدثاً مفكوك العنقدة، "
        f"متوسط صافي>0، حدّ CI{int(CI_LEVEL*100)} الأدنى>0. الجيران سياق فقط.\n\n",
        f"**⚠ رياضيات الإيجابيات الكاذبة:** {n_primary_gates} بوابة أولية × "
        f"{(1-CI_LEVEL)/2:.1%} أحادي الجانب ⟹ **≈{expected_fp:.1f} عبور كاذب متوقَّع بالصدفة "
        "وحدها**. عبور معزول واحد يُقرأ كمرشّح للفحص الكامل (OOS+walk-forward يقضيان)، لا كحافة.\n\n",
        "**السياق:** M1 متاح لأسبوعين فقط (tf_depth_matrix.md) — فحوص M15/M30 الكاملة اللاحقة "
        "ستعمل بالتراجع المتشائم الصريح. الأعماق: M15≈2y، M30≈3.5y، H1/H4/D1≈5.8y.\n\n---\n",
    ]

    all_passes: list[str] = []
    data_cache: dict[tuple[str, str], pd.DataFrame] = {}

    with MT5Client() as client:
        specs = {s: client.symbol_spec(s) for s in SYMBOLS}
        needed_tfs = {tf for _, _, _, _, _, tfs in IDEAS for tf in tfs}
        for symbol in SYMBOLS:
            for tf in sorted(needed_tfs):
                t0 = time.perf_counter()
                df = deepest_pull(client, symbol, tf, now)
                if df is not None:
                    data_cache[(symbol, tf)] = df
                    print(f"[data] {symbol} {tf}: {len(df)} bars ({time.perf_counter()-t0:.1f}s)")
                else:
                    print(f"[data] {symbol} {tf}: FAILED")

    for idea_name, gate_fn, primary, neighbors, h_mode, tfs in IDEAS:
        lines.append(f"\n## الفكرة: {idea_name}\n")
        lines.append(f"الخلية الأولية: `{primary}` — أفق بنمط **{h_mode}**\n\n")
        for symbol in SYMBOLS:
            spec = specs[symbol]
            cost_price = 2 * SLIPPAGE_TICKS * spec.point + COMMISSION / (QTY * spec.trade_contract_size)
            for tf in tfs:
                df = data_cache.get((symbol, tf))
                if df is None:
                    lines.append(f"### {symbol} × {tf}: ❌ لا بيانات\n\n")
                    continue
                cut = int(len(df) * IN_SAMPLE_RATIO)
                h = _h_bars(primary, h_mode, tf)
                r = evaluate_cell(df, gate_fn, primary, h, cut, cost_price)
                passed = r["n"] >= MIN_EVENTS and r["mean_net"] > 0 and r["ci_low"] > 0
                mark = "✅ **مرّت**" if passed else "❌"
                if passed:
                    all_passes.append(f"{idea_name} / {symbol} / {tf}")
                lines.append(
                    f"### {idea_name} — {symbol} × {tf}: {mark}\n"
                    f"- أولية (h={h} شمعة): n={r['n']} | صافي={r['mean_net']:.5f} | "
                    f"CI90=[{r['ci_low']:.5f}, {r['ci_high']:.5f}] | إصابة="
                    + (f"{r['hit_rate']:.1%}" if r["n"] else "—") + "\n"
                )
                print(f"[{idea_name}] {symbol} {tf}: n={r['n']} net={r['mean_net']:.5f} "
                      f"CI_low={r['ci_low']:.5f} -> {'PASS' if passed else 'fail'}")
                neighbor_rows = []
                for delta in neighbors:
                    cell = {**primary, **delta}
                    hn = _h_bars(cell, h_mode, tf)
                    rn = evaluate_cell(df, gate_fn, cell, hn, cut, cost_price)
                    label = ", ".join(f"{k}={v}" for k, v in delta.items())
                    hitn = f"{rn['hit_rate']:.1%}" if rn["n"] else "—"
                    neighbor_rows.append(
                        f"| {label} | {rn['n']} | {rn['mean_net']:.5f} | "
                        f"[{rn['ci_low']:.5f}, {rn['ci_high']:.5f}] | {hitn} |")
                lines.append("\n<details><summary>الجيران</summary>\n\n"
                             "| الخلية | n | صافي | CI90 | إصابة |\n|---|---|---|---|---|\n"
                             + "\n".join(neighbor_rows) + "\n\n</details>\n\n")
                REPORT_PATH.write_text("".join(lines), encoding="utf-8")

    verdict = "PROCEED" if all_passes else "STOP"
    lines.append(f"\n---\n\n## القرار النهائي: **{verdict}**\n\n")
    if all_passes:
        lines.append(f"خلايا مرّت ({len(all_passes)} من {n_primary_gates}؛ المتوقَّع كاذباً ≈{expected_fp:.1f}):\n\n"
                     + "\n".join(f"- {p}" for p in all_passes)
                     + "\n\nالخلايا الناجية تترشّح للفحص الكامل (بناء/Optuna/OOS/walk-forward) — "
                     "وعددها يُقارن بالمتوقَّع الكاذب قبل أي حماس.\n")
    else:
        lines.append("لا خلية مرّت عبر 48 بوابة أولية (3 أفكار × 4 رموز × 4 فريمات) — "
                     "وفق البوابة المُسجَّلة مسبقاً: لا بناء ولا Optuna لأي فكرة على أي فريم. "
                     "نتيجة كاملة مشروعة تُوثَّق كما هي.\n")
    REPORT_PATH.write_text("".join(lines), encoding="utf-8")
    print(f"\n[done] {verdict} — {len(all_passes)} passes / {n_primary_gates} gates (expected FP ~{expected_fp:.1f})")
    print(f"[report] {REPORT_PATH}")


if __name__ == "__main__":
    main()
