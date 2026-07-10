"""optimize — أمثلة آلية تُرمِّز بروتوكول الدستور (§2–3) في كود، لا انضباط يدوي.

يطبّق حرفياً:
    - تقسيم in-sample / out-of-sample؛ الحكم النهائي على out-of-sample فقط (§2.2).
    - Walk-forward: طوّر على نافذة → اختبر على التالية → تقدّم (§2.2).
    - بوابات القرار المسبقة (§2.1): PF ≥ 1.2 و Max DD < 20% ⟵ تستاهل.
      PF < 1.0 ⟵ أرشفة. بين البينين ⟵ بيانات أطول، لا تعديلات أكثر (لا يُعاد البحث تلقائياً).
    - فحص متانة الجوار ±20% (§3 دفاع #2): إعداد فائز ينهار عند تغييره قليلاً = curve-fit مرفوض.
    - كل جولة Optuna تُسجَّل (معاملات + مقاييس) — سجل شفّاف بديل عن "سبب التغيير قبل النتيجة" اليدوي.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import optuna
import pandas as pd

from src.backtesting.engine import BacktestConfig, BacktestEngine
from src.backtesting.metrics import BacktestMetrics, compute_metrics
from src.strategies.base import BaseStrategy

optuna.logging.set_verbosity(optuna.logging.WARNING)  # سجلّنا الخاص (trials_frame) أوضح من سجلّ optuna


@dataclass(frozen=True)
class ParamSpec:
    """مدى بحث لمعامل واحد — يُترجم إلى trial.suggest_* في Optuna."""

    name: str
    low: float
    high: float
    step: float | None = None
    is_int: bool = False

    def suggest(self, trial: optuna.Trial) -> float | int:
        if self.is_int:
            step = int(self.step) if self.step else 1
            return trial.suggest_int(self.name, int(self.low), int(self.high), step=step)
        return trial.suggest_float(self.name, self.low, self.high, step=self.step)

    def perturb(self, value: float, pct: float) -> float:
        """يُطبَّق لفحص متانة الجوار — يُحافظ على الحدود ونوع القيمة."""
        delta = value * pct
        new_val = max(self.low, min(self.high, value + delta))
        return int(round(new_val)) if self.is_int else new_val


Verdict = Literal["accept", "archive", "inconclusive"]


@dataclass
class OptimizationResult:
    best_params: dict[str, Any]
    in_sample_metrics: BacktestMetrics
    out_of_sample_metrics: BacktestMetrics
    neighborhood_robust: bool
    neighborhood_report: dict[str, dict[str, float]] = field(default_factory=dict)
    trials_frame: pd.DataFrame = field(default_factory=pd.DataFrame)
    verdict: Verdict = "inconclusive"

    def summary(self) -> str:
        return (
            f"verdict={self.verdict}  robust={self.neighborhood_robust}\n"
            f"  in-sample:     {self.in_sample_metrics.summary()}\n"
            f"  out-of-sample: {self.out_of_sample_metrics.summary()}\n"
            f"  params: {self.best_params}"
        )


def split_in_out_sample(
    df: pd.DataFrame, in_sample_ratio: float = 0.70
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """تقسيم زمني بسيط — لا خلط عشوائي (يحافظ على الترتيب الزمني، دستور §2.2)."""
    cut = int(len(df) * in_sample_ratio)
    return df.iloc[:cut], df.iloc[cut:]


def _score(metrics: BacktestMetrics, min_trades: int, max_dd_threshold: float) -> float:
    """دالة الهدف لـ Optuna: PF عند استيفاء الشروط، وإلا عقوبة تحت الصفر (لا تُختار أبداً)."""
    if metrics.num_trades < min_trades:
        return -1.0 + metrics.num_trades / max(min_trades, 1)  # كلما زاد العدد، عقوبة أخف
    if metrics.max_drawdown_pct >= max_dd_threshold:
        return -0.5
    if metrics.profit_factor != metrics.profit_factor:  # NaN
        return -1.0
    return min(metrics.profit_factor, 10.0)  # سقف يمنع inf من كسر الترتيب


def classify_verdict(
    metrics: BacktestMetrics, pf_threshold: float = 1.2, max_dd_threshold: float = 0.20
) -> Verdict:
    """بوابة القرار المسبقة (§2.1) — لا حكم بأثر رجعي."""
    if metrics.profit_factor >= pf_threshold and metrics.max_drawdown_pct < max_dd_threshold:
        return "accept"
    if metrics.profit_factor < 1.0:
        return "archive"
    return "inconclusive"  # بين البينين ⟵ بيانات أطول، لا تعديلات أكثر


def run_optimization(
    df: pd.DataFrame,
    strategy_factory: Callable[[dict[str, Any]], BaseStrategy],
    param_space: list[ParamSpec],
    fixed_params: dict[str, Any],
    engine_config: BacktestConfig,
    n_trials: int = 100,
    in_sample_ratio: float = 0.70,
    min_trades: int = 100,
    pf_threshold: float = 1.2,
    max_dd_threshold: float = 0.20,
    neighborhood_pct: float = 0.20,
    seed: int = 42,
    m1_df: pd.DataFrame | None = None,
    n_jobs: int = 1,
) -> OptimizationResult:
    """بحث Optuna على in-sample، حكم نهائي على out-of-sample، ثم فحص متانة الجوار.

    Args:
        n_jobs: تمرير مباشر لـ study.optimize (Optuna) — -1 يستخدم كل الأنوية. تحذير:
            هذا توازٍ بالخيوط (threading) لا بالعمليات؛ حلقة المحرك بايثون خالص CPU-bound
            محكومة بالـ GIL فلا تستفيد توازياً حقيقياً من هذا (عمليات pandas/numpy الداخلية
            نفسها قد تستفيد جزئياً). الكلفة الحقيقية: ترتيب التجارب يصبح غير حتمي (نتائج
            trials_frame قد تختلف بين تشغيلتين بنفس seed) — احفظ best_params/verdict الفعليين
            كدليل التدقيق الدائم، لا افتراض قابلية إعادة الإنتاج الحرفية.
        strategy_factory: دالة تبني نسخة استراتيجية من dict معاملات (مثال: MFSStrategy).
        param_space: معاملات قابلة للبحث فقط (غير المذكورة تبقى ثابتة من fixed_params).
        fixed_params: معاملات ثابتة (لا تُبحث) تُدمج مع كل تجربة.
    """
    in_df, out_df = split_in_out_sample(df, in_sample_ratio)
    engine = BacktestEngine(engine_config)
    trial_records: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = {**fixed_params, **{spec.name: spec.suggest(trial) for spec in param_space}}
        strategy = strategy_factory(params)
        result = engine.run(in_df, strategy, m1_df=m1_df)
        metrics = compute_metrics(result.trades_frame(), engine_config.initial_capital)
        score = _score(metrics, min_trades, max_dd_threshold)
        trial_records.append({
            **{spec.name: params[spec.name] for spec in param_space},
            "score": score, "pf": metrics.profit_factor, "num_trades": metrics.num_trades,
            "max_dd_pct": metrics.max_drawdown_pct, "net_profit": metrics.net_profit,
        })
        return score

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs, show_progress_bar=False)

    best_params = {**fixed_params, **study.best_params}
    best_strategy = strategy_factory(best_params)
    in_result = engine.run(in_df, best_strategy, m1_df=m1_df)
    in_metrics = compute_metrics(in_result.trades_frame(), engine_config.initial_capital)

    out_strategy = strategy_factory(best_params)
    out_result = engine.run(out_df, out_strategy, m1_df=m1_df)
    out_metrics = compute_metrics(out_result.trades_frame(), engine_config.initial_capital)

    # فحص متانة الجوار: نُقيّم على in-sample نفسها (نفس بيانات البحث)، لكل معامل قابل للبحث.
    neighborhood_report: dict[str, dict[str, float]] = {}
    robust = True
    for spec in param_space:
        base_val = best_params[spec.name]
        row: dict[str, float] = {}
        for sign, label in ((+1, "plus20"), (-1, "minus20")):
            perturbed = dict(best_params)
            perturbed[spec.name] = spec.perturb(base_val, sign * neighborhood_pct)
            pert_strategy = strategy_factory(perturbed)
            pert_result = engine.run(in_df, pert_strategy, m1_df=m1_df)
            pert_metrics = compute_metrics(pert_result.trades_frame(), engine_config.initial_capital)
            row[label] = pert_metrics.profit_factor
            # ينهار = يهبط تحت عتبة القبول رغم أن الفائز الأصلي فوقها (هشاشة حول قيمة واحدة بالذات)
            if in_metrics.profit_factor >= pf_threshold and (
                pert_metrics.profit_factor != pert_metrics.profit_factor  # NaN
                or pert_metrics.profit_factor < pf_threshold * 0.7
            ):
                robust = False
        neighborhood_report[spec.name] = row

    verdict = classify_verdict(out_metrics, pf_threshold, max_dd_threshold)
    if verdict == "accept" and not robust:
        verdict = "inconclusive"  # فائز هشّ حول قيمة واحدة ⟵ لا يُعتمد رغم اجتيازه الأرقام

    return OptimizationResult(
        best_params=best_params,
        in_sample_metrics=in_metrics,
        out_of_sample_metrics=out_metrics,
        neighborhood_robust=robust,
        neighborhood_report=neighborhood_report,
        trials_frame=pd.DataFrame(trial_records),
        verdict=verdict,
    )


def walk_forward(
    df: pd.DataFrame,
    strategy_factory: Callable[[dict[str, Any]], BaseStrategy],
    param_space: list[ParamSpec],
    fixed_params: dict[str, Any],
    engine_config: BacktestConfig,
    n_windows: int = 4,
    train_ratio: float = 0.70,
    n_trials_per_window: int = 50,
    min_trades: int = 30,          # أدنى لكل نافذة (أصغر من العتبة الكلية بالضرورة)
    pf_threshold: float = 1.2,
    max_dd_threshold: float = 0.20,
    seed: int = 42,
    m1_df: pd.DataFrame | None = None,
    n_jobs: int = 1,
) -> list[OptimizationResult]:
    """طوّر على نافذة → اختبر على التالية → تقدّم (دستور §2.2) — نوافذ متتالية غير متداخلة.

    كل نافذة: أول train_ratio منها = بحث Optuna (in-sample محلي)، والباقي = out-of-sample محلي.
    """
    n = len(df)
    window_size = n // n_windows
    results: list[OptimizationResult] = []

    for w in range(n_windows):
        start = w * window_size
        end = n if w == n_windows - 1 else (w + 1) * window_size
        window_df = df.iloc[start:end]
        if len(window_df) < 20:
            continue
        window_m1 = None
        if m1_df is not None:
            window_m1 = m1_df.loc[(m1_df.index >= window_df.index[0]) & (m1_df.index <= window_df.index[-1])]

        result = run_optimization(
            window_df, strategy_factory, param_space, fixed_params, engine_config,
            n_trials=n_trials_per_window, in_sample_ratio=train_ratio, min_trades=min_trades,
            pf_threshold=pf_threshold, max_dd_threshold=max_dd_threshold, seed=seed + w,
            m1_df=window_m1, n_jobs=n_jobs,
        )
        results.append(result)

    return results
