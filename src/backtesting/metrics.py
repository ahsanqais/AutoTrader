"""metrics — قاموس المقاييس (المرجع الهندسي §6)، تطبيق حرفي على سجل صفقات.

المدخل الموحّد: DataFrame صفقات بأعمدة على الأقل:
    entry_time, exit_time, direction (1/-1), entry_price, exit_price, pnl, exit_reason

كل المقاييس مشتقة من pnl (بالدولار، بعد العمولة) وحدها — لا من Win% وحده أبداً
(دستور §6: "Win% مضلّل وحده — يُقرأ فقط مع متوسط الربح/الخسارة").
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class BacktestMetrics:
    """نتيجة مقاييس — حقول قاموس §6 بالاسم نفسه لتفادي الالتباس."""

    num_trades: int
    net_profit: float
    profit_factor: float          # PF — inf إن لا خسائر، nan إن لا صفقات
    max_drawdown_pct: float        # كنسبة من قمة رأس المال (0..1)
    max_drawdown_dollars: float
    expectancy: float               # متوسط الربح لكل صفقة
    win_rate: float                 # نسبة الصفقات الرابحة (مرجعية فقط — لا يُحكم بها وحدها)
    avg_win: float
    avg_loss: float                 # سالبة أو صفر
    recovery_factor: float          # net_profit / max_drawdown_dollars
    sharpe: float
    sortino: float
    small_sample: bool = field(init=False)

    def __post_init__(self) -> None:
        self.small_sample = self.num_trades < 100

    def meets_threshold(self, pf_threshold: float = 1.2, max_dd_threshold: float = 0.20) -> bool:
        """بوابة القرار المسبقة (دستور §2.1): PF >= عتبة و Max DD < عتبة."""
        return self.profit_factor >= pf_threshold and self.max_drawdown_pct < max_dd_threshold

    def summary(self) -> str:
        flag = "  (small sample!)" if self.small_sample else ""
        return (
            f"Trades: {self.num_trades}{flag} | Net: {self.net_profit:.2f} | "
            f"PF: {self.profit_factor:.3f} | MaxDD: {self.max_drawdown_pct * 100:.2f}% "
            f"({self.max_drawdown_dollars:.2f}) | Expectancy: {self.expectancy:.3f} | "
            f"Win%: {self.win_rate * 100:.1f} | Recovery: {self.recovery_factor:.2f} | "
            f"Sharpe: {self.sharpe:.2f} | Sortino: {self.sortino:.2f}"
        )


def compute_metrics(
    trades: pd.DataFrame, initial_capital: float, periods_per_year: float = 252.0
) -> BacktestMetrics:
    """يحسب مقاييس §6 كاملة من سجل صفقات.

    Args:
        trades: DataFrame بعمود 'pnl' إلزامي (بالدولار، بعد العمولة/الانزلاق).
                ترتيب الصفوف = ترتيب زمني (حسب exit_time تصاعدياً).
        initial_capital: رأس المال الابتدائي (لحساب Max DD كنسبة).
        periods_per_year: لتحويل عائد الصفقة إلى Sharpe/Sortino سنوي تقريبي
                           (تقريب معقول لا دقيق — للمقارنة النسبية بين الأدوات).

    Returns:
        BacktestMetrics. صفقات صفرية تُعيد قيماً محايدة (nan لِـ PF بلا بيانات).
    """
    n = len(trades)
    if n == 0:
        return BacktestMetrics(
            num_trades=0, net_profit=0.0, profit_factor=float("nan"),
            max_drawdown_pct=0.0, max_drawdown_dollars=0.0, expectancy=float("nan"),
            win_rate=float("nan"), avg_win=0.0, avg_loss=0.0,
            recovery_factor=float("nan"), sharpe=float("nan"), sortino=float("nan"),
        )

    pnl = trades["pnl"].to_numpy(dtype="float64")
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]

    gross_profit = wins.sum() if wins.size else 0.0
    gross_loss = -losses.sum() if losses.size else 0.0  # موجب
    net_profit = float(pnl.sum())

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = float("inf") if gross_profit > 0 else float("nan")

    # منحنى رأس المال (equity curve) وMax Drawdown
    equity = initial_capital + np.cumsum(pnl)
    equity_with_start = np.concatenate([[initial_capital], equity])
    running_peak = np.maximum.accumulate(equity_with_start)
    drawdown_dollars = running_peak - equity_with_start
    max_dd_dollars = float(drawdown_dollars.max())
    # النسبة مقابل القمة وقت حدوث أعمق تراجع (لا رأس المال الابتدائي دوماً)
    peak_at_max_dd = running_peak[int(np.argmax(drawdown_dollars))]
    max_dd_pct = float(max_dd_dollars / peak_at_max_dd) if peak_at_max_dd > 0 else 0.0

    expectancy = float(pnl.mean())
    win_rate = float(wins.size / n)
    avg_win = float(wins.mean()) if wins.size else 0.0
    avg_loss = float(losses.mean()) if losses.size else 0.0
    recovery_factor = (net_profit / max_dd_dollars) if max_dd_dollars > 0 else float("nan")

    # Sharpe/Sortino تقريبيان على مستوى الصفقة (لا اليومي) — للمقارنة النسبية بين الأدوات فقط.
    # حارس رقمي: انحراف شبه صفري (خسائر شبه متطابقة، شائع حين تهيمن العمولة الثابتة على الخسائر
    # الصغيرة) ينتج قيمة هائلة غير ذات معنى عند القسمة عليه — نُعامله كـ nan (غير مُعرَّف) لا كرقم كاذب.
    STD_EPSILON = 1e-6  # بالدولار — pnl هنا مُحوَّل بالفعل لدولارات حقيقية (بعد qty×contract_multiplier)
    pnl_std = pnl.std(ddof=1) if n > 1 else 0.0
    sharpe = float(pnl.mean() / pnl_std * np.sqrt(n)) if pnl_std > STD_EPSILON else float("nan")
    downside = pnl[pnl < 0]
    downside_std = downside.std(ddof=1) if downside.size > 1 else 0.0
    sortino = (
        float(pnl.mean() / downside_std * np.sqrt(n)) if downside_std > STD_EPSILON else float("nan")
    )

    return BacktestMetrics(
        num_trades=n,
        net_profit=net_profit,
        profit_factor=profit_factor,
        max_drawdown_pct=max_dd_pct,
        max_drawdown_dollars=max_dd_dollars,
        expectancy=expectancy,
        win_rate=win_rate,
        avg_win=avg_win,
        avg_loss=avg_loss,
        recovery_factor=recovery_factor,
        sharpe=sharpe,
        sortino=sortino,
    )
