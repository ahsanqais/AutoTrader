"""engine — محرك باكتست event-driven مخصّص، بمطابقة دلالات Pine v6 الدقيقة.

لماذا مخصّص لا vectorbt/backtrader؟ (دستور §1.1–§1.5، §2)
    - الدخول على **افتتاح الشمعة التالية** بعد إشارة إغلاق الشمعة الحالية.
    - SL/TP **يُجمَّدان عند الدخول** (من ATR شمعة الإشارة)، لا trailing غير مقصود —
      ملاحقة مقصودة ممكنة فقط عبر BaseStrategy.trailing_sl_update (اختياري، افتراضياً
      بلا أثر، ratchet-only يفرضه المحرك — راجع عقد الاستراتيجية أدناه).
    - خروج **OCO** (stop + limit معاً) — أيّهما يُضرب أولاً داخل الشمعة يُلغي الآخر.
    - **Bar Magnifier**: بلا بيانات M1 داخل الشمعة، لا يُعرف ترتيب ضرب SL/TP —
      الأطر الجاهزة تفترض الأفضل (كذب متفائل). هنا: نحلّها عبر M1 الفعلية، أو
      نفترض **الأسوأ (SL أولاً)** صراحة إن غابت — لا تفاؤل صامت أبداً.
    - صفقة واحدة، لا عكس مباشر، حجم ثابت (لعزل جودة الإشارة عن الـ compounding).

عقد الاستراتيجية (BaseStrategy.generate_signals):
    يعيد DataFrame بعمودين إلزاميين على الأقل، بنفس فهرس df المُدخل:
        signal : 1 (Buy) / -1 (Sell) / 0 (Hold) — القرار عند **إغلاق** هذه الشمعة.
        atr    : قيمة ATR عند هذه الشمعة (تُجمَّد لحظة تنفيذ الإشارة).
    عمود اختياري:
        force_exit : True يُغلق أي مركز مفتوح عند إغلاق هذه الشمعة (نهاية جلسة).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy


@dataclass
class Trade:
    """صفقة مكتملة أو قيد التنفيذ."""

    direction: int                  # 1 = Long, -1 = Short
    entry_time: pd.Timestamp
    entry_price: float
    sl_price: float
    tp_price: float
    sl_distance: float
    tp_distance: float
    atr_at_entry: float
    sl_source: str
    exit_time: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: str = ""           # "SL" | "TP" | "force_exit" | "end_of_data"
    fill_model: str = ""            # "ohlc_unambiguous" | "m1" | "pessimistic_no_m1"
    pnl: float = 0.0
    trail_extremum: Optional[float] = None  # أعلى high (Long)/أدنى low (Short) منذ الدخول — لملاحقة الربح

    def is_open(self) -> bool:
        return self.exit_time is None


@dataclass
class BacktestConfig:
    """إعدادات محرك التنفيذ — منفصلة عن إعدادات الاستراتيجية."""

    initial_capital: float = 10_000.0
    qty: float = 1.0
    contract_multiplier: float = 1.0    # $ لكل وحدة سعر لكل 1.0 qty (راجع gate_zero للمعايرة)
    commission_per_trade: float = 0.30  # $ لكل صفقة كاملة (round-trip)
    slippage_price: float = 0.0         # بالدولار (= slippage_ticks × point) — لا "نقاط" خام
    pessimistic_intrabar: bool = True   # بلا M1: افترض الأسوأ (SL أولاً) صراحة


@dataclass
class BacktestResult:
    trades: list[Trade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    used_m1_count: int = 0
    pessimistic_count: int = 0
    unambiguous_count: int = 0

    def trades_frame(self) -> pd.DataFrame:
        if not self.trades:
            return pd.DataFrame(
                columns=[
                    "direction", "entry_time", "entry_price", "sl_price", "tp_price",
                    "exit_time", "exit_price", "exit_reason", "fill_model", "pnl",
                    "atr_at_entry", "sl_source",
                ]
            )
        return pd.DataFrame([t.__dict__ for t in self.trades])


def _adverse_slippage(direction: int, is_entry: bool, slippage_price: float) -> float:
    """إزاحة السعر ضد المتداول — نفس المنطق على الدخول والخروج (slippage في Pine يشمل كل الأوامر)."""
    if slippage_price == 0.0:
        return 0.0
    sign = direction if is_entry else -direction
    return sign * slippage_price


def _resolve_intrabar_exit(
    direction: int,
    sl_price: float,
    tp_price: float,
    bar_high: float,
    bar_low: float,
    m1_slice: Optional[pd.DataFrame],
    pessimistic: bool,
) -> tuple[Optional[float], str, str]:
    """يحسم أيّهما يُضرب أولاً (SL أم TP) داخل شمعة — مكافئ Bar Magnifier.

    Returns:
        (exit_price, exit_reason, fill_model) — exit_price=None إن لم يُضرب أيّهما.
    """
    if direction == 1:  # Long
        hit_sl = bar_low <= sl_price
        hit_tp = bar_high >= tp_price
    else:  # Short
        hit_sl = bar_high >= sl_price
        hit_tp = bar_low <= tp_price

    if not hit_sl and not hit_tp:
        return None, "", ""

    if hit_sl and not hit_tp:
        return sl_price, "SL", "ohlc_unambiguous"
    if hit_tp and not hit_sl:
        return tp_price, "TP", "ohlc_unambiguous"

    # كلاهما مرشّح داخل نفس الشمعة — يلزم ترتيب زمني دقيق.
    if m1_slice is not None and not m1_slice.empty:
        for _, m1_bar in m1_slice.iterrows():
            if direction == 1:
                m1_hit_sl = m1_bar["low"] <= sl_price
                m1_hit_tp = m1_bar["high"] >= tp_price
            else:
                m1_hit_sl = m1_bar["high"] >= sl_price
                m1_hit_tp = m1_bar["low"] <= tp_price
            if m1_hit_sl and m1_hit_tp:
                return sl_price, "SL", "m1"          # نادر: كلاهما داخل دقيقة واحدة → الأسوأ
            if m1_hit_sl:
                return sl_price, "SL", "m1"
            if m1_hit_tp:
                return tp_price, "TP", "m1"
        # M1 لا تحسم (نادر: فجوة بيانات) — يسقط إلى الافتراض المتشائم أدناه.

    if pessimistic:
        return sl_price, "SL", "pessimistic_no_m1"
    return tp_price, "TP", "pessimistic_no_m1"  # صراحة اختياري، غير موصى به


class BacktestEngine:
    """محرك event-driven — يمشي شمعة بشمعة، يطبّق دلالات Pine الدقيقة."""

    def __init__(self, config: Optional[BacktestConfig] = None):
        self.config = config or BacktestConfig()

    def run(
        self,
        df: pd.DataFrame,
        strategy: BaseStrategy,
        m1_df: Optional[pd.DataFrame] = None,
        bar_seconds: Optional[int] = None,
    ) -> BacktestResult:
        """يُشغّل الباكتست الكامل.

        Args:
            df: OHLCV بفهرس زمني تصاعدي (أعمدة: open, high, low, close, volume).
            strategy: نسخة من BaseStrategy — generate_signals(df) تُستدعى مرة واحدة.
            m1_df: بيانات M1 اختيارية (لتعبئة السعر داخل الشمعة — Bar Magnifier).
            bar_seconds: مدة الشمعة بالثواني؛ يُستنتج من فهرس df إن غاب.
        """
        sig_df = strategy.generate_signals(df)
        if "signal" not in sig_df or "atr" not in sig_df:
            raise ValueError("generate_signals يجب أن يُعيد عمودي 'signal' و 'atr' على الأقل")
        force_exit = sig_df["force_exit"] if "force_exit" in sig_df else pd.Series(False, index=df.index)

        if bar_seconds is None:
            diffs = df.index.to_series().diff().dropna()
            bar_seconds = int(diffs.median().total_seconds()) if not diffs.empty else 300

        cfg = self.config
        n = len(df)
        idx = df.index
        opens = df["open"].to_numpy()
        highs = df["high"].to_numpy()
        lows = df["low"].to_numpy()
        closes = df["close"].to_numpy()
        signals = sig_df["signal"].to_numpy()
        atrs = sig_df["atr"].to_numpy()
        forces = force_exit.to_numpy()

        trades: list[Trade] = []
        position: Optional[Trade] = None
        pending: Optional[dict] = None
        equity = cfg.initial_capital
        equity_points: list[tuple[pd.Timestamp, float]] = [(idx[0], equity)]
        used_m1 = pessimistic_n = unambiguous_n = 0

        for i in range(n):
            bar_time = idx[i]

            # 1) تنفيذ إشارة معلّقة من إغلاق الشمعة السابقة — عند افتتاح هذه الشمعة
            if position is None and pending is not None:
                direction = pending["direction"]
                raw_entry = opens[i]
                entry_price = raw_entry + _adverse_slippage(direction, True, cfg.slippage_price)
                atr_value = pending["atr"]
                sl_tp = strategy.compute_sl_tp(entry_price, atr_value, direction)
                position = Trade(
                    direction=direction,
                    entry_time=bar_time,
                    entry_price=entry_price,
                    sl_price=sl_tp["sl_price"],
                    tp_price=sl_tp["tp_price"],
                    sl_distance=sl_tp["sl_distance"],
                    tp_distance=sl_tp["tp_distance"],
                    atr_at_entry=atr_value,
                    sl_source=strategy.params.get("risk_mode", "atr"),
                )
                pending = None

            # 2) صفقة مفتوحة: تحقّق من ضرب SL/TP (أو نهاية جلسة) داخل هذه الشمعة
            if position is not None:
                if forces[i]:
                    exit_price = closes[i] + _adverse_slippage(position.direction, False, cfg.slippage_price)
                    self._close_trade(position, bar_time, exit_price, "force_exit", "ohlc_unambiguous", cfg)
                    trades.append(position)
                    equity += position.pnl
                    equity_points.append((bar_time, equity))
                    strategy.on_trade_closed(position)
                    position = None
                else:
                    m1_slice = None
                    if m1_df is not None:
                        window_end = bar_time + pd.Timedelta(seconds=bar_seconds)
                        m1_slice = m1_df.loc[(m1_df.index >= bar_time) & (m1_df.index < window_end)]

                    raw_exit, reason, fill_model = _resolve_intrabar_exit(
                        position.direction, position.sl_price, position.tp_price,
                        highs[i], lows[i], m1_slice, cfg.pessimistic_intrabar,
                    )
                    if raw_exit is not None:
                        if fill_model == "m1":
                            used_m1 += 1
                        elif fill_model == "pessimistic_no_m1":
                            pessimistic_n += 1
                        else:
                            unambiguous_n += 1
                        exit_price = raw_exit + _adverse_slippage(position.direction, False, cfg.slippage_price)
                        self._close_trade(position, bar_time, exit_price, reason, fill_model, cfg)
                        trades.append(position)
                        equity += position.pnl
                        equity_points.append((bar_time, equity))
                        strategy.on_trade_closed(position)
                        position = None

            # 2.5) صفقة ما زالت مفتوحة بعد فحص هذه الشمعة: تحديث SL المُلاحِق (اختياري، افتراضياً بلا أثر).
            # يستخدم بيانات هذه الشمعة *بعد* أن أُغلقت فعلياً (لا lookahead) — نفس منطق "الإشارة على
            # الإغلاق، التنفيذ على افتتاح التالية". المحرك يفرض ratchet دفاعياً (تشديد فقط، لا تخفيف).
            if position is not None:
                new_sl = strategy.trailing_sl_update(position, highs[i], lows[i], closes[i], atrs[i])
                if new_sl is not None and not np.isnan(new_sl):
                    position.sl_price = (
                        max(position.sl_price, new_sl) if position.direction == 1
                        else min(position.sl_price, new_sl)
                    )

            # 3) لا صفقة مفتوحة ولا إشارة معلّقة: قيّم إشارة إغلاق هذه الشمعة لدخول الشمعة التالية
            if position is None and pending is None and i < n - 1:
                sig = int(signals[i])
                if sig != 0:
                    sig = strategy.signal_override(i, sig)  # فرصة الاستراتيجية (مثل SRB regime pause)
                if sig != 0 and not np.isnan(atrs[i]):
                    pending = {"direction": int(sig), "atr": float(atrs[i])}

        # إغلاق أي مركز متبقٍّ عند نهاية البيانات (تقييم علامة نهائي — لا صفقة حقيقية)
        if position is not None:
            exit_price = closes[-1] + _adverse_slippage(position.direction, False, cfg.slippage_price)
            self._close_trade(position, idx[-1], exit_price, "end_of_data", "ohlc_unambiguous", cfg)
            trades.append(position)
            equity += position.pnl
            equity_points.append((idx[-1], equity))

        equity_series = pd.Series(
            [e for _, e in equity_points], index=[t for t, _ in equity_points], name="equity"
        )
        return BacktestResult(
            trades=trades, equity_curve=equity_series,
            used_m1_count=used_m1, pessimistic_count=pessimistic_n, unambiguous_count=unambiguous_n,
        )

    @staticmethod
    def _close_trade(
        trade: Trade, exit_time: pd.Timestamp, exit_price: float,
        reason: str, fill_model: str, cfg: BacktestConfig,
    ) -> None:
        trade.exit_time = exit_time
        trade.exit_price = exit_price
        trade.exit_reason = reason
        trade.fill_model = fill_model
        gross = (exit_price - trade.entry_price) * trade.direction * cfg.qty * cfg.contract_multiplier
        trade.pnl = gross - cfg.commission_per_trade
