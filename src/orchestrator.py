"""orchestrator — الحلقة الرئيسية: إشارة ← مخاطر ← kill switch ← أمر (أو dry-run).

فصل متعمّد بين التقييم (evaluate_pair — صرف، قابل للاختبار بلا MT5) والتنفيذ
(execute_decision — الأثر الجانبي الوحيد، order_send الفعلي). هذا يسمح باختبار
منطق القرار كاملاً دون اتصال حيّ، ويجعل وضع dry-run تبديل سطر واحد لا مساراً موازياً.

⚠ وضع dry_run هو الافتراضي حالياً: الحساب المتّصل لا يملك صلاحية trade_expert
(راجع الذاكرة: mt5-broker-live-verify-blocked) — order_send سيُرفض على أي حال.
بمجرد منح الصلاحية من الوسيط، dry_run=False يُفعِّل الإرسال الفعلي بلا تغيير آخر.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from src.ai_engine.context import MarketContext
from src.execution.failsafe import KillSwitch
from src.execution.mt5_broker import MAGIC_NUMBERS, MT5Broker, OrderResult
from src.execution.mt5_client import SymbolSpec
from src.execution.risk import calculate_position_size
from src.strategies.base import BaseStrategy


@dataclass
class TickDecision:
    """نتيجة تقييم آخر شمعة مُغلقة لِـ pair واحد (استراتيجية، رمز) — بلا أثر جانبي."""

    strategy_key: str
    symbol: str
    timestamp: pd.Timestamp
    raw_signal: int
    would_open: bool
    reason: str
    direction: Optional[int] = None
    lots: Optional[float] = None
    sl_price: Optional[float] = None
    tp_price: Optional[float] = None
    predicted_entry: Optional[float] = None  # تقدير سعر الدخول وقت القرار — لمقارنة حيّ↔باكتست (المرحلة 5)
    order_result: Optional[OrderResult] = field(default=None)


def evaluate_pair(
    df: pd.DataFrame,
    strategy: BaseStrategy,
    strategy_key: str,
    symbol: str,
    spec: SymbolSpec,
    account_balance: float,
    risk_per_trade: float,
    kill_switch: KillSwitch,
    current_open_count: int,
    max_lots: Optional[float] = None,
) -> TickDecision:
    """يقيّم آخر شمعة مُغلقة في df فقط (لا الشمعة الحالية غير المكتملة).

    df يجب أن ينتهي عند آخر شمعة **مُغلقة** فعلياً — مسؤولية الاستدعاء (لا الدالة)
    التأكّد من ذلك، تماماً كما يتطلّب calc_on_every_tick=false في Pine.
    """
    sig_df = strategy.generate_signals(df)
    last = len(df) - 1
    raw_signal = int(sig_df["signal"].iloc[last])
    ts = df.index[last]

    if raw_signal == 0:
        return TickDecision(strategy_key, symbol, ts, 0, False, "لا إشارة")

    signal = strategy.signal_override(last, raw_signal)
    if signal == 0:
        return TickDecision(
            strategy_key, symbol, ts, raw_signal, False,
            "أُلغيت عبر signal_override (مثال: SRB regime pause)",
        )

    if not kill_switch.can_open_new_position(current_open_count):
        reason = "kill switch مُطلَق" if kill_switch.state.triggered else "بلغ الحد الأقصى للصفقات المفتوحة"
        return TickDecision(strategy_key, symbol, ts, signal, False, reason)

    atr_value = float(sig_df["atr"].iloc[last])
    if atr_value != atr_value:  # NaN — فترة إحماء
        return TickDecision(strategy_key, symbol, ts, signal, False, "ATR غير جاهز (فترة إحماء)")

    # تقدير سعر الدخول لحساب الحجم فقط — التنفيذ الفعلي (market_order) يعيد ربط
    # SL/TP بسعر التعبئة الحقيقي من MT5، مطابقةً لقاعدة الدستور §1.1/§1.3.
    entry_estimate = float(df["close"].iloc[last])
    sl_tp = strategy.compute_sl_tp(entry_estimate, atr_value, signal)

    size = calculate_position_size(
        account_balance=account_balance, risk_per_trade=risk_per_trade,
        sl_distance_price=sl_tp["sl_distance"], spec=spec, max_lots=max_lots,
    )

    return TickDecision(
        strategy_key, symbol, ts, signal, True, "إشارة صالحة",
        direction=signal, lots=size.lots, sl_price=sl_tp["sl_price"], tp_price=sl_tp["tp_price"],
        predicted_entry=entry_estimate,
    )


def apply_ai_veto(decision: TickDecision, context: Optional[MarketContext]) -> TickDecision:
    """فيتو AI اختياري — **يمنع فقط، لا يفتح صفقة أبداً** (دستور المرحلة 3).

    context=None يمرّر decision بلا أي تغيير — قابلية فصل تامة، لا مسار موازٍ.
    يُستدعى بعد evaluate_pair وقبل execute_decision. لا يتصل بـ DeepSeek بنفسه:
    المُستدعي يبني MarketContext مسبقاً (بطيء، مرة كل جلسة/يوم — لا كل شمعة) عبر
    ai_engine.context.build_market_context ويمرّره هنا.
    """
    if context is None or not decision.would_open:
        return decision

    if context.event_risk_high:
        decision.would_open = False
        decision.reason += f"  [AI veto: حدث اقتصادي عالي الخطورة — {context.event_reason}]"
        return decision

    if context.directional_bias == "bullish" and decision.direction == -1:
        decision.would_open = False
        decision.reason += f"  [AI veto: انحياز صعودي قوي يمنع Short — {context.reasoning}]"
    elif context.directional_bias == "bearish" and decision.direction == 1:
        decision.would_open = False
        decision.reason += f"  [AI veto: انحياز هبوطي قوي يمنع Long — {context.reasoning}]"

    return decision


def execute_decision(decision: TickDecision, broker: MT5Broker, dry_run: bool = True) -> TickDecision:
    """الأثر الجانبي الوحيد في هذا الملف: يرسل order_send فعلياً إلا في dry_run."""
    if not decision.would_open:
        return decision
    if dry_run:
        decision.reason += "  [DRY-RUN — لم يُرسَل أمر فعلي]"
        return decision

    magic = MAGIC_NUMBERS[decision.strategy_key]
    result = broker.market_order(
        symbol=decision.symbol, direction=decision.direction, volume=decision.lots,
        sl_price=decision.sl_price, tp_price=decision.tp_price, magic=magic,
        comment=f"{decision.strategy_key} auto",
    )
    decision.order_result = result
    if not result.success:
        decision.reason += f"  [فشل order_send: {result.comment}]"
    return decision
