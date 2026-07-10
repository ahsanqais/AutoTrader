"""risk — حجم الصفقة للتشغيل الحيّ/التجريبي (Phase 4+).

⚠ مختلف عمداً عن الباكتست: الباكتست يستخدم **حجماً ثابتاً** (دستور §5) لعزل جودة
الإشارة عن أثر الـ compounding. هنا (تنفيذ حقيقي) نحسب اللوت من نسبة مخاطرة صريحة
من رأس المال — إدارة مخاطر حقيقية، لا اختبار.

الصيغة: lots = (balance × risk_pct) ÷ (sl_distance_price × contract_size)
ثم يُقرَّب لأسفل لأقرب volume_step ضمن [volume_min, volume_max] الفعلية من الوسيط
(symbol_spec) — القيم مصدرها MT5Client.symbol_spec()، لا افتراض يدوي (فخّ التِك).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from src.execution.mt5_client import SymbolSpec


@dataclass(frozen=True)
class PositionSizeResult:
    lots: float
    risk_dollars: float          # المخاطرة الفعلية بعد التقريب (قد تختلف عن المطلوبة إن قُصّت)
    requested_risk_dollars: float
    sl_distance: float
    capped: bool                 # صحيح إن قُصّ الحجم عند حدّ الوسيط
    reason: str = ""


def calculate_position_size(
    account_balance: float,
    risk_per_trade: float,        # نسبة، مثال: 0.02 = 2%
    sl_distance_price: float,     # مسافة SL بوحدة السعر (دولار صريح — دستور §1.4)
    spec: SymbolSpec,
    max_lots: Optional[float] = None,  # سقف صريح من المستخدم — فوق حدود الوسيط (تفضيل شخصي لا حساب مخاطرة)
) -> PositionSizeResult:
    """يحسب حجم اللوت — أبداً لا يتجاوز المخاطرة المطلوبة (يُقرَّب لأسفل لا لأعلى)."""
    if account_balance <= 0:
        raise ValueError("account_balance يجب أن يكون > 0")
    if not (0 < risk_per_trade < 1):
        raise ValueError("risk_per_trade يجب أن يكون نسبة بين 0 و1 (مثال: 0.02)")
    if sl_distance_price <= 0:
        raise ValueError("sl_distance_price يجب أن تكون > 0")

    requested_risk = account_balance * risk_per_trade
    dollar_risk_per_lot = sl_distance_price * spec.trade_contract_size
    if dollar_risk_per_lot <= 0:
        raise ValueError(f"dollar_risk_per_lot غير صالح ({dollar_risk_per_lot}) — تحقّق من trade_contract_size")

    raw_lots = requested_risk / dollar_risk_per_lot
    steps = math.floor(raw_lots / spec.volume_step + 1e-9)  # تسامح فاصلة عائمة صغير
    lots = round(steps * spec.volume_step, 8)

    capped = False
    reason = ""
    if lots < spec.volume_min:
        lots = spec.volume_min
        capped = True
        reason = (
            f"الحجم المحسوب ({raw_lots:.4f}) أقل من الحد الأدنى للوسيط "
            f"({spec.volume_min}) — رُفع إليه؛ المخاطرة الفعلية أعلى من المطلوبة."
        )
    elif lots > spec.volume_max:
        lots = spec.volume_max
        capped = True
        reason = f"الحجم المحسوب تجاوز الحد الأقصى للوسيط ({spec.volume_max}) — خُفِّض إليه."

    if max_lots is not None and lots > max_lots:
        steps = math.floor(max_lots / spec.volume_step + 1e-9)
        lots = round(steps * spec.volume_step, 8)
        capped = True
        reason = (reason + " " if reason else "") + f"قُصَّ إلى السقف المطلوب من المستخدم ({max_lots} لوت)."
        if lots < spec.volume_min:
            raise ValueError(
                f"سقف اللوت المطلوب ({max_lots}) أقل من الحدّ الأدنى للوسيط "
                f"({spec.volume_min}) لِـ {spec.name} — تعارض حقيقي، لا يمكن احترام الاثنين معاً."
            )

    actual_risk = lots * dollar_risk_per_lot
    return PositionSizeResult(
        lots=lots, risk_dollars=actual_risk, requested_risk_dollars=requested_risk,
        sl_distance=sl_distance_price, capped=capped, reason=reason,
    )
