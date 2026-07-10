"""mt5_broker — جسر التنفيذ: يحوّل قرار الاستراتيجية إلى أمر MT5 فعلي (order_send).

كل أمر يحمل **magic number** مميّز للاستراتيجية (MAGIC_NUMBERS) — يفصل صفقات
البوتات المختلفة على نفس الحساب (يمنع تصادم/التباس التتبّع، درس مأخوذ من مشكلة
تسمية بوتات SRB في Pine — دستور §7: "اسم بوت صحيح يطابق النسخة").

إعادة المحاولة محدودة وصريحة (requote/price-off فقط) — رفض حقيقي (هامش غير
كافٍ، سوق مغلق) يتوقّف فوراً بلا محاولات عمياء.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import MetaTrader5 as mt5

from src.execution.mt5_client import MT5Client, MT5ConnectionError

MAGIC_NUMBERS: dict[str, int] = {
    "MFS": 100_001,
    "SRB_v3": 100_002,
    "MRS": 100_003,
}

_RETRYABLE_RETCODES = {mt5.TRADE_RETCODE_REQUOTE, mt5.TRADE_RETCODE_PRICE_OFF}


class OrderRejectedError(RuntimeError):
    """رفض غير قابل لإعادة المحاولة (هامش غير كافٍ، سوق مغلق، حجم غير صالح...)."""


@dataclass(frozen=True)
class OrderResult:
    success: bool
    ticket: Optional[int]
    fill_price: Optional[float]
    volume: float
    retcode: int
    comment: str


class MT5Broker:
    """يبني على اتصال MT5Client القائم — لا يفتح اتصالاً خاصاً به."""

    def __init__(self, client: MT5Client):
        self._client = client

    def market_order(
        self,
        symbol: str,
        direction: int,          # 1=Buy, -1=Sell
        volume: float,
        sl_price: float,
        tp_price: float,
        magic: int,
        comment: str = "",
        deviation_points: int = 20,
        max_retries: int = 3,
    ) -> OrderResult:
        """أمر سوق فوري بـ SL/TP مرفقين. يُعيد المحاولة فقط عند requote/تغيّر سعر."""
        self._client._ensure_connected()
        order_type = mt5.ORDER_TYPE_BUY if direction == 1 else mt5.ORDER_TYPE_SELL

        last_result = None
        for _ in range(max(1, max_retries)):
            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                raise MT5ConnectionError(f"symbol_info_tick({symbol}) أعاد None")
            price = tick.ask if direction == 1 else tick.bid

            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": volume,
                "type": order_type,
                "price": price,
                "sl": sl_price,
                "tp": tp_price,
                "deviation": deviation_points,
                "magic": magic,
                "comment": comment[:31],  # حدّ MT5 لطول التعليق
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            result = mt5.order_send(request)
            last_result = result

            if result is None:
                continue  # فشل اتصال — أعد المحاولة
            if result.retcode == mt5.TRADE_RETCODE_DONE:
                return OrderResult(
                    success=True, ticket=result.order, fill_price=result.price,
                    volume=result.volume, retcode=result.retcode, comment=result.comment,
                )
            if result.retcode not in _RETRYABLE_RETCODES:
                break  # رفض حقيقي — لا فائدة من إعادة المحاولة

        retcode = last_result.retcode if last_result is not None else -1
        comment = last_result.comment if last_result is not None else "order_send أعاد None"
        return OrderResult(
            success=False, ticket=None, fill_price=None, volume=volume,
            retcode=retcode, comment=comment,
        )

    def close_position(self, ticket: int, deviation_points: int = 20) -> OrderResult:
        """يغلق مركزاً مفتوحاً بالكامل بأمر سوق معاكس."""
        self._client._ensure_connected()
        positions = mt5.positions_get(ticket=ticket)
        if not positions:
            raise OrderRejectedError(f"لا مركز مفتوح بتذكرة {ticket}")
        pos = positions[0]

        direction = 1 if pos.type == mt5.ORDER_TYPE_BUY else -1
        tick = mt5.symbol_info_tick(pos.symbol)
        if tick is None:
            raise MT5ConnectionError(f"symbol_info_tick({pos.symbol}) أعاد None")
        close_price = tick.bid if direction == 1 else tick.ask

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": pos.symbol,
            "volume": pos.volume,
            "type": mt5.ORDER_TYPE_SELL if direction == 1 else mt5.ORDER_TYPE_BUY,
            "position": ticket,
            "price": close_price,
            "deviation": deviation_points,
            "magic": pos.magic,
            "comment": "close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            retcode = result.retcode if result is not None else -1
            comment = result.comment if result is not None else "order_send أعاد None"
            return OrderResult(
                success=False, ticket=ticket, fill_price=None, volume=pos.volume,
                retcode=retcode, comment=comment,
            )
        return OrderResult(
            success=True, ticket=ticket, fill_price=result.price,
            volume=result.volume, retcode=result.retcode, comment=result.comment,
        )

    def open_positions(self, magic: Optional[int] = None) -> list:
        """المواقع المفتوحة حالياً — فلترة اختيارية حسب magic (تمييز استراتيجية واحدة)."""
        self._client._ensure_connected()
        positions = mt5.positions_get()
        if positions is None:
            return []
        if magic is not None:
            return [p for p in positions if p.magic == magic]
        return list(positions)

    def position_deals(self, ticket: int) -> list[dict]:
        """كل الصفقات (deals) الدخول/الخروج لمركز — المصدر الوحيد الموثوق لمعرفة

        هل أُغلق مركز فعلياً وبأي سعر/ربح. السبب: market_order يرسل SL/TP **مع**
        الأمر نفسه (OCO من طرف الوسيط) — فالإغلاق يحدث داخل MT5 مباشرة، لا عبر
        استدعاء من orchestrator. يستخدمها src/monitoring/tracker.py للتسوية
        (reconciliation) الدورية، لا لاتخاذ قرار تداول.
        """
        self._client._ensure_connected()
        deals = mt5.history_deals_get(position=ticket)
        if deals is None:
            return []
        return [
            {
                "entry": d.entry,  # DEAL_ENTRY_IN=0 / DEAL_ENTRY_OUT=1 / INOUT=2 / OUT_BY=3
                "price": d.price,
                "time": d.time,  # unix seconds (UTC)
                "profit": d.profit,
                "commission": d.commission,
                "swap": d.swap,
                "reason": self._reason_label(d.reason),
            }
            for d in deals
        ]

    @staticmethod
    def _reason_label(reason: int) -> str:
        return {
            mt5.DEAL_REASON_SL: "sl",
            mt5.DEAL_REASON_TP: "tp",
            mt5.DEAL_REASON_SO: "stop_out",
        }.get(reason, "manual")
