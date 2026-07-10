"""mt5_client — طبقة الاتصال الدنيا مع MetaTrader 5.

المسؤوليات:
    - دورة حياة الاتصال (initialize/login/shutdown) عبر context manager.
    - سحب مواصفات الرمز (symbol_info) — يحسم غموض التِك (0.01 مقابل 0.001)
      تجريبياً على وسيط المستخدم بدل الافتراض.
    - سحب الشموع التاريخية (OHLCV) وبيانات M1 (لتعبئة السعر داخل الشمعة —
      مكافئ Bar Magnifier في محرك الباكتست).

يُستخدم من:
    - scripts/gate_zero.py و src/backtesting/ لسحب البيانات التاريخية.
    - src/execution/mt5_broker.py (المرحلة 4) للتنفيذ الحيّ — يشترك بنفس الاتصال.

⚠ يتطلّب تطبيق MetaTrader 5 (terminal64.exe) مثبّتاً ومسجَّلاً دخول على هذا
   الجهاز (حزمة MetaTrader5 لبايثون تتواصل مع النسخة المحلية، لا API بعيد).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError as exc:  # pragma: no cover - يظهر فقط خارج ويندوز/بلا تثبيت
    raise ImportError(
        "حزمة MetaTrader5 غير مثبّتة أو غير متاحة على هذه المنصة. "
        "ثبّتها عبر: pip install MetaTrader5 (Windows فقط)."
    ) from exc

from src.config import settings


class MT5ConnectionError(RuntimeError):
    """فشل الاتصال أو تسجيل الدخول إلى MT5."""


@dataclass(frozen=True)
class SymbolSpec:
    """مواصفات رمز من MT5 — يحسم فخّ معايرة التِك (دستور §1.4)."""

    name: str
    point: float              # حجم النقطة (mintick) — المصدر الوحيد الموثوق للتِك
    digits: int                # عدد الخانات العشرية في السعر
    trade_tick_size: float     # أصغر تحرّك سعري ممكن للتنفيذ
    trade_tick_value: float    # قيمة التِك بعملة الحساب
    trade_contract_size: float # حجم العقد (لحساب قيمة اللوت)
    spread: int                 # السبريد الحالي بالنقاط (point)
    volume_min: float
    volume_max: float
    volume_step: float

    @property
    def spread_dollars(self) -> float:
        """السبريد الحالي بالدولار — لا "نقاط" (تفادي فخّ التِك)."""
        return self.spread * self.point


# ─────────────────────────────────────────────────────────────────────────
# دورة الاتصال
# ─────────────────────────────────────────────────────────────────────────
class MT5Client:
    """غلاف رفيع حول حزمة MetaTrader5 — يُستخدم كـ context manager.

    مثال:
        with MT5Client() as client:
            spec = client.symbol_spec("XAUUSD")
            bars = client.copy_rates("XAUUSD", "M5", start, end)
    """

    _TIMEFRAME_MAP = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
    }

    def __init__(
        self,
        login: Optional[int] = None,
        password: Optional[str] = None,
        server: Optional[str] = None,
        path: Optional[str] = None,
    ):
        self._login = login if login is not None else (settings.mt5_login or None)
        self._password = password or settings.mt5_password or None
        self._server = server or settings.mt5_server or None
        self._path = path or settings.mt5_path or None
        self._connected = False

    def connect(self) -> None:
        """يهيّئ الاتصال بمحطة MT5 المحلية، ويسجّل دخول إن توفّرت بيانات اعتماد."""
        init_kwargs = {}
        if self._path:
            init_kwargs["path"] = self._path
        if self._login and self._password and self._server:
            init_kwargs.update(
                login=self._login, password=self._password, server=self._server
            )

        if not mt5.initialize(**init_kwargs):
            code, desc = mt5.last_error()
            raise MT5ConnectionError(f"فشل تهيئة MT5 ({code}): {desc}")

        self._connected = True

    def shutdown(self) -> None:
        if self._connected:
            mt5.shutdown()
            self._connected = False

    def __enter__(self) -> "MT5Client":
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.shutdown()

    def _ensure_connected(self) -> None:
        if not self._connected:
            raise MT5ConnectionError("العميل غير متصل — استخدم connect() أو with MT5Client() as c:")

    # ─────────────────────────────────────────────────────────────────
    # مواصفات الرمز (بوابة صفر: حسم غموض التِك)
    # ─────────────────────────────────────────────────────────────────
    def symbol_spec(self, symbol: str) -> SymbolSpec:
        """يسحب مواصفات الرمز الفعلية من الوسيط — لا افتراض يدوي.

        هذا يحسم فخّ "point=0.01 مقابل 0.001" (دستور §1.4، تدقيق SRB #2):
        القيمة الصحيحة الوحيدة هي ما يُعيده الوسيط الآن، لا رقم مكتوب مسبقاً.
        """
        self._ensure_connected()
        if not mt5.symbol_select(symbol, True):
            raise MT5ConnectionError(f"تعذّر اختيار الرمز {symbol} (غير متاح لدى الوسيط؟)")

        info = mt5.symbol_info(symbol)
        if info is None:
            raise MT5ConnectionError(f"symbol_info({symbol}) أعاد None")

        return SymbolSpec(
            name=symbol,
            point=info.point,
            digits=info.digits,
            trade_tick_size=info.trade_tick_size,
            trade_tick_value=info.trade_tick_value,
            trade_contract_size=info.trade_contract_size,
            spread=info.spread,
            volume_min=info.volume_min,
            volume_max=info.volume_max,
            volume_step=info.volume_step,
        )

    # ─────────────────────────────────────────────────────────────────
    # البيانات التاريخية
    # ─────────────────────────────────────────────────────────────────
    def copy_rates(
        self, symbol: str, timeframe: str, start: datetime, end: datetime
    ) -> pd.DataFrame:
        """يسحب شموع OHLCV بين تاريخين. الأعمدة: open, high, low, close, volume.

        Args:
            timeframe: أحد "M1","M5","M15","M30","H1","H4","D1".
        """
        self._ensure_connected()
        tf = self._TIMEFRAME_MAP.get(timeframe.upper())
        if tf is None:
            raise ValueError(f"فريم غير مدعوم: {timeframe}")

        if not mt5.symbol_select(symbol, True):
            raise MT5ConnectionError(f"تعذّر اختيار الرمز {symbol}")

        rates = mt5.copy_rates_range(symbol, tf, start, end)
        if rates is None or len(rates) == 0:
            code, desc = mt5.last_error()
            raise MT5ConnectionError(
                f"copy_rates_range أعاد بيانات فارغة لـ {symbol}/{timeframe} ({code}: {desc})"
            )

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.set_index("time").rename(columns={"tick_volume": "volume"})
        return df[["open", "high", "low", "close", "volume"]]

    def copy_ticks(self, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
        """يسحب التِكات الخام (لتعبئة M1/داخل-الشمعة عالية الدقة إن لزم).

        Returns:
            DataFrame بأعمدة: bid, ask, last, volume (فهرس = وقت التِك، UTC).
        """
        self._ensure_connected()
        if not mt5.symbol_select(symbol, True):
            raise MT5ConnectionError(f"تعذّر اختيار الرمز {symbol}")

        ticks = mt5.copy_ticks_range(symbol, start, end, mt5.COPY_TICKS_ALL)
        if ticks is None or len(ticks) == 0:
            code, desc = mt5.last_error()
            raise MT5ConnectionError(
                f"copy_ticks_range أعاد بيانات فارغة لـ {symbol} ({code}: {desc})"
            )

        df = pd.DataFrame(ticks)
        df["time"] = pd.to_datetime(df["time_msc"], unit="ms", utc=True)
        return df.set_index("time")[["bid", "ask", "last", "volume"]]

    # ─────────────────────────────────────────────────────────────────
    # حالة الحساب (تُستخدم لاحقاً في execution/monitoring)
    # ─────────────────────────────────────────────────────────────────
    def account_summary(self) -> dict:
        self._ensure_connected()
        info = mt5.account_info()
        if info is None:
            raise MT5ConnectionError("account_info() أعاد None")
        return info._asdict()
