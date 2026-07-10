"""
الإعدادات العامة لمشروع Auto Trader
====================================

يستخدم Pydantic Settings لتحميل الإعدادات من:
    1. ملف .env (الأولوية العليا)
    2. متغيرات البيئة
    3. القيم الافتراضية

الاستخدام:
    from src.config import settings
    print(settings.deepseek_api_key)
"""

from __future__ import annotations

import os
from pathlib import Path
from enum import Enum

from pydantic import Field
from pydantic_settings import BaseSettings


# ─── المسارات الثابتة ───────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent          # F:\auto trader
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_RESULTS_DIR = DATA_DIR / "results"
KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"
TOOLS_DIR = PROJECT_ROOT / "tools"


# ─── تعدادات ────────────────────────────────────────────────────────────────
class RiskMode(str, Enum):
    """وضع حساب SL/TP"""
    ATR = "atr"           # SL = max(coef × ATR, floor) — ديناميكي
    FIXED = "fixed"       # نقاط ثابتة — للمقارنة فقط


class SettingsMode(str, Enum):
    """وضع الإعدادات"""
    AUTO = "auto"         # بروفايل تلقائي حسب الفريم
    MANUAL = "manual"     # المستخدم يحدد كل شيء


class Timeframe(str, Enum):
    """الفريمات الزمنية المدعومة"""
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"


class MarketRegime(str, Enum):
    """حالة السوق"""
    TRENDING = "trending"
    RANGING = "ranging"
    HIGH_VOLATILITY = "high_volatility"
    UNKNOWN = "unknown"


# ─── الإعدادات الرئيسية ─────────────────────────────────────────────────────
class Settings(BaseSettings):
    """إعدادات المشروع — تُحمَّل من .env أو متغيرات البيئة"""

    # ── DeepSeek API ──
    deepseek_api_key: str = Field(default="", description="مفتاح DeepSeek API")
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com/v1",
        description="عنوان API"
    )
    deepseek_model: str = Field(
        default="deepseek-chat",
        description="اسم النموذج"
    )

    # ── MetaTrader 5 ──
    mt5_login: int = Field(default=0, description="رقم حساب MT5")
    mt5_password: str = Field(default="", description="كلمة مرور MT5")
    mt5_server: str = Field(default="", description="اسم سيرفر MT5")
    mt5_path: str = Field(
        default=r"C:\Program Files\MetaTrader 5\terminal64.exe",
        description="مسار ملف MT5 التنفيذي"
    )

    # ── Telegram (للتنبيهات) ──
    telegram_bot_token: str = Field(default="", description="توكن بوت Telegram")
    telegram_chat_id: str = Field(default="", description="معرّف المحادثة")

    # ── التداول — إعدادات افتراضية ──
    default_symbols: list[str] = Field(
        default=["XAUUSD", "EURUSD", "GBPUSD"],
        description="الرموز الافتراضية"
    )
    default_timeframe: Timeframe = Field(
        default=Timeframe.H1,
        description="الفريم الافتراضي"
    )

    # ── إدارة المخاطر ──
    max_risk_per_trade: float = Field(
        default=0.02,
        description="أقصى مخاطرة لكل صفقة (2%)"
    )
    max_daily_loss: float = Field(
        default=0.05,
        description="أقصى خسارة يومية (5%)"
    )
    max_drawdown: float = Field(
        default=0.15,
        description="أقصى تراجع قبل Kill Switch (15%)"
    )
    max_consecutive_losses: int = Field(
        default=5,
        description="أقصى خسائر متتالية قبل التوقف"
    )
    max_lot_size: float = Field(
        default=0.01,
        description="سقف صريح لحجم اللوت لكل صفقة حيّة — فوق حساب المخاطرة، تفضيل شخصي بطلب المستخدم"
    )

    # ── الباكتست — بروتوكول الاختبار الصادق ──
    slippage_ticks: int = Field(
        default=15,
        description="انزلاق افتراضي (15 tick — يحاكي سبريد الذهب)"
    )
    commission_per_trade: float = Field(
        default=0.30,
        description="عمولة لكل صفقة بالدولار"
    )
    min_trades_for_judgment: int = Field(
        default=100,
        description="حد أدنى من الصفقات للحكم على الأداة"
    )
    min_months_for_judgment: int = Field(
        default=6,
        description="حد أدنى من الأشهر للحكم"
    )
    pf_threshold: float = Field(
        default=1.2,
        description="عتبة PF المقبولة"
    )
    max_dd_threshold: float = Field(
        default=0.20,
        description="عتبة Max DD المقبولة (20%)"
    )

    # ── المسارات ──
    data_dir: Path = Field(default=DATA_DIR)
    results_dir: Path = Field(default=DATA_RESULTS_DIR)

    model_config = {
        "env_file": str(PROJECT_ROOT / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


# ─── كائن الإعدادات العام (Singleton) ────────────────────────────────────────
settings = Settings()


# ─── ثوابت معمارية (من المرجع الهندسي — غير قابلة للتفاوض) ─────────────────
class TradingConstants:
    """ثوابت ثابتة من المرجع الهندسي — لا تُعدَّل بدون سبب مقيس."""

    # صفقة واحدة في الوقت
    PYRAMIDING = 0

    # الحساب على إغلاق الشمعة فقط
    CALC_ON_EVERY_TICK = False

    # الدخول على افتتاح الشمعة التالية (لا على إغلاق شمعة الإشارة)
    ENTRY_ON_NEXT_BAR_OPEN = True

    # SL/TP مجمّدان عند الدخول
    FREEZE_SL_TP_AT_ENTRY = True

    # حجم ثابت في الباكتست (لعزل جودة الإشارة)
    FIXED_QTY_BACKTEST = True
    DEFAULT_QTY = 1

    # رأس المال الافتراضي للباكتست
    INITIAL_CAPITAL = 10_000

    # In-sample / Out-of-sample split
    IN_SAMPLE_RATIO = 0.70
    OUT_OF_SAMPLE_RATIO = 0.30
