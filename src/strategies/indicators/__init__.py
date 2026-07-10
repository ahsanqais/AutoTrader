"""
المؤشرات الفنية — wrappers ومخصصة
===================================

كل مؤشر يعيد pd.Series أو pd.DataFrame ويتوافق مع نموذج:
    - الحساب على إغلاق الشمعة (لا داخلها)
    - الخرج يحمل نفس الفهرس (index) للبيانات المُدخلة
"""

from src.strategies.indicators.ema import calculate_ema
from src.strategies.indicators.macd import calculate_macd
from src.strategies.indicators.rsi import calculate_rsi
from src.strategies.indicators.bollinger import calculate_bollinger
from src.strategies.indicators.atr import calculate_atr
from src.strategies.indicators.adx import calculate_adx
from src.strategies.indicators.pivot_sr import calculate_pivots, calculate_zigzag
from src.strategies.indicators.volume_filter import calculate_volume_filter

__all__ = [
    "calculate_ema",
    "calculate_macd",
    "calculate_rsi",
    "calculate_bollinger",
    "calculate_atr",
    "calculate_adx",
    "calculate_pivots",
    "calculate_zigzag",
    "calculate_volume_filter",
]
