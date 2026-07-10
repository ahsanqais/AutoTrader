"""OND — انجراف الليل على مؤشرات أمريكا (Overnight Drift). تصميم أصلي، لا مصدر Pine.

الفرضية (أدبيات خارجية موثّقة + فحصان مُسبَقان محليان): علاوة مؤشرات الأسهم تتركّز
بين إغلاق الجلسة النقدية وافتتاحها التالي. الحساب الإسلامي (سواب=0) هو ما يجعلها
قابلة للحياة لتجزئة CFD أصلاً — راجع ond_swapfree_precheck_report.md (UT100Roll:
صافي +8.6 نقطة/ليلة على 614 حدثاً in-sample، CI90 أدناه فوق الصفر).

الميكانيكا (مقيَّدة بدلالات المحرك، صفر تعديل عليه):
    - إشارة شراء عند إغلاق الشمعة المُسمّاة anchor_hour (افتراضياً 22 — تُغلق 23:00
      بتوقيت الخادم = 16:00 ET إغلاق النقد، مستقرة عبر السنة لأن DST الخادم وET
      يتحركان معاً تقريباً) ⟵ الدخول بافتتاح الشمعة التالية (بداية الليل).
    - خروج زمني عبر عمود force_exit عند إغلاق الشمعة المُسمّاة exit_hour (افتراضياً
      16 — تُغلق 17:00 خادم = بُعيد افتتاح النقد 09:30 ET). ليلة واحدة (2-3 ليالٍ
      لصفقة الجمعة عبر نهاية الأسبوع — بلا سواب على الحساب الإسلامي، مخاطرة الفجوة تبقى).
    - وقف حماية ATR (مجمّد عند الدخول، المحرك يتولاه). نسختان مُعلنتان:
      use_tp=False (وقف+خروج زمني فقط — TP معطَّل ∞) أو use_tp=True (وقف+هدف R:R).

⚠ anchor_hour/exit_hour **بنيويان — لا يُبحثان بـ Optuna أبداً**: البحث فيهما = تنقيب
   تقويمي بأثر رجعي (نفس مبدأ تثبيت عتبة فيتو النظام في جولات سابقة).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, StrategyMetadata, StrategyType
from src.strategies.indicators import core


class ONDStrategy(BaseStrategy):
    """شراء ليلي منتظم على مؤشر أمريكي: دخول عند إغلاق النقد، خروج بُعيد افتتاحه."""

    def default_params(self) -> dict[str, Any]:
        return {
            # 1 — المرساة الجلسية (بنيوية، لا تُبحث — راجع رأس الملف)
            "anchor_hour": 22, "exit_hour": 16,
            # 2 — المخاطر: وقف حماية ATR؛ TP اختياري (النسخة الافتراضية: خروج زمني فقط)
            "risk_mode": "atr", "atr_len": 14,
            "sl_coef": 3.0, "rr_ratio": 2.0, "sl_floor": 0.0,
            "use_tp": False,
        }

    def metadata(self) -> StrategyMetadata:
        return StrategyMetadata(
            name="OND", version="v1", strategy_type=StrategyType.TREND_FOLLOWING,
            description=(
                "Overnight Drift على مؤشرات أمريكا — شراء عند إغلاق النقد، خروج زمني بُعيد "
                "الافتتاح، وقف حماية ATR. قابل للحياة على حساب إسلامي (سواب=0) فقط."
            ),
            suitable_markets=["US index CFDs (swap-free account)"],
            suitable_timeframes=["1h"],
            pine_source="",
        )

    # ─────────────────────────────────────────────────────────────────
    def compute_sl_tp(self, entry_price: float, atr_value: float, direction: int) -> dict:
        result = super().compute_sl_tp(entry_price, atr_value, direction)
        if not self.params.get("use_tp", False):
            # الخروج الرابح الوحيد هو الزمني (force_exit) — TP يُعطَّل صراحة
            result["tp_price"] = float("inf") if direction == 1 else float("-inf")
            result["tp_distance"] = float("inf")
        return result

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        hour = df.index.hour

        out = pd.DataFrame(index=df.index)
        out["signal"] = np.where(hour == p["anchor_hour"], 1, 0)
        out["atr"] = core.atr(df["high"], df["low"], df["close"], p["atr_len"])
        # خروج زمني: إغلاق شمعة exit_hour — المحرك يغلق عندها أي مركز مفتوح
        out["force_exit"] = hour == p["exit_hour"]
        return out
