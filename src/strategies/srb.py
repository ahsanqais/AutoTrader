"""SRB v3 — S/R Bounce + ZigZag + Structural Trend Filter (ترجمة tools/Srb/v2/srb_v3.pine).

استراتيجية ارتداد (Mean-Reversion): تبني مستويات دعم/مقاومة من محاور ZigZag رئيسية
(pivot_len)، وتدخل عكس الحركة القصيرة عند الاقتراب من المستوى — بشرط ألا يعارض
الاتجاه الهيكلي المُستنتَج من محاور صغرى (minor_len).

⚠ حسب مانيوال SRB (SRB_manual.md): أداء SRB على **XAUUSD** كان على الحافة
(PF≈1.09) لأن الذهب يترند بقوة — سوق خاطئ لمنطق الارتداد. الغرض من هذه الترجمة:
اختبارها على **فوركس عرضي** (EUR/GBP، EUR/CHF) حيث يُفترض أن تلمع فعلاً.

ثوابت معمارية محافَظ عليها من Pine:
    - محاور ZigZag تتناوب إجبارياً (قمة→قاع→قمة)؛ محوران متتاليان من نفس النوع
      يُبقيان الأكثر تطرّفاً فقط.
    - فلتر الاتجاه الهيكلي: يمنع Long في هابط (قمم وقيعان صغرى تتناقص)،
      ويمنع Short في صاعد — مبني على الهيكل الفعلي لا متوسط.
    - **توقّف النظام (regime pause)**: بعد صفقة خاسرة، توقف حتى يتشكّل محور
      ZigZag رئيسي جديد. يتطلّب تغذية راجعة من المحرك (BaseStrategy.on_trade_closed
      + signal_override) — لا يمكن حسابه متجهياً مسبقاً لأنه يعتمد نتيجة صفقة
      فعلية لم تُنفَّذ بعد وقت توليد الإشارات.
    - SL خلف المستوى (المسافة = coef×ATR أو أرضية)، TP = SL×RR — مجمّدان عند الدخول.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.backtesting.engine import Trade
from src.strategies.base import BaseStrategy, StrategyMetadata, StrategyType
from src.strategies.indicators import core


class SRBv3Strategy(BaseStrategy):
    """SRB v3 — S/R Bounce + ZigZag + فلتر اتجاه هيكلي + توقّف نظام بعد خسارة."""

    def default_params(self) -> dict[str, Any]:
        return {
            # 1 — كشف المحاور
            "pivot_len": 10, "minor_len": 3,
            # 1b — فلتر الاتجاه الهيكلي
            "use_trend": True,
            # 2 — الاقتراب من المستوى (مسافة X — بالدولار الصريح، لا "نقاط")
            "x_mode": "atr", "x_fixed": 3.0, "x_atr_coef": 0.5,
            # 3 — توقّف النظام بعد خسارة
            "use_pause": True,
            # 4 — المخاطر
            "risk_mode": "atr", "atr_len": 14,
            "sl_coef": 1.5, "rr_ratio": 1.5, "sl_floor": 2.50,  # $ (= 250pt × 0.01 على وسيط tick=0.01)
            "sl_fixed": 5.0, "tp_fixed": 7.5,
            # 5 — الجلسة (معطّلة افتراضياً — مطابقة Pine v3)
            "use_session": False, "session_start": "00:00", "session_end": "23:59",
            "session_tz": "Asia/Jerusalem",
        }

    def metadata(self) -> StrategyMetadata:
        return StrategyMetadata(
            name="SRB", version="v3", strategy_type=StrategyType.MEAN_REVERSION,
            description=(
                "S/R Bounce + ZigZag + Structural Trend Filter — ارتداد من مستويات ZigZag "
                "مؤكّدة، مع فلتر اتجاه هيكلي وتوقّف نظام بعد خسارة. على الحافة على XAUUSD "
                "(PF≈1.09) — يُختبر هنا على فوركس عرضي."
            ),
            suitable_markets=["EURGBP", "EURCHF"],
            suitable_timeframes=["5m", "15m", "1h"],
            pine_source="tools/Srb/v2/srb_v3.pine",
        )

    # ─────────────────────────────────────────────────────────────────
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        high, low, close = df["high"], df["low"], df["close"]
        idx = df.index
        n = len(df)

        atr_val = core.atr(high, low, close, p["atr_len"])

        # ── محاور رئيسية (مستويات) وصغرى (اتجاه) — دلالات ta.pivothigh/low الصارمة ──
        piv_high = core.pivot_high(high, p["pivot_len"], p["pivot_len"]).to_numpy()
        piv_low = core.pivot_low(low, p["pivot_len"], p["pivot_len"]).to_numpy()
        min_high = core.pivot_high(high, p["minor_len"], p["minor_len"]).to_numpy()
        min_low = core.pivot_low(low, p["minor_len"], p["minor_len"]).to_numpy()

        # ── ZigZag: تناوب إجباري، الاحتفاظ بالأكثر تطرّفاً عند تكرار النوع ──
        res_level = np.full(n, np.nan)
        sup_level = np.full(n, np.nan)
        new_zig_high = np.zeros(n, dtype=bool)
        new_zig_low = np.zeros(n, dtype=bool)

        last_type = 0  # 1=قمة، -1=قاع، 0=لا شيء بعد
        last_high = last_low = np.nan
        cur_res = cur_sup = np.nan

        for i in range(n):
            if not np.isnan(piv_high[i]):
                if last_type == 1:
                    if piv_high[i] > last_high:
                        last_high = piv_high[i]
                        cur_res = piv_high[i]
                        new_zig_high[i] = True
                else:
                    last_high = piv_high[i]
                    cur_res = piv_high[i]
                    last_type = 1
                    new_zig_high[i] = True
            if not np.isnan(piv_low[i]):
                if last_type == -1:
                    if piv_low[i] < last_low:
                        last_low = piv_low[i]
                        cur_sup = piv_low[i]
                        new_zig_low[i] = True
                else:
                    last_low = piv_low[i]
                    cur_sup = piv_low[i]
                    last_type = -1
                    new_zig_low[i] = True
            res_level[i] = cur_res
            sup_level[i] = cur_sup

        new_pivot = new_zig_high | new_zig_low

        # ── الاتجاه الهيكلي من محاور صغرى: HH+HL=صاعد، LH+LL=هابط ──
        struct_up = np.zeros(n, dtype=bool)
        struct_down = np.zeros(n, dtype=bool)
        m_high1 = m_high2 = m_low1 = m_low2 = np.nan
        for i in range(n):
            if not np.isnan(min_high[i]):
                m_high2, m_high1 = m_high1, min_high[i]
            if not np.isnan(min_low[i]):
                m_low2, m_low1 = m_low1, min_low[i]
            have = not (np.isnan(m_high1) or np.isnan(m_high2) or np.isnan(m_low1) or np.isnan(m_low2))
            if have:
                struct_up[i] = (m_high1 > m_high2) and (m_low1 > m_low2)
                struct_down[i] = (m_high1 < m_high2) and (m_low1 < m_low2)

        if p["use_trend"]:
            trend_long_ok = ~struct_down
            trend_short_ok = ~struct_up
        else:
            trend_long_ok = np.ones(n, dtype=bool)
            trend_short_ok = np.ones(n, dtype=bool)

        # ── مسافة الاقتراب X (بالدولار الصريح) ──
        if p["x_mode"] == "atr":
            x_dist = p["x_atr_coef"] * atr_val.to_numpy()
        else:
            x_dist = np.full(n, p["x_fixed"])

        close_np = close.to_numpy()
        near_sup = ~np.isnan(sup_level) & (close_np >= sup_level) & (close_np - sup_level <= x_dist)
        near_res = ~np.isnan(res_level) & (close_np <= res_level) & (res_level - close_np <= x_dist)

        # ── الجلسة (معطّلة افتراضياً) ──
        if p["use_session"]:
            bar_seconds = self._infer_bar_seconds(idx)
            if bar_seconds <= 3600:
                sess_ok = self._session_mask(idx, p["session_start"], p["session_end"], p["session_tz"]).to_numpy()
            else:
                sess_ok = np.ones(n, dtype=bool)
        else:
            sess_ok = np.ones(n, dtype=bool)

        long_cond = near_sup & trend_long_ok & sess_ok
        short_cond = near_res & trend_short_ok & sess_ok
        signal = np.where(long_cond, 1, np.where(short_cond, -1, 0))

        out = pd.DataFrame(index=idx)
        out["signal"] = signal
        out["atr"] = atr_val

        # ── حالة داخلية لـ signal_override (توقّف النظام بعد خسارة) ──
        self._new_pivot_mask = new_pivot
        self._paused = False

        return out

    # ─────────────────────────────────────────────────────────────────
    # تغذية راجعة من المحرك: توقّف بعد خسارة حتى محور ZigZag رئيسي جديد
    # ─────────────────────────────────────────────────────────────────
    def on_trade_closed(self, trade: Trade) -> None:
        if self.params.get("use_pause", True) and trade.pnl < 0:
            self._paused = True

    def signal_override(self, bar_index: int, raw_signal: int) -> int:
        if not self.params.get("use_pause", True):
            return raw_signal
        if getattr(self, "_new_pivot_mask", None) is not None and self._new_pivot_mask[bar_index]:
            self._paused = False
        return 0 if getattr(self, "_paused", False) else raw_signal

    # ─────────────────────────────────────────────────────────────────
    @staticmethod
    def _infer_bar_seconds(idx: pd.DatetimeIndex) -> int:
        diffs = idx.to_series().diff().dropna()
        return int(diffs.median().total_seconds()) if not diffs.empty else 3600

    @staticmethod
    def _session_mask(idx: pd.DatetimeIndex, start: str, end: str, tz: str) -> pd.Series:
        local = idx.tz_convert(tz) if idx.tz is not None else idx.tz_localize("UTC").tz_convert(tz)
        times = local.time
        start_t = pd.to_datetime(start, format="%H:%M").time()
        end_t = pd.to_datetime(end, format="%H:%M").time()
        if start_t <= end_t:
            mask = (times >= start_t) & (times < end_t)
        else:
            mask = (times >= start_t) | (times < end_t)
        return pd.Series(mask, index=idx)
