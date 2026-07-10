"""SemiAutoSniper — أداة قنص شبه آلية (أمر إداري استثنائي 2026-07-08، بلا فحص مسبق).

⚠ الحالة التوثيقية الصادقة: **executive_override — غير مُصادَق عليها إحصائياً.**
   المستخدم مطّلع على أدلة TPC/SRB (سقف ~1.0-1.1 للقنص الآلي الصرف على هذه الفيود)
   وطلب البناء صراحة لرؤية الأداء حياً تحت إشرافه المباشر. القيمة المفترضة للأداة
   في **الطبقة اليدوية**: البوت يفتح ويلاحق فقط، والإنسان يغلق تقديرياً —
   سجل sniper_trades.db يقيس أداء الهجين (إنسان+آلة) كاملاً.

معمارية الفريمات (مواصفة المستخدم المصحّحة — H1+M15، لا M1):
    - **فريم العمل/الزناد: M5** — df المُمرَّر لهذه الاستراتيجية شموع M5.
    - **الاتجاه من H1 و M15 معاً**: كلاهما **أخشن** من M5 فيُشتقّان داخلياً بإعادة
      تجميع M5 بلا lookahead (قيمة كل دلو لا تُرى قبل وقت إغلاقه — خاصية بادئة
      مُختبَرة). التوافق إلزامي: كلاهما صاعد ⟵ شراء، كلاهما هابط ⟵ بيع، غير ذلك ⟵
      لا صفقة. (النسخة السابقة استخدمت M1 خطأً — M1 سريع/متذبذب فكان يخنق التداول؛
      H1 فلتر اتجاه حقيقي أصحّ، ويُشتق ذاتياً فلا حقن من الخدمة — أبسط وأمتن.)

المنطق:
    1. توافق الاتجاه: EMA50/200 على كلٍّ من H1 و M15 (كلاهما مُعاد تجميعه من M5).
    2. الزناد (pivot_sr.calculate_zigzag على M5، تناوب إجباري): في هبوط متوافق،
       تأكيد قمة فرعية (new_zigzag_high — بعد pivot_len شمعة، تأكيد لا repaint)
       ⟵ بيع، الهدف = القاع المؤكَّد السابق (sup_level). شراء معكوس.
    3. وقف بنيوي: طرف المحور ± sl_atr_buffer×ATR — يمرّ للمحرك عبر هوك
       signal_override ⟵ compute_sl_tp (صفر تعديل على engine.py).
    4. ملاحقة Chandelier عبر هوك trailing_sl_update الجاهز.

حمايات قابلة للتعطيل بأمر المستخدم (نمط مخاطر §5 — ليست فحصاً مسبقاً):
    min_rr (تخطّي هدف أقرب من نصف المخاطرة)، فيتو قفزة ATR (عتبة 2.0 المُثبَتة).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, StrategyMetadata, StrategyType
from src.strategies.indicators import core
from src.strategies.indicators.pivot_sr import calculate_zigzag


class SemiAutoSniperStrategy(BaseStrategy):
    """قنص محاور M5 باتجاه M1+M15 — فتح + ملاحقة فقط؛ الإغلاق اليدوي للمستخدم."""

    def __init__(self, params: dict[str, Any] | None = None):
        super().__init__(params)
        self._sl_price_arr: np.ndarray | None = None
        self._tp_price_arr: np.ndarray | None = None
        self._pending_sl: float = float("nan")
        self._pending_tp: float = float("nan")

    def default_params(self) -> dict[str, Any]:
        return {
            # 1 — الاتجاه متعدد الفريمات (H1 + M15، كلاهما مُشتق داخلياً من M5)
            "ema_fast": 50, "ema_slow": 200,
            "trend_tf_high": "1h", "trend_tf_mid": "15min",
            "use_mtf_trend": True,     # False = تداول كل محور بالاتجاهين (وضع الفوضى/الإجهاد)
            # 2 — زناد المحاور على M5
            "pivot_len": 5,
            # 3 — الوقف البنيوي والهدف
            "sl_atr_buffer": 1.0, "min_rr": 0.5,
            # 4 — فيتو العاصفة (نمط §5 — قابل للتعطيل بأمر المستخدم)
            "use_regime_filter": True, "regime_atr_baseline_len": 100, "regime_atr_spike_mult": 2.0,
            # 5 — الملاحقة (في المحرك عبر الهوك، وفي الحي عبر run_sniper)
            "use_trailing_stop": True, "trail_atr_mult": 2.5,
            # 6 — تراجع المخاطر القياسي (فقط إن غابت مستويات المحور)
            "risk_mode": "atr", "atr_len": 14, "sl_coef": 2.0, "rr_ratio": 1.5, "sl_floor": 0.0,
        }

    def metadata(self) -> StrategyMetadata:
        return StrategyMetadata(
            name="SemiAutoSniper", version="v3-override-h1m15", strategy_type=StrategyType.SR_BOUNCE,
            description=(
                "قنص محاور شبه آلي بأمر إداري (بلا مصادقة إحصائية): اتجاه H1+M15 "
                "(EMA50/200، كلاهما مُشتق من M5)، زناد zigzag على M5، وقف بنيوي خلف "
                "المحور، ملاحقة Chandelier، فتح+تنبيه Telegram فقط — الإغلاق اليدوي للمستخدم."
            ),
            suitable_markets=["XAUUSD (بإشراف مباشر)"],
            suitable_timeframes=["5m"],
            pine_source="",
        )

    # ─────────────────────────────────────────────────────────────────
    @staticmethod
    def _htf_trend_no_lookahead(
        df: pd.DataFrame, ema_fast: int, ema_slow: int, rule: str = "15min"
    ) -> pd.Series:
        """اتجاه الفريم الأعلى (المُعاد تجميعه) مُسقَطاً على فهرس M5 بلا lookahead.

        قيمة دلو الفريم الأعلى تصبح متاحة عند **وقت إغلاقه** (index + rule) —
        الدلو الجاري غير المكتمل لا يُرى أبداً، وخاصية البادئة محفوظة.
        """
        htf_close = df["close"].resample(rule).last().dropna()
        f = core.ema(htf_close, ema_fast)
        s = core.ema(htf_close, ema_slow)
        trend = pd.Series(np.where(f > s, 1, np.where(f < s, -1, 0)), index=htf_close.index)
        trend.index = trend.index + pd.Timedelta(rule)  # متاح عند إغلاق الدلو
        return trend.reindex(df.index, method="ffill").fillna(0).astype(int)

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        close, high, low = df["close"], df["high"], df["low"]
        n = len(df)
        true_arr = np.ones(n, dtype=bool)

        atr_val = core.atr(high, low, close, p["atr_len"])

        # ── الاتجاه: H1 و M15 (كلاهما مُعاد تجميعه من M5، بلا lookahead) — التوافق إلزامي ──
        # use_mtf_trend=False يلغي الفلتر كلياً: تداول كل محور بالاتجاهين (وضع الإجهاد).
        if p.get("use_mtf_trend", True):
            h1 = self._htf_trend_no_lookahead(df, p["ema_fast"], p["ema_slow"], p["trend_tf_high"]).to_numpy()
            m15 = self._htf_trend_no_lookahead(df, p["ema_fast"], p["ema_slow"], p["trend_tf_mid"]).to_numpy()
            trend_up = (h1 == 1) & (m15 == 1)
            trend_dn = (h1 == -1) & (m15 == -1)
        else:
            trend_up = trend_dn = np.ones(n, dtype=bool)

        # ── زناد المحاور على M5 (تناوب إجباري، تأكيد بعد pivot_len شمعة) ──
        zz = calculate_zigzag(df, pivot_length=p["pivot_len"])
        new_high = zz["new_zigzag_high"].to_numpy()
        new_low = zz["new_zigzag_low"].to_numpy()
        res = zz["res_level"].to_numpy()   # آخر قمة مؤكَّدة (مرساة وقف البيع / هدف الشراء)
        sup = zz["sup_level"].to_numpy()   # آخر قاع مؤكَّد (هدف البيع / مرساة وقف الشراء)

        # ── فيتو العاصفة (عتبة مُثبَتة — نمط §5) ──
        if p["use_regime_filter"]:
            atr_baseline = core.sma(atr_val, p["regime_atr_baseline_len"]).shift(1)
            regime_ok = (atr_val < atr_baseline * p["regime_atr_spike_mult"]).fillna(False).to_numpy()
        else:
            regime_ok = true_arr

        c = close.to_numpy()
        a = atr_val.to_numpy()
        buf = p["sl_atr_buffer"]

        # بيع: هبوط متوافق + قمة فرعية مؤكَّدة الآن + هدف (القاع السابق) تحت السعر
        sell_sl = res + buf * a
        sell_risk = sell_sl - c
        sell_reward = c - sup
        sell_ok = (
            trend_dn & new_high & regime_ok
            & ~np.isnan(sup) & ~np.isnan(res)
            & (sell_reward > 0) & (sell_risk > 0)
            & (sell_reward >= p["min_rr"] * sell_risk)
        )

        # شراء: صعود متوافق + قاع فرعي مؤكَّد الآن + هدف (القمة السابقة) فوق السعر
        buy_sl = sup - buf * a
        buy_risk = c - buy_sl
        buy_reward = res - c
        buy_ok = (
            trend_up & new_low & regime_ok
            & ~np.isnan(sup) & ~np.isnan(res)
            & (buy_reward > 0) & (buy_risk > 0)
            & (buy_reward >= p["min_rr"] * buy_risk)
        )

        signal = np.where(buy_ok, 1, np.where(sell_ok, -1, 0))

        # مستويات بنيوية لكل شمعة إشارة — يلتقطها signal_override ويستهلكها compute_sl_tp
        self._sl_price_arr = np.where(buy_ok, buy_sl, np.where(sell_ok, sell_sl, np.nan))
        self._tp_price_arr = np.where(buy_ok, res, np.where(sell_ok, sup, np.nan))

        out = pd.DataFrame(index=df.index)
        out["signal"] = signal
        out["atr"] = atr_val
        return out

    # ─────────────────────────────────────────────────────────────────
    def signal_override(self, bar_index: int, raw_signal: int) -> int:
        """يلتقط مستويات المحور للشمعة المُشيرة — لا يلغي إشارة أبداً (الإلغاء ليس دوره)."""
        if self._sl_price_arr is not None and 0 <= bar_index < len(self._sl_price_arr):
            self._pending_sl = float(self._sl_price_arr[bar_index])
            self._pending_tp = float(self._tp_price_arr[bar_index])
        return raw_signal

    def compute_sl_tp(self, entry_price: float, atr_value: float, direction: int) -> dict:
        sl, tp = self._pending_sl, self._pending_tp
        valid = (
            not (np.isnan(sl) or np.isnan(tp))
            and ((direction == 1 and sl < entry_price < tp) or (direction == -1 and tp < entry_price < sl))
        )
        if not valid:
            return super().compute_sl_tp(entry_price, atr_value, direction)  # تراجع ATR قياسي
        return {
            "sl_distance": abs(entry_price - sl),
            "tp_distance": abs(tp - entry_price),
            "sl_price": sl,
            "tp_price": tp,
        }

    def trailing_sl_update(
        self, trade: Any, bar_high: float, bar_low: float, bar_close: float, atr_value: float
    ) -> float | None:
        """Chandelier — نفس نمط Breakout v2 المُثبَت (المحرك يفرض ratchet دفاعياً)."""
        p = self.params
        if not p.get("use_trailing_stop", True) or np.isnan(atr_value):
            return None
        k = p["trail_atr_mult"]
        base = trade.trail_extremum if trade.trail_extremum is not None else trade.entry_price
        if trade.direction == 1:
            trade.trail_extremum = max(base, bar_high)
            return trade.trail_extremum - k * atr_value
        trade.trail_extremum = min(base, bar_low)
        return trade.trail_extremum + k * atr_value
