"""MRS — Mean-Reversion Strategy (ترجمة بايثون من tools/Mean-reversion/mrs_v1.pine).

الفلسفة (من رأس ملف Pine): عكس MFS تماماً — تشتري حين يمتدّ السعر أسفل نطاق
بولينجر، تبيع حين يمتدّ فوقه، بانتظار العودة للمتوسط. فلتر ADX (صمّام أمان)
يمنع الدخول وقت الترند القوي — يمنع "التقاط سكين طائر" على رمز يترند.

⚠ نطاق هذا المنفذ — **فحص أولي لحافة الدخول فقط** (دستور §3: غيّر معاملاً واحداً
   وسجّل السبب قبل النتيجة؛ لا تبنِ بنية تحتية إضافية قبل إثبات أن ثمة حافة تستحقّها):
   exit_mode المدعوم هنا هو **Fixed R:R فقط** — يستخدم compute_sl_tp الموروث من
   BaseStrategy حرفياً، بلا أي تعديل على BacktestEngine. النسخة الكاملة في Pine
   تدعم أيضاً هدفاً ديناميكياً (خروج عند basis المتحرّك) ووقفاً زمنياً (إغلاق بعد
   N شمعة بلا عودة) — كلاهما يحتاج هوكاً جديداً في المحرك (تحديث TP كل شمعة /
   إغلاق قسري حسب مدّة الصفقة). لا فائدة من بنائهما قبل إثبات أن منطق الدخول
   (اختراق بولينجر + RSI + ADX) يملك حافة أصلاً على أي زوج — إن أظهر هذا الفحص
   PF قريباً من/فوق 1.2، يُبنى الهوكان ويُعاد الاختبار بالتصميم الكامل.

فلتر ADX مبني مباشرة داخل generate_signals (يمنع الإشارة الخام حين adx≥adx_max)
— لا حاجة لـ signal_override، لأن MRS بلا حالة تراكمية بين الصفقات (خلافاً لتوقّف
نظام SRB الذي يعتمد نتيجة الصفقة السابقة).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, StrategyMetadata, StrategyType
from src.strategies.indicators import core


class MRSStrategy(BaseStrategy):
    """MRS v1 — اختراق بولينجر + تأكيد RSI + صمّام أمان ADX (فحص Fixed R:R، راجع رأس الملف)."""

    def default_params(self) -> dict[str, Any]:
        return {
            # 1 — بولينجر (مرجع الدخول)
            "bb_len": 20, "bb_mult": 2.0,
            # 2 — RSI تأكيد
            "use_rsi": True, "rsi_len": 14, "rsi_long": 35.0, "rsi_short": 65.0,
            # 3 — فلتر النظام ADX (صمّام الأمان)
            "use_adx": True, "adx_len": 14, "adx_max": 25.0,
            # 4 — الحجم (اختياري، معطّل افتراضياً)
            "use_vol": False, "vol_len": 20, "vol_mult": 1.2,
            # 5 — المخاطر (Fixed R:R فقط في هذا المنفذ — راجع رأس الملف)
            "risk_mode": "atr", "atr_len": 14,
            "sl_coef": 1.8, "rr_ratio": 1.0, "sl_floor": 2.50,
            # 6 — الجلسة (معطّلة افتراضياً — الارتداد يعمل غالباً في الهدوء، عكس MFS)
            "use_session": False, "session_start": "00:00", "session_end": "23:59",
            "session_tz": "Asia/Jerusalem", "close_eos": False,
        }

    def metadata(self) -> StrategyMetadata:
        return StrategyMetadata(
            name="MRS", version="v1-screen", strategy_type=StrategyType.MEAN_REVERSION,
            description=(
                "اختراق حدّ بولينجر + تأكيد RSI + صمّام أمان ADX (سوق عرضي فقط). "
                "منفذ فحص أولي: Fixed R:R فقط، بلا هدف mean ديناميكي أو وقف زمني (راجع رأس الملف)."
            ),
            suitable_markets=["forex ranging"],
            suitable_timeframes=["15m", "1h"],
            pine_source="tools/Mean-reversion/mrs_v1.pine",
        )

    # ─────────────────────────────────────────────────────────────────
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]
        idx = df.index
        true_series = pd.Series(True, index=idx)

        atr_val = core.atr(high, low, close, p["atr_len"])

        # ── بولينجر: الزناد هو اختراق الحدّ (تطرّف) — لونغ عند كسر السفلي، شورت عند العلوي ──
        lower_bb, basis, upper_bb = core.bollinger(close, p["bb_len"], p["bb_mult"])
        bb_long_trig = core.crossunder(close, lower_bb)
        bb_short_trig = core.crossover(close, upper_bb)

        # ── RSI تأكيد (يتوافق مع منطق الارتداد: تشبّع بيعي=فرصة شراء، عكس MFS) ──
        if p["use_rsi"]:
            rsi_val = core.rsi(close, p["rsi_len"])
            rsi_long_ok = rsi_val <= p["rsi_long"]
            rsi_short_ok = rsi_val >= p["rsi_short"]
        else:
            rsi_long_ok = rsi_short_ok = true_series

        # ── ADX: صمّام الأمان — سوق عرضي فقط ──
        if p["use_adx"]:
            adx_val, _, _ = core.adx(high, low, close, p["adx_len"])
            adx_ok = adx_val < p["adx_max"]
        else:
            adx_ok = true_series

        # ── الحجم (اختياري) ──
        if p["use_vol"]:
            vol_sma_prev = core.sma(volume, p["vol_len"]).shift(1)
            vol_ok = volume > (vol_sma_prev * p["vol_mult"])
        else:
            vol_ok = true_series

        # ── الجلسة (اختياري، تعطّل نفسها فوق فريم 1 ساعة كما في MFS) ──
        bar_seconds = self._infer_bar_seconds(idx)
        sess_relevant = bar_seconds <= 3600
        if p["use_session"] and sess_relevant:
            sess_ok = self._session_mask(idx, p["session_start"], p["session_end"], p["session_tz"])
        else:
            sess_ok = true_series

        long_cond = (
            bb_long_trig.to_numpy() & rsi_long_ok.to_numpy() & adx_ok.to_numpy()
            & vol_ok.to_numpy() & sess_ok.to_numpy()
        )
        short_cond = (
            bb_short_trig.to_numpy() & rsi_short_ok.to_numpy() & adx_ok.to_numpy()
            & vol_ok.to_numpy() & sess_ok.to_numpy()
        )
        signal = np.where(long_cond, 1, np.where(short_cond, -1, 0))

        out = pd.DataFrame(index=idx)
        out["signal"] = signal
        out["atr"] = atr_val
        return out

    # ─────────────────────────────────────────────────────────────────
    @staticmethod
    def _infer_bar_seconds(idx: pd.DatetimeIndex) -> int:
        diffs = idx.to_series().diff().dropna()
        return int(diffs.median().total_seconds()) if not diffs.empty else 3600

    @staticmethod
    def _session_mask(idx: pd.DatetimeIndex, start: str, end: str, tz: str) -> pd.Series:
        """يطابق سلوك Pine time(period, sess, tz): داخل [start, end) بتوقيت tz."""
        local = idx.tz_convert(tz) if idx.tz is not None else idx.tz_localize("UTC").tz_convert(tz)
        times = local.time
        start_t = pd.to_datetime(start, format="%H:%M").time()
        end_t = pd.to_datetime(end, format="%H:%M").time()
        if start_t <= end_t:
            mask = (times >= start_t) & (times < end_t)
        else:  # جلسة تعبر منتصف الليل
            mask = (times >= start_t) | (times < end_t)
        return pd.Series(mask, index=idx)
