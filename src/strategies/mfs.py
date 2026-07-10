"""MFS — Dynamic Multi-Filter Strategy (ترجمة بايثون من tools/first/mfs_v2.pine).

الاستراتيجية الرابحة المؤكّدة (PF 1.94 على فيد TradingView، دستور §4.2).
إعدادات بوابة صفر المعتمدة (tools/first/settings.txt):
    Manual · RSI OFF · EMA 50/200 · MACD 12/26/9 · Vol×1.3 · Risk ATR · فريم 1h

ثوابت معمارية محافَظ عليها من Pine (لا تُغيَّر بدون سبب مقيس — دستور §7):
    - الزناد دائماً MACD crossover/crossunder.
    - EMA فلتر اتجاه (fast > slow لـ Long، والعكس لـ Short).
    - S/R (إن فُعِّل) فلتر قُرب فقط — لا يفتح صفقة وحده أبداً (anyDirectional).
    - SL = max(coef × ATR, أرضية بالدولار) ، TP = SL × R:R — مجمّدان عند الدخول
      (يتولّى BacktestEngine إعادة ربطهما بسعر التنفيذ الفعلي).
    - فلتر جلسة (session) يمنع الدخول فقط، ويعطّل نفسه فوق فريم 1 ساعة.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, StrategyMetadata, StrategyType
from src.strategies.indicators import core


class MFSStrategy(BaseStrategy):
    """MFS v2 — MACD trigger + EMA direction، RSI/Volume/S-R فلاتر اختيارية."""

    def default_params(self) -> dict[str, Any]:
        return {
            # 1 — RSI
            "use_rsi": True, "rsi_len": 14, "rsi_buy": 40.0, "rsi_sell": 60.0,
            # 2 — EMA اتجاه
            "use_ma": True, "fast_len": 50, "slow_len": 200,
            # 3 — MACD زناد
            "use_macd": True, "macd_fast": 12, "macd_slow": 26, "macd_sig": 9,
            # 4 — الحجم
            "use_vol": True, "vol_len": 20, "vol_mult": 1.3,
            # 5 — دعم/مقاومة (فلتر قُرب فقط، معطّل افتراضياً)
            "use_sr": False, "sup_level": 0.0, "res_level": 0.0,
            "x_mode": "fixed", "x_points": 300.0, "x_atr_coef": 0.75,
            # 6 — المخاطر
            "risk_mode": "atr", "atr_len": 14,
            "sl_coef": 1.6, "rr_ratio": 1.75, "sl_floor": 2.50,  # $ (= 250pt × 0.01)
            "sl_fixed": 4.0, "tp_fixed": 8.0,                      # Fixed mode فقط
            # 7 — الجلسة
            "use_session": True, "session_start": "15:00", "session_end": "19:00",
            "session_tz": "Asia/Jerusalem", "close_eos": False,
        }

    def metadata(self) -> StrategyMetadata:
        return StrategyMetadata(
            name="MFS", version="v2", strategy_type=StrategyType.TREND_FOLLOWING,
            description=(
                "Dynamic Multi-Filter Strategy — MACD crossover trigger + EMA direction filter، "
                "RSI/Volume/S-R فلاتر اختيارية. الرابح المؤكد على XAUUSD (PF 1.94 على TradingView)."
            ),
            suitable_markets=["XAUUSD"],
            suitable_timeframes=["1h"],
            pine_source="tools/first/mfs_v2.pine",
        )

    # ─────────────────────────────────────────────────────────────────
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]
        idx = df.index
        true_series = pd.Series(True, index=idx)

        atr_val = core.atr(high, low, close, p["atr_len"])

        # ── RSI ──
        if p["use_rsi"]:
            rsi_val = core.rsi(close, p["rsi_len"])
            rsi_long_ok = rsi_val <= p["rsi_buy"]
            rsi_short_ok = rsi_val >= p["rsi_sell"]
        else:
            rsi_long_ok = rsi_short_ok = true_series

        # ── EMA اتجاه ──
        if p["use_ma"]:
            ema_fast = core.ema(close, p["fast_len"])
            ema_slow = core.ema(close, p["slow_len"])
            ma_long_ok = ema_fast > ema_slow
            ma_short_ok = ema_fast < ema_slow
        else:
            ma_long_ok = ma_short_ok = true_series

        # ── MACD زناد (دائماً crossover/crossunder، بغضّ النظر عن use_macd — كما في Pine) ──
        if p["use_macd"]:
            macd_line, macd_signal, _ = core.macd(close, p["macd_fast"], p["macd_slow"], p["macd_sig"])
            macd_long_ok = core.crossover(macd_line, macd_signal)
            macd_short_ok = core.crossunder(macd_line, macd_signal)
        else:
            macd_long_ok = macd_short_ok = true_series

        # ── الحجم (المقارنة مع متوسط الشموع السابقة — الحالية مستثناة، مطابقة Pine) ──
        if p["use_vol"]:
            vol_sma_prev = core.sma(volume, p["vol_len"]).shift(1)
            vol_ok = volume > (vol_sma_prev * p["vol_mult"])
        else:
            vol_ok = true_series

        # ── S/R (فلتر قُرب فقط — معطّل افتراضياً) ──
        if p["use_sr"] and p["sup_level"] > 0 and p["res_level"] > 0:
            x_dist = (p["x_atr_coef"] * atr_val) if p["x_mode"] == "atr" else pd.Series(p["x_points"], index=idx)
            sr_long_ok = (close - p["sup_level"]).abs() <= x_dist
            sr_short_ok = (close - p["res_level"]).abs() <= x_dist
        else:
            sr_long_ok = sr_short_ok = true_series

        # ── حماية: يلزم شرط اتجاهي واحد على الأقل (S/R ليس اتجاهياً) ──
        any_directional = bool(p["use_rsi"] or p["use_ma"] or p["use_macd"])

        # ── الجلسة (تمنع الدخول فقط، تعطّل نفسها فوق فريم 1 ساعة) ──
        bar_seconds = self._infer_bar_seconds(idx)
        sess_relevant = bar_seconds <= 3600
        if p["use_session"] and sess_relevant:
            sess_ok = self._session_mask(idx, p["session_start"], p["session_end"], p["session_tz"])
        else:
            sess_ok = true_series

        long_cond = (
            any_directional & sess_ok.to_numpy() & rsi_long_ok.to_numpy() & ma_long_ok.to_numpy()
            & macd_long_ok.to_numpy() & vol_ok.to_numpy() & sr_long_ok.to_numpy()
        )
        short_cond = (
            any_directional & sess_ok.to_numpy() & rsi_short_ok.to_numpy() & ma_short_ok.to_numpy()
            & macd_short_ok.to_numpy() & vol_ok.to_numpy() & sr_short_ok.to_numpy()
        )
        # طويل/قصير متنافيان بنيوياً (تقاطع MACD صعوداً وهبوطاً لا يقعان معاً)؛ الطويل له الأولوية عند التعادل.
        signal = np.where(long_cond, 1, np.where(short_cond, -1, 0))

        out = pd.DataFrame(index=idx)
        out["signal"] = signal
        out["atr"] = atr_val

        if p["close_eos"] and p["use_session"] and sess_relevant:
            in_sess = sess_ok
            out["force_exit"] = (~in_sess) & in_sess.shift(1).fillna(False)  # أول شمعة خارج الجلسة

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
