"""اختبار SemiAutoSniper v3 — زناد M5، اتجاه H1+M15 (كلاهما مُشتق من M5)، الوقف البنيوي، الملاحقة."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.strategies.semi_auto_sniper import SemiAutoSniperStrategy


def _m5_index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2025-01-06", periods=n, freq="5min", tz="UTC")


def _df_from_close(close: np.ndarray, spread: float = 0.4) -> pd.DataFrame:
    high = close + spread
    low = close - spread
    open_ = np.roll(close, 1); open_[0] = close[0]
    vol = np.full(len(close), 100.0)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol},
                        index=_m5_index(len(close)))


def _downtrend_with_pullback(n_warm: int = 2400) -> tuple[pd.DataFrame, int]:
    """هبوط طويل (يُشبع EMA200 على H1 **و** M15 المُعاد تجميعهما من M5) ⟵ قاع محلي ⟵
    ارتداد صغير ⟵ قمة فرعية تنكسر. يعيد (df، فهرس شمعة تأكيد القمة = ذروة الارتداد + pivot_len).

    2400 شمعة M5 = 200 ساعة = 200 شمعة H1 (تسخين EMA200 كامل على أخشن فريم اتجاه)."""
    close = 2400.0 - 0.25 * np.arange(n_warm)
    seg = []
    last = close[-1]
    for step in [-3, -3, -3, -3, -3, -3]:               # اندفاعة هابطة نحو القاع المحلي
        last += step; seg.append(last)
    for step in [+2, +2, +2, +2, +2, +2]:               # الارتداد الصاعد الصغير (قصير — لا يقلب M15/H1)
        last += step; seg.append(last)
    peak_idx_in_seg = len(seg) - 1
    for step in [-2, -2, -2, -2, -2, -2, -2, -2]:        # الانكسار بعدها (يؤكد المحور)
        last += step; seg.append(last)
    close_full = np.concatenate([close, np.array(seg)])
    confirm_idx = n_warm + peak_idx_in_seg + 5           # pivot_len=5
    return _df_from_close(close_full), confirm_idx


def test_sell_signal_at_pivot_high_confirmation_in_downtrend():
    df, confirm_idx = _downtrend_with_pullback()
    strat = SemiAutoSniperStrategy({"use_regime_filter": False, "min_rr": 0.0})
    sig = strat.generate_signals(df)
    assert sig["signal"].iloc[confirm_idx] == -1
    assert (sig["signal"] == 1).sum() == 0  # لا شراء في هبوط متوافق (H1+M15 هابطان)


def test_structural_sl_behind_pivot_and_tp_at_previous_low():
    df, confirm_idx = _downtrend_with_pullback()
    strat = SemiAutoSniperStrategy({"use_regime_filter": False, "min_rr": 0.0, "sl_atr_buffer": 1.0})
    sig = strat.generate_signals(df)
    atr_at = float(sig["atr"].iloc[confirm_idx])
    # مسار المحرك الحقيقي: signal_override بشمعة الإشارة ثم compute_sl_tp عند الدخول
    strat.signal_override(confirm_idx, -1)
    entry = float(df["close"].iloc[confirm_idx])
    sl_tp = strat.compute_sl_tp(entry, atr_at, -1)
    pivot_high_price = float(df["high"].iloc[confirm_idx - 5])   # ذروة الارتداد
    prev_low_price = float(df["low"].iloc[confirm_idx - 11])     # القاع المحلي قبل الارتداد
    assert sl_tp["sl_price"] == pytest.approx(pivot_high_price + 1.0 * atr_at, rel=1e-6)
    assert sl_tp["tp_price"] == pytest.approx(prev_low_price, rel=1e-6)
    assert sl_tp["sl_price"] > entry > sl_tp["tp_price"]


def test_buy_mirrored_in_uptrend():
    df_dn, confirm_idx = _downtrend_with_pullback()
    mirrored_close = 4800.0 - df_dn["close"].to_numpy()  # مرآة: هبوط ⟵ صعود (H1+M15 صاعدان)
    df_up = _df_from_close(mirrored_close)
    strat = SemiAutoSniperStrategy({"use_regime_filter": False, "min_rr": 0.0})
    sig = strat.generate_signals(df_up)
    assert sig["signal"].iloc[confirm_idx] == 1
    assert (sig["signal"] == -1).sum() == 0


def _reversal_series() -> pd.DataFrame:
    """هبوط طويل ثم صعود طويل — يخلق نافذة انتقال يختلف فيها H1 (البطيء) عن M15 (الأسرع)."""
    down = 3000.0 - 0.25 * np.arange(2000)
    up = down[-1] + 0.25 * np.arange(1, 2001)
    return _df_from_close(np.concatenate([down, up]))


def test_htf_disagreement_blocks_signals():
    """حيثما اختلف اتجاه H1 عن M15 (نافذة الانعكاس) يجب ألا تصدر أي إشارة (التوافق إلزامي)."""
    df = _reversal_series()
    strat = SemiAutoSniperStrategy({"use_regime_filter": False, "min_rr": 0.0})
    h1 = strat._htf_trend_no_lookahead(df, 50, 200, "1h").to_numpy()
    m15 = strat._htf_trend_no_lookahead(df, 50, 200, "15min").to_numpy()
    disagree = (h1 != m15) & (h1 != 0) & (m15 != 0)
    assert disagree.any()  # الاختبار ذو معنى: توجد فعلاً نافذة اختلاف
    sig = strat.generate_signals(df)["signal"].to_numpy()
    assert (sig[disagree] == 0).all()  # لا إشارة في أي شمعة اختلاف


def test_htf_no_lookahead_prefix_property():
    df, _ = _downtrend_with_pullback()
    strat = SemiAutoSniperStrategy()
    for rule in ("1h", "15min"):
        full = strat._htf_trend_no_lookahead(df, 50, 200, rule)
        trunc = strat._htf_trend_no_lookahead(df.iloc[:-40], 50, 200, rule)
        pd.testing.assert_series_equal(full.loc[trunc.index], trunc)


def test_signals_prefix_property_no_lookahead():
    df, confirm_idx = _downtrend_with_pullback()
    full = SemiAutoSniperStrategy({"use_regime_filter": False, "min_rr": 0.0}).generate_signals(df)["signal"]
    trunc = SemiAutoSniperStrategy({"use_regime_filter": False, "min_rr": 0.0}).generate_signals(
        df.iloc[: confirm_idx + 1])["signal"]
    pd.testing.assert_series_equal(full.iloc[: confirm_idx + 1], trunc)


def test_min_rr_guard_blocks_poor_reward():
    df, confirm_idx = _downtrend_with_pullback()
    permissive = SemiAutoSniperStrategy({"use_regime_filter": False, "min_rr": 0.0})
    assert permissive.generate_signals(df)["signal"].iloc[confirm_idx] == -1
    strict = SemiAutoSniperStrategy({"use_regime_filter": False, "min_rr": 50.0})  # مستحيل عمداً
    assert strict.generate_signals(df)["signal"].iloc[confirm_idx] == 0


def test_regime_filter_never_increases_signals():
    df, _ = _downtrend_with_pullback()
    with_f = SemiAutoSniperStrategy({"min_rr": 0.0, "use_regime_filter": True}).generate_signals(df)
    without_f = SemiAutoSniperStrategy({"min_rr": 0.0, "use_regime_filter": False}).generate_signals(df)
    assert (without_f["signal"] != 0).sum() >= (with_f["signal"] != 0).sum()


def test_default_params_use_h1_and_m15_not_m1():
    """تأكيد التصحيح: الاتجاه من H1 و M15، لا M1 (لا معامل m1_trend بعد الآن)."""
    p = SemiAutoSniperStrategy().default_params()
    assert p["trend_tf_high"] == "1h"
    assert p["trend_tf_mid"] == "15min"
    assert p["use_mtf_trend"] is True
    assert "m1_trend" not in p


def _oscillating_series(n: int = 4000) -> pd.DataFrame:
    """اتجاه بطيء متعرّج + تذبذب جيبي — يُنتج محاور علوية وسفلية بوفرة (لاختبار وضع الفوضى)."""
    t = np.arange(n)
    close = 3000.0 + 0.03 * t + 10.0 * np.sin(t / 4.0)  # تذبذب دوري كل ~25 شمعة + انجراف
    return _df_from_close(close, spread=1.5)


def test_disabling_mtf_trend_never_reduces_and_trades_both_ways():
    """وضع الفوضى (use_mtf_trend=False) لا يقلّل الإشارات أبداً، ويتداول الاتجاهين معاً."""
    df = _oscillating_series()  # محاور علوية وسفلية متكررة
    with_trend = SemiAutoSniperStrategy(
        {"use_regime_filter": False, "min_rr": 0.0}).generate_signals(df)["signal"]
    chaos = SemiAutoSniperStrategy(
        {"use_regime_filter": False, "min_rr": 0.0, "use_mtf_trend": False}).generate_signals(df)["signal"]
    assert (chaos != 0).sum() >= (with_trend != 0).sum()      # إلغاء فلتر لا يقلّل أبداً
    assert (chaos == 1).sum() > 0 and (chaos == -1).sum() > 0  # يتداول الاتجاهين بلا قيد اتجاه


def test_compute_sl_tp_falls_back_to_atr_when_no_pivot_levels():
    strat = SemiAutoSniperStrategy({"sl_coef": 2.0, "rr_ratio": 1.5, "sl_floor": 0.0})
    sl_tp = strat.compute_sl_tp(entry_price=2400.0, atr_value=5.0, direction=-1)  # لا pending
    assert sl_tp["sl_price"] == pytest.approx(2400.0 + 10.0)
    assert sl_tp["tp_price"] == pytest.approx(2400.0 - 15.0)


class _FakeTrade:
    def __init__(self, direction: int, entry_price: float):
        self.direction = direction
        self.entry_price = entry_price
        self.trail_extremum = None


def test_chandelier_trailing_ratchets_for_short():
    strat = SemiAutoSniperStrategy({"trail_atr_mult": 2.0})
    trade = _FakeTrade(direction=-1, entry_price=2400.0)
    sl1 = strat.trailing_sl_update(trade, bar_high=2399.0, bar_low=2390.0, bar_close=2392.0, atr_value=3.0)
    assert sl1 == pytest.approx(2396.0)  # 2390 + 2×3
    sl2 = strat.trailing_sl_update(trade, bar_high=2394.0, bar_low=2385.0, bar_close=2386.0, atr_value=3.0)
    assert sl2 == pytest.approx(2391.0)  # يتشدّد مع الهبوط
    sl3 = strat.trailing_sl_update(trade, bar_high=2392.0, bar_low=2388.0, bar_close=2390.0, atr_value=3.0)
    assert sl3 == pytest.approx(2391.0)  # لا يتراجع (extremum ثابت)


def test_control_file_semantics():
    """قراءة مفتاح الإيقاف — ACTIVE افتراضاً، PAUSED فقط بنصّها، غياب الملف = ACTIVE."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "run_sniper", Path(__file__).resolve().parent.parent / "scripts" / "run_sniper.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    original = mod.CONTROL_PATH
    try:
        import tempfile
        tmp = Path(tempfile.mkdtemp()) / "sniper_control.txt"
        mod.CONTROL_PATH = tmp
        assert mod.read_control() == "ACTIVE"          # غياب الملف
        tmp.write_text("PAUSED\n", encoding="utf-8")
        assert mod.read_control() == "PAUSED"
        tmp.write_text("paused  ", encoding="utf-8")   # حالة أحرف مختلفة
        assert mod.read_control() == "PAUSED"
        tmp.write_text("ACTIVE", encoding="utf-8")
        assert mod.read_control() == "ACTIVE"
        tmp.write_text("nonsense", encoding="utf-8")   # أي شيء غير PAUSED = ACTIVE
        assert mod.read_control() == "ACTIVE"
    finally:
        mod.CONTROL_PATH = original
