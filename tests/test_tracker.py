"""اختبار LiveTracker (src/monitoring/tracker.py) — تسوية صرفة عبر history_fn وهمي،

بلا أي اتصال MT5 حقيقي (نفس نمط بقية اختبارات execution/* وorchestrator).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.execution.failsafe import KillSwitch, KillSwitchConfig
from src.monitoring.tracker import LiveTracker, deviation_warning


def _tracker(tmp_path: Path) -> LiveTracker:
    return LiveTracker(tmp_path / "live_trades.db")


def _open_trade(tracker: LiveTracker, ticket: int = 1, strategy_key: str = "MFS") -> None:
    tracker.record_open(
        ticket=ticket, strategy_key=strategy_key, symbol="XAUUSD.sd", direction=1, lots=0.1,
        predicted_entry=2000.0, predicted_sl=1990.0, predicted_tp=2020.0,
        actual_entry_price=2000.5,
    )


class _FakeKillSwitch:
    def __init__(self):
        self.calls: list[float] = []

    def on_trade_closed(self, pnl: float) -> None:
        self.calls.append(pnl)


def test_record_open_appears_in_open_tickets(tmp_path):
    tracker = _tracker(tmp_path)
    _open_trade(tracker, ticket=555)
    assert tracker.open_tickets() == [555]


# ── وضع القراءة-فقط (إصلاح تدقيق 2026-07-08: القرّاء لا يقفلون قاعدة البوت الحيّ) ──
def test_read_only_reads_existing_db_without_schema_write(tmp_path):
    db = tmp_path / "live_trades.db"
    writer = LiveTracker(db)                      # كاتب ينشئ المخطّط ويكتب
    _open_trade(writer, ticket=777)

    reader = LiveTracker(db, read_only=True)      # قارئ — لا DDL
    assert reader.read_only is True
    assert reader.open_tickets() == [777]         # القراءة تعمل


def test_read_only_cannot_write(tmp_path):
    db = tmp_path / "live_trades.db"
    LiveTracker(db)                               # أنشئ القاعدة أولاً
    reader = LiveTracker(db, read_only=True)
    with pytest.raises(Exception):                # كتابة على اتصال ro تفشل (حماية)
        reader.set_state("k", "v")


def test_read_only_on_missing_db_fails_fast(tmp_path):
    # القارئ لا ينشئ القاعدة — فتح غير موجودة بوضع ro يفشل (المستدعي يحرس بـ.exists())
    reader = LiveTracker(tmp_path / "nope.db", read_only=True)
    with pytest.raises(Exception):
        reader.open_tickets()


def test_reconcile_leaves_still_open_position_untouched(tmp_path):
    tracker = _tracker(tmp_path)
    _open_trade(tracker, ticket=1)

    def history_fn(ticket):
        return [{"entry": 0, "price": 2000.5, "time": 1_000, "profit": 0.0,
                  "commission": -0.3, "swap": 0.0, "reason": "manual"}]

    closed = tracker.reconcile(history_fn)
    assert closed == []
    assert tracker.open_tickets() == [1]


def test_reconcile_closes_position_and_sums_pnl_commission_swap(tmp_path):
    tracker = _tracker(tmp_path)
    _open_trade(tracker, ticket=1)

    def history_fn(ticket):
        return [
            {"entry": 0, "price": 2000.5, "time": 1_000, "profit": 0.0, "commission": -0.3, "swap": 0.0, "reason": "manual"},
            {"entry": 1, "price": 2020.0, "time": 5_000, "profit": 20.0, "commission": 0.0, "swap": -0.05, "reason": "tp"},
        ]

    fake_ks = _FakeKillSwitch()
    closed = tracker.reconcile(history_fn, kill_switch=fake_ks)

    assert closed == [1]
    assert tracker.open_tickets() == []
    # total = (0 + -0.3 + 0) + (20.0 + 0 + -0.05) = 19.65
    assert fake_ks.calls == [pytest.approx(19.65)]

    df = tracker.closed_trades_frame()
    assert len(df) == 1
    assert df.iloc[0]["pnl"] == pytest.approx(19.65)
    assert df.iloc[0]["exit_reason"] == "tp"
    assert df.iloc[0]["actual_exit_price"] == pytest.approx(2020.0)


def test_reconcile_ignores_already_closed_trades_on_next_call(tmp_path):
    tracker = _tracker(tmp_path)
    _open_trade(tracker, ticket=1)
    calls = {"n": 0}

    def history_fn(ticket):
        calls["n"] += 1
        return [
            {"entry": 0, "price": 2000.5, "time": 1_000, "profit": 0.0, "commission": 0.0, "swap": 0.0, "reason": "manual"},
            {"entry": 1, "price": 2020.0, "time": 5_000, "profit": 20.0, "commission": 0.0, "swap": 0.0, "reason": "tp"},
        ]

    tracker.reconcile(history_fn)
    assert calls["n"] == 1
    second_pass = tracker.reconcile(history_fn)  # لا تذاكر open متبقية — لا يستدعي history_fn مجدداً
    assert second_pass == []
    assert calls["n"] == 1


def test_reconcile_maps_sl_exit_reason(tmp_path):
    tracker = _tracker(tmp_path)
    _open_trade(tracker, ticket=1)

    def history_fn(ticket):
        return [
            {"entry": 0, "price": 2000.5, "time": 1_000, "profit": 0.0, "commission": 0.0, "swap": 0.0, "reason": "manual"},
            {"entry": 1, "price": 1990.0, "time": 5_000, "profit": -10.0, "commission": 0.0, "swap": 0.0, "reason": "sl"},
        ]

    tracker.reconcile(history_fn)
    df = tracker.closed_trades_frame()
    assert df.iloc[0]["exit_reason"] == "sl"
    assert df.iloc[0]["pnl"] == pytest.approx(-10.0)


def test_reconcile_integrates_with_real_kill_switch_consecutive_losses(tmp_path):
    tracker = _tracker(tmp_path)
    ks = KillSwitch(KillSwitchConfig(max_consecutive_losses=2), initial_equity=10_000)

    for ticket in (1, 2):
        _open_trade(tracker, ticket=ticket)

        def history_fn(t, ticket=ticket):
            return [
                {"entry": 0, "price": 2000.5, "time": 1_000, "profit": 0.0, "commission": 0.0, "swap": 0.0, "reason": "manual"},
                {"entry": 1, "price": 1990.0, "time": 5_000, "profit": -10.0, "commission": 0.0, "swap": 0.0, "reason": "sl"},
            ]

        tracker.reconcile(history_fn, kill_switch=ks)

    assert ks.state.triggered is True  # خسارتان متتاليتان حيّتان فعلياً أطلقتا المفتاح


def test_closed_trades_frame_filters_by_strategy(tmp_path):
    tracker = _tracker(tmp_path)
    _open_trade(tracker, ticket=1, strategy_key="MFS")
    _open_trade(tracker, ticket=2, strategy_key="SRB_v3")

    def history_fn(ticket):
        return [
            {"entry": 0, "price": 2000.5, "time": 1_000, "profit": 0.0, "commission": 0.0, "swap": 0.0, "reason": "manual"},
            {"entry": 1, "price": 2010.0, "time": 5_000, "profit": 10.0, "commission": 0.0, "swap": 0.0, "reason": "tp"},
        ]

    tracker.reconcile(history_fn)
    mfs_only = tracker.closed_trades_frame(strategy_key="MFS")
    assert len(mfs_only) == 1
    assert mfs_only.iloc[0]["strategy_key"] == "MFS"


def test_compute_live_metrics_reuses_backtest_metrics(tmp_path):
    tracker = _tracker(tmp_path)
    for i, (exit_price, pnl) in enumerate([(2020.0, 20.0), (1990.0, -10.0), (2030.0, 30.0)], start=1):
        _open_trade(tracker, ticket=i)

        def history_fn(t, exit_price=exit_price, pnl=pnl):
            return [
                {"entry": 0, "price": 2000.5, "time": 1_000, "profit": 0.0, "commission": 0.0, "swap": 0.0, "reason": "manual"},
                {"entry": 1, "price": exit_price, "time": 5_000, "profit": pnl, "commission": 0.0, "swap": 0.0, "reason": "tp"},
            ]

        tracker.reconcile(history_fn)

    metrics = tracker.compute_live_metrics(initial_capital=10_000)
    assert metrics.num_trades == 3
    assert metrics.net_profit == pytest.approx(40.0)
    assert metrics.profit_factor == pytest.approx(50.0 / 10.0)  # gross_profit/gross_loss


def test_compute_live_metrics_empty_returns_nan_pf(tmp_path):
    tracker = _tracker(tmp_path)
    metrics = tracker.compute_live_metrics(initial_capital=10_000)
    assert metrics.num_trades == 0
    assert metrics.profit_factor != metrics.profit_factor  # NaN


def test_state_roundtrip_and_upsert(tmp_path):
    tracker = _tracker(tmp_path)
    assert tracker.get_state("last_bar") is None
    tracker.set_state("last_bar", "2026-07-08T10:00:00+00:00")
    assert tracker.get_state("last_bar") == "2026-07-08T10:00:00+00:00"
    tracker.set_state("last_bar", "2026-07-08T11:00:00+00:00")  # upsert لا صف جديد
    assert tracker.get_state("last_bar") == "2026-07-08T11:00:00+00:00"


def test_state_survives_reopening_tracker_same_db_path(tmp_path):
    """أمان إعادة التشغيل: مسار DB واحد، كائنان مختلفان — الحالة يجب أن تصمد."""
    db_path = tmp_path / "live_trades.db"
    LiveTracker(db_path).set_state("last_bar", "X")
    reopened = LiveTracker(db_path)
    assert reopened.get_state("last_bar") == "X"


# ─────────────────────────────────────────────────────────────────────────
# deviation_warning — إنذار انحراف حيّ↔باكتست (خطة المرحلة 5)
# ─────────────────────────────────────────────────────────────────────────
def _metrics(num_trades: int, pf: float):
    from src.backtesting.metrics import BacktestMetrics
    return BacktestMetrics(
        num_trades=num_trades, net_profit=0.0, profit_factor=pf, max_drawdown_pct=0.0,
        max_drawdown_dollars=0.0, expectancy=0.0, win_rate=0.5, avg_win=0.0, avg_loss=0.0,
        recovery_factor=0.0, sharpe=0.0, sortino=0.0,
    )


def test_deviation_warning_none_when_close_to_reference():
    warning = deviation_warning(_metrics(50, pf=1.70), reference_pf=1.66)
    assert warning is None


def test_deviation_warning_fires_when_far_from_reference():
    warning = deviation_warning(_metrics(50, pf=0.80), reference_pf=1.66)
    assert warning is not None
    assert "انحراف" in warning


def test_deviation_warning_none_below_min_trades():
    warning = deviation_warning(_metrics(5, pf=0.10), reference_pf=1.66, min_trades=20)
    assert warning is None


def test_deviation_warning_none_when_pf_is_nan():
    warning = deviation_warning(_metrics(50, pf=float("nan")), reference_pf=1.66)
    assert warning is None
