"""اختبار Kill Switch (failsafe.py) — منطق صرف، لا يحتاج اتصال MT5."""

from __future__ import annotations

from src.execution.failsafe import KillSwitch, KillSwitchConfig


def _switch(**overrides) -> KillSwitch:
    cfg = KillSwitchConfig(
        max_daily_loss_pct=0.05, max_total_drawdown_pct=0.15,
        max_consecutive_losses=3, max_open_positions=1,
    )
    return KillSwitch(cfg, initial_equity=overrides.get("initial_equity", 10_000))


def test_no_trigger_under_normal_conditions():
    ks = _switch()
    ks.on_equity_update(10_050)
    ks.on_equity_update(9_980)
    assert ks.state.triggered is False
    assert ks.can_open_new_position(0) is True


def test_daily_loss_triggers():
    ks = _switch()
    ks.on_equity_update(9_400)  # هبوط 6% من 10000 — يتجاوز حد 5% اليومي
    assert ks.state.triggered is True
    assert "الخسارة اليومية" in ks.state.reason
    assert ks.can_open_new_position(0) is False


def test_total_drawdown_triggers_from_peak_not_start():
    ks = _switch()
    ks.on_equity_update(12_000)  # قمة جديدة
    ks.on_equity_update(10_200)  # تراجع 15% من القمة 12000 (وليس من البداية 10000)
    assert ks.state.triggered is True
    assert "التراجع الكلي" in ks.state.reason


def test_consecutive_losses_trigger():
    ks = _switch()
    ks.on_trade_closed(-10.0)
    ks.on_trade_closed(-5.0)
    assert ks.state.triggered is False
    ks.on_trade_closed(-1.0)  # الخسارة الثالثة تصل للحد
    assert ks.state.triggered is True
    assert "خسائر متتالية" in ks.state.reason


def test_winning_trade_resets_consecutive_loss_counter():
    ks = _switch()
    ks.on_trade_closed(-10.0)
    ks.on_trade_closed(-5.0)
    ks.on_trade_closed(20.0)  # ربح — يصفّر العدّاد
    assert ks.state.consecutive_losses == 0
    ks.on_trade_closed(-1.0)
    ks.on_trade_closed(-1.0)
    assert ks.state.triggered is False  # عدّاد جديد، لم يصل 3 بعد


def test_max_open_positions_enforced_even_without_trigger():
    ks = _switch()
    assert ks.can_open_new_position(1) is False  # الحد=1، يوجد مركز واحد بالفعل
    assert ks.can_open_new_position(0) is True


def test_manual_reset_clears_trigger_and_streak():
    ks = _switch()
    ks.on_trade_closed(-10.0)
    ks.on_trade_closed(-10.0)
    ks.on_trade_closed(-10.0)
    assert ks.state.triggered is True
    ks.reset(note="راجعت السبب يدوياً")
    assert ks.state.triggered is False
    assert ks.state.consecutive_losses == 0
    assert ks.can_open_new_position(0) is True


def test_trigger_is_sticky_does_not_auto_clear():
    """بمجرّد الإطلاق يبقى مُطلَقاً حتى تحسّن equity لاحقاً — لا استئناف تلقائي."""
    ks = _switch()
    ks.on_equity_update(9_000)  # يتجاوز 5% يومياً
    assert ks.state.triggered is True
    ks.on_equity_update(10_500)  # equity تحسّن كثيراً
    assert ks.state.triggered is True  # لا يزال مُطلَقاً — يحتاج reset() يدوي


def test_to_dict_from_dict_roundtrip_preserves_state():
    from src.execution.failsafe import KillSwitch, KillSwitchConfig

    ks = _switch()
    ks.on_equity_update(12_000)
    ks.on_trade_closed(-10.0)
    ks.on_trade_closed(-5.0)
    data = ks.to_dict()

    restored = KillSwitch.from_dict(ks.config, data)
    assert restored.state.peak_equity == ks.state.peak_equity
    assert restored.state.consecutive_losses == ks.state.consecutive_losses
    assert restored.state.day_start_equity == ks.state.day_start_equity
    assert restored.state.day_start_date == ks.state.day_start_date
    assert restored.state.triggered == ks.state.triggered


def test_to_dict_from_dict_roundtrip_preserves_triggered_state():
    ks = _switch()
    ks.on_equity_update(9_000)  # يُطلق kill switch
    data = ks.to_dict()

    restored = KillSwitch.from_dict(ks.config, data)
    assert restored.state.triggered is True
    assert restored.state.reason == ks.state.reason
    assert restored.state.triggered_at == ks.state.triggered_at
    assert restored.can_open_new_position(0) is False  # يبقى مُطلَقاً بعد الاسترجاع
