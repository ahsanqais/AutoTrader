"""اختبار حاسبة حجم الصفقة الحيّة (risk.py) — رياضيات صرفة، لا يحتاج اتصال MT5."""

from __future__ import annotations

import pytest

from src.execution.mt5_client import SymbolSpec
from src.execution.risk import calculate_position_size

XAUUSD_SPEC = SymbolSpec(
    name="XAUUSD", point=0.01, digits=2, trade_tick_size=0.01, trade_tick_value=1.0,
    trade_contract_size=100.0, spread=25, volume_min=0.01, volume_max=100.0, volume_step=0.01,
)


def test_basic_position_size_matches_hand_calc():
    # مخاطرة 2% من 10000 = 200$. SL=2.5$ × contract=100 = 250$ لكل لوت. lots = 200/250 = 0.8
    result = calculate_position_size(
        account_balance=10_000, risk_per_trade=0.02, sl_distance_price=2.5, spec=XAUUSD_SPEC
    )
    assert result.lots == pytest.approx(0.8)
    assert result.requested_risk_dollars == pytest.approx(200.0)
    assert result.risk_dollars == pytest.approx(200.0)  # لا قصّ هنا
    assert result.capped is False


def test_rounds_down_to_volume_step_never_exceeds_requested_risk():
    # lots خام = 200/250=0.8 بالضبط مع step=0.01 → لا تقريب إضافي. جرّب حالة غير قابلة للقسمة.
    spec = SymbolSpec(**{**XAUUSD_SPEC.__dict__, "volume_step": 0.03})
    result = calculate_position_size(
        account_balance=10_000, risk_per_trade=0.02, sl_distance_price=2.5, spec=spec
    )
    # 0.8 / 0.03 = 26.67 → floor=26 → lots=0.78 (أقل من 0.8، لا يتجاوز المخاطرة أبداً)
    assert result.lots == pytest.approx(0.78)
    assert result.risk_dollars <= result.requested_risk_dollars


def test_floors_to_volume_min_when_calculated_size_too_small():
    result = calculate_position_size(
        account_balance=100, risk_per_trade=0.01, sl_distance_price=2.5, spec=XAUUSD_SPEC
    )
    # مخاطرة=1$ / (2.5×100)=250$/لوت → lots خام=0.004 < volume_min(0.01)
    assert result.lots == pytest.approx(0.01)
    assert result.capped is True
    assert "أقل من الحد الأدنى" in result.reason
    # المخاطرة الفعلية الآن أعلى من المطلوبة — نتيجة صريحة موثّقة، لا مُخفاة
    assert result.risk_dollars > result.requested_risk_dollars


def test_caps_to_volume_max_when_calculated_size_too_large():
    result = calculate_position_size(
        account_balance=10_000_000, risk_per_trade=0.5, sl_distance_price=0.01, spec=XAUUSD_SPEC
    )
    assert result.lots == pytest.approx(XAUUSD_SPEC.volume_max)
    assert result.capped is True
    assert "الحد الأقصى" in result.reason


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        calculate_position_size(account_balance=0, risk_per_trade=0.02, sl_distance_price=2.5, spec=XAUUSD_SPEC)
    with pytest.raises(ValueError):
        calculate_position_size(account_balance=10_000, risk_per_trade=1.5, sl_distance_price=2.5, spec=XAUUSD_SPEC)
    with pytest.raises(ValueError):
        calculate_position_size(account_balance=10_000, risk_per_trade=0.02, sl_distance_price=0, spec=XAUUSD_SPEC)


def test_max_lots_caps_below_calculated_size():
    # lots خام = 0.8 (كما في test_basic_position_size_matches_hand_calc) — نقصّه لـ 0.01
    result = calculate_position_size(
        account_balance=10_000, risk_per_trade=0.02, sl_distance_price=2.5,
        spec=XAUUSD_SPEC, max_lots=0.01,
    )
    assert result.lots == pytest.approx(0.01)
    assert result.capped is True
    assert "السقف المطلوب" in result.reason
    assert result.risk_dollars < result.requested_risk_dollars


def test_max_lots_no_effect_when_calculated_size_already_below_cap():
    result = calculate_position_size(
        account_balance=100, risk_per_trade=0.001, sl_distance_price=2.5,
        spec=XAUUSD_SPEC, max_lots=0.5,
    )
    assert result.lots == pytest.approx(XAUUSD_SPEC.volume_min)  # لا يزال يُرفَع لحدّ الوسيط الأدنى فقط
    assert result.lots < 0.5


def test_max_lots_below_broker_volume_min_raises():
    with pytest.raises(ValueError):
        calculate_position_size(
            account_balance=10_000, risk_per_trade=0.02, sl_distance_price=2.5,
            spec=XAUUSD_SPEC, max_lots=0.005,  # أقل من volume_min=0.01 — تعارض حقيقي
        )


def test_forex_tiny_price_scale_still_works():
    eurgbp_spec = SymbolSpec(
        name="EURGBP", point=0.00001, digits=5, trade_tick_size=0.00001, trade_tick_value=1.0,
        trade_contract_size=100_000.0, spread=15, volume_min=0.01, volume_max=100.0, volume_step=0.01,
    )
    # SL = 25 pips = 0.00025. مخاطرة 2% من 10000=200$. dollar_risk_per_lot = 0.00025×100000=25$.
    result = calculate_position_size(
        account_balance=10_000, risk_per_trade=0.02, sl_distance_price=0.00025, spec=eurgbp_spec
    )
    assert result.lots == pytest.approx(8.0)  # 200/25=8 لوت — ضمن الحد الأقصى هنا
