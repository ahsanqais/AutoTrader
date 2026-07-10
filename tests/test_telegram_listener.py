"""اختبار telegram_listener — المنطق الصرف: الأمان، التصريف، آلة تأكيد /kill (بلا شبكة/MT5/قتل)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from src.monitoring import telegram_listener as tl


# ── الأمان: تصريح chat_id ──
def test_is_authorized_int_str_match():
    assert tl.is_authorized(123456789, "123456789") is True
    assert tl.is_authorized("123456789", "123456789") is True


def test_is_authorized_rejects_mismatch_and_empty():
    assert tl.is_authorized(999, "123456789") is False
    assert tl.is_authorized(123456789, "") is False       # مالك غير مضبوط ⟵ رفض الكل
    assert tl.is_authorized(None, "123456789") is False
    assert tl.is_authorized("abc", "123456789") is False


# ── تحليل الأوامر ──
@pytest.mark.parametrize("text,expected_cmd,expected_args", [
    ("/status", "status", []),
    ("/status@ExampleTraderBot", "status", []),
    ("/SNIPER_PAUSE", "sniper_pause", []),
    ("/kill extra args", "kill", ["extra", "args"]),
    ("/close 123456", "close", ["123456"]),
    ("مرحبا", None, []),
    ("", None, []),
    ("no slash", None, []),
])
def test_parse_command(text, expected_cmd, expected_args):
    assert tl.parse_command(text) == (expected_cmd, expected_args)


# ── /help يشمل كل الأوامر ──
def test_help_lists_all_commands():
    txt = tl.cmd_help()
    for c in ("/status", "/news", "/report", "/close", "/kill", "/help"):
        assert c in txt


# ── /close: تحقّق الوسيط قبل أي لمس لـ MT5 ──
def test_close_rejects_missing_or_bad_ticket():
    assert "الاستخدام" in tl.cmd_close([])
    assert "الاستخدام" in tl.cmd_close(["abc"])


def test_close_unknown_ticket_reports_not_found(monkeypatch):
    class _Broker:
        def __init__(self, *a): pass
        def open_positions(self, magic=None):
            class _P: ticket = 999
            return [_P()]
    class _Client:
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr("src.execution.mt5_client.MT5Client", lambda *a, **k: _Client())
    monkeypatch.setattr("src.execution.mt5_broker.MT5Broker", _Broker)
    assert "لا توجد صفقة" in tl.cmd_close(["123456"])


# ── القنّاص أُرشِف 2026-07-10: أوامره خاملة، لا تلمس أي ملف بعد الآن ──
def test_sniper_pause_start_are_inert_after_decommission(tmp_path, monkeypatch):
    ctrl = tmp_path / "sniper_control.txt"
    monkeypatch.setattr(tl, "SNIPER_CONTROL_PATH", ctrl)
    assert "أُرشِف" in tl.cmd_sniper_pause()
    assert "أُرشِف" in tl.cmd_sniper_start()
    assert not ctrl.exists()


# ── آلة تأكيد /kill (الجزء الحرج أمنياً) — execute_kill مُستبدَل بوكيل ──
def test_kill_confirm_without_pending_is_rejected():
    state = tl.ListenerState()
    reply = tl.handle_command("kill_confirm", [], state)
    assert "لا يوجد أمر" in reply


def test_kill_confirm_within_window_executes(monkeypatch):
    called = {"n": 0}
    monkeypatch.setattr(tl, "execute_kill", lambda: called.__setitem__("n", called["n"] + 1) or "EXECUTED")
    state = tl.ListenerState(pending_kill_at=datetime.now(timezone.utc))
    reply = tl.handle_command("kill_confirm", [], state)
    assert reply == "EXECUTED"
    assert called["n"] == 1
    assert state.pending_kill_at is None  # استُهلك التأكيد (لا تكرار)


def test_kill_confirm_after_window_expires(monkeypatch):
    monkeypatch.setattr(tl, "execute_kill", lambda: "SHOULD_NOT_RUN")
    stale = datetime.now(timezone.utc) - timedelta(seconds=tl.KILL_CONFIRM_WINDOW_S + 5)
    state = tl.ListenerState(pending_kill_at=stale)
    reply = tl.handle_command("kill_confirm", [], state)
    assert "انتهت مهلة" in reply
    assert state.pending_kill_at is None


def test_unknown_command_returns_help_hint():
    assert "غير معروف" in tl.handle_command("frobnicate", [], tl.ListenerState())


# ── التنبيه الاستباقي للتراجع اليومي (منطق صرف، وقت/حساب محقونان) ──
def test_dd_warning_fires_once_at_threshold():
    state = tl.ListenerState()
    today = date(2026, 7, 9)
    # أول قراءة تُثبّت بداية اليوم (1000) بلا تحذير
    assert tl.dd_warning_check(state, 1000.0, today, max_daily_loss=0.05) is None
    assert state.day_start_equity == 1000.0
    # تراجع 3% (< 80% من 5% = 4%) ⟵ لا تحذير بعد
    assert tl.dd_warning_check(state, 970.0, today, max_daily_loss=0.05) is None
    # تراجع 4.2% (≥ 4%) ⟵ تحذير
    msg = tl.dd_warning_check(state, 958.0, today, max_daily_loss=0.05)
    assert msg is not None and "تراجع يومي" in msg
    # لا يتكرر في نفس اليوم
    assert tl.dd_warning_check(state, 950.0, today, max_daily_loss=0.05) is None


def test_dd_warning_resets_on_new_day():
    state = tl.ListenerState()
    tl.dd_warning_check(state, 1000.0, date(2026, 7, 9), 0.05)
    tl.dd_warning_check(state, 958.0, date(2026, 7, 9), 0.05)   # حذّر
    assert state.dd_warned_today is True
    # يوم جديد يُعيد الضبط ويلتقط بداية جديدة
    assert tl.dd_warning_check(state, 900.0, date(2026, 7, 10), 0.05) is None
    assert state.day_start_equity == 900.0
    assert state.dd_warned_today is False


# ── جدولة التقرير اليومي (منطق صرف) ──
# ── مراقب تقاطع EMA (منطق صرف، حالة per-key) ──
K = "50/200"


def test_ema_cross_first_call_initializes_no_alert():
    state = tl.ListenerState()
    assert tl.check_ema_cross(state, K, 100.0, 101.0, 100.2, 101.0, atr_now=2.0) is None
    assert state.ema_last_sign[K] == -1  # 100.2 < 101.0


def test_ema_golden_cross_detected_once():
    state = tl.ListenerState()
    tl.check_ema_cross(state, K, 99.0, 101.0, 99.5, 101.0, atr_now=2.0)   # تهيئة: تحت (-1)
    assert tl.check_ema_cross(state, K, 100.5, 101.0, 101.5, 101.0, atr_now=2.0) == "golden"
    assert tl.check_ema_cross(state, K, 102.0, 101.0, 103.0, 101.0, atr_now=2.0) is None


def test_ema_death_cross_detected():
    state = tl.ListenerState()
    tl.check_ema_cross(state, K, 103.0, 101.0, 102.5, 101.0, atr_now=2.0)  # تهيئة: فوق (+1)
    assert tl.check_ema_cross(state, K, 101.5, 101.0, 100.5, 101.0, atr_now=2.0) == "death"


def test_ema_pairs_tracked_independently():
    """زوجان مختلفان لهما حالة منفصلة — تقاطع أحدهما لا يؤثر على الآخر."""
    state = tl.ListenerState()
    tl.check_ema_cross(state, "9/50", 99.0, 101.0, 99.5, 101.0, atr_now=2.0)   # تهيئة تحت
    tl.check_ema_cross(state, "50/200", 103.0, 101.0, 102.5, 101.0, atr_now=2.0)  # تهيئة فوق
    assert tl.check_ema_cross(state, "9/50", 100.5, 101.0, 101.5, 101.0, atr_now=2.0) == "golden"
    assert state.ema_last_sign["50/200"] == 1  # الزوج الآخر لم يتأثّر


def test_ema_imminent_when_close_and_converging_once():
    state = tl.ListenerState()
    tl.check_ema_cross(state, K, 90.0, 100.0, 91.0, 100.0, atr_now=2.0)   # تهيئة كبيرة
    assert tl.check_ema_cross(state, K, 99.0, 100.0, 99.5, 100.0, atr_now=2.0) == "imminent"
    assert tl.check_ema_cross(state, K, 99.5, 100.0, 99.6, 100.0, atr_now=2.0) is None


def test_ema_imminent_rearms_after_divergence():
    state = tl.ListenerState()
    tl.check_ema_cross(state, K, 90.0, 100.0, 99.5, 100.0, atr_now=2.0)
    assert tl.check_ema_cross(state, K, 99.5, 100.0, 99.6, 100.0, atr_now=2.0) == "imminent"
    tl.check_ema_cross(state, K, 99.6, 100.0, 97.0, 100.0, atr_now=2.0)  # تباعدا
    assert state.ema_imminent_alerted[K] is False
    assert tl.check_ema_cross(state, K, 97.0, 100.0, 99.5, 100.0, atr_now=2.0) == "imminent"


# ── تحكّم اتجاه القنّاص أصبح خاملاً بعد الأرشفة (2026-07-10) — لا يلمس أي ملف ──
def test_direction_commands_are_inert_after_decommission(monkeypatch, tmp_path):
    f = tmp_path / "sniper_direction.txt"
    monkeypatch.setattr(tl, "SNIPER_DIRECTION_PATH", f)
    st = tl.ListenerState()
    for cmd in ("buy_only", "sell_only", "both"):
        assert "أُرشِف" in tl.handle_command(cmd, [], st)
    assert not f.exists()


# ── تبديل التنبيهات ──
def test_alerts_toggle_and_status():
    st = tl.ListenerState()
    assert st.alerts_ema is True
    r = tl.handle_command("alerts", ["ema", "off"], st)
    assert st.alerts_ema is False and "متوقّفة" in r
    tl.handle_command("alerts", ["dd", "off"], st)
    assert st.alerts_dd is False
    status = tl.handle_command("alerts", [], st)
    assert "حالة التنبيهات" in status
    tl.handle_command("alerts", ["ema", "on"], st)
    assert st.alerts_ema is True


def test_daily_report_due_only_after_hour_once_per_day():
    state = tl.ListenerState()
    before = datetime(2026, 7, 9, 19, 59, tzinfo=tl.LOCAL_TZ)
    at = datetime(2026, 7, 9, 20, 1, tzinfo=tl.LOCAL_TZ)
    assert tl.daily_report_due(state, before) is False
    assert tl.daily_report_due(state, at) is True
    state.last_report_date = at.date()     # بعد الإرسال
    assert tl.daily_report_due(state, at) is False
    next_day = datetime(2026, 7, 10, 20, 5, tzinfo=tl.LOCAL_TZ)
    assert tl.daily_report_due(state, next_day) is True


# ── الأمان على مستوى معالجة التحديث: رسالة دخيل تُرفَض ولا تُصرَّف ──
def test_process_update_rejects_unauthorized(monkeypatch):
    replies = []
    monkeypatch.setattr(tl, "_reply", lambda t: replies.append(t))
    dispatched = []
    monkeypatch.setattr(tl, "handle_command", lambda cmd, args, state: dispatched.append(cmd) or "x")
    state = tl.ListenerState()
    upd = {"update_id": 1, "message": {"chat": {"id": 999}, "text": "/kill"}}
    tl.process_update(upd, state, owner_chat_id="123456789")
    assert dispatched == []                       # لم يُصرَّف الأمر إطلاقاً
    assert any("غير موثّق" in r for r in replies)  # نُبّه المالك مرة


def test_process_update_authorized_dispatches(monkeypatch):
    replies = []
    monkeypatch.setattr(tl, "_reply", lambda t: replies.append(t))
    monkeypatch.setattr(tl, "handle_command", lambda cmd, args, state: f"handled:{cmd}")
    state = tl.ListenerState()
    upd = {"update_id": 2, "message": {"chat": {"id": 123456789}, "text": "/status"}}
    tl.process_update(upd, state, owner_chat_id="123456789")
    assert replies == ["handled:status"]


def test_process_update_ignores_non_command_from_owner(monkeypatch):
    replies = []
    monkeypatch.setattr(tl, "_reply", lambda t: replies.append(t))
    state = tl.ListenerState()
    upd = {"update_id": 3, "message": {"chat": {"id": 123456789}, "text": "شكراً"}}
    tl.process_update(upd, state, owner_chat_id="123456789")
    assert replies == []  # رسالة عادية من المالك ⟵ تُتجاهَل بلا رد


def test_intrusion_alert_sent_once(monkeypatch):
    replies = []
    monkeypatch.setattr(tl, "_reply", lambda t: replies.append(t))
    state = tl.ListenerState()
    for _ in range(3):
        tl.process_update(
            {"update_id": 1, "message": {"chat": {"id": 111}, "text": "/kill"}},
            state, owner_chat_id="123456789",
        )
    assert sum("غير موثّق" in r for r in replies) == 1  # تنبيه واحد فقط لا سيل
