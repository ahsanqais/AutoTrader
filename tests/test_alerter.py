"""اختبار alerter — عقد "لا استثناء أبداً"، لا-عملية بلا مفاتيح، شكل الحمولة (بلا شبكة)."""

from __future__ import annotations

import pytest

from src.monitoring import alerter


def test_noop_when_unconfigured(monkeypatch):
    monkeypatch.setattr(alerter.settings, "telegram_bot_token", "")
    monkeypatch.setattr(alerter.settings, "telegram_chat_id", "")
    assert alerter.send_telegram("test") is False  # لا-عملية، لا استثناء


def test_payload_shape_and_success(monkeypatch):
    captured = {}

    class _Resp:
        ok = True
        status_code = 200
        text = ""
        def json(self):
            return {"ok": True}

    def _fake_post(url, json=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return _Resp()

    monkeypatch.setattr(alerter.settings, "telegram_bot_token", "TOK123")
    monkeypatch.setattr(alerter.settings, "telegram_chat_id", "42")
    monkeypatch.setattr(alerter.requests, "post", _fake_post)

    assert alerter.send_telegram("مرحبا") is True
    assert "botTOK123/sendMessage" in captured["url"]
    assert captured["json"]["chat_id"] == "42"
    assert captured["json"]["text"] == "مرحبا"
    assert captured["timeout"] == 10


def test_network_exception_swallowed(monkeypatch):
    monkeypatch.setattr(alerter.settings, "telegram_bot_token", "TOK")
    monkeypatch.setattr(alerter.settings, "telegram_chat_id", "1")
    def _boom(*a, **k):
        raise ConnectionError("network down")
    monkeypatch.setattr(alerter.requests, "post", _boom)
    assert alerter.send_telegram("x") is False  # يُبتلع ويعاد False — الحلقة لا تسقط


def test_open_alert_format_contains_essentials():
    txt = alerter.format_open_alert(
        "XAUUSD.sd", -1, 0.01, 4100.5, 4110.0, 4080.0, "قمة فرعية في هبوط", dry_run=True,
        sentiment_note="DeepSeek: bearish",
    )
    for needle in ("DRY-RUN", "بيع", "XAUUSD.sd", "4110", "4080", "DeepSeek", "الإغلاق قرارك"):
        assert needle in txt
