import pytest

from app.services import email_templates as t

FRONT = "https://app.example.com"


@pytest.mark.parametrize(
    "content,url",
    [
        (t.verify_email(f"{FRONT}/verify-email?token=abc&x=1", FRONT), f"{FRONT}/verify-email?token=abc&x=1"),
        (t.password_reset(f"{FRONT}/reset-password?token=r", FRONT), f"{FRONT}/reset-password?token=r"),
        (t.password_changed(FRONT), f"{FRONT}/forgot-password"),
        (t.welcome(FRONT), f"{FRONT}/login"),
        (t.invitation(f"{FRONT}/register?invite=i", FRONT), f"{FRONT}/register?invite=i"),
    ],
)
def test_template_renders(content, url):
    assert "REELZOY" in content.subject
    html = content.html
    assert html.startswith("<!DOCTYPE html>")
    assert "Cutroom" not in html and "Cutroom" not in content.text
    assert 'width="600"' in html
    assert "v:roundrect" in html  # Outlook VML button
    assert "display:none" in html  # preheader
    assert "prefers-color-scheme: dark" in html
    assert url.replace("&", "&amp;") in html  # CTA + fallback link escaped
    assert url in content.text
    assert "no-reply" in content.text


def test_send_email_builds_multipart(monkeypatch):
    import asyncio

    from app.services import auth_service

    sent = {}

    async def fake_send(msg, **kw):
        sent["msg"] = msg

    import aiosmtplib

    monkeypatch.setattr(aiosmtplib, "send", fake_send)
    monkeypatch.setattr(auth_service.settings, "smtp_host", "smtp.test", raising=False)
    c = t.welcome(FRONT)
    asyncio.run(auth_service._send_template("u@example.com", c))
    msg = sent["msg"]
    assert msg.get_content_type() == "multipart/alternative"
    assert [p.get_content_type() for p in msg.get_payload()] == ["text/plain", "text/html"]
