"""Branded transactional email templates (REELZOY).

Every builder returns an ``EmailContent`` with a subject, an HTML body
(table-based, inline CSS, 600px, Outlook VML button fallback) and a matching
plain-text alternative. No I/O here, so templates are trivially testable.
"""
from __future__ import annotations

from dataclasses import dataclass
from html import escape

BRAND = "REELZOY"
SUPPORT_EMAIL = "support@reelzoy.com"

_BG = "#0b0b12"
_CARD = "#ffffff"
_INK = "#141420"
_MUTED = "#5b5b6e"
_ACCENT = "#7c5cff"
_GRADIENT = "linear-gradient(90deg,#7c5cff 0%,#e8508f 50%,#ffb347 100%)"


@dataclass(frozen=True)
class EmailContent:
    subject: str
    html: str
    text: str


def _button(url: str, label: str) -> str:
    u, lbl = escape(url, quote=True), escape(label)
    return f"""<table role="presentation" border="0" cellspacing="0" cellpadding="0" style="margin:28px 0;">
  <tr><td align="center" bgcolor="{_ACCENT}" style="border-radius:10px;">
    <!--[if mso]>
    <v:roundrect xmlns:v="urn:schemas-microsoft-com:vml" xmlns:w="urn:schemas-microsoft-com:office:word" href="{u}" style="height:48px;v-text-anchor:middle;width:260px;" arcsize="20%" stroke="f" fillcolor="{_ACCENT}">
      <w:anchorlock/>
      <center style="color:#ffffff;font-family:Arial,sans-serif;font-size:16px;font-weight:bold;">{lbl}</center>
    </v:roundrect>
    <![endif]-->
    <!--[if !mso]><!-- -->
    <a href="{u}" target="_blank" style="display:inline-block;padding:14px 32px;font-family:Arial,Helvetica,sans-serif;font-size:16px;font-weight:bold;line-height:20px;color:#ffffff;text-decoration:none;border-radius:10px;background:{_ACCENT};">{lbl}</a>
    <!--<![endif]-->
  </td></tr>
</table>"""


def _layout(*, title: str, preheader: str, heading: str, paragraphs: list[str],
            cta_url: str | None = None, cta_label: str | None = None,
            note: str | None = None, reason: str, frontend_url: str) -> str:
    paras = "".join(
        f'<p style="margin:0 0 16px;font-size:16px;line-height:24px;color:{_INK};" class="rz-ink">{p}</p>'
        for p in paragraphs
    )
    cta = ""
    if cta_url and cta_label:
        u = escape(cta_url, quote=True)
        cta = _button(cta_url, cta_label) + (
            f'<p style="margin:0 0 8px;font-size:13px;line-height:20px;color:{_MUTED};" class="rz-muted">'
            "Button not working? Copy and paste this link into your browser:</p>"
            f'<p style="margin:0 0 16px;font-size:13px;line-height:20px;word-break:break-all;">'
            f'<a href="{u}" style="color:{_ACCENT};text-decoration:underline;">{escape(cta_url)}</a></p>'
        )
    note_html = (
        f'<p style="margin:16px 0 0;font-size:13px;line-height:20px;color:{_MUTED};" class="rz-muted">{note}</p>'
        if note else ""
    )
    home = escape(frontend_url, quote=True)
    return f"""<!DOCTYPE html>
<html lang="en" xmlns="http://www.w3.org/1999/xhtml" xmlns:v="urn:schemas-microsoft-com:vml" xmlns:o="urn:schemas-microsoft-com:office:office">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="x-apple-disable-message-reformatting">
<meta name="color-scheme" content="light dark">
<meta name="supported-color-schemes" content="light dark">
<title>{escape(title)}</title>
<!--[if mso]><xml><o:OfficeDocumentSettings><o:PixelsPerInch>96</o:PixelsPerInch></o:OfficeDocumentSettings></xml><![endif]-->
<style>
  @media (max-width:620px) {{ .rz-container {{ width:100% !important; }} .rz-pad {{ padding:24px !important; }} }}
  @media (prefers-color-scheme: dark) {{
    .rz-card {{ background:#16161f !important; }}
    .rz-ink {{ color:#f2f2f7 !important; }}
    .rz-muted {{ color:#a7a7b8 !important; }}
  }}
  [data-ogsc] .rz-card {{ background:#16161f !important; }}
  [data-ogsc] .rz-ink {{ color:#f2f2f7 !important; }}
</style>
</head>
<body style="margin:0;padding:0;background:{_BG};-webkit-text-size-adjust:100%;">
<div style="display:none;max-height:0;overflow:hidden;opacity:0;mso-hide:all;">{escape(preheader)}&#847;&zwnj;&nbsp;&#847;&zwnj;&nbsp;&#847;&zwnj;&nbsp;</div>
<table role="presentation" width="100%" border="0" cellspacing="0" cellpadding="0" bgcolor="{_BG}" style="background:{_BG};">
<tr><td align="center" style="padding:32px 12px;">
  <table role="presentation" class="rz-container" width="600" border="0" cellspacing="0" cellpadding="0" style="width:600px;max-width:600px;">
    <tr><td align="left" style="padding:0 8px 20px;">
      <a href="{home}" style="font-family:Arial,Helvetica,sans-serif;font-size:22px;font-weight:800;letter-spacing:4px;color:#ffffff;text-decoration:none;">{BRAND}</a>
    </td></tr>
    <tr><td height="4" bgcolor="{_ACCENT}" style="height:4px;line-height:4px;font-size:0;background:{_ACCENT};background-image:{_GRADIENT};border-radius:4px 4px 0 0;">&nbsp;</td></tr>
    <tr><td class="rz-card rz-pad" bgcolor="{_CARD}" style="background:{_CARD};padding:40px;border-radius:0 0 12px 12px;font-family:Arial,Helvetica,sans-serif;">
      <h1 class="rz-ink" style="margin:0 0 20px;font-size:24px;line-height:32px;font-weight:bold;color:{_INK};">{escape(heading)}</h1>
      {paras}{cta}{note_html}
    </td></tr>
    <tr><td style="padding:24px 8px;font-family:Arial,Helvetica,sans-serif;font-size:12px;line-height:18px;color:#8d8da0;">
      <p style="margin:0 0 8px;">{reason}</p>
      <p style="margin:0 0 8px;">Need help? Contact <a href="mailto:{SUPPORT_EMAIL}" style="color:#b9a8ff;">{SUPPORT_EMAIL}</a>. This mailbox doesn't accept replies.</p>
      <p style="margin:0;">&copy; {BRAND} &middot; AI video editing</p>
    </td></tr>
  </table>
</td></tr>
</table>
</body>
</html>"""


def _text(heading: str, lines: list[str], cta_url: str | None, reason: str) -> str:
    out = [BRAND, "", heading, ""] + lines
    if cta_url:
        out += ["", cta_url]
    out += ["", "--", reason,
            f"Need help? Contact {SUPPORT_EMAIL}. This is a no-reply address."]
    return "\n".join(out) + "\n"


def verify_email(url: str, frontend_url: str, hours: int = 24) -> EmailContent:
    heading = "Confirm your email"
    reason = f"You're receiving this because someone signed up for {BRAND} with this address. If it wasn't you, ignore this email."
    lines = [f"Welcome to {BRAND}! Confirm your email address to activate your account and start turning raw footage into finished edits.",
             f"This link expires in {hours} hours."]
    return EmailContent(
        subject=f"Verify your {BRAND} account",
        html=_layout(title=heading, preheader="Confirm your email to activate your REELZOY account.",
                     heading=heading, paragraphs=[escape(lines[0])], cta_url=url, cta_label="Verify email",
                     note=escape(lines[1]), reason=escape(reason), frontend_url=frontend_url),
        text=_text(heading, lines + ["Verify your email:"], url, reason),
    )


def password_reset(url: str, frontend_url: str, hours: int = 1) -> EmailContent:
    heading = "Reset your password"
    reason = f"You're receiving this because a password reset was requested for your {BRAND} account. If you didn't ask for it, you can safely ignore this email."
    unit = "hour" if hours == 1 else "hours"
    lines = ["We received a request to reset your password. Choose a new one using the button below.",
             f"This link expires in {hours} {unit} and can only be used once."]
    return EmailContent(
        subject=f"Reset your {BRAND} password",
        html=_layout(title=heading, preheader="Use this link to choose a new password.", heading=heading,
                     paragraphs=[escape(lines[0])], cta_url=url, cta_label="Reset password",
                     note=escape(lines[1]), reason=escape(reason), frontend_url=frontend_url),
        text=_text(heading, lines + ["Reset your password:"], url, reason),
    )


def password_changed(frontend_url: str) -> EmailContent:
    heading = "Your password was changed"
    url = f"{frontend_url}/forgot-password"
    reason = f"You're receiving this security notice because the password on your {BRAND} account changed."
    lines = ["The password for your account was just changed, and other sessions were signed out.",
             "If this was you, no action is needed. If not, reset your password right away and contact support."]
    return EmailContent(
        subject=f"Your {BRAND} password was changed",
        html=_layout(title=heading, preheader="Security notice: your password was changed.", heading=heading,
                     paragraphs=[escape(p) for p in lines], cta_url=url, cta_label="Secure my account",
                     reason=escape(reason), frontend_url=frontend_url),
        text=_text(heading, lines + ["Secure your account:"], url, reason),
    )


def welcome(frontend_url: str) -> EmailContent:
    heading = f"Welcome to {BRAND}"
    url = f"{frontend_url}/login"
    reason = f"You're receiving this because you just verified your {BRAND} account."
    lines = ["Your email is verified and your workspace is ready.",
             "Upload footage and let AI plan beat-synced cuts, highlights and designed thumbnails for you to review."]
    return EmailContent(
        subject=f"Welcome to {BRAND}",
        html=_layout(title=heading, preheader="Your account is ready. Upload your first video.", heading=heading,
                     paragraphs=[escape(p) for p in lines], cta_url=url, cta_label="Open REELZOY",
                     reason=escape(reason), frontend_url=frontend_url),
        text=_text(heading, lines + ["Get started:"], url, reason),
    )


def invitation(url: str, frontend_url: str, days: int = 7) -> EmailContent:
    heading = f"You're invited to {BRAND}"
    reason = f"You're receiving this because a {BRAND} admin invited this address. If you weren't expecting it, ignore this email."
    lines = [f"You've been invited to join a {BRAND} workspace. Create your account to start editing with AI.",
             f"This invite expires in {days} days."]
    return EmailContent(
        subject=f"You've been invited to {BRAND}",
        html=_layout(title=heading, preheader="Accept your invite and create your account.", heading=heading,
                     paragraphs=[escape(lines[0])], cta_url=url, cta_label="Accept invite",
                     note=escape(lines[1]), reason=escape(reason), frontend_url=frontend_url),
        text=_text(heading, lines + ["Accept your invite:"], url, reason),
    )


def render_finished(video_title: str, ok: bool, url: str, frontend_url: str, error: str | None = None) -> EmailContent:
    heading = "Your video is ready" if ok else "Your render didn't finish"
    reason = f"You're receiving this because you exported a video on {BRAND}."
    lines = ([f"“{video_title}” has finished rendering and is ready to download."] if ok else
             [f"“{video_title}” couldn't be rendered.", (error or "Open the render page to see what happened and retry.")[:300]])
    return EmailContent(
        subject=(f"Ready: {video_title}" if ok else f"Render failed: {video_title}")[:120],
        html=_layout(title=heading, preheader=lines[0], heading=heading,
                     paragraphs=[escape(x) for x in lines], cta_url=url,
                     cta_label="Download video" if ok else "Open render page",
                     note="", reason=escape(reason), frontend_url=frontend_url),
        text=_text(heading, lines, url, reason),
    )
