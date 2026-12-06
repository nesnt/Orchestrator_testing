"""Centralized WhatsApp Admin Bot adapter supporting Fonnte, WAHA, and Meta Cloud."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from be_orchestrator.config import get_settings


@dataclass
class IncomingWaMessage:
    sender_phone: str
    text: str
    media_url: str | None = None
    mime_type: str | None = None
    is_from_me: bool = False
    is_group: bool = False


def normalize_phone_number(raw: str) -> str:
    """Normalize Indonesian/international phone number to digits starting with 62 (10-15 digits)."""
    digits = re.sub(r"\D", "", (raw or "").strip())
    if not digits:
        raise ValueError("Nomor WhatsApp wajib diisi.")
    if digits.startswith("0"):
        digits = "62" + digits[1:]
    elif digits.startswith("8"):
        digits = "62" + digits
    if len(digits) < 10 or len(digits) > 15:
        raise ValueError("Nomor WhatsApp harus terdiri dari 10 hingga 15 digit angka.")
    return digits


def format_reply_for_whatsapp(text: str) -> str:
    """Convert standard Markdown reply to WhatsApp-friendly formatting (*bold*)."""
    if not text:
        return ""
    out = re.sub(r"\*\*([^*]+)\*\*", r"*\1*", text)
    out = re.sub(r"^#{1,4}\s+", "", out, flags=re.MULTILINE)
    return out.strip()


def parse_incoming_webhook(provider: str, payload: dict[str, Any]) -> IncomingWaMessage:
    """Normalize webhook payload from Fonnte, WAHA, or Meta Cloud into IncomingWaMessage."""
    prov = (provider or "fonnte").strip().lower()

    if prov == "waha":
        data = payload.get("payload") if isinstance(payload.get("payload"), dict) else payload
        from_jid = str(data.get("from") or payload.get("from") or "")
        is_group = "@g.us" in from_jid or bool(data.get("isGroup"))
        sender_raw = from_jid.split("@")[0]
        text = str(data.get("body") or data.get("text") or "").strip()
        media_url = None
        mime_type = None
        if isinstance(data.get("media"), dict):
            media_url = data["media"].get("url")
            mime_type = data["media"].get("mimetype")
        elif data.get("mediaUrl"):
            media_url = str(data["mediaUrl"])
        return IncomingWaMessage(
            sender_phone=sender_raw,
            text=text,
            media_url=media_url,
            mime_type=mime_type,
            is_from_me=bool(data.get("fromMe")),
            is_group=is_group,
        )

    if prov == "meta_cloud":
        entry = (payload.get("entry") or [{}])[0]
        change = (entry.get("changes") or [{}])[0]
        value = change.get("value") or {}
        messages = value.get("messages") or []
        if not messages:
            return IncomingWaMessage(sender_phone="", text="", is_from_me=True)
        msg = messages[0]
        sender_raw = str(msg.get("from") or "")
        text = str((msg.get("text") or {}).get("body") or "").strip()
        media_url = None
        mime_type = None
        if isinstance(msg.get("image"), dict):
            if not text:
                text = str(msg["image"].get("caption") or "").strip()
            media_id = msg["image"].get("id")
            if media_id:
                media_url = f"meta_media:{media_id}"
            mime_type = msg["image"].get("mime_type")
        return IncomingWaMessage(
            sender_phone=sender_raw,
            text=text,
            media_url=media_url,
            mime_type=mime_type,
            is_from_me=False,
            is_group=False,
        )

    # Default: Fonnte webhook format
    sender_raw = str(payload.get("sender") or payload.get("pengirim") or payload.get("from") or "")
    text = str(payload.get("message") or payload.get("pesan") or payload.get("text") or "").strip()
    media_url = payload.get("url") or payload.get("media_url")
    is_group = "@g.us" in sender_raw or bool(payload.get("isGroup"))
    is_from_me = bool(payload.get("fromMe") or payload.get("is_from_me"))
    return IncomingWaMessage(
        sender_phone=sender_raw.split("@")[0],
        text=text,
        media_url=str(media_url) if media_url else None,
        mime_type=str(payload.get("mime_type")) if payload.get("mime_type") else None,
        is_from_me=is_from_me,
        is_group=is_group,
    )


async def send_wa_text(to_phone: str, text: str) -> dict[str, Any]:
    """Send a WhatsApp text message using the configured platform admin gateway."""
    settings = get_settings()
    token = (settings.wa_api_token or "").strip()
    normalized = normalize_phone_number(to_phone)
    if not token:
        return {
            "sent": False,
            "simulated": True,
            "to": normalized,
            "reason": "WA_API_TOKEN belum dikonfigurasi di backend.",
        }

    prov = (settings.wa_provider or "fonnte").strip().lower()
    base_url = (settings.wa_api_base_url or "https://api.fonnte.com").rstrip("/")

    async with httpx.AsyncClient(timeout=20.0) as client:
        if prov == "waha":
            resp = await client.post(
                f"{base_url}/api/sendText",
                headers={"X-Api-Key": token},
                json={"chatId": f"{normalized}@c.us", "text": text, "session": "default"},
            )
        elif prov == "meta_cloud":
            phone_id = (settings.wa_bot_number or "").strip()
            resp = await client.post(
                f"{base_url}/{phone_id}/messages",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "messaging_product": "whatsapp",
                    "to": normalized,
                    "type": "text",
                    "text": {"body": text},
                },
            )
        else:
            resp = await client.post(
                f"{base_url}/send",
                headers={"Authorization": token},
                data={"target": normalized, "message": text},
            )

    return {
        "sent": resp.is_success,
        "simulated": False,
        "status_code": resp.status_code,
        "to": normalized,
        "response": resp.text[:300],
    }


async def send_wa_image(
    to_phone: str,
    image_url: str,
    caption: str = "",
    file_path: Path | None = None,
) -> dict[str, Any]:
    """Send a raster WhatsApp image message (.png / .jpg) via platform gateway."""
    if image_url.lower().endswith(".svg") and (file_path is None or file_path.suffix.lower() == ".svg"):
        return {
            "sent": False,
            "skipped": True,
            "reason": "WhatsApp image API hanya mendukung format raster (.png/.jpg), bukan .svg.",
        }

    settings = get_settings()
    token = (settings.wa_api_token or "").strip()
    normalized = normalize_phone_number(to_phone)
    if not token:
        return {
            "sent": False,
            "simulated": True,
            "to": normalized,
            "image_url": image_url,
            "reason": "WA_API_TOKEN belum dikonfigurasi di backend.",
        }

    prov = (settings.wa_provider or "fonnte").strip().lower()
    base_url = (settings.wa_api_base_url or "https://api.fonnte.com").rstrip("/")
    is_local_url = "localhost" in image_url or "127.0.0.1" in image_url

    async with httpx.AsyncClient(timeout=30.0) as client:
        if prov == "waha":
            if is_local_url and file_path and file_path.exists():
                b64 = base64.b64encode(file_path.read_bytes()).decode("ascii")
                mime = "image/png" if file_path.suffix.lower() == ".png" else "image/jpeg"
                file_obj: dict[str, Any] = {"mimetype": mime, "filename": file_path.name, "data": b64}
            else:
                file_obj = {"url": image_url}
            resp = await client.post(
                f"{base_url}/api/sendImage",
                headers={"X-Api-Key": token},
                json={
                    "chatId": f"{normalized}@c.us",
                    "file": file_obj,
                    "caption": caption,
                    "session": "default",
                },
            )
        elif prov == "meta_cloud":
            if is_local_url:
                return {"sent": False, "skipped": True, "reason": "Meta Cloud membutuhkan BACKEND_PUBLIC_URL publik."}
            phone_id = (settings.wa_bot_number or "").strip()
            resp = await client.post(
                f"{base_url}/{phone_id}/messages",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "messaging_product": "whatsapp",
                    "to": normalized,
                    "type": "image",
                    "image": {"link": image_url, "caption": caption},
                },
            )
        else:
            # Fonnte supports direct multipart binary upload (works even from localhost!)
            if file_path and file_path.exists():
                mime = "image/png" if file_path.suffix.lower() == ".png" else "image/jpeg"
                resp = await client.post(
                    f"{base_url}/send",
                    headers={"Authorization": token},
                    data={"target": normalized, "message": caption},
                    files={"file": (file_path.name, file_path.read_bytes(), mime)},
                )
            elif not is_local_url and image_url:
                resp = await client.post(
                    f"{base_url}/send",
                    headers={"Authorization": token},
                    data={"target": normalized, "url": image_url, "message": caption},
                )
            else:
                return {"sent": False, "skipped": True, "reason": "File gambar lokal tidak ditemukan."}

    return {
        "sent": resp.is_success,
        "simulated": False,
        "status_code": resp.status_code,
        "to": normalized,
    }


async def download_media_as_base64(media_url: str) -> tuple[str, str]:
    """Download media URL (or Meta Cloud media ID) and convert to (base64_str, mime_type)."""
    settings = get_settings()
    token = (settings.wa_api_token or "").strip()

    async with httpx.AsyncClient(timeout=25.0, follow_redirects=True) as client:
        if media_url.startswith("meta_media:") and token:
            media_id = media_url.split(":", 1)[1]
            base_url = (settings.wa_api_base_url or "https://graph.facebook.com/v21.0").rstrip("/")
            meta_info = await client.get(
                f"{base_url}/{media_id}",
                headers={"Authorization": f"Bearer {token}"},
            )
            meta_info.raise_for_status()
            real_url = meta_info.json().get("url")
            resp = await client.get(real_url, headers={"Authorization": f"Bearer {token}"})
        else:
            resp = await client.get(media_url)

        resp.raise_for_status()
        mime_type = (resp.headers.get("content-type") or "image/jpeg").split(";")[0].strip()
        b64_str = base64.b64encode(resp.content).decode("ascii")
        return b64_str, mime_type
