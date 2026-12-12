from __future__ import annotations

import io
import textwrap
from pathlib import Path
from typing import Any, TypeVar
from uuid import uuid4

from google import genai
from google.genai import types
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from be_orchestrator.config import get_settings
from be_orchestrator.schemas import KasirExtraction

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMConfigError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing."""


def _require_gemini_key() -> str:
    settings = get_settings()
    key = (settings.gemini_api_key or "").strip()
    if not key or key == "your_gemini_api_key_here":
        raise LLMConfigError(
            "GEMINI_API_KEY belum diisi di file .env. Silakan isi GEMINI_API_KEY terlebih dahulu."
        )
    return key


def extract_text_content(content: object) -> str:
    """Menormalisasi output content dari LangChain (str atau list content block) menjadi teks bersih."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item and item["text"] is not None:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def _build_single_chat_model(model_name: str, temperature: float) -> ChatGoogleGenerativeAI:
    api_key = _require_gemini_key()
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=temperature,
        max_retries=1,
        timeout=20,
    )


def get_chat_model(temperature: float = 0.2) -> Runnable[Any, Any]:
    """Chat model dengan auto-fallback antar model Gemini jika terjadi 503/429."""
    settings = get_settings()
    models = [_build_single_chat_model(m, temperature) for m in settings.gemini_model_chain]
    if len(models) == 1:
        return models[0]
    return models[0].with_fallbacks(models[1:])


def get_structured_chat_model(schema_cls: type[SchemaT], temperature: float = 0.1) -> Runnable[Any, Any]:
    """Structured-output model dengan auto-fallback instan antar model Gemini."""
    settings = get_settings()
    structured_models = [
        _build_single_chat_model(m, temperature).with_structured_output(schema_cls)
        for m in settings.gemini_model_chain
    ]
    if len(structured_models) == 1:
        return structured_models[0]
    return structured_models[0].with_fallbacks(structured_models[1:])


def get_genai_client(fast_fail: bool = True) -> genai.Client:
    api_key = _require_gemini_key()
    if fast_fail:
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=20000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
    return genai.Client(api_key=api_key)


def decode_base64_image(raw_b64: str) -> bytes:
    cleaned = raw_b64.strip()
    if "," in cleaned and cleaned.startswith("data:"):
        cleaned = cleaned.split(",", 1)[1]
    return base64.b64decode(cleaned)


def extract_receipt_multimodal(
    prompt_text: str,
    products_summary: str,
    categories_summary: str,
    image_b64: str | None = None,
    mime_type: str = "image/jpeg",
) -> KasirExtraction:
    """
    Menggunakan Google GenAI SDK langsung untuk ekstraksi transaksi dari teks
    dan/atau foto nota (vision) dengan auto-fallback antar model.
    """
    client = get_genai_client(fast_fail=True)
    settings = get_settings()

    system_instruction = (
        "Kamu adalah Agen Kasir UMKM yang teliti. Ekstrak detail transaksi (income untuk penjualan, "
        "expense untuk pengeluaran/belanja) dalam Rupiah. Cocokkan nama produk dengan daftar produk toko "
        "Jika user menyebut penjualan produk tanpa total Rupiah eksplisit, "
        "hitung unit_price dari harga Jual produk di Daftar Produk Toko dan kalikan dengan quantity untuk mengisi total_amount. "
        "PENTING: Jika user TIDAK menyebutkan nominal Rupiah maupun jumlah produk yang dijual/dibeli secara jelas, "
        "JANGAN mengarang atau menebak nominal—isi total_amount=0.\n\n"
        f"Daftar Produk Toko:\n{products_summary}\n\n"
        f"Daftar Kategori Transaksi:\n{categories_summary}"
    )

    contents: list[types.Part | str] = []
    if image_b64:
        img_bytes = decode_base64_image(image_b64)
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type=mime_type))
    contents.append(prompt_text)

    last_err: Exception | None = None
    for model_name in settings.gemini_model_chain:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_schema=KasirExtraction,
                ),
            )
            if resp.parsed and isinstance(resp.parsed, KasirExtraction):
                return resp.parsed
            return KasirExtraction.model_validate_json(resp.text or "{}")
        except Exception as exc:
            last_err = exc
            continue

    raise RuntimeError(f"Semua model Gemini sedang sibuk: {last_err}")


def _load_poster_font(size: int, *, bold: bool = False):
    from PIL import ImageFont

    candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _render_poster_png(
    *,
    output_path: Path,
    headline: str,
    subheadline: str,
    business_name: str,
    bg_bytes: bytes | None = None,
) -> None:
    """Merender poster promosi 800x800 menjadi file PNG agar siap unggah ke IG/WhatsApp."""
    from PIL import Image, ImageDraw

    size = 800
    if bg_bytes:
        try:
            src = Image.open(io.BytesIO(bg_bytes)).convert("RGBA")
            w, h = src.size
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            canvas = src.crop((left, top, left + side, top + side)).resize(
                (size, size), Image.Resampling.LANCZOS
            )
        except Exception:
            bg_bytes = None

    if not bg_bytes:
        canvas = Image.new("RGBA", (size, size), (15, 23, 42, 255))
        draw_bg = ImageDraw.Draw(canvas)
        for y in range(size):
            ratio = y / (size - 1)
            r = int(17 + (16 - 17) * ratio)
            g = int(24 + (115 - 24) * ratio * 0.45)
            b = int(52 + (90 - 52) * ratio * 0.65)
            draw_bg.line([(0, y), (size, y)], fill=(r, g, b, 255))
        decor = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        d_decor = ImageDraw.Draw(decor)
        d_decor.ellipse((490, -40, 860, 330), fill=(16, 185, 129, 36))
        d_decor.ellipse((-110, 490, 320, 920), fill=(245, 158, 11, 28))
        canvas = Image.alpha_composite(canvas, decor)

    # Dark bottom gradient overlay for crisp text legibility
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d_ov = ImageDraw.Draw(overlay)
    for y in range(size):
        alpha = int(110 * max(0.0, 1.0 - y / 220.0)) if y < 220 else int(225 * max(0.0, (y - 340) / 460.0))
        d_ov.line([(0, y), (size, y)], fill=(10, 15, 28, min(235, alpha)))
    canvas = Image.alpha_composite(canvas, overlay)

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        [(40, 40), (size - 40, size - 40)],
        radius=28,
        outline=(255, 255, 255, 70),
        width=2,
    )

    f_badge = _load_poster_font(22, bold=True)
    f_head = _load_poster_font(50, bold=True)
    f_sub = _load_poster_font(26, bold=False)
    f_cta = _load_poster_font(24, bold=True)

    biz_label = (business_name or "UMKM").strip()[:34].upper()
    draw.rounded_rectangle(
        [(68, 68), (min(size - 68, 120 + len(biz_label) * 14), 116)],
        radius=24,
        fill=(15, 23, 42, 200),
        outline=(253, 230, 138, 160),
        width=2,
    )
    draw.text((92, 81), biz_label, font=f_badge, fill=(253, 230, 138, 255))

    head_lines = textwrap.wrap((headline or "Promo Spesial").strip(), width=22)[:3]
    y_cursor = 430 if len(head_lines) >= 3 else 470
    for line in head_lines:
        draw.text((70, y_cursor), line, font=f_head, fill=(255, 255, 255, 255))
        y_cursor += 58

    sub_lines = textwrap.wrap((subheadline or "").strip(), width=40)[:2]
    y_cursor += 8
    for line in sub_lines:
        draw.text((70, y_cursor), line, font=f_sub, fill=(226, 232, 240, 240))
        y_cursor += 34

    draw.rounded_rectangle([(70, 666), (344, 728)], radius=31, fill=(253, 224, 71, 255))
    draw.text((104, 684), "PESAN SEKARANG", font=f_cta, fill=(15, 23, 42, 255))

    canvas.convert("RGB").save(output_path, format="PNG", optimize=True)


def generate_poster_asset(
    visual_prompt: str,
    headline: str,
    subheadline: str,
    business_name: str,
    output_dir: Path,
) -> dict[str, str]:
    """
    Mencoba generate gambar poster menggunakan Gemini Image model via Google GenAI SDK.
    Jika model gambar terkena limit kuota/503 saat demo, otomatis fallback ke render PNG
    menggunakan Pillow (atau Pollinations AI + Pillow PNG) agar siap unggah ke IG/WhatsApp.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    asset_id = uuid4().hex[:10]

    try:
        client = get_genai_client(fast_fail=True)
        settings = get_settings()
        for img_model in (settings.gemini_image_model, "gemini-3.1-flash-image"):
            try:
                img_resp = client.models.generate_content(
                    model=img_model,
                    contents=(
                        f"Create a clean modern promotional social media poster for Indonesian SME '{business_name}'. "
                        f"Headline text on poster: '{headline}'. Subheadline: '{subheadline}'. "
                        f"Visual scene: {visual_prompt}. Vibrant commercial photography style, 1:1 square."
                    ),
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                    ),
                )
                candidates = getattr(img_resp, "candidates", None) or []
                for cand in candidates:
                    parts = getattr(getattr(cand, "content", None), "parts", None) or []
                    for part in parts:
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            file_name = f"poster_{asset_id}.png"
                            file_path = output_dir / file_name
                            file_path.write_bytes(inline.data)
                            return {
                                "format": "png",
                                "file_name": file_name,
                                "url": f"/assets/{file_name}",
                                "wa_file_name": file_name,
                                "wa_url": f"/assets/{file_name}",
                                "generator": img_model,
                            }
            except Exception:
                continue
    except Exception:
        pass

    # Fallback 1: Hugging Face Inference API (jika HF_TOKEN diisi di .env)
    try:
        settings = get_settings()
        hf_token = (settings.hf_token or "").strip()
        if hf_token:
            import httpx

            prompt_text = (
                f"Create a clean modern promotional social media poster for Indonesian SME '{business_name}'. "
                f"Headline text on poster: '{headline}'. Subheadline: '{subheadline}'. "
                f"Visual scene: {visual_prompt}. Vibrant commercial photography style, 1:1 square."
            )
            hf_url = f"https://router.huggingface.co/hf-inference/models/{settings.hf_image_model}"
            with httpx.Client(timeout=35.0) as http_client:
                hf_resp = http_client.post(
                    hf_url,
                    headers={"Authorization": f"Bearer {hf_token}"},
                    json={"inputs": prompt_text},
                )
            if hf_resp.status_code == 200 and hf_resp.headers.get("content-type", "").startswith("image/"):
                ext = "jpg" if "jpeg" in hf_resp.headers.get("content-type", "") else "png"
                file_name = f"poster_{asset_id}.{ext}"
                file_path = output_dir / file_name
                file_path.write_bytes(hf_resp.content)
                return {
                    "format": ext,
                    "file_name": file_name,
                    "url": f"/assets/{file_name}",
                    "wa_file_name": file_name,
                    "wa_url": f"/assets/{file_name}",
                    "generator": settings.hf_image_model,
                }
    except Exception:
        pass

    # Fallback 2: Pollinations AI (gratis tanpa API key)
    try:
        from urllib.parse import quote
        import httpx

        prompt_text = (
            f"Clean modern promotional social media poster for Indonesian SME {business_name}, "
            f"{headline}, {subheadline}, {visual_prompt}, vibrant commercial photography, 1:1 square"
        )
        poll_url = (
            f"https://image.pollinations.ai/prompt/{quote(prompt_text)}"
            "?width=1024&height=1024&nologo=true"
        )
        with httpx.Client(timeout=35.0, follow_redirects=True) as http_client:
            poll_resp = http_client.get(poll_url)
        ct = poll_resp.headers.get("content-type", "")
        if poll_resp.status_code == 200 and ct.startswith("image/") and len(poll_resp.content) > 1000:
            file_name = f"poster_{asset_id}.png"
            file_path = output_dir / file_name
            _render_poster_png(
                output_path=file_path,
                headline=headline,
                subheadline=subheadline,
                business_name=business_name,
                bg_bytes=poll_resp.content,
            )
            return {
                "format": "png",
                "file_name": file_name,
                "url": f"/assets/{file_name}",
                "wa_file_name": file_name,
                "wa_url": f"/assets/{file_name}",
                "generator": "pollinations-ai+pillow-png",
            }
    except Exception:
        pass

    file_name = f"poster_{asset_id}.png"
    file_path = output_dir / file_name
    _render_poster_png(
        output_path=file_path,
        headline=headline,
        subheadline=subheadline,
        business_name=business_name,
    )
    return {
        "format": "png",
        "file_name": file_name,
        "url": f"/assets/{file_name}",
        "wa_file_name": file_name,
        "wa_url": f"/assets/{file_name}",
        "generator": "pillow-png-fallback",
    }
