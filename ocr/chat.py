"""OpenAI Responses API vision client for sheet OCR."""

from __future__ import annotations

import base64
import mimetypes
import os
import tempfile
from pathlib import Path

from .prompts import TABLE_JSON_SCHEMA

# Phone photos are huge; shrink before upload while keeping handwriting readable.
# Ablation on IMG_4196: edge 5600 beat 4096 on day recall for gpt-5.4-mini.
MAX_IMAGE_EDGE = int(os.environ.get("NINI_IMAGE_EDGE", "5600"))
MAX_VL_PIXELS = int(os.environ.get("NINI_MAX_PIXELS", "16_000_000"))


def ocr_model() -> str:
    return (os.environ.get("OPENAI_OCR_MODEL") or "gpt-5.4-mini").strip()


def file_to_data_url(path: str | Path, mime: str | None = None) -> str:
    path = Path(path)
    if mime is None:
        mime, _ = mimetypes.guess_type(str(path))
        mime = mime or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def _fit_image(img, max_edge: int, max_pixels: int):
    w, h = img.size
    scale = 1.0
    if max_edge > 0 and max(w, h) > max_edge:
        scale = min(scale, max_edge / max(w, h))
    if max_pixels > 0 and w * h > max_pixels:
        scale = min(scale, (max_pixels / (w * h)) ** 0.5)
    if scale < 1.0:
        from PIL import Image

        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    return img


def prepare_image(
    path: Path,
    max_edge: int | None = None,
    *,
    enhance: bool = True,
    contrast: bool = False,
) -> Path:
    """Return a JPEG suitable for OCR (may be a temp file)."""
    from PIL import Image, ImageOps

    from .preprocess import contrast_variant, enhance_for_ocr, perspective_rectify

    if max_edge is None:
        max_edge = MAX_IMAGE_EDGE

    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = _fit_image(img, max_edge, MAX_VL_PIXELS)
    try:
        img = perspective_rectify(img)
    except Exception:
        pass
    if enhance:
        img = enhance_for_ocr(img)
    if contrast:
        try:
            img = contrast_variant(img)
        except Exception:
            pass
    img = _fit_image(img, max_edge, MAX_VL_PIXELS)
    out = Path(tempfile.gettempdir()) / (
        f"nini_ocr_{os.getpid()}_{path.stem}_{os.urandom(4).hex()}.jpg"
    )
    img.save(out, format="JPEG", quality=92, optimize=True)
    return out


def _client():
    from openai import OpenAI

    key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return OpenAI(api_key=key)


def _strict_schema(schema: dict) -> dict:
    """Copy schema into OpenAI strict Structured Outputs shape."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "title": {"type": ["string", "null"]},
            "tables": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "caption": {"type": ["string", "null"]},
                        "columns": {"type": "array", "items": {"type": "string"}},
                        "rows": {
                            "type": "array",
                            "items": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                    "required": ["caption", "columns", "rows"],
                },
            },
            "notes": {"type": "array", "items": {"type": "string"}},
            "complete": {"type": "boolean"},
        },
        "required": ["title", "tables", "notes", "complete"],
    } if schema is TABLE_JSON_SCHEMA or schema.get("properties", {}).get("tables") else schema


def _names_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {"names": {"type": "array", "items": {"type": "string"}}},
        "required": ["names"],
    }


def _responses_create(
    *,
    model: str,
    prompt: str,
    image_data_url: str | None,
    json_schema: dict,
    schema_name: str,
    timeout: int,
) -> str:
    from .cancel import InferenceCancelled, is_cancelled, raise_if_cancelled

    raise_if_cancelled()
    content: list[dict] = [{"type": "input_text", "text": prompt}]
    if image_data_url:
        content.append(
            {
                "type": "input_image",
                "image_url": image_data_url,
                "detail": "original",
            }
        )
    client = _client()
    try:
        response = client.responses.create(
            model=model,
            input=[{"role": "user", "content": content}],
            text={
                "verbosity": "high",
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "strict": True,
                    "schema": json_schema,
                },
            },
            reasoning={"effort": "high"},
            timeout=timeout,
        )
    except Exception as e:
        if is_cancelled():
            raise InferenceCancelled("OCR cancelled by user") from e
        raise
    if is_cancelled():
        raise InferenceCancelled("OCR cancelled by user")
    text = (getattr(response, "output_text", None) or "").strip()
    if not text:
        raise RuntimeError("The model returned no text.")
    return text


def chat_with_image(
    model_id: str,
    image_path: Path,
    text: str,
    *,
    max_tokens: int = 2048,
    temperature: float | None = None,
    timeout: int = 600,
    guided_json: bool = True,
    json_schema: dict | None = None,
    schema_name: str = "sheet_tables",
    enhance: bool = True,
    contrast: bool = False,
    max_edge: int | None = None,
    reuse_prepared: bool = False,
) -> str:
    _ = (max_tokens, temperature, guided_json)
    prepared = image_path if reuse_prepared else prepare_image(
        image_path, max_edge=max_edge, enhance=enhance, contrast=contrast
    )
    try:
        schema = json_schema or TABLE_JSON_SCHEMA
        if schema_name == "reading_order":
            strict = _names_schema()
        else:
            strict = _strict_schema(schema)
        return _responses_create(
            model=model_id or ocr_model(),
            prompt=text,
            image_data_url=file_to_data_url(prepared),
            json_schema=strict,
            schema_name=schema_name,
            timeout=timeout,
        )
    finally:
        if not reuse_prepared and prepared != image_path:
            prepared.unlink(missing_ok=True)


def chat_text(
    model_id: str,
    text: str,
    *,
    max_tokens: int = 2048,
    temperature: float | None = None,
    timeout: int = 600,
    guided_json: bool = True,
    json_schema: dict | None = None,
    schema_name: str = "sheet_tables",
) -> str:
    """Text-only Responses call (corrections / pings)."""
    _ = (max_tokens, temperature)
    if not guided_json:
        from .cancel import InferenceCancelled, is_cancelled, raise_if_cancelled

        raise_if_cancelled()
        client = _client()
        try:
            response = client.responses.create(
                model=model_id or ocr_model(),
                input=[{"role": "user", "content": [{"type": "input_text", "text": text}]}],
                reasoning={"effort": "low"},
                timeout=timeout,
            )
        except Exception as e:
            if is_cancelled():
                raise InferenceCancelled("OCR cancelled by user") from e
            raise
        return (getattr(response, "output_text", None) or "").strip()
    schema = json_schema or TABLE_JSON_SCHEMA
    strict = _names_schema() if schema_name == "reading_order" else _strict_schema(schema)
    return _responses_create(
        model=model_id or ocr_model(),
        prompt=text,
        image_data_url=None,
        json_schema=strict,
        schema_name=schema_name,
        timeout=timeout,
    )
