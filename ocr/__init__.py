"""Sheet OCR via OpenAI Responses API (gpt-5.4-mini by default)."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .chat import ocr_model

MODEL_ID = "gpt-5.4-mini"
MODEL_CFG = {
    "id": MODEL_ID,
    "max_output": 8192,
    "prompt_style": "responses_ocr",
}


def _ensure_env() -> None:
    from dotenv import load_dotenv

    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env")
    os.environ.setdefault("NINI_IMAGE_EDGE", "5600")


def _load_knowledge_records(sheet_kind: str = "work") -> list[dict]:
    """Pull guiding client rows from Postgres (live knowledge, not gold)."""
    try:
        from app import db

        with db.connect() as conn:
            return db.knowledge_records_for_sheet(conn, sheet_kind)
    except Exception as e:
        print(f"  knowledge load failed ({e}); guided OCR will fall back", flush=True)
        return []


def extract_sheet(
    image_path: Path | str,
    *,
    max_passes: int = 4,
    sheet_kind: str = "work",
    knowledge_names: list[str] | None = None,
    knowledge_records: list[dict] | None = None,
    chunk_size: int | None = None,
    wave_workers: int | None = None,
    model_id: str | None = None,
    model_cfg: dict | None = None,
    strategy: str | None = None,
    max_edge: int | None = None,
) -> dict:
    """Knowledge-guided OCR: strategy selectable (full / names_then_cells / halves)."""
    _ = (max_passes, chunk_size, wave_workers)
    _ensure_env()
    from .guided import extract_guided

    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    records = knowledge_records
    if records is None:
        records = _load_knowledge_records(sheet_kind)
        if knowledge_names is not None:
            wanted = {n.strip().lower() for n in knowledge_names}
            filtered = [r for r in records if str(r.get("name") or "").strip().lower() in wanted]
            records = filtered or [{"name": n} for n in knowledge_names if str(n).strip()]

    cfg = dict(MODEL_CFG)
    if model_cfg:
        cfg.update(model_cfg)
    mid = model_id or ocr_model()
    obj = extract_guided(
        mid,
        cfg,
        path,
        knowledge_records=records,
        sheet_kind=sheet_kind,
        fx_id=path.stem,
        strategy=strategy,
        max_edge=max_edge,
    )
    obj.pop("_guided_meta", None)
    return obj


def apply_correction(
    image_path: Path | str | None,
    table_json: dict,
    instruction: str,
) -> dict:
    """Apply a plain-English correction to an extract (optional image re-look)."""
    _ensure_env()
    from .chat import chat_text, chat_with_image, ocr_model
    from .jsonutil import try_parse_json

    prompt = (
        "You are correcting a JSON extract of a paper sheet.\n\n"
        f"Current JSON:\n{json.dumps(table_json, indent=2, ensure_ascii=False)[:12000]}\n\n"
        f"User correction:\n{instruction.strip()}\n\n"
        "Return the FULL corrected JSON only (same schema: title, tables, notes, complete). "
        "Do not invent rows. Apply the correction faithfully."
    )
    mid = ocr_model()
    if image_path and Path(image_path).is_file():
        text = chat_with_image(
            mid,
            Path(image_path),
            prompt,
            max_tokens=int(MODEL_CFG["max_output"]),
            temperature=0.0,
            guided_json=True,
        )
    else:
        text = chat_text(
            mid,
            prompt,
            max_tokens=int(MODEL_CFG["max_output"]),
            temperature=0.0,
            guided_json=True,
        )
    obj, _ = try_parse_json(text or "")
    if isinstance(obj, dict):
        obj.setdefault("title", None)
        obj.setdefault("tables", [])
        obj.setdefault("notes", [])
        obj.setdefault("complete", False)
        return obj
    return table_json


def model_status(*, live: bool = True) -> dict:
    """Return {id, up, base_url}. ``up`` is true when OPENAI_API_KEY is set."""
    _ = live
    _ensure_env()
    mid = ocr_model()
    key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    return {
        "id": mid,
        "up": bool(key),
        "base_url": "https://api.openai.com/v1",
    }


def load_model() -> None:
    """No local model to deploy; ensure the API key is present."""
    ensure_model()


def ensure_model() -> None:
    """Require OPENAI_API_KEY before OCR."""
    _ensure_env()
    if not (os.environ.get("OPENAI_API_KEY") or "").strip():
        raise RuntimeError("OPENAI_API_KEY is not set")


def unload_model() -> None:
    """No-op: cloud API has nothing to unload."""
    return
