"""Knowledge-guided OCR for a photographed work-completed sheet.

Strategies (``strategy`` / ``OCR_STRATEGY``):
- ``full`` — one full-page extract + optional roster gap pass (default)
- ``names_then_cells`` — list names with work, then fill those work cells
- ``halves`` — overlapping top/bottom crops, merge rows
"""

from __future__ import annotations

import os
import re
import tempfile
import time
from pathlib import Path

from .cancel import raise_if_cancelled
from .chat import chat_with_image, prepare_image
from .prompts import (
    READING_ORDER_SCHEMA,
    TABLE_JSON_SCHEMA,
    WORK_NAME_PROMPT,
    full_work_sheet_prompt,
    gap_pass_prompt,
    guided_work_prompt,
)
from .tables import _as_obj, fill_stats, prefer_sheet_tables
from .work_marks import normalize_work_marks

_BLEED = re.compile(
    r"@|\bregular mail\b|\b(?:rd|road|ln|lane|st|street|ave|avenue|dr|drive|way|blvd)\b",
    re.I,
)
_PHONE = re.compile(r"^\+?[\d\s().-]{7,}$")
_DAY_LIST = re.compile(
    r"^(?:[1-9]|[12]\d|3[01])[A-Za-z]*(?:\s+(?:[1-9]|[12]\d|3[01])[A-Za-z]*)*$"
)
_STOP_TOKENS = {"THE", "AND", "FOR", "MRS", "MR", "SEE"}
_HEADER_WORD = re.compile(
    r"\b(contact|client|name|address|price|hedge|lawn|notes?|billing|date|work|amount|completed)\b",
    re.I,
)
_VALUE_LIKE = re.compile(
    r"@|\$\s*\d|\bregular\s+mail\b|\d{1,5}\s+[A-Za-z]{3,}|,\s*[A-Za-z]",
    re.I,
)


def _max_out(cfg: dict) -> int:
    return int(cfg.get("max_output") or 8192)


def _chunks(items: list[str], size: int) -> list[list[str]]:
    size = max(1, size)
    return [items[i : i + size] for i in range(0, len(items), size)]


def headers_look_valid(cols: list[str]) -> bool:
    """Reject columns that are actually cell values ($53, emails, street addresses)."""
    if not cols or len(cols) < 2 or len(cols) > 8:
        return False
    good = 0
    for raw in cols:
        s = str(raw).strip()
        if not s or len(s) > 48:
            return False
        if _VALUE_LIKE.search(s):
            return False
        if s.lower().startswith("col_"):
            return False
        if _HEADER_WORD.search(s):
            good += 1
    return good >= 2


def _off_sheet_value(text: str) -> bool:
    s = (text or "").strip()
    if not s or _DAY_LIST.fullmatch(s):
        return False
    digits = sum(ch.isdigit() for ch in s)
    if _PHONE.fullmatch(s) and digits >= 7:
        return True
    return bool(_BLEED.search(s))


def canonical_columns(sheet_kind: str) -> list[str]:
    kind = (sheet_kind or "mowing").lower()
    if kind == "hedges":
        return ["Contact", "Address", "Hedge", "Notes"]
    if kind in ("work", "work_completed"):
        return ["CLIENT", "DATE & WORK COMPLETED"]
    return ["Contact", "Address", "New Price", "Billing Address / Notes"]


def _name_keys(name: str) -> list[str]:
    raw = re.sub(r"\([^)]*\)", " ", name)
    head = raw.split(",")[0] if "," in raw else raw
    keys: list[str] = []
    for part in re.findall(r"[A-Za-z0-9]+", head):
        key = part.upper()
        if len(key) >= 3 and key not in _STOP_TOKENS:
            keys.append(key)
    return keys


def _name_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _name_score(query: str, candidate: str) -> int:
    qk = [k for k in _name_keys(query) if len(k) >= 4]
    ck = [k for k in _name_keys(candidate) if len(k) >= 4]
    if not qk or not ck:
        return 0
    score = 0
    for q in qk:
        if q in ck:
            score += len(q) + 4
            continue
        for c in ck:
            if len(q) >= 4 and len(c) >= 4 and (q[:4] == c[:4]):
                score += 3
                break
    return score


def _row_name(row: list, columns: list[str]) -> str:
    for i, col in enumerate(columns):
        c = str(col).lower()
        if any(word in c for word in ("contact", "name", "client")):
            return str(row[i]) if i < len(row) else ""
    return str(row[0]) if row else ""


def _vision(
    model_id: str,
    cfg: dict,
    image: Path,
    prompt: str,
    *,
    reuse_prepared: bool = False,
    schema_name: str = "sheet_tables",
    json_schema: dict | None = None,
) -> dict:
    text = chat_with_image(
        model_id,
        image,
        prompt,
        max_tokens=_max_out(cfg),
        temperature=0.0,
        guided_json=True,
        json_schema=json_schema or TABLE_JSON_SCHEMA,
        schema_name=schema_name,
        reuse_prepared=reuse_prepared,
    )
    if schema_name == "reading_order":
        return _as_obj(text) if isinstance(_as_obj(text), dict) else {"names": []}
    return prefer_sheet_tables(_as_obj(text))


def _work_cells(obj: dict, columns: list[str]) -> list[list[str]]:
    width = max(len(columns), 1)
    rows: list[list[str]] = []
    for table in obj.get("tables") or []:
        if not isinstance(table, dict):
            continue
        for row in table.get("rows") or []:
            if not isinstance(row, list) or not any(str(c).strip() for c in row):
                continue
            cells = [str(c).strip() for c in row]
            if width == 1:
                cells = cells[:1]
            elif len(cells) > width:
                head = cells[: width - 1]
                tail = " ".join(part for part in cells[width - 1 :] if part)
                cells = head + [tail]
            if len(cells) < width:
                cells += [""] * (width - len(cells))
            cells = cells[:width]
            for i in range(1, width):
                if _off_sheet_value(cells[i]):
                    cells[i] = ""
                else:
                    cells[i] = normalize_work_marks(cells[i])
            if cells[0] and any(part.strip() for part in cells[1:]):
                rows.append(cells)
    return rows


def _work_text_len(row: list) -> int:
    return sum(len(str(cell).strip()) for cell in list(row)[1:])


def _collapse_work_rows(rows: list[list[str]], columns: list[str]) -> list[list[str]]:
    out: list[list[str]] = []
    at: dict[str, int] = {}
    for row in rows:
        cells = [str(c) for c in row]
        key = _name_key(_row_name(cells, columns))
        if not key:
            out.append(cells)
            continue
        prev = at.get(key)
        if prev is None:
            at[key] = len(out)
            out.append(cells)
            continue
        if _work_text_len(cells) > _work_text_len(out[prev]):
            out[prev] = cells
    return out


def _has_name(name: str, rows: list[list[str]], columns: list[str]) -> bool:
    for row in rows:
        if _name_score(name, _row_name(row, columns)) >= 4:
            return True
        if _name_key(name) and _name_key(name) == _name_key(_row_name(row, columns)):
            return True
    return False


def _take_work_row(name: str, pool: list[list[str]], columns: list[str]) -> list[str] | None:
    best_i = None
    best = 0
    for i, row in enumerate(pool):
        score = _name_score(name, _row_name(row, columns))
        if score > best:
            best = score
            best_i = i
    if best_i is None or best < 4:
        return None
    return pool.pop(best_i)


def _assemble_work_rows(
    names: list[str], pool: list[list[str]], columns: list[str]
) -> list[list[str]]:
    """Place each sheet name once. A name with no work written is left out."""
    pool = _collapse_work_rows([row for row in pool if _work_text_len(row) > 0], columns)
    rows: list[list[str]] = []
    for name in names:
        hit = _take_work_row(name, pool, columns)
        if hit is None:
            key = _name_key(name)
            for i, row in enumerate(pool):
                if key and _name_key(_row_name(row, columns)) == key:
                    hit = pool.pop(i)
                    break
        if hit is not None and _work_text_len(hit) > 0:
            rows.append(hit)
    rows.extend(row for row in pool if _work_text_len(row) > 0)
    return _collapse_work_rows(rows, columns)


def _sheet_names(model_id: str, cfg: dict, page: Path) -> list[str]:
    data = _vision(
        model_id,
        cfg,
        page,
        WORK_NAME_PROMPT,
        reuse_prepared=True,
        schema_name="reading_order",
        json_schema=READING_ORDER_SCHEMA,
    )
    names = data.get("names") if isinstance(data, dict) else None
    if not isinstance(names, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for name in names:
        text_name = str(name).strip()
        key = _name_key(text_name)
        if not text_name or not key or key in seen:
            continue
        seen.add(key)
        out.append(text_name)
    return out


def _crop_vertical(page: Path, *, top: float, bottom: float) -> Path:
    from PIL import Image

    img = Image.open(page).convert("RGB")
    w, h = img.size
    y0 = max(0, int(h * top))
    y1 = min(h, int(h * bottom))
    if y1 <= y0:
        y0, y1 = 0, h
    crop = img.crop((0, y0, w, y1))
    out = Path(tempfile.gettempdir()) / (
        f"nini_half_{os.getpid()}_{page.stem}_{os.urandom(3).hex()}.jpg"
    )
    crop.save(out, format="JPEG", quality=92, optimize=True)
    return out


def _finalize(
    *,
    title,
    columns: list[str],
    rows: list[list[str]],
    notes: list[str],
    prefix: str,
    t0: float,
) -> dict:
    if not rows:
        raise RuntimeError("The model did not find any work rows on the sheet.")
    merged = {
        "title": title,
        "tables": [{"caption": None, "columns": columns, "rows": rows}],
        "notes": notes,
        "complete": bool(rows),
    }
    st = fill_stats(merged)
    print(
        f"  {prefix} work sheet in {time.time() - t0:.0f}s — rows={st['rows']} cols={columns!r}",
        flush=True,
    )
    return merged


def _run_full(
    model_id: str,
    cfg: dict,
    page: Path,
    *,
    columns: list[str],
    names: list[str],
    prefix: str,
    use_gap: bool = True,
) -> tuple[str | None, list[str], list[list[str]], list[str]]:
    first = _vision(
        model_id,
        cfg,
        page,
        full_work_sheet_prompt(columns, names or None),
        reuse_prepared=True,
    )
    title = first.get("title")
    detected_cols: list[str] = []
    for table in first.get("tables") or []:
        if isinstance(table, dict) and table.get("columns"):
            detected_cols = [str(c) for c in table["columns"]]
            break
    if len(detected_cols) >= 2:
        columns = detected_cols[:2]
    rows = _collapse_work_rows(_work_cells(first, columns), columns)
    notes = [str(n) for n in (first.get("notes") or []) if str(n).strip()]
    if use_gap:
        missing = [n for n in names if not _has_name(n, rows, columns)]
        if missing and rows:
            gap_names = missing[:24]
            print(f"  {prefix} gap pass for {len(gap_names)} missing names", flush=True)
            try:
                gap = _vision(
                    model_id,
                    cfg,
                    page,
                    gap_pass_prompt(columns, title, gap_names),
                    reuse_prepared=True,
                )
                rows = _collapse_work_rows(rows + _work_cells(gap, columns), columns)
            except Exception as e:
                print(f"  {prefix} gap pass failed ({e})", flush=True)
    return title, columns, rows, notes


def _run_names_then_cells(
    model_id: str,
    cfg: dict,
    page: Path,
    *,
    columns: list[str],
    prefix: str,
) -> tuple[str | None, list[str], list[list[str]], list[str]]:
    print(f"  {prefix} names-then-cells: listing names with work", flush=True)
    sheet_names = _sheet_names(model_id, cfg, page)
    print(f"  {prefix} sheet names: {len(sheet_names)}", flush=True)
    title = None
    notes: list[str] = []
    pool: list[list[str]] = []
    if not sheet_names:
        return _run_full(
            model_id, cfg, page, columns=columns, names=[], prefix=prefix, use_gap=False
        )
    # Fill work cells in chunks of ~12 names to keep responses focused.
    for group in _chunks(sheet_names, 12):
        got = _vision(
            model_id,
            cfg,
            page,
            guided_work_prompt(group, columns, title),
            reuse_prepared=True,
        )
        if not title:
            title = got.get("title")
        notes.extend(str(n) for n in (got.get("notes") or []) if str(n).strip())
        pool.extend(_work_cells(got, columns))
    rows = _assemble_work_rows(sheet_names, pool, columns)
    return title, columns, rows, notes


def _run_halves(
    model_id: str,
    cfg: dict,
    page: Path,
    *,
    columns: list[str],
    names: list[str],
    prefix: str,
    inner_strategy: str = "full",
) -> tuple[str | None, list[str], list[list[str]], list[str]]:
    crops = [
        ("top", 0.0, 0.58),
        ("bottom", 0.42, 1.0),
    ]
    title = None
    notes: list[str] = []
    rows: list[list[str]] = []
    temps: list[Path] = []
    try:
        for label, top, bottom in crops:
            crop = _crop_vertical(page, top=top, bottom=bottom)
            temps.append(crop)
            print(f"  {prefix} half={label}", flush=True)
            if inner_strategy == "names_then_cells":
                t, columns, part, n = _run_names_then_cells(
                    model_id, cfg, crop, columns=columns, prefix=f"{prefix}/{label}"
                )
            else:
                t, columns, part, n = _run_full(
                    model_id,
                    cfg,
                    crop,
                    columns=columns,
                    names=names,
                    prefix=f"{prefix}/{label}",
                    use_gap=False,
                )
            if t and not title:
                title = t
            notes.extend(n)
            rows.extend(part)
        rows = _collapse_work_rows(rows, columns)
        return title, columns, rows, notes
    finally:
        for path in temps:
            path.unlink(missing_ok=True)


def extract_guided(
    model_id: str,
    cfg: dict,
    image_path: Path,
    *,
    knowledge_names: list[str] | None = None,
    knowledge_records: list[dict] | None = None,
    sheet_kind: str = "work",
    chunk_size: int = 4,
    wave_workers: int | None = None,
    fx_id: str | None = None,
    strategy: str | None = None,
    max_edge: int | None = None,
) -> dict:
    """Run OCR on a work-completed photo. Returns sheet JSON dict."""
    _ = (chunk_size, wave_workers)
    page = Path(image_path)
    if not page.is_file():
        raise FileNotFoundError(page)
    raise_if_cancelled()

    strategy = (strategy or os.environ.get("OCR_STRATEGY") or "full").strip().lower()
    names: list[str] = []
    if knowledge_names:
        names = [str(n).strip() for n in knowledge_names if str(n).strip()]
    elif knowledge_records:
        for rec in knowledge_records:
            if isinstance(rec, str):
                n = rec.strip()
            else:
                n = str((rec or {}).get("name") or "").strip()
            if n:
                names.append(n)

    original = page
    page = prepare_image(original, max_edge=max_edge)
    prefix = f"[{fx_id or original.stem}/{strategy}]"
    t0 = time.time()
    try:
        columns = canonical_columns(sheet_kind)
        print(f"  {prefix} OCR via {model_id} edge={max_edge or 'default'}", flush=True)
        if strategy in ("names_then_cells", "names"):
            title, columns, rows, notes = _run_names_then_cells(
                model_id, cfg, page, columns=columns, prefix=prefix
            )
        elif strategy in ("halves", "half"):
            title, columns, rows, notes = _run_halves(
                model_id, cfg, page, columns=columns, names=names, prefix=prefix
            )
        elif strategy in ("halves_names", "half_names"):
            title, columns, rows, notes = _run_halves(
                model_id,
                cfg,
                page,
                columns=columns,
                names=names,
                prefix=prefix,
                inner_strategy="names_then_cells",
            )
        else:
            title, columns, rows, notes = _run_full(
                model_id, cfg, page, columns=columns, names=names, prefix=prefix
            )
        return _finalize(
            title=title, columns=columns, rows=rows, notes=notes, prefix=prefix, t0=t0
        )
    finally:
        if page != original:
            page.unlink(missing_ok=True)
