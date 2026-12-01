"""Knowledge-guided OCR for a photographed work-completed sheet.

One full-page Responses API call extracts the work grid; an optional gap pass
asks again for known roster names that still have no work row.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from .cancel import raise_if_cancelled
from .chat import chat_with_image, prepare_image
from .prompts import TABLE_JSON_SCHEMA, full_work_sheet_prompt, gap_pass_prompt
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
) -> dict:
    text = chat_with_image(
        model_id,
        image,
        prompt,
        max_tokens=_max_out(cfg),
        temperature=0.0,
        guided_json=True,
        json_schema=TABLE_JSON_SCHEMA,
        reuse_prepared=reuse_prepared,
    )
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
) -> dict:
    """Run full-image OCR on a work-completed photo. Returns sheet JSON dict."""
    _ = (chunk_size, wave_workers)
    page = Path(image_path)
    if not page.is_file():
        raise FileNotFoundError(page)
    raise_if_cancelled()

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
    page = prepare_image(original)
    prefix = f"[{fx_id or original.stem}]"
    t0 = time.time()
    try:
        columns = canonical_columns(sheet_kind)
        print(f"  {prefix} full-page OCR via {model_id}", flush=True)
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
            columns = detected_cols[:2] if sheet_kind in ("work", "work_completed") else detected_cols
        rows = _collapse_work_rows(_work_cells(first, columns), columns)
        notes = [str(n) for n in (first.get("notes") or []) if str(n).strip()]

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
    finally:
        if page != original:
            page.unlink(missing_ok=True)
