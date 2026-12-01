"""Prompts for work-completed sheet OCR."""

from __future__ import annotations

import json
import re

# Cells are strings so later steps can interpret days, marks, and names.
TABLE_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": True,
    "properties": {
        "title": {"type": ["string", "null"]},
        "tables": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": True,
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
}


READING_ORDER_SCHEMA = {
    "type": "object",
    "additionalProperties": True,
    "properties": {"names": {"type": "array", "items": {"type": "string"}}},
    "required": ["names"],
}

WORK_NAME_PROMPT = """
Read this photographed work-completed sheet from top to bottom, the way the rows were written.
List a client name only when that row has work written in the work cell: a day, a hedge mark, or a job note.
Skip the name when the work cell is empty. A printed name with nothing beside it is not work completed.
Do not alphabetize. Use the name as written, usually LAST, First. One entry per row that has work.
Do not include days, prices, addresses, or phone numbers.
Return JSON {"names": ["name 1", "name 2"]}.
""".strip()


def full_work_sheet_prompt(
    columns: list[str] | None = None,
    knowledge_names: list[str] | None = None,
) -> str:
    """Single-pass prompt: extract every work row from the photo."""
    cols = columns or ["CLIENT", "DATE & WORK COMPLETED"]
    col_line = " | ".join(cols)
    guide = ""
    if knowledge_names:
        sample = knowledge_names[:80]
        guide = (
            "Known client names (use only when written on the page; spelling may differ):\n"
            + "\n".join(f"- {n}" for n in sample)
            + "\n\n"
        )
    return f"""
Extract ALL visible work-completed rows from this photographed paper sheet.
Include printed text and handwriting. Preserve original wording.

This is a work-completed log, not a price list or mailing roster.

Columns left to right:
{col_line}

{guide}Rules:
- One row is one horizontal line on the paper.
- Copy the client name and everything written in the work cell on that line. Nothing else.
- Return a row only when the work cell has a day, hedge mark, or job note. Skip blank work cells.
- The numbers in the work cell are days of this month. Each number is its own day. They are not a month/day date.
- A cell that shows 9, then 16, then 23 means day 9, day 16, and day 23. Write every number, separated by spaces.
- Do not join days with a slash or a hyphen. Do not drop a day to form a pair.
- WRONG: "9/16" or "9/16/23" or "9/23"
- RIGHT: "9 16 23"
- A letter written on a day stays with that day. 19h is one mark. RIGHT: "9 16 19h 23"
- Words written in the cell are details about a job. Copy them too, in the same cell, after the days they belong to.
- RIGHT: "5 11 22 Bush trimming $50"
- RIGHT: "14 paid"
- Do not add address, phone, email, mowing price, hedge price, or billing notes from memory.
- Put every day and every job note for that person in the one work cell.
- title: the printed sheet title if any (often MONTH YEAR WORK COMPLETED).
- notes: margin/footer notes that are not part of the grid.
- complete: true when at least one work row was found.

Return ONLY JSON matching the schema.
""".strip()


def guided_work_prompt(names: list[str], columns: list[str], title: str | None = None) -> str:
    """Visible work-log rows only. No roster address, phone, email, or price."""
    col_line = " | ".join(columns)
    title_bit = f'Title: "{title}".\n' if title else ""
    if names:
        who = (
            "Look for these names. Return a row only when that name is written on the page "
            "and the work cell on that line is not empty:\n"
            + "\n".join(f"- {n}" for n in names)
        )
    else:
        who = (
            "Return every row that has work written in the work cell. "
            "Skip a name when nothing is written beside it."
        )
    return f"""
This is a photo of a work-completed sheet, not a price list.
{title_bit}Transcribe ONLY the table printed on the paper.

Columns left to right, exactly as printed:
{col_line}

{who}

Rules:
- One row is one horizontal line on the paper.
- Copy the name and everything written in the work cell on that line. Nothing else.
- The numbers in that cell are days of this month. Each number is its own day. They are not a month/day date.
- A cell that shows 9, then 16, then 23 means day 9, day 16, and day 23. Write every number, separated by spaces.
- Do not join days with a slash or a hyphen. Do not drop a day to form a pair.
- WRONG: "9/16" or "9/16/23" or "9/23"
- RIGHT: "9 16 23"
- A letter written on a day stays with that day. 19h is one mark. RIGHT: "9 16 19h 23"
- Words written in the cell are details about a job. Copy them too, in the same cell, after the days they belong to.
- RIGHT: "5 11 22 Bush trimming $50"
- RIGHT: "14 paid"
- Do not add address, phone, email, mowing price, hedge price, or billing notes. Those are not columns on this sheet and must not be copied from memory.
- Skip a row when the work cell is blank. Do not return that name, and do not use "" to stand for missing work.
- A printed name with no days, hedge mark, or job note is an empty row. Leave it out.
- Omit anyone who is not written on this page.
- Do not add columns. Put every day and every job note for that person in the one work cell.

Return ONLY JSON:
{{
  "title": {json.dumps(title)},
  "tables": [{{"caption": null, "columns": {json.dumps(columns)}, "rows": [["...", "..."]]}}],
  "notes": [],
  "complete": true
}}
""".strip()


def guided_header_prompt(sheet_kind: str) -> str:
    kind = (sheet_kind or "work").lower()
    hint = {
        "work": "Often CLIENT | DATE & WORK COMPLETED (monthly work log).",
        "work_completed": "Often CLIENT | DATE & WORK COMPLETED (monthly work log).",
    }.get(kind, "Read whatever headers are printed.")
    return f"""
Look at this full photo of a paper sheet. Do NOT extract every data row.

Return JSON with:
- title: the printed title if any
- tables: ONE table with columns[] = the printed headers left-to-right EXACTLY,
  and rows: [] (empty — headers only)
- notes: any margin / footer notes that are not part of the grid
- complete: false

Hint for this sheet kind ({kind}): {hint}
Return ONLY JSON.
""".strip()


def gap_pass_prompt(
    columns: list[str],
    title: str | None,
    missing_names: list[str],
) -> str:
    """Second pass: fill rows still missing after the first extract."""
    return guided_work_prompt(missing_names, columns, title) + (
        "\n\nThis is a gap pass. Only return rows for the names listed above "
        "when work is written beside them. Skip names with empty work cells."
    )


def _locator_line(rec: dict, sheet_kind: str) -> str:
    """Known Postgres fields that help find the row. The sheet still wins."""
    if isinstance(rec, str):
        return rec
    bits = [str(rec.get("name") or "").strip()]
    if rec.get("address"):
        bits.append(f"service address: {rec['address']}")
    if rec.get("phone"):
        bits.append(f"phone: {rec['phone']}")
    if rec.get("email"):
        bits.append(f"email: {rec['email']}")
    elif rec.get("prefer_mail"):
        bits.append("billed by regular mail")
    kind = (sheet_kind or "work").lower()
    if kind in ("work", "work_completed"):
        bits.append("work dates are not on file — read them from the sheet")
    notes = _notes_without_money(str(rec.get("billing_notes") or ""))
    if notes:
        bits.append(f"notes: {notes[:90]}")
    return " — ".join(bits)


_MONEY_TEXT = re.compile(r"\$\s*\d+(?:\.\d+)?|\b\d+\.\d{2}\b")


def _notes_without_money(notes: str) -> str:
    cleaned = _MONEY_TEXT.sub("", notes or "")
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;|/])", r"\1", cleaned)
    return cleaned.strip(" |;-")
