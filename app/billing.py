"""PDF bills + tax table."""

from __future__ import annotations

import io
import re
from collections import defaultdict
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.pdfgen import canvas

from . import config, storage

_MONEY = Decimal("0.01")
_TAX_RATE = Decimal(str(config.CT_SALES_TAX_RATE))
_THANKS = (
    "Thank you for your business. I look forward to continuing my work with you. "
    "Let me know if you have any questions or anything else I can help you with. "
    "Please make the checks payable to Nick's Lawn Care LLC."
)
_MOW = re.compile(r"(?i)^mow(?:ing)?(?:\s+(\d{1,2}))?$")
_HEDGE = re.compile(r"(?i)^hedg(?:e|ing)(?:\s+(\d{1,2}))?$")
_NOTE_DAY = re.compile(r"(?i)^(\d{1,2})h?$")
_PRIOR_NOTE = re.compile(
    r"(?i)^prior(?P<taxed>-taxed)?:(?P<month>\d{4}-\d{2})(?::(?P<day>\d{1,2}))?$",
)
_EMAIL = re.compile(r"[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}", re.IGNORECASE)


def _money(amount) -> Decimal:
    return Decimal(str(amount or 0)).quantize(_MONEY, rounding=ROUND_HALF_UP)


def _money_label(amount: Decimal) -> str:
    if amount == amount.to_integral():
        return f"${int(amount)}"
    return f"${amount:.2f}"


def _ordinal(day: int) -> str:
    if 10 <= day % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"{day}{suffix}"


def _first_name(name: str) -> str:
    """Given name only. Roster rows are stored LAST, First."""
    raw = " ".join(str(name or "").split())
    if not raw:
        return "Customer"
    if "," in raw:
        given = raw.split(",", 1)[1].strip()
    else:
        parts = raw.split()
        if len(parts) >= 2 and parts[0].isupper():
            given = parts[-1]
        else:
            given = raw
    parts = [part for part in given.split() if part not in {"&", "and"}]
    word = parts[0] if parts else ""
    if not word:
        return "Customer"
    if word.isupper():
        word = word.title()
    return word


def work_month_ym(today: date | None = None) -> str:
    """YYYY-MM of the work being billed today.

    Invoices go out on the first of the following month, so on November 1 the
    billing month is October.
    """
    today = today or date.today()
    if today.month == 1:
        return f"{today.year - 1}-12"
    return f"{today.year}-{today.month - 1:02d}"


def _invoice_when(month: str) -> tuple[str, str, int]:
    """Letter date, work-month name, and work-month number.

    A YYYY-MM month is billed on the first of the next month. Any other label,
    such as a test month, uses today's date and that label as the period.
    """
    raw = str(month or "").strip()
    parts = raw.split("-", 1)
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        year, mon = int(parts[0]), int(parts[1])
        if 1 <= mon <= 12:
            work = date(year, mon, 1)
            if mon == 12:
                issued = date(year + 1, 1, 1)
            else:
                issued = date(year, mon + 1, 1)
            letter = f"{issued.strftime('%B')} {_ordinal(issued.day)}, {issued.year}"
            return letter, work.strftime("%B"), mon
    today = date.today()
    letter = f"{today.strftime('%B')} {_ordinal(today.day)}, {today.year}"
    label = raw.replace("_", " ") or "this period"
    return letter, label, 0


def invoice_sentence(month: str, custom: str | None = None) -> str:
    """The line under Dear. A saved sentence replaces the month line."""
    text = _letter_text(custom)
    if text:
        return text
    _letter, work_month, _month_num = _invoice_when(month)
    return f"Below is the invoice for any work done in {work_month}."


def default_greeting(client_name: str) -> str:
    return f"Dear {_first_name(client_name)},"


def default_closing() -> str:
    return _THANKS


def default_signoff() -> str:
    return f"With regards,\n{config.INVOICE_SIGNOFF}"


def _letter_text(value: str | None) -> str:
    return "\n".join(str(value or "").replace("\r\n", "\n").replace("\r", "\n").splitlines()).strip()


def letter_or_default(custom: str | None, default: str) -> str:
    text = _letter_text(custom)
    return text or default


def stored_letter(custom: str | None, default: str) -> str | None:
    """None when the editor still has the usual wording, so a later default can change."""
    text = _letter_text(custom)
    if not text or text == _letter_text(default):
        return None
    return text


def _service(line: dict) -> tuple[str, int | None]:
    """Job name and day-of-month for one stored work row."""
    desc = str(line.get("description") or "").strip()
    note = str(line.get("day_or_note") or "").strip()
    day = None
    noted = _NOTE_DAY.fullmatch(note)
    if noted:
        day = int(noted.group(1))
    mow = _MOW.fullmatch(desc)
    if mow:
        return "Mowing", day if day is not None else (int(mow.group(1)) if mow.group(1) else None)
    hedge = _HEDGE.fullmatch(desc)
    if hedge:
        return "Hedging", day if day is not None else (int(hedge.group(1)) if hedge.group(1) else None)
    return desc, day


def line_role(line: dict) -> tuple[str, str, str]:
    """visit, discount, prior, or prior_taxed, plus prior month and optional day."""
    note = str(line.get("day_or_note") or "").strip()
    desc = str(line.get("description") or "").strip()
    if note.lower() == "discount" or desc.lower().startswith("discount"):
        return "discount", "", ""
    prior = _PRIOR_NOTE.match(note)
    if prior:
        role = "prior_taxed" if prior.group("taxed") else "prior"
        return role, (prior.group("month") or "").strip(), (prior.group("day") or "").strip()
    kind = str(line.get("kind") or "").strip()
    if kind in {"discount", "prior", "prior_taxed"}:
        return kind, str(line.get("prior_month") or "").strip(), str(line.get("date") or "").strip()
    return "visit", "", ""


def _visit_day(line: dict) -> int | None:
    note = str(line.get("day_or_note") or "").strip()
    noted = _NOTE_DAY.fullmatch(note)
    if noted:
        return int(noted.group(1))
    _label, day = _service(line)
    return day


def _line_date(line: dict) -> str:
    note = str(line.get("day_or_note") or "").strip()
    prior = _PRIOR_NOTE.match(note)
    if prior and prior.group("day"):
        return prior.group("day")
    day = _visit_day(line)
    return str(day) if day is not None else ""


def contact_email(row: dict) -> str:
    """Addresses to email. Notes count only when the email field is empty."""
    email = (row.get("email") or "").strip()
    if "@" in email:
        return email
    return ", ".join(_EMAIL.findall(row.get("billing_notes") or ""))


def delivery_channel(row: dict) -> str:
    """A saved choice wins. Otherwise Mail is paper, then email, then SMS, then paper."""
    choice = str(row.get("delivery") or "").strip().lower()
    if choice in {"email", "sms", "mail"}:
        return choice
    if row.get("prefer_mail"):
        return "mail"
    if "@" in contact_email(row):
        return "email"
    if (row.get("phone") or "").strip():
        return "sms"
    return "mail"


def face_bill(row: dict) -> dict:
    """Use this month's name, email, and delivery when the bill has its own."""
    shown = dict(row)
    name = str(shown.get("display_name") or "").strip()
    if name:
        shown["client_name"] = name
    if shown.get("bill_email") is not None:
        shown["email"] = shown.get("bill_email") or ""
    choice = str(shown.get("bill_delivery") or "").strip().lower()
    if choice in {"email", "sms", "mail"}:
        shown["delivery"] = choice
    return shown


def compile_invoice_lines(lines: list[dict], month: str) -> list[dict]:
    """Group visits into Date / Description / Price rows, then sales tax and total.

    Every mowing day in the month shares one row. Every hedge day shares one row.
    A written job keeps its name. A discount reduces the taxable subtotal and has
    no date. A previous-month total is taxed with this month unless it is marked
    as already including sales tax, in which case it is added after the tax.
    """
    _letter, _work_name, month_num = _invoice_when(month)
    groups: list[dict] = []
    index: dict[str, dict] = {}
    prior_items: list[dict] = []
    prior_visits: dict[tuple[str, str, str], dict] = {}
    for line in lines:
        role, prior_month, prior_day = line_role(line)
        label, day = _service(line)
        note = str(line.get("day_or_note") or "").strip()
        loose = _parse_editor_dates(note, month)
        if role == "visit" and loose and label not in {"Mowing", "Hedging"}:
            if len(loose) == 1:
                visit_month, visit_day, _hedge = loose[0]
                if visit_month != month:
                    role = "prior"
                    prior_month = visit_month
                    prior_day = str(visit_day)
                else:
                    day = visit_day
        if not label:
            continue
        if label.lower() in {"sales tax", "total"}:
            continue
        if role in {"prior", "prior_taxed"} and prior_day and label in {"Mowing", "Hedging"}:
            key = (prior_month, label, role)
            bucket = prior_visits.setdefault(
                key,
                {
                    "days": [],
                    "amount": Decimal("0"),
                    "role": role,
                    "prior_month": prior_month,
                    "description": label,
                },
            )
            bucket["days"].append(int(prior_day))
            bucket["amount"] += _money(line.get("amount"))
            continue
        if role in {"prior", "prior_taxed"} and prior_day:
            prior_num = int(prior_month.split("-")[1]) if prior_month and "-" in prior_month else None
            dates = f"{prior_num}/{prior_day}" if prior_num else prior_day
            prior_items.append({
                "date": dates,
                "description": label,
                "amount": _money(line.get("amount")),
                "role": role,
                "prior_month": prior_month,
            })
            continue
        key = f"{role}:{label.casefold()}"
        row = index.get(key)
        if row is None:
            row = {"description": label, "days": [], "amount": Decimal("0"), "role": role, "unit": None}
            index[key] = row
            groups.append(row)
        if role == "visit" and day is not None and 1 <= day <= 31 and day not in row["days"]:
            row["days"].append(day)
        piece = _money(line.get("amount"))
        if piece == 0 and label == "Mowing" and line.get("mow_price") not in (None, ""):
            piece = _money(line.get("mow_price"))
            row["unit"] = piece
        elif piece == 0 and label == "Hedging" and line.get("hedge_price") not in (None, ""):
            piece = _money(line.get("hedge_price"))
            row["unit"] = piece
        elif label == "Mowing" and line.get("mow_price") not in (None, ""):
            row["unit"] = _money(line.get("mow_price"))
        elif label == "Hedging" and line.get("hedge_price") not in (None, ""):
            row["unit"] = _money(line.get("hedge_price"))
        row["amount"] += piece
    table = []
    taxable = Decimal("0")
    after_tax = Decimal("0")
    taxed_rows = []
    for row in groups:
        amount = row["amount"].quantize(_MONEY, rounding=ROUND_HALF_UP)
        if (
            row.get("unit") is not None
            and row["days"]
            and row["description"] in {"Mowing", "Hedging"}
            and amount == 0
        ):
            amount = (row["unit"] * len(row["days"])).quantize(_MONEY, rounding=ROUND_HALF_UP)
        if row["role"] == "discount":
            amount = -abs(amount)
        days = sorted(row["days"])
        if row["role"] == "visit" and days:
            if month_num:
                dates = ", ".join(f"{month_num}/{day}" for day in days)
            else:
                dates = ", ".join(str(day) for day in days)
        else:
            dates = ""
        printed = {
            "date": dates,
            "description": row["description"],
            "amount": amount,
            "kind": row["role"],
            "prior_month": "",
        }
        if row["role"] == "prior_taxed":
            taxed_rows.append(printed)
            after_tax += amount
        else:
            table.append(printed)
            taxable += amount
    for bucket in prior_visits.values():
        prior_num = (
            int(bucket["prior_month"].split("-")[1])
            if bucket.get("prior_month") and "-" in bucket["prior_month"]
            else None
        )
        days = sorted(set(bucket["days"]))
        dates = ", ".join(f"{prior_num}/{day}" for day in days) if prior_num else ", ".join(str(day) for day in days)
        prior_items.append({
            "date": dates,
            "description": bucket["description"],
            "amount": bucket["amount"].quantize(_MONEY, rounding=ROUND_HALF_UP),
            "role": bucket["role"],
            "prior_month": bucket.get("prior_month") or "",
        })
    for item in prior_items:
        printed = {
            "date": item["date"],
            "description": item["description"],
            "amount": item["amount"],
            "kind": item["role"],
            "prior_month": item.get("prior_month") or "",
        }
        if item["role"] == "prior_taxed":
            taxed_rows.append(printed)
            after_tax += printed["amount"]
        else:
            table.append(printed)
            taxable += printed["amount"]
    tax = (taxable * _TAX_RATE).quantize(_MONEY, rounding=ROUND_HALF_UP)
    total = (taxable + tax + after_tax).quantize(_MONEY, rounding=ROUND_HALF_UP)
    table.append({"date": "", "description": "Sales tax", "amount": tax})
    table.extend(taxed_rows)
    table.append({"date": "", "description": "Total", "amount": total})
    return table


def _wrap(text: str, font: str, size: float, width: float) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = word if not current else f"{current} {word}"
        if stringWidth(trial, font, size) <= width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def build_pdf_bytes(*, company: str, client_name: str, address: str, month: str,
                    lines: list[dict], email: str = "", intro: str | None = None,
                    greeting: str | None = None, closing: str | None = None,
                    signoff: str | None = None) -> bytes:
    del company, address, email
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    page_w, page_h = letter
    left = 0.75 * inch
    right = page_w - 0.75 * inch
    width = right - left
    rows = compile_invoice_lines(lines, month)
    letter_date, _work_month, _month_num = _invoice_when(month)

    cell = ParagraphStyle(
        "invCell", fontName="Times-Roman", fontSize=11, leading=14,
        alignment=TA_LEFT, textColor=colors.black,
    )
    cell_center = ParagraphStyle("invCenter", parent=cell, alignment=TA_CENTER)
    cell_right = ParagraphStyle("invRight", parent=cell, alignment=TA_RIGHT)
    data = [[
        Paragraph("Date", cell_center),
        Paragraph("Description", cell_center),
        Paragraph("Price", cell_center),
    ]]
    for row in rows:
        data.append([
            Paragraph(escape(row["date"]), cell),
            Paragraph(escape(row["description"]), cell),
            Paragraph(escape(_money_label(row["amount"])), cell_right),
        ])
    table = Table(data, colWidths=[width * 0.34, width * 0.46, width * 0.20])
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.8, colors.black),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
    ]))
    _tw, table_h = table.wrap(width, page_h)

    def footer() -> None:
        c.setFillColor(colors.black)
        c.setFont("Times-Italic", 11)
        y = 0.95 * inch
        for line in (config.SERVICE_LINE, config.TAX_REGISTRATION):
            c.drawCentredString(page_w / 2, y, line)
            y -= 14
        y -= 8
        c.drawCentredString(page_w / 2, y, config.INSURED_LINE)

    def letterhead(y: float) -> float:
        c.setFillColor(colors.black)
        c.setFont("Times-Roman", 12)
        for line in (
            config.OWNER_NAME,
            config.COMPANY_NAME,
            config.COMPANY_ADDRESS,
            f"{config.COMPANY_PHONE}  {config.COMPANY_EMAIL}",
        ):
            c.drawCentredString(page_w / 2, y, line)
            y -= 15
        return y - 22

    y = letterhead(page_h - 0.7 * inch)
    c.setFont("Times-Roman", 12)
    c.drawString(left, y, letter_date)
    y -= 22

    def draw_text(text: str, y_pos: float, *, center: bool, width_limit: float) -> float:
        c.setFont("Times-Roman", 12)
        paragraphs = str(text).splitlines() or [""]
        for para in paragraphs:
            wrapped = _wrap(para, "Times-Roman", 12, width_limit) if para.strip() else [""]
            for line in wrapped:
                if center and line:
                    c.drawCentredString(page_w / 2, y_pos, line)
                else:
                    c.drawString(left, y_pos, line)
                y_pos -= 16
        return y_pos

    y = draw_text(letter_or_default(greeting, default_greeting(client_name)), y, center=False, width_limit=width)
    y -= 4
    y = draw_text(invoice_sentence(month, intro), y, center=False, width_limit=width)
    y -= 6
    table.drawOn(c, left, y - table_h)
    y = y - table_h - 28
    y = draw_text(letter_or_default(closing, default_closing()), y, center=True, width_limit=width * 0.92)
    y -= 8
    draw_text(letter_or_default(signoff, default_signoff()), y, center=False, width_limit=width)
    footer()
    c.showPage()
    c.save()
    return buf.getvalue()


def _reprice_visits(conn, lines: list[dict]) -> list[dict]:
    """Fill in mowing/hedging prices only when a visit line is still $0."""
    from . import db

    seen: set[tuple[str, int]] = set()
    kept: list[dict] = []
    for line in lines:
        role, _prior, _prior_day = line_role(line)
        if role != "visit":
            kept.append(line)
            continue
        label, day = _service(line)
        if label in {"Mowing", "Hedging"} and day is not None:
            key = (label, day)
            if key in seen:
                if line.get("id"):
                    db.delete_work_item(conn, int(line["id"]))
                continue
            seen.add(key)
        stored = float(line.get("amount") or 0)
        price = None
        if label == "Mowing":
            price = line.get("mow_price")
        elif label == "Hedging":
            price = line.get("hedge_price")
        if price is not None and stored == 0 and line.get("id"):
            amount = float(price)
            db.update_work_item(
                conn, int(line["id"]), description=line.get("description") or label, amount=amount,
            )
            line["amount"] = amount
        kept.append(line)
    return kept


def restore_job_dates(conn, month: str) -> None:
    """Put the day written next to a custom job back on that line.

    Review used to split that day into its own mowing mark. The job then had
    no date, and the PDF date column was blank.
    """
    import json

    from ocr.work_marks import parse_work_marks

    from . import db
    from .knowledge import _client_key, _work_text, extract_rows, filing_client

    work = [dict(row) for row in db.work_for_month(conn, month)]
    job_ids = sorted({str(row["source_job_id"]) for row in work if row.get("source_job_id")})
    if not job_ids:
        return
    stored = conn.execute(
        "SELECT id, extract_json FROM upload_jobs WHERE id = ANY(%s)",
        (job_ids,),
    ).fetchall()
    roster = [row for row in db.list_clients(conn) if row.get("on_roster") is not False]
    by_name = {}
    for row in work:
        by_name.setdefault(_client_key(row.get("client_name") or ""), int(row["client_id"]))
    parsed: dict[int, list[dict]] = defaultdict(list)
    for job in stored:
        extract = job["extract_json"]
        if isinstance(extract, str):
            extract = json.loads(extract)
        if not isinstance(extract, dict):
            continue
        for row in extract_rows(extract):
            text = str(row.get("work") or _work_text(row)).strip()
            marks = [mark for mark in parse_work_marks(text) if mark["kind"] != "note"]
            if not marks:
                continue
            chosen = filing_client(row["name"], roster) if roster else None
            cid = int(chosen["id"]) if chosen else by_name.get(_client_key(row["name"]))
            if cid:
                parsed[cid].extend(marks)
    for cid, marks in parsed.items():
        customs = [mark for mark in marks if mark["kind"] == "custom" and mark.get("day")]
        mow_counts: dict[int, int] = defaultdict(int)
        for mark in marks:
            if mark["kind"] == "mow" and mark.get("day"):
                mow_counts[int(mark["day"])] += 1
        items = [row for row in work if int(row["client_id"]) == cid]
        used: set[int] = set()
        for item in items:
            label, _day = _service(item)
            if label in {"Mowing", "Hedging"} or item.get("day_or_note"):
                continue
            note = str(item.get("day_or_note") or "")
            if note.startswith("prior"):
                continue
            desc = str(item.get("description") or "")
            amount = round(float(item.get("amount") or 0), 2)
            for index, mark in enumerate(customs):
                if index in used:
                    continue
                if str(mark["name"]).casefold() != desc.casefold():
                    continue
                if round(float(mark["amount"]), 2) != amount:
                    continue
                db.update_work_item(
                    conn,
                    int(item["id"]),
                    description=desc,
                    amount=item.get("amount"),
                    day_or_note=str(mark["day"]),
                )
                item["day_or_note"] = str(mark["day"])
                used.add(index)
                break
        custom_days = {int(mark["day"]) for mark in customs}
        held: dict[int, list[dict]] = defaultdict(list)
        for item in items:
            label, day = _service(item)
            if label == "Mowing" and day in custom_days:
                held[int(day)].append(item)
        for day, rows in held.items():
            keep = mow_counts.get(day, 0)
            for item in rows[keep:]:
                db.delete_work_item(conn, int(item["id"]))


def _retarget_month_clients(conn, month: str) -> None:
    """Point this month's work at the set-up client when the sheet spelling differs."""
    from . import db
    from .knowledge import client_is_set_up, filing_client

    roster = [row for row in db.list_clients(conn) if row.get("on_roster") is not False]
    names = {}
    for row in db.work_for_month(conn, month):
        names[int(row["client_id"])] = row["client_name"]
    for cid, name in names.items():
        hit = filing_client(name, roster)
        if not hit or int(hit["id"]) == cid:
            continue
        db.reassign_month_client(conn, month, cid, int(hit["id"]))
        current = db.get_client(conn, cid)
        if not current or client_is_set_up(current):
            continue
        if not db.client_has_work(conn, cid):
            db.delete_client(conn, cid)


def generate_month_bills(conn, month: str) -> list[dict]:
    """Create PDFs for each client with work in month; upload to S3; save bill rows.

    Rebuilds sourced work from the newest matching Step 2 sheet first. Old bill
    rows for clients who no longer have work this month are removed so stale
    PDFs (for example October work wrongly dated as November) cannot linger.
    """
    from . import db

    from .knowledge import rebuild_month_from_review

    _retarget_month_clients(conn, month)
    rebuilt = rebuild_month_from_review(conn, month)
    if rebuilt and rebuilt.get("conflicts"):
        raise RuntimeError(
            "The saved Step 2 table has names that are not on the client list. "
            "Open review, finish those names, and Send to datastore."
        )
    rows = db.work_for_month(conn, month)
    by_client: dict[int, list] = defaultdict(list)
    meta: dict[int, dict] = {}
    for r in rows:
        cid = int(r["client_id"])
        by_client[cid].append(dict(r))
        meta[cid] = r
    keep_ids = set(by_client)
    orphan_keys: list[str] = []
    for bill in db.bills_for_month(conn, month):
        cid = int(bill["client_id"])
        if cid in keep_ids:
            continue
        orphan_keys.extend(db.delete_client_month(conn, month, cid))
    out = []
    for cid, lines in by_client.items():
        m = meta[cid]
        lines = _reprice_visits(conn, lines)
        letter = db.bill_letter(conn, month, cid)
        shown = str(letter.get("display_name") or "").strip() or m["client_name"]
        pdf = build_pdf_bytes(
            company=config.COMPANY_NAME,
            client_name=shown,
            address=m.get("address") or "",
            month=month,
            lines=lines,
            email=m.get("email") or "",
            intro=letter.get("cover_note"),
            greeting=letter.get("greeting"),
            closing=letter.get("closing"),
            signoff=letter.get("signoff"),
        )
        key = f"bills/{month}/{cid}_{shown.replace(' ', '_')[:40]}.pdf"
        storage.put_bytes(pdf, key, content_type="application/pdf")
        bid = db.upsert_bill(conn, month=month, client_id=cid, s3_key=key)
        out.append({"bill_id": bid, "client_id": cid, "client_name": shown,
                    "email": m.get("email"), "s3_key": key})
    for key in orphan_keys:
        try:
            storage.delete_key(key)
        except Exception:
            pass
    return out


def get_editable_bill(conn, month: str, client_id: int) -> dict | None:
    from . import db

    client = db.get_client(conn, client_id)
    if not client:
        return None
    lines = db.work_for_client_month(conn, month, client_id)
    bill = db.bill_for_client_month(conn, month, client_id)
    shown_name = client["name"]
    if bill and str(bill.get("display_name") or "").strip():
        shown_name = str(bill.get("display_name")).strip()
    bill_choice = str(bill.get("bill_delivery") or "").strip().lower() if bill else ""
    if bill and bill.get("bill_email") is not None:
        shown_email = bill.get("bill_email") or ""
    else:
        shown_email = client.get("email") or ""
    return {
        "month": month,
        "client_id": client_id,
        "client_name": shown_name,
        "email": shown_email,
        "phone": client.get("phone") or "",
        "address": client.get("address") or "",
        "delivery": bill_choice if bill_choice in {"email", "sms", "mail"} else delivery_channel(client),
        "s3_key": bill["s3_key"] if bill else None,
        "bill_id": bill["id"] if bill else None,
        "greeting": letter_or_default(bill.get("greeting") if bill else None, default_greeting(shown_name)),
        "intro": invoice_sentence(month, bill.get("cover_note") if bill else None),
        "closing": letter_or_default(bill.get("closing") if bill else None, default_closing()),
        "signoff": letter_or_default(bill.get("signoff") if bill else None, default_signoff()),
        "lines": _editable_bill_lines(lines, month),
        "preview": [
            {"date": row["date"], "description": row["description"], "amount": float(row["amount"])}
            for row in compile_invoice_lines(lines, month)
        ],
        "roster_email": client.get("email") or "",
        "roster_phone": client.get("phone") or "",
        "roster_address": client.get("address") or "",
        "roster_delivery": delivery_channel(client),
    }


def _visit_label(desc: str) -> str | None:
    text = str(desc or "").strip()
    if _MOW.fullmatch(text) or re.match(r"(?i)^mowing", text):
        return "Mowing"
    if _HEDGE.fullmatch(text) or re.match(r"(?i)^hedging", text) or text.lower() == "hedging":
        return "Hedging"
    return None


def _parse_editor_dates(raw: str, bill_month: str) -> list[tuple[str, int, bool]]:
    """Split a date cell into (month, day, is_hedge) tuples."""
    _, _, _bill_mon = _invoice_when(bill_month)
    year = int(str(bill_month).split("-")[0])
    out: list[tuple[str, int, bool]] = []
    for part in re.split(r"[,;]+", str(raw or "")):
        piece = part.strip()
        if not piece:
            continue
        is_hedge = piece.lower().endswith("h") and not re.fullmatch(r"\d{1,2}/\d{1,2}h?", piece, re.I)
        piece = piece.rstrip("hH").strip()
        month_day = re.fullmatch(r"(\d{1,2})/(\d{1,2})", piece)
        if month_day:
            mon = int(month_day.group(1))
            day = int(month_day.group(2))
            out.append((f"{year}-{mon:02d}", day, is_hedge))
            continue
        day_only = re.fullmatch(r"(\d{1,2})", piece)
        if day_only:
            out.append((bill_month, int(day_only.group(1)), is_hedge))
    return out


def _split_amount(total: float, count: int) -> list[float]:
    if count <= 0:
        return []
    if count == 1:
        return [float(total)]
    pieces = [round(float(total) / count, 2)] * count
    pieces[-1] = round(float(total) - sum(pieces[:-1]), 2)
    return pieces


def _editable_bill_lines(stored: list[dict], month: str) -> list[dict]:
    """PDF-shaped rows for the bill editor (no tax/total)."""
    out: list[dict] = []
    for row in compile_invoice_lines(stored, month):
        desc = row["description"]
        if desc in {"Sales tax", "Total"}:
            continue
        out.append({
            "description": desc,
            "amount": float(row["amount"]),
            "date": row.get("date") or "",
            "kind": row.get("kind") or "visit",
            "prior_month": row.get("prior_month") or "",
        })
    return out


def _work_items_from_editor_line(ln: dict, bill_month: str) -> list[dict]:
    """Turn one editor row into stored work items."""
    kind = str(ln.get("kind") or "visit").strip()
    desc = str(ln.get("description") or "").strip()
    raw_amt = ln.get("amount")
    try:
        amount = float(raw_amt) if raw_amt is not None and str(raw_amt).strip() != "" else 0.0
    except (TypeError, ValueError):
        amount = 0.0
    if not desc and amount == 0:
        return []
    if desc in {"Sales tax", "Total"}:
        return []

    if kind == "discount" or desc.lower().startswith("discount"):
        return [{"description": desc, "amount": amount, "day_or_note": "discount"}]

    if kind in {"prior", "prior_taxed"}:
        prior_month = str(ln.get("prior_month") or "").strip()
        if not prior_month and desc.startswith("Previous bill ("):
            inner = desc[len("Previous bill (") :]
            if inner.endswith(")"):
                prior_month = inner[:-1].strip()
        taxed = kind == "prior_taxed"
        dates = _parse_editor_dates(str(ln.get("date") or ""), bill_month)
        if dates:
            items = []
            pieces = _split_amount(amount, len(dates))
            for (visit_month, day, _is_hedge), piece in zip(dates, pieces):
                base = f"prior{'-taxed' if taxed else ''}:{visit_month}"
                items.append({
                    "description": desc,
                    "amount": piece,
                    "day_or_note": f"{base}:{day}",
                })
            return items
        base = f"prior{'-taxed' if taxed else ''}:{prior_month}"
        return [{"description": desc, "amount": amount, "day_or_note": base}]

    visit_label = _visit_label(desc)
    dates = _parse_editor_dates(str(ln.get("date") or ""), bill_month)
    if dates:
        pieces = _split_amount(amount, len(dates))
        items = []
        for (visit_month, day, is_hedge), piece in zip(dates, pieces):
            if visit_month != bill_month:
                note = f"prior:{visit_month}:{day}"
            elif is_hedge or visit_label == "Hedging" or re.search(r"(?i)hedg", desc):
                note = f"{day}h"
            else:
                note = str(day)
            item_desc = f"{visit_label} {day}" if visit_label else desc
            items.append({
                "description": item_desc,
                "amount": piece,
                "day_or_note": note,
            })
        return items

    note = _note_for_line(ln, None)
    return [{"description": desc, "amount": amount, "day_or_note": note}]


def _note_for_line(ln: dict, existing: dict | None) -> str | None:
    role, prior_month, prior_day = line_role(ln)
    if str(ln.get("kind") or "").strip():
        role = str(ln.get("kind") or "").strip()
        prior_month = str(ln.get("prior_month") or prior_month).strip()
        prior_day = str(ln.get("date") or prior_day).strip()
    desc = str(ln.get("description") or "").strip()
    date = str(ln.get("date") or prior_day or "").strip().rstrip("hH")
    if role == "discount" or desc.lower().startswith("discount"):
        return "discount"
    if role == "prior_taxed":
        base = f"prior-taxed:{prior_month}"
        return f"{base}:{date}" if date else base
    if role == "prior":
        base = f"prior:{prior_month}"
        return f"{base}:{date}" if date else base
    if date:
        if re.search(r"(?i)hedg", desc):
            return f"{date}h"
        return date
    if existing and existing.get("day_or_note"):
        return existing.get("day_or_note")
    return None


def save_editable_bill(conn, month: str, client_id: int, *, email: str, address: str,
                       lines: list[dict], intro: str | None = None, phone: str | None = None,
                       delivery: str | None = None, greeting: str | None = None,
                       closing: str | None = None, signoff: str | None = None,
                       save_to_client: bool = True) -> dict:
    """Update work lines, regenerate PDF, and optionally update the client list."""
    from . import db

    client = db.get_client(conn, client_id)
    if not client:
        raise ValueError("client not found")
    choice = str(delivery or "").strip().lower()
    if choice not in {"email", "sms", "mail"}:
        choice = delivery_channel(client)
    email_text = str(email or "").strip()
    phone_text = str(phone or "").strip()
    address_text = str(address or "").strip()
    roster_delivery = delivery_channel(client)
    if save_to_client:
        db.update_client_contact(
            conn,
            client_id,
            email=email_text or None,
            address=address_text or None,
            phone=phone_text or None,
            delivery=choice,
            prefer_mail=choice == "mail",
        )

    for row in db.work_for_client_month(conn, month, client_id):
        db.delete_work_item(conn, int(row["id"]))
    for ln in lines:
        for item in _work_items_from_editor_line(ln, month):
            db.add_work_item(
                conn,
                client_id=client_id,
                month=month,
                day_or_note=item.get("day_or_note"),
                description=item["description"],
                amount=item["amount"],
            )

    rows = [dict(r) for r in db.work_for_client_month(conn, month, client_id)]
    client = db.get_client(conn, client_id)
    for row in rows:
        row["mow_price"] = client.get("mow_price")
        row["hedge_price"] = client.get("hedge_price")
    rows = _reprice_visits(conn, rows)
    letter = db.bill_letter(conn, month, client_id)
    shown = str(letter.get("display_name") or "").strip() or client["name"]
    pdf = build_pdf_bytes(
        company=config.COMPANY_NAME,
        client_name=shown,
        address=address_text or client.get("address") or "",
        month=month,
        lines=rows,
        email=email_text or client.get("email") or "",
        intro=intro,
        greeting=greeting,
        closing=closing,
        signoff=signoff,
    )
    key = f"bills/{month}/{client_id}_{shown.replace(' ', '_')[:40]}.pdf"
    storage.put_bytes(pdf, key, content_type="application/pdf")
    bid = db.upsert_bill(conn, month=month, client_id=client_id, s3_key=key)
    db.set_bill_letter(
        conn,
        bid,
        note=stored_letter(intro, invoice_sentence(month)),
        greeting=stored_letter(greeting, default_greeting(shown)),
        closing=stored_letter(closing, default_closing()),
        signoff=stored_letter(signoff, default_signoff()),
    )
    if save_to_client:
        db.set_bill_face(
            conn,
            bid,
            display_name=str(letter.get("display_name") or "").strip() or None,
            bill_email=None,
            bill_delivery=None,
        )
    else:
        roster_email = str(client.get("email") or "").strip()
        db.set_bill_face(
            conn,
            bid,
            display_name=str(letter.get("display_name") or "").strip() or None,
            bill_email=None if email_text == roster_email else email_text,
            bill_delivery=None if choice == roster_delivery else choice,
        )
    return {
        "bill_id": bid,
        "client_id": client_id,
        "client_name": shown,
        "email": client.get("email"),
        "s3_key": key,
        "month": month,
    }


def apply_bill_face(
    conn,
    month: str,
    client_id: int,
    *,
    name: str,
    email: str,
    delivery: str,
    save_to_client: bool,
) -> dict:
    """Rebuild this month's PDF from the list. Keep the client list unless asked."""
    from . import db

    client = db.get_client(conn, client_id)
    if not client:
        raise ValueError("Client was not found")
    bill = db.bill_for_client_month(conn, month, client_id)
    if not bill:
        raise ValueError("There is no bill for this month yet")
    shown = " ".join(str(name or "").split())
    if not shown:
        raise ValueError("Enter a name")
    choice = str(delivery or "").strip().lower()
    if choice not in {"email", "sms", "mail"}:
        raise ValueError("Delivery must be email, SMS, or paper")
    email_text = str(email or "").strip()
    if save_to_client:
        other = db.get_client_by_name(conn, shown)
        if other and int(other["id"]) != int(client_id):
            raise ValueError(f"{shown} is already on the client list")
        db.update_client_contact(
            conn,
            client_id,
            email=email_text or None,
            address=client.get("address"),
            name=shown,
            phone=client.get("phone"),
            delivery=choice,
            prefer_mail=choice == "mail",
        )
        db.set_bill_face(conn, int(bill["id"]), display_name=None, bill_email=None, bill_delivery=None)
    else:
        roster_name = str(client.get("name") or "").strip()
        roster_email = str(client.get("email") or "").strip()
        roster_delivery = delivery_channel(client)
        db.set_bill_face(
            conn,
            int(bill["id"]),
            display_name=None if shown == roster_name else shown,
            bill_email=None if email_text == roster_email else email_text,
            bill_delivery=None if choice == roster_delivery else choice,
        )
    rows = [dict(row) for row in db.work_for_client_month(conn, month, client_id)]
    priced = db.get_client(conn, client_id) or client
    for row in rows:
        row["mow_price"] = priced.get("mow_price")
        row["hedge_price"] = priced.get("hedge_price")
    letter = db.bill_letter(conn, month, client_id)
    greeting = letter.get("greeting")
    if not _letter_text(greeting) or _letter_text(greeting) == _letter_text(default_greeting(client.get("name") or "")):
        greeting = None
        db.set_bill_letter(
            conn,
            int(bill["id"]),
            note=letter.get("cover_note"),
            greeting=None,
            closing=letter.get("closing"),
            signoff=letter.get("signoff"),
        )
    pdf = build_pdf_bytes(
        company=config.COMPANY_NAME,
        client_name=shown,
        address=priced.get("address") or "",
        month=month,
        lines=rows,
        email=email_text,
        intro=letter.get("cover_note"),
        greeting=greeting,
        closing=letter.get("closing"),
        signoff=letter.get("signoff"),
    )
    key = f"bills/{month}/{client_id}_{shown.replace(' ', '_')[:40]}.pdf"
    storage.put_bytes(pdf, key, content_type="application/pdf")
    bid = db.upsert_bill(conn, month=month, client_id=client_id, s3_key=key)
    return {
        "bill_id": bid,
        "client_id": client_id,
        "client_name": shown,
        "email": email_text,
        "delivery": choice,
        "s3_key": key,
        "month": month,
        "saved_to_client": bool(save_to_client),
    }


def tax_table_tsv(conn, month: str) -> str:
    from . import db

    rows = db.work_for_month(conn, month)
    lines = ["client\tdescription\tamount\tmonth"]
    for r in rows:
        amount = r.get("amount")
        shown = "" if amount is None else amount
        lines.append(
            f"{r['client_name']}\t{r.get('description') or ''}\t{shown}\t{month}"
        )
    return "\n".join(lines) + "\n"


def tax_client_figures(lines: list[dict]) -> dict:
    """This month's revenue, earlier unpaid balances, and the sales tax on the bill.

    Revenue is this month's work after discounts. An earlier unpaid total is not
    revenue. One that has not been taxed yet is included in this month's sales
    tax. One that already includes tax is added after the tax.
    """
    revenue = Decimal("0")
    prior = Decimal("0")
    prior_taxed = Decimal("0")
    prior_notes: list[str] = []
    prior_taxed_notes: list[str] = []
    for line in lines:
        role, prior_month, _prior_day = line_role(line)
        label, _day = _service(line)
        if not label or label.lower() in {"sales tax", "total"}:
            continue
        amount = _money(line.get("amount"))
        if role == "discount":
            revenue += -abs(amount)
        elif role == "prior":
            prior += amount
            if prior_month:
                prior_notes.append(_month_label(prior_month))
        elif role == "prior_taxed":
            prior_taxed += amount
            if prior_month:
                prior_taxed_notes.append(_month_label(prior_month))
        else:
            revenue += amount
    revenue = revenue.quantize(_MONEY, rounding=ROUND_HALF_UP)
    prior = prior.quantize(_MONEY, rounding=ROUND_HALF_UP)
    prior_taxed = prior_taxed.quantize(_MONEY, rounding=ROUND_HALF_UP)
    tax = ((revenue + prior) * _TAX_RATE).quantize(_MONEY, rounding=ROUND_HALF_UP)
    total = (revenue + prior + tax + prior_taxed).quantize(_MONEY, rounding=ROUND_HALF_UP)
    notes = []
    if prior_notes:
        notes.append(", ".join(prior_notes) + " — taxed with this month")
    if prior_taxed_notes:
        notes.append(", ".join(prior_taxed_notes) + " — tax already included")
    return {
        "revenue": revenue,
        "prior": prior,
        "prior_taxed": prior_taxed,
        "tax": tax,
        "total": total,
        "note": "; ".join(notes),
    }


def _month_label(raw: str) -> str:
    text = str(raw or "").strip()
    parts = text.split("-", 1)
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        year, mon = int(parts[0]), int(parts[1])
        if 1 <= mon <= 12:
            return date(year, mon, 1).strftime("%B %Y")
    return text


def tax_table_xlsx(conn, month: str) -> bytes:
    """Excel workbook: this month's revenue, sales tax, and any earlier unpaid balance."""
    from . import db

    rows = db.work_for_month(conn, month)
    by_client: dict[int, list] = defaultdict(list)
    order: list[int] = []
    names: dict[int, str] = {}
    for row in rows:
        cid = int(row["client_id"])
        if cid not in by_client:
            order.append(cid)
            names[cid] = row["client_name"]
        by_client[cid].append(row)
    figures = [(names[cid], tax_client_figures(by_client[cid])) for cid in order]
    return tax_workbook_bytes(month, figures)


def tax_workbook_bytes(month: str, figures: list[tuple[str, dict]]) -> bytes:
    """Build the tax workbook from per-client figures."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill, Side, Border

    _letter, work_month, _month_num = _invoice_when(month)
    del _letter, _month_num
    year = ""
    parts = str(month or "").split("-", 1)
    if len(parts) == 2 and parts[0].isdigit():
        year = parts[0]
    title = f"Tax table for {work_month} {year}".strip()

    book = Workbook()
    sheet = book.active
    sheet.title = "Tax"
    headers = [
        "Client",
        "This month's revenue",
        "Previous unpaid, taxed this month",
        "Sales tax",
        "Previous unpaid, tax already included",
        "Total billed",
        "Previous unpaid from",
    ]
    sheet.append([title])
    sheet.append([])
    sheet.append(headers)
    header_row = 3
    first_data = 4
    for name, fig in figures:
        sheet.append([
            name,
            float(fig["revenue"]),
            float(fig["prior"]),
            float(fig["tax"]),
            float(fig["prior_taxed"]),
            float(fig["total"]),
            fig["note"],
        ])
    last_data = header_row + len(figures)
    sheet.append([])
    totals = {
        "revenue": sum((fig["revenue"] for _name, fig in figures), Decimal("0")),
        "prior": sum((fig["prior"] for _name, fig in figures), Decimal("0")),
        "tax": sum((fig["tax"] for _name, fig in figures), Decimal("0")),
        "prior_taxed": sum((fig["prior_taxed"] for _name, fig in figures), Decimal("0")),
        "total": sum((fig["total"] for _name, fig in figures), Decimal("0")),
    }
    summary = [
        ("This month's revenue", totals["revenue"]),
        ("Sales tax", totals["tax"]),
        ("Previous unpaid, taxed this month", totals["prior"]),
        ("Previous unpaid, tax already included", totals["prior_taxed"]),
        ("Total billed", totals["total"]),
    ]
    summary_start = last_data + 2
    for label, amount in summary:
        sheet.append([label, float(amount)])
    if totals["prior"] == 0 and totals["prior_taxed"] == 0:
        sheet.append(["No previous unpaid amounts on these bills."])
    else:
        sheet.append(["Previous unpaid amounts are listed above. They are not this month's revenue."])

    money = '"$"#,##0.00'
    thin = Border(
        left=Side(style="thin", color="D0D0D0"),
        right=Side(style="thin", color="D0D0D0"),
        top=Side(style="thin", color="D0D0D0"),
        bottom=Side(style="thin", color="D0D0D0"),
    )
    header_fill = PatternFill("solid", fgColor="1F4E36")
    tax_fill = PatternFill("solid", fgColor="FFF2CC")
    unpaid_fill = PatternFill("solid", fgColor="FCE4D6")
    title_font = Font(name="Calibri", bold=True, size=14)
    head_font = Font(name="Calibri", bold=True, color="FFFFFF")
    sheet["A1"].font = title_font
    sheet.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(headers))
    for col in range(1, len(headers) + 1):
        cell = sheet.cell(header_row, col)
        cell.font = head_font
        cell.fill = header_fill
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    for row in range(first_data, last_data + 1):
        for col in range(1, len(headers) + 1):
            cell = sheet.cell(row, col)
            cell.border = thin
            cell.alignment = Alignment(vertical="center", wrap_text=True)
        for col in (2, 3, 4, 5, 6):
            sheet.cell(row, col).number_format = money
        sheet.cell(row, 4).fill = tax_fill
        if float(sheet.cell(row, 3).value or 0):
            sheet.cell(row, 3).fill = unpaid_fill
            sheet.cell(row, 7).font = Font(name="Calibri", bold=True)
        if float(sheet.cell(row, 5).value or 0):
            sheet.cell(row, 5).fill = unpaid_fill
            sheet.cell(row, 7).font = Font(name="Calibri", bold=True)
    for offset, (label, _amount) in enumerate(summary):
        row = summary_start + offset
        label_cell = sheet.cell(row, 1)
        value_cell = sheet.cell(row, 2)
        label_cell.font = Font(name="Calibri", bold=True)
        value_cell.font = Font(name="Calibri", bold=True)
        value_cell.number_format = money
        if label == "Sales tax":
            label_cell.fill = tax_fill
            value_cell.fill = tax_fill
        if label.startswith("Previous unpaid") and float(value_cell.value or 0):
            label_cell.fill = unpaid_fill
            value_cell.fill = unpaid_fill
    sheet.freeze_panes = "A4"
    sheet.auto_filter.ref = f"A{header_row}:G{last_data if figures else header_row}"
    widths = [34, 24, 34, 16, 40, 16, 46]
    for index, width in enumerate(widths, start=1):
        sheet.column_dimensions[chr(64 + index)].width = width
    sheet.row_dimensions[header_row].height = 32
    buf = io.BytesIO()
    book.save(buf)
    return buf.getvalue()


def _has_email(bill: dict) -> bool:
    return delivery_channel(bill) == "email"


def _bills_for_download(conn, month: str, *, mode: str) -> list[dict]:
    """PDF bills for the month, filtered by delivery mode."""
    from . import db

    bills = db.bills_for_month(conn, month)
    if mode == "mailing_only":
        bills = [b for b in bills if delivery_channel(b) == "mail"]
    elif mode == "sms_only":
        bills = [b for b in bills if delivery_channel(b) == "sms"]
    elif mode == "with_email":
        bills = [b for b in bills if delivery_channel(b) == "email"]
    return bills


def merge_bills_pdf(conn, month: str, *, mode: str = "all") -> bytes:
    """One PDF with every matching bill, each on its own page(s)."""
    from pypdf import PdfReader, PdfWriter

    bills = _bills_for_download(conn, month, mode=mode)
    if not bills:
        raise ValueError("No bills match that filter")
    writer = PdfWriter()
    for bill in bills:
        reader = PdfReader(io.BytesIO(storage.get_bytes(bill["s3_key"])))
        for page in reader.pages:
            writer.add_page(page)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def zip_bills(conn, month: str, *, mode: str = "all") -> bytes:
    """Zip PDFs. mode: all | mailing_only (paper) | sms_only | with_email."""
    import zipfile

    bills = _bills_for_download(conn, month, mode=mode)
    if not bills:
        raise ValueError("No bills match that filter")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for b in bills:
            data = storage.get_bytes(b["s3_key"])
            safe = str(b.get("client_name") or "client").replace(" ", "_")
            name = f"{b.get('client_id', '')}_{safe}.pdf"
            zf.writestr(name, data)
    return buf.getvalue()
