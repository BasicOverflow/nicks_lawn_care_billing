#!/usr/bin/env python3
"""Ablate OCR levers separately, then combine winners.

Fair score: only gold rows that have work days. Empty-day gold names are
reported but do not count against client/day recall.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

OUT = ROOT / "bench_results" / "ocr_ablation.json"

# Separate ablations first; combos filled after we see winners.
VARIANTS = [
    {"id": "baseline", "model": "gpt-5.4-mini", "strategy": "full", "max_edge": 4096},
    {"id": "edge_5600", "model": "gpt-5.4-mini", "strategy": "full", "max_edge": 5600},
    {"id": "edge_6000", "model": "gpt-5.4-mini", "strategy": "full", "max_edge": 6000},
    {"id": "names_then_cells", "model": "gpt-5.4-mini", "strategy": "names_then_cells", "max_edge": 4096},
    {"id": "halves", "model": "gpt-5.4-mini", "strategy": "halves", "max_edge": 4096},
    {"id": "gpt54_full", "model": "gpt-5.4", "strategy": "full", "max_edge": 4096},
]


def _norm_name(s: str) -> str:
    s = (s or "").upper()
    s = re.sub(r"[^A-Z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _tokens(name: str) -> list[str]:
    return [t for t in _norm_name(name).split() if len(t) >= 4]


def _names_match(gold: str, pred: str) -> bool:
    if gold == pred:
        return True
    gt, pt = _tokens(gold), _tokens(pred)
    if not gt or not pt or gt[0] != pt[0]:
        return False
    if len(gt) == 1 or len(pt) == 1:
        return len(gt[0]) >= 5
    return len(set(gt) & set(pt)) >= 2


def _day_set(values) -> set[str]:
    out: set[str] = set()
    for value in values:
        for num in re.findall(r"\d+", str(value)):
            out.add(str(int(num)))
    return out


def load_fixture() -> dict:
    idx = json.loads((ROOT / "ground_truth" / "index.json").read_text(encoding="utf-8"))
    for fx in idx["fixtures"]:
        if "work" not in str(fx.get("kind") or "").lower():
            continue
        img = ROOT / fx["image"]
        gold_path = ROOT / fx["gold_file"]
        if img.is_file() and gold_path.is_file():
            return {
                "id": fx["id"],
                "image": img,
                "gold": json.loads(gold_path.read_text(encoding="utf-8")),
            }
    raise SystemExit("no work_completed fixture")


def score_work_rows(extract: dict, gold: dict) -> dict:
    """Score only gold clients that have at least one work day/mark."""
    gold_rows = []
    blank_gold = 0
    for row in gold.get("rows") or []:
        name = _norm_name(row.get("client") or "")
        if not name:
            continue
        days = _day_set(row.get("days") or [])
        if not days:
            blank_gold += 1
            continue
        gold_rows.append({"name": name, "days": days})

    pred_rows = []
    for table in extract.get("tables") or []:
        if not isinstance(table, dict):
            continue
        cols = [str(c).lower() for c in (table.get("columns") or [])]
        name_i = next(
            (i for i, c in enumerate(cols) if "contact" in c or "name" in c or "client" in c),
            0,
        )
        work_i = next(
            (i for i, c in enumerate(cols) if "date" in c or "work" in c or "day" in c),
            -1,
        )
        for row in table.get("rows") or []:
            if not isinstance(row, list) or not row:
                continue
            name = _norm_name(str(row[name_i] if name_i < len(row) else ""))
            if not name:
                continue
            cell = str(row[work_i]) if 0 <= work_i < len(row) else ""
            pred_days = _day_set([cell])
            if not pred_days and not cell.strip():
                continue
            pred_rows.append({"name": name, "days": pred_days})

    used: set[int] = set()
    hit = day_hit = 0
    missing = []
    for grow in gold_rows:
        match = None
        for i, prow in enumerate(pred_rows):
            if i in used:
                continue
            if _names_match(grow["name"], prow["name"]):
                match = prow
                used.add(i)
                break
        if match is None:
            missing.append(grow["name"])
            continue
        hit += 1
        if grow["days"] and grow["days"] <= match["days"]:
            day_hit += 1
    n = len(gold_rows)
    return {
        "work_client_recall": round(hit / n, 4) if n else 0.0,
        "work_day_recall": round(day_hit / n, 4) if n else 0.0,
        "n_work_gold": n,
        "n_blank_gold": blank_gold,
        "n_pred": len(pred_rows),
        "matched_work_clients": hit,
        "matched_work_days": day_hit,
        "missing_clients": missing,
        "title": extract.get("title"),
    }


def run_variant(fx: dict, records: list, variant: dict) -> dict:
    import ocr

    print(
        f"\n=== {variant['id']} model={variant['model']} "
        f"strategy={variant['strategy']} edge={variant['max_edge']} ===",
        flush=True,
    )
    t0 = time.time()
    err = None
    extract = {"title": None, "tables": [], "notes": [], "complete": False}
    try:
        extract = ocr.extract_sheet(
            fx["image"],
            sheet_kind="work",
            knowledge_records=records,
            model_id=variant["model"],
            strategy=variant["strategy"],
            max_edge=variant["max_edge"],
        )
    except Exception as e:
        err = str(e)
        print(f"  ERROR: {err}", flush=True)
    elapsed = round(time.time() - t0, 2)
    sc = score_work_rows(extract, fx["gold"])
    n_rows = sum(
        len(t.get("rows") or [])
        for t in (extract.get("tables") or [])
        if isinstance(t, dict)
    )
    row = {
        **variant,
        "seconds": elapsed,
        "error": err,
        "n_pred_rows": n_rows,
        **sc,
    }
    print(
        f"  -> {elapsed}s work_client={sc['work_client_recall']} "
        f"work_day={sc['work_day_recall']} rows={n_rows} "
        f"missing={len(sc['missing_clients'])}",
        flush=True,
    )
    return row


def pick_combo(results: list[dict]) -> dict:
    """Build a combo from the best separate levers."""
    ok = [r for r in results if not r.get("error")]
    if not ok:
        return {
            "id": "combo_fallback",
            "model": "gpt-5.4-mini",
            "strategy": "names_then_cells",
            "max_edge": 5600,
        }

    def key(r):
        return (
            float(r.get("work_client_recall") or 0),
            float(r.get("work_day_recall") or 0),
            -float(r.get("seconds") or 1e9),
        )

    best_overall = max(ok, key=key)
    by_edge = [r for r in ok if r["id"].startswith("edge_") or r["id"] == "baseline"]
    best_edge = max(by_edge, key=key) if by_edge else best_overall
    baseline = next((r for r in ok if r["id"] == "baseline"), None)
    names = next((r for r in ok if r["id"] == "names_then_cells"), None)
    halves = next((r for r in ok if r["id"] == "halves"), None)
    gpt54 = next((r for r in ok if r["id"] == "gpt54_full"), None)
    base_c = float((baseline or {}).get("work_client_recall") or 0)
    names_c = float((names or {}).get("work_client_recall") or 0)
    halves_c = float((halves or {}).get("work_client_recall") or 0)

    model = "gpt-5.4" if gpt54 and key(gpt54) >= key(best_overall) else best_overall["model"]
    edge = int(best_edge.get("max_edge") or 4096)

    strategy = "full"
    if names and names_c >= base_c:
        strategy = "names_then_cells"
    if halves and halves_c >= max(base_c, names_c):
        strategy = "halves_names" if strategy == "names_then_cells" else "halves"

    return {
        "id": "combo_best",
        "model": model,
        "strategy": strategy,
        "max_edge": edge,
        "from": {
            "best_overall": best_overall["id"],
            "best_edge": best_edge["id"],
            "names": None if not names else names_c,
            "halves": None if not halves else halves_c,
            "gpt54": None if not gpt54 else gpt54.get("work_client_recall"),
        },
    }


def main() -> None:
    import ocr
    from app import db

    if not (os.environ.get("OPENAI_API_KEY") or "").strip():
        raise SystemExit("OPENAI_API_KEY is not set")

    fx = load_fixture()
    ocr.ensure_model()
    with db.connect() as conn:
        records = db.knowledge_records_for_sheet(conn, "work")
    print(f"fixture={fx['id']} knowledge={len(records)}", flush=True)

    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    variants = VARIANTS
    if only:
        variants = [v for v in VARIANTS if v["id"] in only]
        if not variants and only[0] == "combo":
            variants = []

    results = []
    for variant in variants:
        results.append(run_variant(fx, records, variant))

    if not only or "combo" in only or only == []:
        combo = pick_combo(results) if results else {
            "id": "combo_best",
            "model": "gpt-5.4",
            "strategy": "halves_names",
            "max_edge": 5600,
        }
        print(f"\nChosen combo: {combo}", flush=True)
        results.append(run_variant(fx, records, combo))

    payload = {
        "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "fixture": fx["id"],
        "results": results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== SUMMARY (work-row fair score) ===", flush=True)
    for r in results:
        print(
            f"{r['id']:18} client={r.get('work_client_recall')} "
            f"day={r.get('work_day_recall')} s={r.get('seconds')} "
            f"err={r.get('error')}",
            flush=True,
        )
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
