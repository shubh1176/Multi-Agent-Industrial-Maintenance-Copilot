"""Build a demo installation: users, equipment, the real public manuals, a synthetic fleet.

    uv run python scripts/seed.py --reset                 # everything (real LLM via Ollama)
    uv run python scripts/seed.py --reset --max-pages 400 # cap pages per manual for a faster run

Fleet data (assets, inventory quantities, fault history, cases) is SYNTHETIC; the manuals
and everything extracted from them are real.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from maintagent.config import get_settings  # noqa: E402
from maintagent.core import db, memory  # noqa: E402
from maintagent.core.llm import get_llm  # noqa: E402
from maintagent.core.security import create_user  # noqa: E402
from maintagent.ingest.pipeline import IngestionAgent, activate_manual, create_manual  # noqa: E402

MANUALS = [
    # (equipment model, category, file, asset prefix, n assets, usage unit/hour rate)
    ("MEP Tactical Quiet Generator Set (TM 9-6115-671-14)", "generator", "TM-9-6115-671-14_generator.pdf", "GEN", 8),
    ("Tactical Truck (TM 9-2320-273-20)", "vehicle", "TM-9-2320-273-20_truck.pdf", "TRK", 10),
    ("Generator Diesel Engine (TM 9-2815-260-24)", "engine", "TM-9-2815-260-24_engine.pdf", "ENG", 4),
    ("Aviation Hydraulic Test Stand (TM 1-4920-446-13&P)", "ground support", "TM-1-4920-446-13P_aviation_gse.pdf", "HTS", 3),
]
LOCATIONS = ["Depot A", "Depot B", "Forward Site 1"]


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--max-pages", type=int, default=None)
    ap.add_argument("--refine-budget", type=int, default=None, help="LLM repairs per manual (default from settings)")
    ap.add_argument("--only", nargs="*", help="asset prefixes to ingest, e.g. GEN ENG")
    args = ap.parse_args()
    rng = random.Random(42)
    s = get_settings()
    if args.reset and s.db_path.exists():
        for suffix in ("", "-wal", "-shm"):
            Path(str(s.db_path) + suffix).unlink(missing_ok=True)
    llm = get_llm()
    log(f"LLM: {llm.name} available={llm.available()}")

    tokens = {}
    with db.session() as conn:
        for name, role, clr, skills, hpd in [
            ("admin", "admin", 3, [], 0), ("sgt_rao", "supervisor", 1, [], 0), ("stores", "stores", 0, [], 0),
            ("tech_ali", "technician", 0, ["engine", "electrical"], 6), ("tech_mehta", "technician", 0, ["engine", "hydraulic"], 6),
            ("tech_singh", "technician", 0, ["vehicle", "engine"], 6), ("tech_das", "technician", 0, ["electrical", "hydraulic"], 6),
        ]:
            _, tokens[name] = create_user(conn, name, role, clr, skills, hpd)
    tok_path = s.data_dir / "tokens.json"
    tok_path.write_text(json.dumps(tokens, indent=2))
    log(f"users created; tokens written to {tok_path} (keep private)")

    for model_name, cat, fname, prefix, n in MANUALS:
        if args.only and prefix not in args.only:
            continue
        with db.session() as conn:
            mid = db.insert(conn, "equipment_model", {"name": model_name, "category": cat, "maker": "US Government (public TM)"})
            man_id, job = create_manual(conn, mid, ROOT / "data" / "manuals_source" / fname, actor="admin")
        t0 = time.time()
        log(f"ingesting {fname} …")
        stats = IngestionAgent(job, llm=llm, max_pages=args.max_pages, refine_budget=args.refine_budget).run()
        log(f"  done in {time.time() - t0:.0f}s: " + ", ".join(f"{k}={v}" for k, v in stats.items() if k != "page_kinds"))
        with db.session() as conn:
            activate_manual(conn, man_id, "admin")
            for i in range(1, n + 1):
                hours = rng.uniform(300, 3000)
                db.insert(conn, "asset", {"model_id": mid, "tag": f"{prefix}-{i:02d}", "serial": f"{prefix[0]}{rng.randint(100000, 999999)}",
                                          "status": "ready", "usage_hours": round(hours), "usage_km": round(hours * 28) if cat == "vehicle" else 0,
                                          "location": rng.choice(LOCATIONS), "last_service_hours": round(hours - rng.uniform(20, 400))})

    with db.session() as conn:
        seed_inventory(conn, rng)
        seed_history(conn, rng, llm)
        seed_open_work(conn, rng)
        n = {t: db.row(conn, f"SELECT COUNT(*) n FROM {t}")["n"] for t in
             ("asset", "fault_entry", "part", "inventory_item", "fault_event", "case_memory", "work_order", "chunk")}
    log(f"seed complete: {n}")


def seed_inventory(conn, rng) -> None:
    parts = db.rows(conn, "SELECT DISTINCT nsn, part_number, name FROM part WHERE nsn IS NOT NULL AND name NOT LIKE 'Item NSN%'")
    rng.shuffle(parts)
    for p in parts[:150]:
        qty = rng.choice([0, 0, 1, 2, 3, 5, 8])
        db.insert(conn, "inventory_item", {"name": p["name"], "nsn": p["nsn"], "part_number": p["part_number"], "qty": qty,
                                           "min_qty": rng.choice([1, 2, 3]), "location": f"Bin {rng.choice('ABCDE')}{rng.randint(1, 40)}",
                                           "lead_time_days": rng.choice([3, 7, 14, 21, 30])})


def seed_history(conn, rng, llm) -> None:
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    assets = db.rows(conn, "SELECT * FROM asset")
    batches = ["FB-2604", "FB-2607", "FB-2609", "FB-2610"]
    for a in assets:
        faults = db.rows(conn, "SELECT f.id, f.symptom FROM fault_entry f JOIN manual m ON m.id = f.manual_id "
                               "WHERE m.model_id = ? AND f.status = 'ok' AND f.confidence >= 0.8", (a["model_id"],))
        if not faults:
            continue
        hours, day = 0.0, 365
        while True:
            hours += rng.weibullvariate(450, 1.6)
            day -= rng.uniform(20, 70)
            if hours >= a["usage_hours"] or day < 25:
                break
            f = rng.choice(faults)
            checks = db.rows(conn, "SELECT check_text, corrective_action FROM fault_check WHERE fault_id = ? ORDER BY seq", (f["id"],))
            real = [c for c in checks if c["check_text"] != "(no test listed)"] or checks
            if not real:
                continue
            c = real[min(int(rng.expovariate(1.2)), len(real) - 1)]  # earlier-listed causes are more common
            when = now - timedelta(days=day)
            db.insert(conn, "fault_event", {"asset_id": a["id"], "occurred_at": when.strftime("%Y-%m-%d %H:%M:%S"),
                                            "usage_hours": round(hours), "symptom": f["symptom"], "root_cause": c["check_text"],
                                            "attributes": {"fuel_batch": rng.choice(batches)}})
            memory.add_case(conn, llm, a["model_id"], f["symptom"], c["check_text"], c["corrective_action"])
    # Hidden pattern for the fleet analyst: 4 trucks lose power within 3 weeks, all fuelled from one batch.
    trucks = db.rows(conn, "SELECT a.* FROM asset a JOIN equipment_model m ON m.id = a.model_id WHERE m.category = 'vehicle' LIMIT 4")
    power = db.row(conn, "SELECT f.symptom FROM fault_entry f JOIN manual m ON m.id = f.manual_id JOIN equipment_model e ON e.id = m.model_id "
                         "WHERE e.category = 'vehicle' AND (lower(f.symptom) LIKE '%loss of power%' OR lower(f.symptom) LIKE '%lacks power%' "
                         "OR lower(f.symptom) LIKE '%low power%' OR lower(f.symptom) LIKE '%power loss%') LIMIT 1")
    symptom = power["symptom"] if power else "Engine lacks power"
    for i, t in enumerate(trucks):
        when = now - timedelta(days=3 + 5 * i)
        db.insert(conn, "fault_event", {"asset_id": t["id"], "occurred_at": when.strftime("%Y-%m-%d %H:%M:%S"),
                                        "usage_hours": t["usage_hours"] - rng.uniform(1, 10), "symptom": symptom,
                                        "attributes": {"fuel_batch": "FB-2611"}})


def seed_open_work(conn, rng) -> None:
    from maintagent.agents.logistics import check_stock, parts_for_fault
    assets = db.rows(conn, "SELECT * FROM asset")
    rng.shuffle(assets)
    sup = db.row(conn, "SELECT id FROM users WHERE role = 'supervisor'")["id"]
    for a in assets[: max(3, len(assets) // 4)]:
        f = db.row(conn, "SELECT f.id, f.symptom FROM fault_entry f JOIN manual m ON m.id = f.manual_id WHERE m.model_id = ? "
                         "AND f.status = 'ok' ORDER BY RANDOM() LIMIT 1", (a["model_id"],))
        if not f:
            continue
        c = db.row(conn, "SELECT * FROM fault_check WHERE fault_id = ? AND corrective_action IS NOT NULL ORDER BY seq LIMIT 1", (f["id"],))
        if not c:
            continue
        parts = check_stock(conn, parts_for_fault(conn, f["id"], c["corrective_action"]), exclude_asset_id=a["id"])
        db.insert(conn, "work_order", {"asset_id": a["id"], "title": f"{a['tag']}: {f['symptom']}", "fault_text": f["symptom"],
                                       "diagnosis": c["check_text"], "steps": [{"text": c["corrective_action"], "page": c["page"]}],
                                       "parts": parts, "est_hours": round(rng.uniform(2, 10), 1), "priority": rng.choice([1, 2, 3]),
                                       "status": rng.choice(["draft", "approved", "approved"]), "approved_by": sup,
                                       "skill": rng.choice(["engine", "electrical", "hydraulic", "vehicle"])})
        db.update(conn, "asset", a["id"], {"status": "down"})


if __name__ == "__main__":
    main()
