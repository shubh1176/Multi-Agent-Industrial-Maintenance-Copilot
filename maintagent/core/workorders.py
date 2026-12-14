"""Work-order lifecycle: draft (by agent) → approve/reject (supervisor) → close (records learning)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from maintagent.core import db, memory
from maintagent.core.llm import LLM
from maintagent.core.security import append_audit


class WorkOrderError(ValueError):
    pass


def draft_from_session(conn: sqlite3.Connection, session_id: int, user: dict) -> int:
    s = db.row(conn, "SELECT * FROM chat_session WHERE id = ?", (session_id,))
    state = db.jload(s["state"], {})
    d = state.get("diag", {})
    concl = d.get("conclusion")
    if not concl or not s["asset_id"]:
        raise WorkOrderError("No diagnosis in this session yet.")
    asset = db.row(conn, "SELECT * FROM asset WHERE id = ?", (s["asset_id"],))
    parts = concl.get("parts", [])
    est = 1.5 + 0.75 * len(parts) + (1.0 if "replace" in (concl["action"] or "").lower() else 0)
    wid = db.insert(conn, "work_order", {
        "asset_id": asset["id"], "title": f"{asset['tag']}: {d['symptom']}", "kind": "repair",
        "fault_text": d.get("description") or d["symptom"],
        "diagnosis": f"{concl['cause']} (p={concl['p']})",
        "steps": [{"text": concl["action"], "page": concl["page"], "manual_id": d["manual_id"]}],
        "parts": parts, "est_hours": round(est, 1), "priority": 1 if asset["status"] == "down" else 2,
        "status": "draft", "created_by": user["id"], "session_id": session_id,
    })
    if asset["status"] == "ready":
        db.update(conn, "asset", asset["id"], {"status": "maintenance"})
    append_audit(conn, user["username"], "work_order.draft", f"work_order:{wid}", {"session": session_id, "asset": asset["tag"]})
    return wid


def draft_controlled_exchange(conn: sqlite3.Connection, donor_asset_id: int, recipient_asset_id: int, part: dict, user: dict) -> int:
    donor = db.row(conn, "SELECT * FROM asset WHERE id = ?", (donor_asset_id,))
    rec = db.row(conn, "SELECT * FROM asset WHERE id = ?", (recipient_asset_id,))
    if donor["status"] != "down":
        raise WorkOrderError("Controlled exchange only from units that are already down.")
    wid = db.insert(conn, "work_order", {
        "asset_id": donor_asset_id, "title": f"Controlled exchange: {part.get('name')} {donor['tag']} → {rec['tag']}",
        "kind": "controlled_exchange", "parts": [part], "est_hours": 2, "priority": 1, "status": "draft", "created_by": user["id"],
    })
    append_audit(conn, user["username"], "work_order.draft_exchange", f"work_order:{wid}", {"donor": donor["tag"], "recipient": rec["tag"]})
    return wid


def decide(conn: sqlite3.Connection, wo_id: int, user: dict, approve: bool, note: str = "", assignee_id: int | None = None) -> None:
    wo = db.row(conn, "SELECT * FROM work_order WHERE id = ?", (wo_id,))
    if not wo or wo["status"] != "draft":
        raise WorkOrderError("Only draft work orders can be approved or rejected.")
    db.update(conn, "work_order", wo_id, {"status": "approved" if approve else "rejected", "approved_by": user["id"],
                                          **({"assignee_id": assignee_id} if assignee_id else {})})
    append_audit(conn, user["username"], "work_order.approve" if approve else "work_order.reject", f"work_order:{wo_id}", {"note": note})


def close(conn: sqlite3.Connection, llm: LLM | None, wo_id: int, user: dict, root_cause: str, fixed: bool = True,
          fix: str | None = None, usage_hours: float | None = None, attributes: dict | None = None) -> None:
    """Close a job. The confirmed root cause becomes case memory and fleet history."""
    wo = db.row(conn, "SELECT * FROM work_order WHERE id = ?", (wo_id,))
    if not wo or wo["status"] not in ("approved", "in_progress"):
        raise WorkOrderError("Only approved work orders can be closed.")
    asset = db.row(conn, "SELECT * FROM asset WHERE id = ?", (wo["asset_id"],))
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    db.update(conn, "work_order", wo_id, {"status": "closed", "root_cause": root_cause, "closed_at": now})
    for p in db.jload(wo["parts"], []):
        if p.get("inventory_id") and p.get("in_stock"):
            conn.execute("UPDATE inventory_item SET qty = MAX(0, qty - ?) WHERE id = ?", (int(p.get("qty_used", 1)), p["inventory_id"]))
    hours = usage_hours if usage_hours is not None else asset["usage_hours"]
    db.insert(conn, "fault_event", {"asset_id": asset["id"], "occurred_at": wo["created_at"], "usage_hours": hours,
                                    "usage_km": asset["usage_km"], "symptom": wo["fault_text"] or wo["title"],
                                    "root_cause": root_cause, "attributes": attributes or {}})
    memory.add_case(conn, llm, asset["model_id"], wo["fault_text"] or wo["title"], root_cause,
                    fix or "; ".join(s["text"] for s in db.jload(wo["steps"], [])), "fixed" if fixed else "not_fixed", wo_id)
    if fixed and wo["kind"] == "repair":
        open_other = db.row(conn, "SELECT COUNT(*) n FROM work_order WHERE asset_id = ? AND id != ? AND status IN ('draft','approved','in_progress')",
                            (asset["id"], wo_id))["n"]
        if not open_other:
            db.update(conn, "asset", asset["id"], {"status": "ready"})
    append_audit(conn, user["username"], "work_order.close", f"work_order:{wo_id}", {"root_cause": root_cause, "fixed": fixed})
