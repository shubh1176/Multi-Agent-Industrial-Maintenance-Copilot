"""Readiness Planner: "I need N units ready by <day>" → an ordered, staffed, parts-aware plan."""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta

from maintagent.analytics.predict import failure_risk
from maintagent.core import db


def readiness_plan(conn: sqlite3.Connection, target_ready: int, horizon_days: int, model_id: int | None = None) -> dict:
    where = "WHERE a.model_id = ?" if model_id else ""
    params = (model_id,) if model_id else ()
    assets = db.rows(conn, f"SELECT a.*, m.name model FROM asset a JOIN equipment_model m ON m.id = a.model_id {where}", params)
    ready = [a for a in assets if a["status"] == "ready"]
    need = max(0, target_ready - len(ready))

    techs = db.rows(conn, "SELECT id, username, skills, hours_per_day FROM users WHERE role = 'technician'")
    free_at = {t["id"]: 0.0 for t in techs}  # hours of work already booked per technician
    capacity = {t["id"]: t["hours_per_day"] * horizon_days for t in techs}

    jobs = []
    for a in assets:
        if a["status"] == "ready":
            continue
        wos = db.rows(conn, "SELECT * FROM work_order WHERE asset_id = ? AND status IN ('draft','approved','in_progress')", (a["id"],))
        if not wos:
            jobs.append({"asset": a, "hours": None, "parts_eta_days": 0, "wos": [], "note": "no diagnosis yet: troubleshoot first"})
            continue
        hours = sum(w["est_hours"] for w in wos)
        eta = 0
        missing = []
        for w in wos:
            for p in db.jload(w["parts"], []):
                if not p.get("in_stock", True):
                    eta = max(eta, p.get("lead_time_days") or 14)
                    missing.append({"name": p.get("name"), "swap_from": [s["tag"] for s in p.get("swap_from", [])]})
        skill = next((w["skill"] for w in wos if w["skill"]), None)
        jobs.append({"asset": a, "hours": hours, "parts_eta_days": eta, "missing": missing, "wos": [w["id"] for w in wos], "skill": skill})

    # quickest-to-ready first: parts available, then fewest hours
    jobs.sort(key=lambda j: (j["hours"] is None, j["parts_eta_days"], j["hours"] or 1e9))
    plan, risks = [], []
    for j in jobs:
        a = j["asset"]
        if j["hours"] is None:
            risks.append(f"{a['tag']}: down with no diagnosis; run guided troubleshooting first.")
            continue
        cands = [t for t in techs if not j.get("skill") or j["skill"] in db.jload(t["skills"], [])] or techs
        if not cands:
            risks.append("No technicians registered.")
            break
        t = min(cands, key=lambda t: free_at[t["id"]])
        start_h = free_at[t["id"]]
        finish_h = start_h + j["hours"]
        finish_day = max(j["parts_eta_days"], int(finish_h // max(t["hours_per_day"], 1)) + 1)
        feasible = finish_day <= horizon_days and finish_h <= capacity[t["id"]]
        entry = {"tag": a["tag"], "model": a["model"], "work_orders": j["wos"], "technician": t["username"],
                 "est_hours": j["hours"], "parts_eta_days": j["parts_eta_days"], "ready_by_day": finish_day,
                 "ready_by": (date.today() + timedelta(days=finish_day)).isoformat(), "feasible": feasible,
                 "counts_toward_target": False}
        if feasible:
            free_at[t["id"]] = finish_h
        else:
            for m in j.get("missing", []):
                if m["swap_from"]:
                    risks.append(f"{a['tag']}: '{m['name']}' could come from {', '.join(m['swap_from'])} (controlled exchange, needs approval).")
        plan.append(entry)
    counted = 0
    for e in plan:
        if e["feasible"] and counted < need:
            e["counts_toward_target"] = True
            counted += 1
    achievable = len(ready) + sum(1 for e in plan if e["feasible"])

    at_risk = [r for r in failure_risk(conn) if r["status"] == "ready" and r["level"] == "high"
               and (not model_id or any(a["id"] == r["asset_id"] for a in ready))]
    for r in at_risk[:5]:
        risks.append(f"{r['tag']} is ready but has high failure risk ({r['risk']:.0%}); inspect before committing it.")
    return {
        "target": target_ready, "horizon_days": horizon_days, "ready_now": len(ready), "needed": need,
        "achievable": achievable, "meets_target": achievable >= target_ready,
        "plan": plan, "risks": risks,
        "summary": ((f"{assets[0]['model']}: " if model_id and assets else "") + f"{len(ready)} ready now; {sum(1 for e in plan if e['feasible'])} more can be ready within {horizon_days} days "
                    f"→ {achievable}/{target_ready} " + ("(target met)." if achievable >= target_ready else "(short of target).")),
    }
