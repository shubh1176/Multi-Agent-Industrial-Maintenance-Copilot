"""Fleet-wide fault patterns: the same symptom on several units, sharing a hidden common factor."""

from __future__ import annotations

import sqlite3
from collections import Counter

from rapidfuzz import fuzz
from rapidfuzz.utils import default_process

from maintagent.core import db


def readiness(conn: sqlite3.Connection) -> dict:
    by_model = db.rows(conn, "SELECT m.name model, a.status, COUNT(*) n FROM asset a JOIN equipment_model m ON m.id = a.model_id "
                             "GROUP BY m.name, a.status")
    totals = Counter()
    models: dict[str, dict] = {}
    for r in by_model:
        totals[r["status"]] += r["n"]
        models.setdefault(r["model"], {"ready": 0, "down": 0, "maintenance": 0})[r["status"]] += r["n"]
    waiting_parts = db.row(conn, "SELECT COUNT(DISTINCT asset_id) n FROM work_order WHERE status IN ('draft','approved','in_progress') "
                                 "AND parts LIKE '%\"in_stock\": false%'")["n"]
    total = sum(totals.values()) or 1
    return {"total": sum(totals.values()), "ready": totals["ready"], "down": totals["down"], "maintenance": totals["maintenance"],
            "readiness_rate": round(totals["ready"] / total, 3), "waiting_parts": waiting_parts, "by_model": models}


def patterns(conn: sqlite3.Connection, days: int = 60, min_assets: int = 3, sim: int = 80) -> list[dict]:
    events = db.rows(conn, "SELECT e.*, a.tag, a.model_id, a.location FROM fault_event e JOIN asset a ON a.id = e.asset_id "
                           "WHERE e.occurred_at >= datetime('now', ?) ORDER BY e.occurred_at", (f"-{days} days",))
    # union-find clustering on symptom similarity within the same equipment model
    parent = list(range(len(events)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(events)):
        for j in range(i + 1, len(events)):
            if events[i]["model_id"] == events[j]["model_id"] and \
                    fuzz.token_set_ratio(events[i]["symptom"].lower(), events[j]["symptom"].lower(), processor=default_process) >= sim:
                parent[find(i)] = find(j)
    groups: dict[int, list[dict]] = {}
    for i, e in enumerate(events):
        groups.setdefault(find(i), []).append(e)

    # baseline attribute frequencies across the whole fleet history, to spot unusual shared factors
    all_events = db.rows(conn, "SELECT e.attributes, a.location FROM fault_event e JOIN asset a ON a.id = e.asset_id")
    base: Counter = Counter()
    for e in all_events:
        attrs = {**db.jload(e["attributes"], {}), "location": e["location"]}
        base.update(f"{k}={v}" for k, v in attrs.items() if v)
    n_all = max(1, len(all_events))

    out = []
    for g in groups.values():
        assets = {e["asset_id"] for e in g}
        if len(assets) < min_assets:
            continue
        share: Counter = Counter()
        for e in g:
            attrs = {**db.jload(e["attributes"], {}), "location": e["location"]}
            share.update({f"{k}={v}" for k, v in attrs.items() if v})
        factors = []
        for kv, c in share.most_common():
            frac = c / len(g)
            lift = frac / max(base[kv] / n_all, 1e-6)
            if frac >= 0.6 and lift >= 1.5:
                factors.append({"factor": kv, "share": round(frac, 2), "lift": round(lift, 1)})
        out.append({
            "symptom": Counter(e["symptom"] for e in g).most_common(1)[0][0],
            "model_id": g[0]["model_id"],
            "events": len(g), "assets": sorted({e["tag"] for e in g}),
            "first": g[0]["occurred_at"], "last": g[-1]["occurred_at"],
            "common_factors": factors[:3],
            "assessment": ("Likely common cause: " + ", ".join(f["factor"] for f in factors[:2])) if factors
            else "Repeated symptom across units; no shared factor found in records.",
        })
    return sorted(out, key=lambda x: (-len(x["common_factors"]), -x["events"]))
