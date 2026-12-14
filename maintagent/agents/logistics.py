"""Parts & Logistics agent: parts for a repair, stock, alternatives, controlled exchange, reorders."""

from __future__ import annotations

import re
import sqlite3

from rapidfuzz import fuzz
from rapidfuzz.utils import default_process

from maintagent.agents.base import Ctx, reply
from maintagent.core import db, kg


def parts_for_fault(conn: sqlite3.Connection, fault_id: int, action_text: str = "") -> list[dict]:
    """Parts linked to a fault in the knowledge graph, narrowed to the chosen corrective action."""
    keys = [e["dst"] for e in db.rows(conn, "SELECT dst FROM kg_edge WHERE src = ? AND rel = 'needs_part'", (f"fault:{fault_id}",))]
    man = db.row(conn, "SELECT manual_id FROM fault_entry WHERE id = ?", (fault_id,))
    parts = db.rows(conn, "SELECT * FROM part WHERE manual_id = ?", (man["manual_id"],)) if man else []
    out = []
    for p in parts:
        key = kg.part_key(p["nsn"], p["name"])
        in_action = bool(action_text) and kg.part_mentioned(p["name"], action_text)
        if in_action or (key in keys and not action_text):
            out.append({"nsn": p["nsn"], "part_number": p["part_number"], "name": p["name"], "page": p["page"], "key": key})
    # de-duplicate by key
    return list({p["key"]: p for p in out}.values())[:6]


def _inventory_match(conn: sqlite3.Connection, part: dict) -> dict | None:
    if part.get("nsn"):
        r = db.row(conn, "SELECT * FROM inventory_item WHERE nsn = ?", (part["nsn"],))
        if r:
            return r
    if part.get("part_number"):
        r = db.row(conn, "SELECT * FROM inventory_item WHERE part_number = ?", (part["part_number"],))
        if r:
            return r
    best, score = None, 0
    target = kg.normalize_part_name(part["name"])
    for it in db.rows(conn, "SELECT * FROM inventory_item"):
        s = fuzz.token_set_ratio(target, kg.normalize_part_name(it["name"]), processor=default_process)
        if s > score:
            best, score = it, s
    return best if score >= 90 else None


def swap_candidates(conn: sqlite3.Connection, part: dict, exclude_asset_id: int | None) -> list[dict]:
    """Assets already down for other reasons that carry this part (controlled exchange)."""
    key = part.get("key") or kg.part_key(part.get("nsn"), part["name"])
    manuals = [e["src"].split(":")[1] for e in db.rows(conn, "SELECT src FROM kg_edge WHERE dst = ? AND rel = 'lists_part'", (key,))]
    if not manuals:
        return []
    models = [r["model_id"] for r in db.rows(conn, f"SELECT DISTINCT model_id FROM manual WHERE id IN ({','.join('?' * len(manuals))})",
                                               tuple(int(m) for m in manuals))]
    if not models:
        return []
    return db.rows(conn, f"SELECT id, tag, status, location FROM asset WHERE status = 'down' AND model_id IN ({','.join('?' * len(models))}) "
                         "AND id != ?", (*models, exclude_asset_id or -1))[:3]


def check_stock(conn: sqlite3.Connection, parts: list[dict], exclude_asset_id: int | None = None) -> list[dict]:
    out = []
    for p in parts:
        inv = _inventory_match(conn, p)
        row = {**p, "in_stock": bool(inv and inv["qty"] > 0), "qty": inv["qty"] if inv else 0,
               "location": inv["location"] if inv else None, "lead_time_days": inv["lead_time_days"] if inv else None,
               "inventory_id": inv["id"] if inv else None, "alternatives": [], "swap_from": []}
        if not row["in_stock"]:
            target = kg.normalize_part_name(p["name"])
            row["alternatives"] = [
                {"name": it["name"], "nsn": it["nsn"], "qty": it["qty"], "location": it["location"]}
                for it in db.rows(conn, "SELECT * FROM inventory_item WHERE qty > 0")
                if fuzz.token_set_ratio(target, kg.normalize_part_name(it["name"]), processor=default_process) >= 85 and (not inv or it["id"] != inv["id"])
            ][:3]
            row["swap_from"] = swap_candidates(conn, p, exclude_asset_id)
        out.append(row)
    return out


def reorder_suggestions(conn: sqlite3.Connection) -> list[dict]:
    """Items below minimum, sized by recent usage on closed work orders."""
    usage: dict[int, int] = {}
    for wo in db.rows(conn, "SELECT parts FROM work_order WHERE status = 'closed' AND closed_at >= datetime('now','-90 days')"):
        for p in db.jload(wo["parts"], []):
            if p.get("inventory_id"):
                usage[p["inventory_id"]] = usage.get(p["inventory_id"], 0) + int(p.get("qty_used", 1))
    out = []
    for it in db.rows(conn, "SELECT * FROM inventory_item WHERE qty < min_qty ORDER BY qty - min_qty"):
        used = usage.get(it["id"], 0)
        qty = max(it["min_qty"] * 2 - it["qty"], used)
        out.append({"inventory_item_id": it["id"], "name": it["name"], "nsn": it["nsn"], "qty_on_hand": it["qty"],
                    "min_qty": it["min_qty"], "used_90d": used, "suggested_qty": qty, "lead_time_days": it["lead_time_days"]})
    return out


def handle(ctx: Ctx, text: str) -> dict:
    """Chat questions about parts: where used, stock, alternatives."""
    nsn = re.search(r"\d{4}-\d{2}-\d{3}-\d{4}", text)
    query = nsn.group(0) if nsn else re.sub(r"(?i)\b(do we have|is there|stock|in stock|where|used|which|part|parts|"
                                             r"vehicles?|equipment|use|uses|the|a|an|any|of|for|other|have|we)\b", " ", text).strip(" ?.")
    usage = kg.where_used(ctx.conn, query) if query else {"matches": []}
    lines, data = [], {"where_used": usage, "stock": []}
    for m in usage["matches"][:3]:
        name = (m["names"] or [m["part"]])[0]
        models = ", ".join(x["name"] for x in m["models"]) or "no linked equipment"
        lines.append(f"- **{name}** ({m['part'][5:]}): used by {models}; {len(m['faults'])} troubleshooting entr(y/ies) involve it.")
        stock = check_stock(ctx.conn, [{"nsn": m["part"][5:] if m["part"][5:].count('-') == 3 else None,
                                        "part_number": None, "name": name, "key": m["part"]}],
                            exclude_asset_id=ctx.asset["id"] if ctx.asset else None)
        data["stock"].extend(stock)
        s = stock[0]
        lines.append(f"  Stock: {s['qty']} at {s['location'] or 'n/a'}" if s["in_stock"] else
                     f"  Out of stock (lead time {s['lead_time_days'] or '?'} d). "
                     + (f"Swap candidates: {', '.join(a['tag'] for a in s['swap_from'])} (needs approval)." if s["swap_from"] else ""))
    if not lines:
        return reply("logistics", f"I couldn't find a part matching '{query}' in the loaded manuals.", "answer", data=data)
    return reply("logistics", "\n".join(lines), "answer", data=data)
