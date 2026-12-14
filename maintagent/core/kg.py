"""Cross-manual knowledge graph.

Nodes: ``model:<id>``, ``manual:<id>``, ``part:<NSN or name>``, ``fault:<id>``.
Edges: model -has_manual-> manual, manual -lists_part-> part, fault -in_manual-> manual,
fault -needs_part-> part.

NSNs are shared across manuals, so the same part node links different equipment models.
That gives multi-hop answers such as "which other vehicles use this failing part?" and
"which faults on other equipment involve the same component?".
"""

from __future__ import annotations

import re
import sqlite3

import networkx as nx
from rapidfuzz import fuzz
from rapidfuzz.utils import default_process

from maintagent.core import db

_STOP = {"assembly", "assy", "kit", "set", "unit", "and", "the", "with", "for", "of", "type"}


def part_key(nsn: str | None, name: str) -> str:
    return f"part:{nsn}" if nsn else f"part:{normalize_part_name(name)}"


def normalize_part_name(name: str) -> str:
    """'FILTER ELEMENT, FLUID' -> 'fluid filter element' (military noun-first naming)."""
    name = re.sub(r"\(.*?\)", "", name).strip().lower()
    if "," in name:
        head, *mods = [x.strip() for x in name.split(",")]
        name = " ".join([*reversed(mods), head])
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", name)).strip()


def part_mentioned(part_name: str, text: str) -> bool:
    norm = normalize_part_name(part_name)
    words = [w for w in norm.split() if len(w) > 2 and w not in _STOP]
    if not words:
        return False
    head = words[-1]  # the noun, e.g. 'filter'
    t = text.lower()
    if not re.search(rf"\b{re.escape(head)}", t):
        return False
    return fuzz.token_set_ratio(" ".join(words), t, processor=default_process) >= 85 or (len(words) == 1)


def rebuild_for_manual(conn: sqlite3.Connection, manual_id: int) -> int:
    conn.execute("DELETE FROM kg_edge WHERE manual_id = ?", (manual_id,))
    man = db.row(conn, "SELECT id, model_id FROM manual WHERE id = ?", (manual_id,))
    if not man:
        return 0
    edges: list[tuple] = [(f"model:{man['model_id']}", f"manual:{manual_id}", "has_manual", manual_id, None)]
    parts = db.rows(conn, "SELECT * FROM part WHERE manual_id = ?", (manual_id,))
    for p in parts:
        edges.append((f"manual:{manual_id}", part_key(p["nsn"], p["name"]), "lists_part", manual_id, p["page"]))
    faults = db.rows(conn, "SELECT id, symptom, page_start FROM fault_entry WHERE manual_id = ? AND status != 'rejected'", (manual_id,))
    for f in faults:
        edges.append((f"fault:{f['id']}", f"manual:{manual_id}", "in_manual", manual_id, f["page_start"]))
        checks = db.rows(conn, "SELECT check_text, corrective_action FROM fault_check WHERE fault_id = ?", (f["id"],))
        text = " ".join(f"{c['check_text']} {c['corrective_action'] or ''}" for c in checks)
        for p in parts:
            if part_mentioned(p["name"], text):
                edges.append((f"fault:{f['id']}", part_key(p["nsn"], p["name"]), "needs_part", manual_id, f["page_start"]))
    conn.executemany("INSERT INTO kg_edge (src, dst, rel, manual_id, page) VALUES (?,?,?,?,?)", edges)
    return len(edges)


def load_graph(conn: sqlite3.Connection) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for e in conn.execute("SELECT src, dst, rel, manual_id, page FROM kg_edge"):
        g.add_edge(e["src"], e["dst"], rel=e["rel"], manual_id=e["manual_id"], page=e["page"])
    return g


def _part_nodes(conn: sqlite3.Connection, query: str) -> list[str]:
    q = query.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{3}-\d{4}", q):
        return [f"part:{q}"]
    hits = db.rows(conn, "SELECT nsn, name FROM part")
    scored = sorted(
        ((fuzz.token_set_ratio(normalize_part_name(h["name"]), normalize_part_name(q), processor=default_process), part_key(h["nsn"], h["name"])) for h in hits),
        reverse=True,
    )
    return list(dict.fromkeys(k for s, k in scored if s >= 80))[:5]


def where_used(conn: sqlite3.Connection, query: str) -> dict:
    """Which equipment models, assets and faults involve a part (by NSN or name)."""
    g = load_graph(conn)
    results = []
    for node in _part_nodes(conn, query):
        if node not in g:
            continue
        manuals = {u for u, _, d in g.in_edges(node, data=True) if d["rel"] == "lists_part"}
        faults = {u for u, _, d in g.in_edges(node, data=True) if d["rel"] == "needs_part"}
        model_ids = {int(u.split(":")[1]) for m in manuals for u, _, d in g.in_edges(m, data=True) if d["rel"] == "has_manual"}
        names = sorted({p["name"] for p in db.rows(conn, "SELECT nsn, name FROM part") if part_key(p["nsn"], p["name"]) == node})
        models = db.rows(conn, f"SELECT id, name FROM equipment_model WHERE id IN ({','.join('?' * len(model_ids)) or 'NULL'})", tuple(model_ids))
        assets = db.rows(conn, f"SELECT tag, status, model_id FROM asset WHERE model_id IN ({','.join('?' * len(model_ids)) or 'NULL'})", tuple(model_ids))
        fault_rows = db.rows(conn, f"SELECT f.id, f.symptom, f.page_start, m.title FROM fault_entry f JOIN manual m ON m.id = f.manual_id WHERE f.id IN ({','.join('?' * len(faults)) or 'NULL'})",
                             tuple(int(f.split(':')[1]) for f in faults))
        results.append({
            "part": node,
            "names": names[:5],
            "models": models,
            "assets": assets,
            "faults": fault_rows,
            "shared_across_models": len(models) > 1,
        })
    return {"query": query, "matches": results}


def related_faults(conn: sqlite3.Connection, fault_id: int) -> list[dict]:
    """Faults (possibly on other equipment) that involve the same parts as this one."""
    g = load_graph(conn)
    node = f"fault:{fault_id}"
    if node not in g:
        return []
    out: dict[int, dict] = {}
    for _, part, d in g.out_edges(node, data=True):
        if d["rel"] != "needs_part":
            continue
        for other, _, d2 in g.in_edges(part, data=True):
            if d2["rel"] == "needs_part" and other != node:
                fid = int(other.split(":")[1])
                out.setdefault(fid, {"fault_id": fid, "shared_parts": []})["shared_parts"].append(part)
    if not out:
        return []
    rows = db.rows(conn, f"SELECT f.id, f.symptom, f.page_start, m.model_id FROM fault_entry f JOIN manual m ON m.id=f.manual_id WHERE f.id IN ({','.join('?' * len(out))})", tuple(out))
    for r in rows:
        out[r["id"]].update(r)
    return sorted(out.values(), key=lambda x: -len(x["shared_parts"]))


def stats(conn: sqlite3.Connection) -> dict:
    g = load_graph(conn)
    parts = [n for n in g if n.startswith("part:")]
    shared = 0
    for p in parts:
        manuals = {u for u, _, d in g.in_edges(p, data=True) if d["rel"] == "lists_part"}
        models = {u for m in manuals for u, _, d in g.in_edges(m, data=True) if d["rel"] == "has_manual"}
        shared += len(models) > 1
    return {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "parts": len(parts), "parts_shared_across_models": shared}
