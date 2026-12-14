"""Hybrid retrieval: BM25 (SQLite FTS5) + embeddings, fused with reciprocal-rank fusion.

Always scoped to the manuals of one equipment model and to the user's clearance, and only
to manuals that are live (``active``). Quarantined (injection-flagged) chunks are excluded.
"""

from __future__ import annotations

import re
import sqlite3

import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.utils import default_process

from maintagent.core import db
from maintagent.core.llm import LLM, LLMError


def visible_manual_ids(conn: sqlite3.Connection, model_id: int | None, clearance: int) -> list[int]:
    sql = "SELECT id FROM manual WHERE status = 'active' AND classification <= ?"
    params: list = [clearance]
    if model_id is not None:
        sql += " AND model_id = ?"
        params.append(model_id)
    return [r["id"] for r in db.rows(conn, sql, tuple(params))]


def _fts_query(text: str) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9]{3,}", text.lower())
             if w not in {"the", "and", "what", "how", "for", "with", "does", "this", "that", "when", "from", "not"}]
    return " OR ".join(f'"{w}"' for w in words[:12])


def search(conn: sqlite3.Connection, llm: LLM | None, query: str, manual_ids: list[int], k: int = 6,
           kinds: list[str] | None = None) -> list[dict]:
    if not manual_ids:
        return []
    marks = ",".join("?" * len(manual_ids))
    kind_sql = f" AND c.kind IN ({','.join('?' * len(kinds))})" if kinds else ""
    kind_params = tuple(kinds or [])
    ranked: dict[int, float] = {}

    fq = _fts_query(query)
    if fq:
        bm = db.rows(
            conn,
            f"SELECT c.id FROM chunk_fts f JOIN chunk c ON c.id = f.rowid "
            f"WHERE chunk_fts MATCH ? AND c.manual_id IN ({marks}) AND c.injection_flag = 0{kind_sql} "
            f"ORDER BY bm25(chunk_fts) LIMIT 40",
            (fq, *manual_ids, *kind_params),
        )
        for rank, r in enumerate(bm):
            ranked[r["id"]] = ranked.get(r["id"], 0) + 1 / (60 + rank)

    if llm is not None:
        try:
            qv = llm.embed([query])[0]
            cand = db.rows(conn, f"SELECT id, embedding FROM chunk c WHERE manual_id IN ({marks}) AND embedding IS NOT NULL "
                                 f"AND injection_flag = 0{kind_sql}", (*manual_ids, *kind_params))
            if cand:
                mat = np.stack([db.from_blob(c["embedding"]) for c in cand])
                if mat.shape[1] == qv.shape[0]:
                    sims = mat @ qv
                    for rank, idx in enumerate(np.argsort(-sims)[:40]):
                        cid = cand[int(idx)]["id"]
                        ranked[cid] = ranked.get(cid, 0) + 1 / (60 + rank)
        except LLMError:
            pass

    top = sorted(ranked.items(), key=lambda x: -x[1])[:k]
    if not top:
        return []
    ids = [cid for cid, _ in top]
    meta = {r["id"]: r for r in db.rows(
        conn,
        f"SELECT c.id, c.manual_id, c.page_no, c.kind, c.text, m.title, p.label FROM chunk c "
        f"JOIN manual m ON m.id = c.manual_id LEFT JOIN page p ON p.manual_id = c.manual_id AND p.page_no = c.page_no "
        f"WHERE c.id IN ({','.join('?' * len(ids))})", tuple(ids))}
    return [{**meta[cid], "score": round(score, 4)} for cid, score in top if cid in meta]


def match_faults(conn: sqlite3.Connection, llm: LLM | None, query: str, manual_ids: list[int], k: int = 3) -> list[dict]:
    """Rank extracted fault entries against a technician's description."""
    if not manual_ids:
        return []
    marks = ",".join("?" * len(manual_ids))
    faults = db.rows(conn, f"SELECT id, manual_id, symptom, page_start, confidence, embedding FROM fault_entry "
                           f"WHERE manual_id IN ({marks}) AND status != 'rejected'", tuple(manual_ids))
    if not faults:
        return []
    q = query.lower()
    lex = np.array([fuzz.token_set_ratio(q, f["symptom"].lower(), processor=default_process) / 100 for f in faults])
    sem = np.zeros(len(faults))
    if llm is not None:
        try:
            qv = llm.embed([query])[0]
            for i, f in enumerate(faults):
                v = db.from_blob(f["embedding"])
                if v is not None and v.shape[0] == qv.shape[0]:
                    sem[i] = float(v @ qv)
        except LLMError:
            pass
    score = 0.55 * lex + 0.45 * sem if sem.any() else lex
    order = np.argsort(-score)[:k]
    out = []
    for i in order:
        f = {k2: v for k2, v in faults[int(i)].items() if k2 != "embedding"}
        f["match"] = round(float(score[int(i)]), 3)
        out.append(f)
    return out
