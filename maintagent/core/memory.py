"""Case memory: every closed repair becomes experience the diagnostician can reuse."""

from __future__ import annotations

import sqlite3

import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.utils import default_process

from maintagent.core import db
from maintagent.core.llm import LLM, LLMError


def add_case(conn: sqlite3.Connection, llm: LLM | None, model_id: int, symptom: str, root_cause: str,
             fix: str | None = None, outcome: str = "fixed", work_order_id: int | None = None) -> int:
    emb = None
    if llm is not None:
        try:
            emb = db.to_blob(llm.embed([symptom])[0])
        except LLMError:
            emb = None
    return db.insert(conn, "case_memory", {"model_id": model_id, "symptom": symptom, "root_cause": root_cause,
                                           "fix": fix, "outcome": outcome, "work_order_id": work_order_id, "embedding": emb})


def similar_cases(conn: sqlite3.Connection, llm: LLM | None, model_id: int, symptom: str, k: int = 5,
                  min_score: float = 0.55) -> list[dict]:
    cases = db.rows(conn, "SELECT * FROM case_memory WHERE model_id = ? AND outcome = 'fixed'", (model_id,))
    if not cases:
        return []
    lex = np.array([fuzz.token_set_ratio(symptom.lower(), c["symptom"].lower(), processor=default_process) / 100 for c in cases])
    sem = np.zeros(len(cases))
    if llm is not None:
        try:
            qv = llm.embed([symptom])[0]
            for i, c in enumerate(cases):
                v = db.from_blob(c["embedding"])
                if v is not None and v.shape[0] == qv.shape[0]:
                    sem[i] = float(v @ qv)
        except LLMError:
            pass
    score = np.maximum(lex, 0.5 * lex + 0.5 * sem) if sem.any() else lex
    order = [int(i) for i in np.argsort(-score) if score[int(i)] >= min_score][:k]
    return [{**{k2: v for k2, v in cases[i].items() if k2 != "embedding"}, "similarity": round(float(score[i]), 3)} for i in order]


def cause_counts(cases: list[dict], candidates: list[str], threshold: int = 70) -> list[int]:
    """How many past fixed cases match each candidate cause text."""
    out = []
    for cand in candidates:
        out.append(sum(1 for c in cases if fuzz.token_set_ratio(cand.lower(), c["root_cause"].lower(), processor=default_process) >= threshold))
    return out
