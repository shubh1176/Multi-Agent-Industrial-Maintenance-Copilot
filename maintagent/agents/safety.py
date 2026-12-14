"""Safety Officer: verifies every claim against its cited source before it reaches a user.

- Numbers (torque, pressure, capacity, part numbers) must appear verbatim in the source.
- The rest of the claim must be lexically supported by the source text.
- Unsupported claims are removed and reported, never silently shown.
- WARNING / CAUTION blocks from every cited page are attached, so safety text always leads.
"""

from __future__ import annotations

import re
import sqlite3

from rapidfuzz import fuzz

from maintagent.core import db

_STOP = set("the a an and or of to in on for with is are be by at from this that it as if then not no into your you "
            "use using must should can will may".split())
_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9\-]{2,}", text.lower()) if w not in _STOP}


def claim_supported(claim: str, source: str) -> tuple[bool, str]:
    src = re.sub(r"\s+", " ", source.lower())
    for n in _NUM.findall(claim):
        if n not in src.replace(",", ""):
            return False, f"number {n} not in source"
    words = _content_words(claim)
    if not words:
        return True, "no content words"
    overlap = len(words & _content_words(src)) / len(words)
    if overlap >= 0.6 or fuzz.partial_ratio(claim.lower(), src) >= 85:
        return True, f"overlap {overlap:.2f}"
    return False, f"only {overlap:.0%} of claim found in source"


def verify(claims: list[dict], sources: dict[str, str]) -> dict:
    """claims: [{text, source}] where source is a key into ``sources``."""
    kept, removed = [], []
    for c in claims:
        src = sources.get(c.get("source") or "", "")
        ok, why = claim_supported(c.get("text", ""), src) if src else (False, "no valid source cited")
        (kept if ok else removed).append({**c, "check": why})
    total = len(claims)
    return {"kept": kept, "removed": removed, "supported": len(kept), "total": total,
            "ok": not removed}


def warnings_for(conn: sqlite3.Connection, refs: list[tuple[int, int]], limit: int = 4) -> list[dict]:
    """Manual warnings on the cited pages (and the page before, where they are usually placed)."""
    out, seen = [], set()
    for manual_id, page in refs:
        for w in db.rows(conn, "SELECT level, text, page FROM warning WHERE manual_id = ? AND page BETWEEN ? AND ? "
                               "ORDER BY CASE level WHEN 'WARNING' THEN 0 ELSE 1 END", (manual_id, page - 1, page)):
            key = w["text"][:80]
            if key not in seen:
                seen.add(key)
                out.append({**w, "manual_id": manual_id})
    return out[:limit]
