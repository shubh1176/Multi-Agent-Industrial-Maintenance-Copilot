"""Shared agent context and reply format."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Any

from maintagent.core import db, retrieval
from maintagent.core.llm import LLM


@dataclass
class Ctx:
    conn: sqlite3.Connection
    llm: LLM
    user: dict
    asset: dict | None = None
    session_id: int | None = None
    state: dict = field(default_factory=dict)

    @property
    def model_id(self) -> int | None:
        return self.asset["model_id"] if self.asset else None

    @property
    def manual_ids(self) -> list[int]:
        return retrieval.visible_manual_ids(self.conn, self.model_id, self.user.get("clearance", 0))

    def page_ref(self, manual_id: int, page_no: int) -> dict:
        r = db.row(self.conn, "SELECT m.title, p.label FROM manual m LEFT JOIN page p ON p.manual_id = m.id AND p.page_no = ? "
                              "WHERE m.id = ?", (page_no, manual_id))
        return {"manual_id": manual_id, "page": page_no, "label": (r or {}).get("label"), "title": (r or {}).get("title")}


def reply(agent: str, text: str, kind: str = "answer", **extra: Any) -> dict:
    out = {"agent": agent, "text": text, "kind": kind, "citations": [], "warnings": [], "actions": [], "data": {}}
    out.update(extra)
    return out
