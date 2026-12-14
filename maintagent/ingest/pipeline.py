"""Ingestion agent: upload → parse → classify → extract → self-check → index → review.

The agent decides where to spend expensive LLM calls (only on low-confidence entries),
validates every LLM output against the page text, compares its own result with the
manual's symptom index, and turns anything it is unsure of into questions for an admin.
"""

from __future__ import annotations

import re

import hashlib
import json
import logging
import shutil
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path

from rapidfuzz import fuzz
from rapidfuzz.utils import default_process

from maintagent.config import get_settings
from maintagent.core import db, kg
from maintagent.core.llm import LLM, LLMError, get_llm
from maintagent.core.security import append_audit, scan_injection
from maintagent.ingest import extract as ex
from maintagent.ingest.parse import ParsedDoc, parse_pdf
from maintagent.ingest.flowchart import apply_flowcharts
from maintagent.ingest.tables import extract_fault_tables

log = logging.getLogger(__name__)

REFINE_SCHEMA = {
    "type": "object",
    "properties": {
        "symptom": {"type": "string"},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"check": {"type": "string"}, "action": {"type": "string"}},
                "required": ["check", "action"],
            },
        },
    },
    "required": ["symptom", "steps"],
}

REFINE_PROMPT = """You convert a troubleshooting section of an equipment manual into structured steps.
Copy wording from the text; do not invent anything. Each step is a test/inspection ("check")
and the corrective action to take if that check finds a problem ("action").
The symptom is: {symptom}

<page_text>
{text}
</page_text>"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def create_manual(
    conn,
    model_id: int,
    source_path: str | Path,
    title: str | None = None,
    revision: str | None = None,
    classification: int | None = None,
    actor: str = "system",
) -> tuple[int, int]:
    """Register an uploaded manual and queue an ingestion job. Returns (manual_id, job_id)."""
    src = Path(source_path)
    digest = _sha256(src)
    dest_dir = get_settings().uploads_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{digest[:16]}_{src.name}"
    if src.resolve() != dest.resolve():
        shutil.copyfile(src, dest)
    manual_id = db.insert(
        conn,
        "manual",
        {
            "model_id": model_id,
            "title": title or src.stem,
            "filename": str(dest),
            "sha256": digest,
            "revision": revision,
            "classification": classification if classification is not None else -1,  # -1 = decide from document
            "status": "processing",
        },
    )
    job_id = db.insert(conn, "ingest_job", {"manual_id": manual_id, "status": "queued", "progress": 0})
    append_audit(conn, actor, "manual.upload", f"manual:{manual_id}", {"file": src.name, "sha256": digest, "model_id": model_id})
    return manual_id, job_id


class IngestionAgent:
    def __init__(self, job_id: int, llm: LLM | None = None, max_pages: int | None = None,
                 refine_budget: int | None = None, embed: bool = True):
        self.job_id = job_id
        self.llm = llm or get_llm()
        self.max_pages = max_pages
        self.refine_budget = get_settings().llm_refine_budget if refine_budget is None else refine_budget
        self.embed = embed
        self.stats: dict = {}

    # -------------------------------------------------------------- helpers
    def _progress(self, conn, stage: str, progress: float, message: str = "") -> None:
        db.update(conn, "ingest_job", self.job_id, {"stage": stage, "progress": round(progress, 3), "message": message})
        conn.commit()

    def _question(self, conn, manual_id: int, item_type: str, question: str, item_id: int | None = None, page: int | None = None) -> None:
        db.insert(conn, "review_question", {"manual_id": manual_id, "item_type": item_type, "item_id": item_id, "page": page, "question": question})

    # -------------------------------------------------------------- main
    def run(self) -> dict:
        with db.session() as conn:
            job = db.row(conn, "SELECT * FROM ingest_job WHERE id = ?", (self.job_id,))
            manual = db.row(conn, "SELECT * FROM manual WHERE id = ?", (job["manual_id"],))
            db.update(conn, "ingest_job", self.job_id, {"status": "running", "started_at": _now()})
            conn.commit()
            try:
                self._run(conn, manual)
                db.update(conn, "ingest_job", self.job_id, {"status": "done", "progress": 1.0, "stage": "done",
                                                            "finished_at": _now(), "stats": self.stats})
            except Exception as e:  # noqa: BLE001 - record any failure on the job
                log.exception("ingestion failed")
                conn.rollback()
                db.update(conn, "manual", manual["id"], {"status": "failed"})
                db.update(conn, "ingest_job", self.job_id, {"status": "failed", "message": f"{e}\n{traceback.format_exc()[-1500:]}",
                                                            "finished_at": _now()})
                conn.commit()
                raise
        return self.stats

    def _run(self, conn, manual: dict) -> None:
        mid = manual["id"]
        for table in ("page", "chunk", "fault_entry", "part", "spec", "warning", "service_interval", "review_question"):
            conn.execute(f"DELETE FROM {table} WHERE manual_id = ?", (mid,))

        # 1. parse ---------------------------------------------------------
        self._progress(conn, "parse", 0.02, "Reading PDF")
        doc: ParsedDoc = parse_pdf(manual["filename"], max_pages=self.max_pages)
        for p in doc.pages:
            p.kind = ex.classify_page(p)
        conn.executemany(
            "INSERT INTO page (manual_id, page_no, label, kind, text) VALUES (?,?,?,?,?)",
            [(mid, p.page_no, p.label, p.kind, p.text) for p in doc.pages],
        )
        title = manual["title"] if manual["title"] and manual["title"] != Path(manual["filename"]).stem.split("_", 1)[-1] else doc.title
        db.update(conn, "manual", mid, {"pages": len(doc.pages), "distribution": doc.distribution, "title": title or doc.title,
                                        "classification": doc.suggested_classification if manual["classification"] < 0 else manual["classification"]})
        kinds: dict[str, int] = {}
        for p in doc.pages:
            kinds[p.kind] = kinds.get(p.kind, 0) + 1
        self.stats.update({"pages": len(doc.pages), "page_kinds": kinds, "distribution": doc.distribution})
        for note in doc.notes:
            self._question(conn, mid, "classification", note + " Reply with a level: 0=PUBLIC, 1=RESTRICTED, 2=CONFIDENTIAL, 3=SECRET.")
        self._progress(conn, "classify", 0.15, f"{len(doc.pages)} pages, {kinds.get('troubleshooting', 0)} troubleshooting")

        # 2. troubleshooting: tables first, then flow-text ----------------
        ts_pages = [p.page_no for p in doc.pages if p.kind == "troubleshooting"]
        table_faults = extract_fault_tables(manual["filename"], ts_pages) if ts_pages else []
        table_pages = {c.page for d in table_faults for c in d.checks} | {d.page_start for d in table_faults}
        text_faults = [d for d in ex.extract_faults(doc.pages) if d.page_start not in table_pages]
        self.stats["flowchart_fixes"] = apply_flowcharts(manual["filename"], text_faults)
        faults = table_faults + text_faults
        self._progress(conn, "extract", 0.3, f"{len(faults)} fault entries (rules)")

        # 3. agent: repair low-confidence entries with the LLM, validated against the page
        page_text = {p.page_no: p.text for p in doc.pages}
        refined = 0
        llm_ok = self.refine_budget > 0 and self.llm.available()
        low = sorted((d for d in faults if d.confidence < 0.7), key=lambda d: d.confidence)
        for i, d in enumerate(low):
            if not llm_ok or refined >= self.refine_budget:
                break
            text = "\n".join(page_text.get(n, "") for n in range(d.page_start, d.page_end + 1))[:6000]
            try:
                out = self.llm.chat([{"role": "user", "content": REFINE_PROMPT.format(symptom=d.symptom, text=text)}],
                                    schema=REFINE_SCHEMA, max_tokens=900)
            except LLMError as e:
                log.warning("refine failed: %s", e)
                continue
            refined += 1
            steps = [s for s in out.get("steps", []) if s.get("check") or s.get("action")]
            good = [s for s in steps if ex.grounded(s.get("check", ""), text, 80) and (not s.get("action") or ex.grounded(s["action"], text, 80))]
            if good and len(good) >= len(d.checks):
                cand = ex.FaultDraft(symptom=d.symptom, page_start=d.page_start, page_end=d.page_end, source="llm",
                                     checks=[ex.FaultCheck(s.get("check") or "(no test listed)", s.get("action") or None, d.page_start) for s in good])
                cand.confidence = min(1.0, ex.score_fault(cand) + (0.05 if len(good) == len(steps) else -0.1))
                if cand.confidence > d.confidence:
                    d.checks, d.source, d.confidence = cand.checks, "llm", cand.confidence
            self._progress(conn, "refine", 0.3 + 0.2 * (i + 1) / max(1, len(low)), f"LLM-repaired {refined} entries")
        self.stats["llm_refined"] = refined

        # 4. persist faults ---------------------------------------------
        fault_ids = []
        for d in faults:
            status = "ok" if d.confidence >= 0.6 else "needs_review"
            symptom = re.sub(r"^\s*(\d{1,3}|[a-z])[.)]\s+", "", d.symptom).rstrip(" :.") or d.symptom
            fid = db.insert(conn, "fault_entry", {"manual_id": mid, "symptom": symptom, "page_start": d.page_start,
                                                   "page_end": d.page_end, "confidence": d.confidence, "source": d.source, "status": status})
            fault_ids.append(fid)
            conn.executemany(
                "INSERT INTO fault_check (fault_id, seq, check_text, corrective_action, page) VALUES (?,?,?,?,?)",
                [(fid, i, c.check, c.action, c.page) for i, c in enumerate(d.checks)],
            )
            if status == "needs_review":
                self._question(conn, mid, "fault", f"Low confidence ({d.confidence:.2f}) for symptom '{d.symptom}' on page {d.page_start} "
                               f"({len(d.checks)} steps found). Reply 'approve', 'reject', or correct steps as 'check => action' lines.",
                               item_id=fid, page=d.page_start)

        # 5. self-check against the manual's own symptom index ----------
        index = ex.parse_symptom_index(doc.pages)
        missing = [s for s in index if not any(fuzz.token_set_ratio(s.lower(), d.symptom.lower(), processor=default_process) >= 85 for d in faults)]
        for s in missing:
            self._question(conn, mid, "index_gap", f"The manual's symptom index lists '{s}' but no matching troubleshooting entry was "
                           "extracted. Reply with the PDF page number that covers it, or 'ignore'.")
        self.stats.update({"faults": len(faults), "symptom_index": len(index), "index_covered": len(index) - len(missing)})

        # 6. parts, specs, warnings, service intervals ---------------------
        parts = ex.extract_parts(doc.pages)
        conn.executemany("INSERT INTO part (manual_id, nsn, part_number, name, page, confidence) VALUES (?,?,?,?,?,?)",
                         [(mid, p.nsn, p.part_number, p.name, p.page, p.confidence) for p in parts])
        specs = ex.extract_specs(doc.pages)
        conn.executemany("INSERT INTO spec (manual_id, name, value, unit, page, context, confidence) VALUES (?,?,?,?,?,?,?)",
                         [(mid, s.name, s.value, s.unit, s.page, s.context, s.confidence) for s in specs])
        warns = ex.extract_warnings(doc.pages)
        conn.executemany("INSERT INTO warning (manual_id, page, level, text) VALUES (?,?,?,?)",
                         [(mid, w.page, w.level, w.text) for w in warns])
        intervals = ex.extract_intervals(doc.pages)
        conn.executemany("INSERT INTO service_interval (manual_id, task, interval_value, interval_unit, page) VALUES (?,?,?,?,?)",
                         [(mid, iv.task, iv.value, iv.unit, iv.page) for iv in intervals])
        self.stats.update({"parts": len(parts), "specs": len(specs), "warnings": len(warns), "service_intervals": len(intervals)})
        self._progress(conn, "extract", 0.55, f"{len(parts)} parts, {len(specs)} specs, {len(warns)} warnings")

        # 7. chunks + injection scan ---------------------------------------
        chunk_rows = []
        flagged = 0
        for p in doc.pages:
            for c in ex.chunk_page(p):
                hits = scan_injection(c)
                if hits:
                    flagged += 1
                    self._question(conn, mid, "security", f"Page {p.page_no} contains text that tries to instruct an AI "
                                   f"({hits[0]!r}). It is quarantined from answers. Reply 'ack' once the source is verified.",
                                   page=p.page_no)
                chunk_rows.append((mid, p.page_no, p.kind, c, 1 if hits else 0))
        ids = []
        for r in chunk_rows:
            cur = conn.execute("INSERT INTO chunk (manual_id, page_no, kind, text, injection_flag) VALUES (?,?,?,?,?)", r)
            ids.append(cur.lastrowid)
            conn.execute("INSERT INTO chunk_fts (rowid, text) VALUES (?, ?)", (cur.lastrowid, r[3]))
        self.stats.update({"chunks": len(ids), "injection_flagged": flagged})
        self._progress(conn, "index", 0.65, f"{len(ids)} chunks")

        # 8. embeddings (chunks + fault symptoms) ---------------------------
        if self.embed and self.llm.available():
            try:
                batch = 64
                for i in range(0, len(ids), batch):
                    vecs = self.llm.embed([r[3] for r in chunk_rows[i : i + batch]])
                    conn.executemany("UPDATE chunk SET embedding = ? WHERE id = ?",
                                     [(db.to_blob(v), cid) for v, cid in zip(vecs, ids[i : i + batch])])
                    self._progress(conn, "embed", 0.65 + 0.25 * min(1, (i + batch) / max(1, len(ids))), f"embedded {min(i + batch, len(ids))}/{len(ids)}")
                if fault_ids:
                    vecs = self.llm.embed([d.symptom for d in faults])
                    conn.executemany("UPDATE fault_entry SET embedding = ? WHERE id = ?",
                                     [(db.to_blob(v), fid) for v, fid in zip(vecs, fault_ids)])
                self.stats["embedded"] = True
            except LLMError as e:
                self.stats["embedded"] = False
                self._question(conn, mid, "system", f"Embeddings failed ({e}); keyword search only until re-run.")
        else:
            self.stats["embedded"] = False

        # 9. knowledge graph + status ---------------------------------------
        self.stats["kg_edges"] = kg.rebuild_for_manual(conn, mid)
        open_q = db.row(conn, "SELECT COUNT(*) n FROM review_question WHERE manual_id = ? AND status = 'open'", (mid,))["n"]
        self.stats["open_questions"] = open_q
        db.update(conn, "manual", mid, {"status": "review" if open_q else "active"})
        append_audit(conn, "ingestion-agent", "manual.ingested", f"manual:{mid}", {k: v for k, v in self.stats.items() if k != "page_kinds"})
        self._progress(conn, "done", 1.0, json.dumps({k: self.stats[k] for k in ("faults", "parts", "chunks", "open_questions")}))


def activate_manual(conn, manual_id: int, actor: str) -> None:
    """Make a manual live; supersede older active manuals for the same model with the same title."""
    man = db.row(conn, "SELECT * FROM manual WHERE id = ?", (manual_id,))
    older = db.rows(conn, "SELECT id FROM manual WHERE model_id = ? AND id != ? AND status = 'active' AND title = ?",
                    (man["model_id"], manual_id, man["title"]))
    for o in older:
        db.update(conn, "manual", o["id"], {"status": "superseded", "superseded_by": manual_id})
    db.update(conn, "manual", manual_id, {"status": "active"})
    append_audit(conn, actor, "manual.activate", f"manual:{manual_id}", {"superseded": [o["id"] for o in older]})


def start_job_thread(job_id: int, **kwargs) -> threading.Thread:
    t = threading.Thread(target=lambda: IngestionAgent(job_id, **kwargs).run(), daemon=True, name=f"ingest-{job_id}")
    t.start()
    return t
