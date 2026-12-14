"""HTTP API. Every request is authenticated, permission-checked and (for changes) audited."""

from __future__ import annotations

import csv
import io
import sqlite3
import tempfile
from pathlib import Path
from typing import Iterator

import pymupdf
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from maintagent.agents import logistics, planner, supervisor, vision
from maintagent.agents.base import Ctx
from maintagent.analytics import fleet, predict
from maintagent.core import db, kg, workorders
from maintagent.core.llm import get_llm
from maintagent.core.security import CLEARANCE_LABELS, append_audit, can, create_user, user_for_token, verify_audit
from maintagent.ingest import pipeline

app = FastAPI(title="Maintenance Agent", version="0.1.0",
              description="Offline multi-agent maintenance assistant that learns any equipment manual.")


# ------------------------------------------------------------------ dependencies

def get_conn() -> Iterator[sqlite3.Connection]:
    with db.session() as conn:
        yield conn


def current_user(authorization: str = Header(default=""), conn: sqlite3.Connection = Depends(get_conn)) -> dict:
    token = authorization.removeprefix("Bearer ").strip()
    user = user_for_token(conn, token) if token else None
    if not user:
        raise HTTPException(401, "Invalid or missing token")
    return user


def need(permission: str):
    def dep(user: dict = Depends(current_user)) -> dict:
        if not can(user["role"], permission):
            raise HTTPException(403, f"Role '{user['role']}' may not '{permission}'")
        return user
    return dep


def _404(x, what: str):
    if not x:
        raise HTTPException(404, f"{what} not found")
    return x


# ------------------------------------------------------------------ system / users

@app.get("/health")
def health() -> dict:
    llm = get_llm()
    return {"ok": True, "llm": llm.name, "llm_available": llm.available()}


@app.get("/me")
def me(user: dict = Depends(current_user)) -> dict:
    return {k: user[k] for k in ("id", "username", "role", "clearance")} | {"clearance_label": CLEARANCE_LABELS[user["clearance"]]}


class NewUser(BaseModel):
    username: str
    role: str
    clearance: int = 0
    skills: list[str] = []
    hours_per_day: float = 6


@app.post("/users")
def add_user(body: NewUser, user: dict = Depends(need("manage_users")), conn=Depends(get_conn)) -> dict:
    uid, token = create_user(conn, body.username, body.role, body.clearance, body.skills, body.hours_per_day)
    conn.commit()
    return {"id": uid, "token": token, "note": "Store this token now; it is not shown again."}


@app.get("/users")
def list_users(user: dict = Depends(need("read")), conn=Depends(get_conn)) -> list[dict]:
    return db.rows(conn, "SELECT id, username, role, clearance, skills, hours_per_day FROM users")


# ------------------------------------------------------------------ equipment, manuals, ingestion

class NewModel(BaseModel):
    name: str
    category: str = "general"
    maker: str | None = None


@app.get("/models")
def list_models(user: dict = Depends(need("read")), conn=Depends(get_conn)) -> list[dict]:
    return db.rows(conn, "SELECT m.*, (SELECT COUNT(*) FROM manual WHERE model_id = m.id AND status='active') manuals, "
                         "(SELECT COUNT(*) FROM asset WHERE model_id = m.id) assets FROM equipment_model m ORDER BY name")


@app.post("/models")
def add_model(body: NewModel, user: dict = Depends(need("manage_manuals")), conn=Depends(get_conn)) -> dict:
    mid = db.insert(conn, "equipment_model", body.model_dump())
    append_audit(conn, user["username"], "model.create", f"model:{mid}", body.model_dump())
    conn.commit()
    return {"id": mid}


@app.get("/manuals")
def list_manuals(user: dict = Depends(need("read")), conn=Depends(get_conn)) -> list[dict]:
    return db.rows(conn, "SELECT m.id, m.model_id, e.name model, m.title, m.revision, m.classification, m.distribution, m.status, m.pages, "
                         "(SELECT COUNT(*) FROM review_question q WHERE q.manual_id = m.id AND q.status='open') open_questions "
                         "FROM manual m JOIN equipment_model e ON e.id = m.model_id WHERE m.classification <= ? ORDER BY m.id",
                   (user["clearance"],))


@app.post("/manuals")
async def upload_manual(model_id: int = Form(...), file: UploadFile = File(...), revision: str | None = Form(None),
                        classification: int | None = Form(None), max_pages: int | None = Form(None),
                        user: dict = Depends(need("manage_manuals")), conn=Depends(get_conn)) -> dict:
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF manuals are supported")
    _404(db.row(conn, "SELECT id FROM equipment_model WHERE id = ?", (model_id,)), "Equipment model")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(file.filename).name
        path.write_bytes(await file.read())
        manual_id, job_id = pipeline.create_manual(conn, model_id, path, revision=revision,
                                                   classification=classification, actor=user["username"])
    conn.commit()
    pipeline.start_job_thread(job_id, max_pages=max_pages)
    conn.commit()
    return {"manual_id": manual_id, "job_id": job_id}


@app.get("/jobs/{job_id}")
def job(job_id: int, user: dict = Depends(need("read")), conn=Depends(get_conn)) -> dict:
    j = _404(db.row(conn, "SELECT * FROM ingest_job WHERE id = ?", (job_id,)), "Job")
    j["stats"] = db.jload(j["stats"], {})
    return j


@app.get("/manuals/{manual_id}")
def manual_detail(manual_id: int, user: dict = Depends(need("read")), conn=Depends(get_conn)) -> dict:
    m = _404(db.row(conn, "SELECT * FROM manual WHERE id = ? AND classification <= ?", (manual_id, user["clearance"])), "Manual")
    counts = {t: db.row(conn, f"SELECT COUNT(*) n FROM {t} WHERE manual_id = ?", (manual_id,))["n"]
              for t in ("fault_entry", "part", "spec", "warning", "service_interval", "chunk")}
    jobs = db.rows(conn, "SELECT id, status, stage, progress, message FROM ingest_job WHERE manual_id = ? ORDER BY id DESC LIMIT 1", (manual_id,))
    return {**m, "counts": counts, "job": jobs[0] if jobs else None}


@app.get("/manuals/{manual_id}/faults")
def manual_faults(manual_id: int, user: dict = Depends(need("read")), conn=Depends(get_conn)) -> list[dict]:
    faults = db.rows(conn, "SELECT id, symptom, page_start, page_end, confidence, source, status FROM fault_entry WHERE manual_id = ?", (manual_id,))
    for f in faults:
        f["checks"] = db.rows(conn, "SELECT seq, check_text, corrective_action, page FROM fault_check WHERE fault_id = ? ORDER BY seq", (f["id"],))
    return faults


@app.get("/manuals/{manual_id}/review")
def review_queue(manual_id: int, user: dict = Depends(need("manage_manuals")), conn=Depends(get_conn)) -> list[dict]:
    return db.rows(conn, "SELECT * FROM review_question WHERE manual_id = ? ORDER BY status, id", (manual_id,))


class Answer(BaseModel):
    answer: str


@app.post("/review/{qid}")
def answer_review(qid: int, body: Answer, user: dict = Depends(need("manage_manuals")), conn=Depends(get_conn)) -> dict:
    q = _404(db.row(conn, "SELECT * FROM review_question WHERE id = ?", (qid,)), "Question")
    a = body.answer.strip()
    status = "dismissed" if a.lower() in ("ignore", "dismiss") else "answered"
    if q["item_type"] == "fault" and q["item_id"]:
        if a.lower() == "approve":
            db.update(conn, "fault_entry", q["item_id"], {"status": "ok", "confidence": 1.0, "source": "admin"})
        elif a.lower() == "reject":
            db.update(conn, "fault_entry", q["item_id"], {"status": "rejected"})
        elif "=>" in a:
            conn.execute("DELETE FROM fault_check WHERE fault_id = ?", (q["item_id"],))
            for i, line in enumerate(x for x in a.splitlines() if "=>" in x):
                chk, act = (s.strip() for s in line.split("=>", 1))
                db.insert(conn, "fault_check", {"fault_id": q["item_id"], "seq": i, "check_text": chk, "corrective_action": act, "page": q["page"] or 0})
            db.update(conn, "fault_entry", q["item_id"], {"status": "ok", "confidence": 1.0, "source": "admin"})
        kg.rebuild_for_manual(conn, q["manual_id"])
    elif q["item_type"] == "classification" and a.isdigit():
        db.update(conn, "manual", q["manual_id"], {"classification": max(0, min(3, int(a)))})
    db.update(conn, "review_question", qid, {"status": status, "answer": a})
    append_audit(conn, user["username"], "review.answer", f"review:{qid}", {"answer": a[:200], "type": q["item_type"]})
    conn.commit()
    return {"ok": True, "status": status}


@app.post("/manuals/{manual_id}/activate")
def activate(manual_id: int, user: dict = Depends(need("manage_manuals")), conn=Depends(get_conn)) -> dict:
    _404(db.row(conn, "SELECT id FROM manual WHERE id = ?", (manual_id,)), "Manual")
    pipeline.activate_manual(conn, manual_id, user["username"])
    conn.commit()
    return {"ok": True}


@app.get("/manuals/{manual_id}/page/{page_no}.png")
def page_image(manual_id: int, page_no: int, user: dict = Depends(need("read")), conn=Depends(get_conn)) -> Response:
    m = _404(db.row(conn, "SELECT filename FROM manual WHERE id = ? AND classification <= ?", (manual_id, user["clearance"])), "Manual")
    doc = pymupdf.open(m["filename"])
    if not 1 <= page_no <= doc.page_count:
        raise HTTPException(404, "Page out of range")
    png = doc[page_no - 1].get_pixmap(dpi=110).tobytes("png")
    return Response(png, media_type="image/png")


# ------------------------------------------------------------------ assets

class NewAsset(BaseModel):
    model_id: int
    tag: str
    serial: str | None = None
    location: str | None = None
    usage_hours: float = 0
    usage_km: float = 0


@app.get("/assets")
def list_assets(user: dict = Depends(need("read")), conn=Depends(get_conn)) -> list[dict]:
    return db.rows(conn, "SELECT a.*, m.name model FROM asset a JOIN equipment_model m ON m.id = a.model_id ORDER BY a.tag")


@app.post("/assets")
def add_asset(body: NewAsset, user: dict = Depends(need("manage_manuals")), conn=Depends(get_conn)) -> dict:
    aid = db.insert(conn, "asset", body.model_dump())
    append_audit(conn, user["username"], "asset.create", f"asset:{aid}", body.model_dump())
    conn.commit()
    return {"id": aid}


@app.get("/assets/{asset_id}/history")
def asset_history(asset_id: int, user: dict = Depends(need("read")), conn=Depends(get_conn)) -> dict:
    return {"events": db.rows(conn, "SELECT * FROM fault_event WHERE asset_id = ? ORDER BY occurred_at DESC", (asset_id,)),
            "work_orders": db.rows(conn, "SELECT id, title, status, created_at, closed_at, root_cause FROM work_order WHERE asset_id = ? ORDER BY id DESC", (asset_id,))}


# ------------------------------------------------------------------ chat / agents

class NewSession(BaseModel):
    asset_id: int


class Message(BaseModel):
    text: str


@app.post("/sessions")
def new_session(body: NewSession, user: dict = Depends(need("chat")), conn=Depends(get_conn)) -> dict:
    _404(db.row(conn, "SELECT id FROM asset WHERE id = ?", (body.asset_id,)), "Asset")
    sid = db.insert(conn, "chat_session", {"user_id": user["id"], "asset_id": body.asset_id})
    conn.commit()
    return {"session_id": sid}


@app.post("/sessions/{sid}/messages")
def send_message(sid: int, body: Message, user: dict = Depends(need("chat")), conn=Depends(get_conn)) -> dict:
    s = _404(db.row(conn, "SELECT * FROM chat_session WHERE id = ?", (sid,)), "Session")
    if s["user_id"] != user["id"] and user["role"] not in ("supervisor", "admin"):
        raise HTTPException(403, "Not your session")
    asset = db.row(conn, "SELECT * FROM asset WHERE id = ?", (s["asset_id"],))
    ctx = Ctx(conn=conn, llm=get_llm(), user=user, asset=asset, session_id=sid, state=db.jload(s["state"], {}))
    conn.commit()
    return supervisor.handle_message(ctx, body.text)


@app.get("/sessions/{sid}/messages")
def get_messages(sid: int, user: dict = Depends(need("chat")), conn=Depends(get_conn)) -> list[dict]:
    msgs = db.rows(conn, "SELECT role, content, meta, created_at FROM chat_message WHERE session_id = ? ORDER BY id", (sid,))
    for m in msgs:
        m["meta"] = db.jload(m["meta"], {})
    return msgs


# ------------------------------------------------------------------ work orders

@app.post("/sessions/{sid}/work_order")
def draft_wo(sid: int, user: dict = Depends(need("draft_work_order")), conn=Depends(get_conn)) -> dict:
    try:
        out = {"work_order_id": workorders.draft_from_session(conn, sid, user)}
        conn.commit()
        return out
    except workorders.WorkOrderError as e:
        raise HTTPException(400, str(e)) from e


@app.get("/work_orders")
def list_wos(status: str | None = None, user: dict = Depends(need("read")), conn=Depends(get_conn)) -> list[dict]:
    sql = "SELECT w.*, a.tag FROM work_order w JOIN asset a ON a.id = w.asset_id"
    rows = db.rows(conn, sql + (" WHERE w.status = ?" if status else "") + " ORDER BY w.id DESC", (status,) if status else ())
    for r in rows:
        r["steps"], r["parts"] = db.jload(r["steps"], []), db.jload(r["parts"], [])
    return rows


class Decision(BaseModel):
    approve: bool
    note: str = ""
    assignee_id: int | None = None


@app.post("/work_orders/{wid}/decision")
def decide_wo(wid: int, body: Decision, user: dict = Depends(need("approve")), conn=Depends(get_conn)) -> dict:
    try:
        workorders.decide(conn, wid, user, body.approve, body.note, body.assignee_id)
    except workorders.WorkOrderError as e:
        raise HTTPException(400, str(e)) from e
    conn.commit()
    return {"ok": True}


class Closing(BaseModel):
    root_cause: str
    fixed: bool = True
    fix: str | None = None
    attributes: dict = {}


@app.post("/work_orders/{wid}/close")
def close_wo(wid: int, body: Closing, user: dict = Depends(need("close_work_order")), conn=Depends(get_conn)) -> dict:
    try:
        workorders.close(conn, get_llm(), wid, user, body.root_cause, body.fixed, body.fix, attributes=body.attributes)
    except workorders.WorkOrderError as e:
        raise HTTPException(400, str(e)) from e
    conn.commit()
    return {"ok": True}


class Exchange(BaseModel):
    donor_asset_id: int
    recipient_asset_id: int
    part: dict


@app.post("/work_orders/exchange")
def exchange(body: Exchange, user: dict = Depends(need("draft_work_order")), conn=Depends(get_conn)) -> dict:
    try:
        out = {"work_order_id": workorders.draft_controlled_exchange(conn, body.donor_asset_id, body.recipient_asset_id, body.part, user)}
        conn.commit()
        return out
    except workorders.WorkOrderError as e:
        raise HTTPException(400, str(e)) from e


# ------------------------------------------------------------------ inventory, parts, knowledge graph

@app.get("/inventory")
def inventory(user: dict = Depends(need("read")), conn=Depends(get_conn)) -> list[dict]:
    return db.rows(conn, "SELECT * FROM inventory_item ORDER BY name")


@app.post("/inventory/import")
async def import_inventory(file: UploadFile = File(...), user: dict = Depends(need("inventory")), conn=Depends(get_conn)) -> dict:
    """CSV columns: name, nsn, part_number, qty, min_qty, location, lead_time_days (extra columns ignored)."""
    reader = csv.DictReader(io.StringIO((await file.read()).decode("utf-8-sig")))
    n = 0
    for r in reader:
        if not r.get("name"):
            continue
        row = {"name": r["name"], "nsn": r.get("nsn") or None, "part_number": r.get("part_number") or None,
               "qty": int(r.get("qty") or 0), "min_qty": int(r.get("min_qty") or 1), "location": r.get("location"),
               "lead_time_days": int(r.get("lead_time_days") or 14)}
        existing = db.row(conn, "SELECT id FROM inventory_item WHERE nsn = ? OR (nsn IS NULL AND name = ?)", (row["nsn"], row["name"]))
        if existing:
            db.update(conn, "inventory_item", existing["id"], row)
        else:
            db.insert(conn, "inventory_item", row)
        n += 1
    append_audit(conn, user["username"], "inventory.import", None, {"rows": n})
    conn.commit()
    return {"imported": n}


@app.get("/reorders/suggest")
def suggest_reorders(user: dict = Depends(need("inventory")), conn=Depends(get_conn)) -> list[dict]:
    return logistics.reorder_suggestions(conn)


class ReorderReq(BaseModel):
    inventory_item_id: int
    qty: int
    reason: str = ""


@app.post("/reorders")
def create_reorder(body: ReorderReq, user: dict = Depends(need("draft_reorder")), conn=Depends(get_conn)) -> dict:
    rid = db.insert(conn, "reorder", body.model_dump())
    append_audit(conn, user["username"], "reorder.draft", f"reorder:{rid}", body.model_dump())
    conn.commit()
    return {"id": rid}


@app.get("/kg/where_used")
def where_used(q: str, user: dict = Depends(need("read")), conn=Depends(get_conn)) -> dict:
    return kg.where_used(conn, q)


@app.get("/kg/stats")
def kg_stats(user: dict = Depends(need("read")), conn=Depends(get_conn)) -> dict:
    return kg.stats(conn)


# ------------------------------------------------------------------ fleet

@app.get("/fleet/readiness")
def fleet_readiness(user: dict = Depends(need("read")), conn=Depends(get_conn)) -> dict:
    return fleet.readiness(conn)


@app.get("/fleet/patterns")
def fleet_patterns(days: int = 60, user: dict = Depends(need("fleet")), conn=Depends(get_conn)) -> list[dict]:
    return fleet.patterns(conn, days)


@app.get("/fleet/risk")
def fleet_risk(horizon_hours: float = 100, user: dict = Depends(need("fleet")), conn=Depends(get_conn)) -> list[dict]:
    return predict.failure_risk(conn, horizon_hours)


class PlanReq(BaseModel):
    target_ready: int
    horizon_days: int = 7
    model_id: int | None = None


@app.post("/plan/readiness")
def plan(body: PlanReq, user: dict = Depends(need("plan")), conn=Depends(get_conn)) -> dict:
    out = planner.readiness_plan(conn, body.target_ready, body.horizon_days, body.model_id)
    append_audit(conn, user["username"], "plan.readiness", None, {"target": body.target_ready, "days": body.horizon_days})
    conn.commit()
    return out


# ------------------------------------------------------------------ vision

@app.post("/vision/{task}")
async def analyze_photo(task: str, file: UploadFile = File(...), user: dict = Depends(need("vision")), conn=Depends(get_conn)) -> dict:
    try:
        out = vision.analyze(conn, get_llm(), await file.read(), task)
        conn.commit()
        return out
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except vision.VisionUnavailable as e:
        raise HTTPException(503, str(e)) from e


# ------------------------------------------------------------------ audit

@app.get("/audit/verify")
def audit_verify(user: dict = Depends(need("audit")), conn=Depends(get_conn)) -> dict:
    return verify_audit(conn)


@app.get("/audit")
def audit(limit: int = 100, user: dict = Depends(need("audit")), conn=Depends(get_conn)) -> list[dict]:
    return db.rows(conn, "SELECT id, ts, actor, action, target, details FROM audit_log ORDER BY id DESC LIMIT ?", (limit,))
