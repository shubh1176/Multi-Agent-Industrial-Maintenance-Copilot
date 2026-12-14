"""Streamlit front end. Talks only to the API, so it works the same on a laptop or a workshop server.

    uv run streamlit run maintagent/ui/app.py
"""

from __future__ import annotations

import os
import re

import httpx
import pandas as pd
import streamlit as st

API = os.environ.get("MA_API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="Maintenance Agent", page_icon="🔧", layout="wide")


# ------------------------------------------------------------------ API helpers

def api(method: str, path: str, **kw):
    headers = {"Authorization": f"Bearer {st.session_state.get('token', '')}"}
    try:
        r = httpx.request(method, f"{API}{path}", headers=headers, timeout=900, **kw)
    except httpx.HTTPError as e:
        st.error(f"API unreachable at {API}: {e}")
        st.stop()
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text
        raise RuntimeError(f"{r.status_code}: {detail}")
    return r.json() if r.headers.get("content-type", "").startswith("application/json") else r.content


def safe(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except RuntimeError as e:
        st.error(str(e))
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def page_png(token: str, manual_id: int, page: int) -> bytes:
    r = httpx.get(f"{API}/manuals/{manual_id}/page/{page}.png", headers={"Authorization": f"Bearer {token}"}, timeout=60)
    r.raise_for_status()
    return r.content


# ------------------------------------------------------------------ login

if "me" not in st.session_state:
    st.title("🔧 Maintenance Agent")
    st.caption("Offline maintenance assistant that learns your equipment manuals.")
    with st.form("login"):
        tok = st.text_input("Access token", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted and tok:
        st.session_state.token = tok
        me = safe(api, "GET", "/me")
        if me:
            st.session_state.me = me
            st.rerun()
    st.stop()

me = st.session_state.me
role = me["role"]
health = safe(api, "GET", "/health") or {}
with st.sidebar:
    st.markdown(f"**{me['username']}** · {role} · clearance **{me['clearance_label']}**")
    st.caption(f"Model: {health.get('llm', '?')} " + ("🟢" if health.get("llm_available") else "🔴 offline"))
    pages = ["Troubleshoot", "Work orders", "Fleet", "Parts", "Manuals"] + (["Admin"] if role == "admin" else [])
    if role == "stores":
        pages = ["Parts", "Troubleshoot"]
    page = st.radio("Go to", pages, label_visibility="collapsed")
    if st.button("Sign out"):
        st.session_state.clear()
        st.rerun()


def show_reply(meta: dict) -> None:
    """Citations (with page images), safety warnings and verification info under an answer."""
    for w in meta.get("warnings", []):
        (st.error if w["level"] == "WARNING" else st.warning)(f"**{w['level']}** (p.{w['page']}): {w['text'][:400]}")
    cites = meta.get("citations", [])
    if cites:
        cols = st.columns(min(4, len(cites)))
        for i, c in enumerate(cites[:4]):
            with cols[i]:
                with st.popover(f"📄 p.{c['page']}" + (f" ({c['label']})" if c.get("label") else "")):
                    st.caption(c.get("title") or "")
                    try:
                        st.image(page_png(st.session_state.token, c["manual_id"], c["page"]))
                    except httpx.HTTPError:
                        st.write("Page image unavailable.")
    v = meta.get("data", {}).get("verification")
    if v:
        st.caption(f"✅ Self-check: {v['supported']}/{v['total']} statements verified against the cited pages.")
    meta_data = meta.get("data", {})
    if meta.get("kind") == "diagnosis" and meta_data.get("parts"):
        st.dataframe(pd.DataFrame([{"part": p["name"], "NSN": p.get("nsn"), "in stock": p["in_stock"], "qty": p["qty"],
                                    "location": p.get("location"), "swap from (needs approval)": ", ".join(s["tag"] for s in p.get("swap_from", []))}
                                   for p in meta_data["parts"]]), hide_index=True)


def root_cause_hint(diagnosis: str) -> str:
    """'Check for clogged fuel filter (refer to para 3.12.2). (p=0.92)' -> 'Clogged fuel filter'."""
    t = re.sub(r"\s*\(p=[\d.]+\)\s*$", "", diagnosis)
    t = re.sub(r"\s*\((refer to|see) [^)]*\)\.?", "", t, flags=re.I)
    t = re.sub(r"^(check|inspect|test)( for)?\s+", "", t, flags=re.I).strip(" .")
    return t[:1].upper() + t[1:]


# ------------------------------------------------------------------ pages

def troubleshoot() -> None:
    st.header("Troubleshoot")
    assets = safe(api, "GET", "/assets") or []
    if not assets:
        st.info("No equipment registered yet.")
        return
    labels = {f"{a['tag']} · {a['model']} · {a['status']}": a for a in assets}
    pick = st.selectbox("Equipment", list(labels))
    asset = labels[pick]
    key = f"session_{asset['id']}"
    c1, c2 = st.columns([2, 5])
    if c1.button("New conversation", width="stretch") or key not in st.session_state:
        st.session_state[key] = safe(api, "POST", "/sessions", json={"asset_id": asset["id"]})["session_id"]
    sid = st.session_state[key]
    c2.caption(f"Session #{sid} · hours {asset['usage_hours']:.0f} · {asset.get('location') or ''}")

    with st.expander("📷 Photo: read nameplate, fault display or damage"):
        task = st.radio("What is in the photo?", ["nameplate", "display", "damage"], horizontal=True)
        img = st.file_uploader("Photo", type=["jpg", "jpeg", "png"], key=f"img_{sid}")
        if img and st.button("Analyze photo"):
            with st.spinner("Reading photo…"):
                res = safe(api, "POST", f"/vision/{task}", files={"file": (img.name, img.getvalue())})
            if res:
                st.json(res["extracted"])
                if res.get("matched_asset"):
                    st.success(f"Matches asset {res['matched_asset']['tag']}")

    for m in safe(api, "GET", f"/sessions/{sid}/messages") or []:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                st.caption(f"agent: {m['meta'].get('agent')}")
                show_reply(m["meta"])
    last = (safe(api, "GET", f"/sessions/{sid}/messages") or [{}])[-1]
    if last.get("meta", {}).get("kind") == "choose":
        opts = next((a["options"] for a in last["meta"].get("actions", []) if a.get("type") == "choose_fault"), [])
        cols = st.columns(max(1, len(opts)))
        for i, (col, o) in enumerate(zip(cols, opts), 1):
            if col.button(f"{i}. {o['label'][:48]} (p.{o['page']})", key=f"ch_{sid}_{i}", width="stretch"):
                with st.spinner("Thinking…"):
                    safe(api, "POST", f"/sessions/{sid}/messages", json={"text": str(i)})
                st.rerun()
    if last.get("meta", {}).get("kind") == "question":
        cols = st.columns(4)
        for col, (label, txt) in zip(cols, [("✅ OK", "ok, normal"), ("❌ Problem found", "not ok, problem found"),
                                             ("⏭ Can't check", "can't check"), ("🤷 Not sure", "not sure")]):
            if col.button(label):
                with st.spinner("Thinking…"):
                    safe(api, "POST", f"/sessions/{sid}/messages", json={"text": txt})
                st.rerun()
    if last.get("meta", {}).get("kind") == "diagnosis" and role in ("technician", "supervisor", "admin"):
        if st.button("📝 Draft work order from this diagnosis", type="primary"):
            r = safe(api, "POST", f"/sessions/{sid}/work_order")
            if r:
                st.success(f"Work order #{r['work_order_id']} drafted; waiting for supervisor approval.")
    if prompt := st.chat_input("Describe the fault, or ask about a procedure, spec or part"):
        with st.spinner("Agents working…"):
            safe(api, "POST", f"/sessions/{sid}/messages", json={"text": prompt})
        st.rerun()


def work_orders() -> None:
    st.header("Work orders")
    status = st.segmented_control("Status", ["draft", "approved", "closed", "rejected"], default="draft")
    wos = safe(api, "GET", "/work_orders", params={"status": status}) or []
    users = {u["username"]: u["id"] for u in (safe(api, "GET", "/users") or []) if u["role"] == "technician"}
    if not wos:
        st.info("Nothing here.")
    for w in wos:
        with st.expander(f"#{w['id']} · {w['title']} · P{w['priority']} · {w['est_hours']} h · {w['kind']}"):
            st.markdown(f"**Diagnosis:** {w.get('diagnosis') or '—'}")
            for s in w["steps"]:
                st.markdown(f"- {s['text']} _(p.{s.get('page')})_")
            if w["parts"]:
                st.dataframe(pd.DataFrame([{"part": p.get("name"), "NSN": p.get("nsn"), "in stock": p.get("in_stock"),
                                            "qty": p.get("qty")} for p in w["parts"]]), hide_index=True)
            if w["status"] == "draft" and role in ("supervisor", "admin"):
                c1, c2, c3 = st.columns([2, 1, 1])
                who = c1.selectbox("Assign to", ["—"] + list(users), key=f"as_{w['id']}")
                if c2.button("Approve", key=f"ap_{w['id']}", type="primary"):
                    safe(api, "POST", f"/work_orders/{w['id']}/decision", json={"approve": True, "assignee_id": users.get(who)})
                    st.rerun()
                if c3.button("Reject", key=f"rj_{w['id']}"):
                    safe(api, "POST", f"/work_orders/{w['id']}/decision", json={"approve": False})
                    st.rerun()
            if w["status"] in ("approved", "in_progress") and role != "stores":
                rc = st.text_input("Confirmed root cause", key=f"rc_{w['id']}", value=root_cause_hint(w.get("diagnosis") or ""))
                fixed = st.checkbox("Fault fixed", value=True, key=f"fx_{w['id']}")
                batch = st.text_input("Fuel batch / other factor (optional)", key=f"fb_{w['id']}")
                if st.button("Close job", key=f"cl_{w['id']}", type="primary"):
                    safe(api, "POST", f"/work_orders/{w['id']}/close",
                         json={"root_cause": rc, "fixed": fixed, "attributes": {"fuel_batch": batch} if batch else {}})
                    st.success("Closed. The agent will remember this case.")
                    st.rerun()
            if w["status"] == "closed":
                st.markdown(f"**Root cause:** {w['root_cause']}")


def fleet_page() -> None:
    st.header("Fleet")
    r = safe(api, "GET", "/fleet/readiness") or {}
    c = st.columns(5)
    c[0].metric("Units", r.get("total", 0))
    c[1].metric("Ready", r.get("ready", 0))
    c[2].metric("Down", r.get("down", 0))
    c[3].metric("Readiness", f"{r.get('readiness_rate', 0):.0%}")
    c[4].metric("Waiting on parts", r.get("waiting_parts", 0))
    if r.get("by_model"):
        st.dataframe(pd.DataFrame(r["by_model"]).T, width="stretch")
    if role not in ("supervisor", "admin"):
        return
    t1, t2, t3 = st.tabs(["Readiness planner", "Fault patterns", "Failure risk"])
    with t1:
        models = {"All": None} | {m["name"]: m["id"] for m in safe(api, "GET", "/models") or []}
        c1, c2, c3 = st.columns(3)
        target = c1.number_input("Units needed ready", 1, 500, max(1, r.get("ready", 0) + 2))
        days = c2.number_input("Within days", 1, 60, 5)
        model = c3.selectbox("Equipment", list(models))
        if st.button("Make plan", type="primary"):
            p = safe(api, "POST", "/plan/readiness", json={"target_ready": int(target), "horizon_days": int(days), "model_id": models[model]})
            if p:
                (st.success if p["meets_target"] else st.warning)(p["summary"])
                if p["plan"]:
                    st.dataframe(pd.DataFrame(p["plan"]), hide_index=True)
                for x in p["risks"]:
                    st.markdown(f"- ⚠ {x}")
    with t2:
        for p in safe(api, "GET", "/fleet/patterns") or []:
            st.markdown(f"**{p['symptom']}**: {p['events']} events on {', '.join(p['assets'])} ({p['first'][:10]} → {p['last'][:10]})")
            st.caption(p["assessment"])
    with t3:
        risk = safe(api, "GET", "/fleet/risk") or []
        if risk:
            df = pd.DataFrame([{**x, "overdue": "; ".join(o["task"][:50] for o in x["overdue_services"])} for x in risk])
            st.dataframe(df[["tag", "model", "status", "hours", "risk", "level", "model_fit", "overdue"]], hide_index=True)


def parts_page() -> None:
    st.header("Parts")
    q = st.text_input("Where is this part used? (name or NSN)")
    if q:
        res = safe(api, "GET", "/kg/where_used", params={"q": q}) or {"matches": []}
        for m in res["matches"][:5]:
            st.markdown(f"**{(m['names'] or [m['part']])[0]}** `{m['part']}`: "
                        f"{', '.join(x['name'] for x in m['models']) or '—'}; fixes {len(m['faults'])} listed fault(s)")
            if m.get("shared_across_models"):
                st.caption("Common part: the same item is listed for several equipment models (useful for cross-fleet supply).")
    inv = safe(api, "GET", "/inventory") or []
    st.subheader(f"Stock ({len(inv)} items)")
    if inv:
        st.dataframe(pd.DataFrame(inv)[["name", "nsn", "part_number", "qty", "min_qty", "location", "lead_time_days"]], hide_index=True)
    if role in ("stores", "supervisor", "admin"):
        up = st.file_uploader("Import stock CSV (name, nsn, part_number, qty, min_qty, location, lead_time_days)", type=["csv"])
        if up and st.button("Import"):
            r = safe(api, "POST", "/inventory/import", files={"file": (up.name, up.getvalue())})
            if r:
                st.success(f"Imported {r['imported']} rows")
        sug = safe(api, "GET", "/reorders/suggest") or []
        if sug:
            st.subheader("Reorder suggestions")
            for s in sug[:20]:
                c1, c2 = st.columns([5, 1])
                c1.write(f"{s['name']} ({s['nsn'] or '—'}): {s['qty_on_hand']}/{s['min_qty']} on hand, used {s['used_90d']} in 90 d → order **{s['suggested_qty']}**")
                if c2.button("Draft", key=f"ro_{s['inventory_item_id']}"):
                    safe(api, "POST", "/reorders", json={"inventory_item_id": s["inventory_item_id"], "qty": s["suggested_qty"], "reason": "below minimum"})
                    st.toast("Reorder drafted")


def manuals_page() -> None:
    st.header("Manuals")
    mans = safe(api, "GET", "/manuals") or []
    if mans:
        st.dataframe(pd.DataFrame(mans), hide_index=True)
    if role != "admin":
        return
    st.subheader("Add equipment & upload a manual")
    models = {m["name"]: m["id"] for m in safe(api, "GET", "/models") or []}
    with st.form("new_model"):
        c1, c2 = st.columns(2)
        name = c1.text_input("New equipment model")
        cat = c2.text_input("Category", "general")
        if st.form_submit_button("Add model") and name:
            safe(api, "POST", "/models", json={"name": name, "category": cat})
            st.rerun()
    if models:
        with st.form("upload"):
            model = st.selectbox("Equipment model", list(models))
            f = st.file_uploader("Manual (PDF)", type=["pdf"])
            c1, c2 = st.columns(2)
            cls = c1.selectbox("Classification", ["auto-detect", "0 PUBLIC", "1 RESTRICTED", "2 CONFIDENTIAL", "3 SECRET"])
            maxp = c2.number_input("Page limit (0 = all)", 0, 5000, 0)
            if st.form_submit_button("Upload & learn", type="primary") and f:
                r = safe(api, "POST", "/manuals", files={"file": (f.name, f.getvalue(), "application/pdf")},
                         data={"model_id": models[model], **({"classification": cls[0]} if cls[0].isdigit() else {}),
                               **({"max_pages": int(maxp)} if maxp else {})})
                if r:
                    st.session_state.watch_job = r["job_id"]
    if jid := st.session_state.get("watch_job"):
        j = safe(api, "GET", f"/jobs/{jid}")
        if j:
            st.progress(j["progress"] or 0.0, text=f"{j['stage']}: {j['message'] or ''}")
            if j["status"] in ("running", "queued") and st.button("Refresh"):
                st.rerun()
            if j["status"] == "done":
                st.success("Done: " + ", ".join(f"{k}={v}" for k, v in j["stats"].items() if not isinstance(v, dict)))

    st.subheader("Review what the agent was unsure about")
    review = [m for m in mans if m["open_questions"]]
    if not review:
        st.caption("No open questions.")
    for m in review:
        with st.expander(f"{m['title'][:80]}: {m['open_questions']} open"):
            for q in [x for x in safe(api, "GET", f"/manuals/{m['id']}/review") or [] if x["status"] == "open"][:25]:
                st.markdown(f"**[{q['item_type']}]" + (f" p.{q['page']}" if q["page"] else "") + f"**: {q['question']}")
                if q["page"]:
                    with st.popover("Show page"):
                        st.image(page_png(st.session_state.token, m["id"], q["page"]))
                hint = ("approve / reject / or lines 'check => action'" if q["item_type"] == "fault"
                        else "0-3" if q["item_type"] == "classification" else "note, or 'dismiss'")
                a = st.text_input(f"Answer ({hint})", key=f"q_{q['id']}")
                if st.button("Submit", key=f"qs_{q['id']}") and a:
                    safe(api, "POST", f"/review/{q['id']}", json={"answer": a})
                    st.rerun()
            if m["status"] == "review" and st.button("Activate manual", key=f"act_{m['id']}"):
                safe(api, "POST", f"/manuals/{m['id']}/activate")
                st.rerun()


def admin_page() -> None:
    st.header("Admin")
    v = safe(api, "GET", "/audit/verify") or {}
    (st.success if v.get("ok") else st.error)(f"Audit chain: {'intact' if v.get('ok') else 'BROKEN: ' + str(v)} ({v.get('entries', 0)} entries)")
    st.dataframe(pd.DataFrame(safe(api, "GET", "/audit", params={"limit": 200}) or []), hide_index=True)
    st.subheader("Knowledge graph")
    st.json(safe(api, "GET", "/kg/stats") or {})
    st.subheader("Users")
    st.dataframe(pd.DataFrame(safe(api, "GET", "/users") or []), hide_index=True)
    with st.form("nu"):
        c = st.columns(4)
        un = c[0].text_input("Username")
        rl = c[1].selectbox("Role", ["technician", "supervisor", "stores", "admin"])
        cl = c[2].number_input("Clearance", 0, 3, 0)
        sk = c[3].text_input("Skills (comma)")
        if st.form_submit_button("Create user") and un:
            r = safe(api, "POST", "/users", json={"username": un, "role": rl, "clearance": int(cl),
                                                  "skills": [s.strip() for s in sk.split(",") if s.strip()]})
            if r:
                st.code(r["token"])
                st.caption(r["note"])


{"Troubleshoot": troubleshoot, "Work orders": work_orders, "Fleet": fleet_page, "Parts": parts_page,
 "Manuals": manuals_page, "Admin": admin_page}[page]()
