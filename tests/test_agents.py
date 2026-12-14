from maintagent.agents import diagnostician, planner, researcher, safety, supervisor
from maintagent.agents.base import Ctx
from maintagent.core import db, workorders


def _ctx(conn, env, role="tech"):
    user = db.row(conn, "SELECT * FROM users WHERE id = ?", (env["users"][role],))
    asset = db.row(conn, "SELECT * FROM asset WHERE id = ?", (env["asset_id"],))
    sid = db.insert(conn, "chat_session", {"user_id": user["id"], "asset_id": asset["id"]})
    return Ctx(conn=conn, llm=env["llm"], user=user, asset=asset, session_id=sid, state={})


def test_parse_answer():
    assert diagnostician.parse_answer("not ok, filter is clogged") == "found"
    assert diagnostician.parse_answer("looks fine") == "ok"
    assert diagnostician.parse_answer("no problem there") == "ok"
    assert diagnostician.parse_answer("can't reach it") == "cant"


def test_guided_troubleshooting_converges(env):
    with db.session() as conn:
        ctx = _ctx(conn, env)
        r = supervisor.handle_message(ctx, "engine fails to start this morning")
        assert r["agent"] == "diagnostician" and r["kind"] == "question"
        first = ctx.state["diag"]["pending"]
        hyps = {h["idx"]: h for h in ctx.state["diag"]["hyps"]}
        # Answer: everything ok except the fuel filter
        for _ in range(4):
            pending = ctx.state["diag"].get("pending")
            if pending is None:
                break
            found = "filter" in hyps[pending]["check"].lower()
            r = supervisor.handle_message(ctx, "not ok, clogged" if found else "ok")
        assert r["kind"] == "diagnosis"
        assert "fuel filter" in r["text"].lower()
        assert first is not None
        # Parts: fuel filter out of stock → flagged
        parts = r["data"]["parts"]
        assert parts and parts[0]["in_stock"] is False
        assert r["citations"] and r["citations"][0]["page"] == 3
        wid = workorders.draft_from_session(conn, ctx.session_id, ctx.user)
        wo = db.row(conn, "SELECT * FROM work_order WHERE id = ?", (wid,))
        assert wo["status"] == "draft"


def test_case_memory_reorders_priors(env):
    from maintagent.core import memory
    with db.session() as conn:
        for _ in range(3):
            memory.add_case(conn, env["llm"], env["model_id"], "Engine fails to start", "Battery voltage low; recharge or replace battery")
        ctx = _ctx(conn, env)
        f = db.row(conn, "SELECT id FROM fault_entry WHERE symptom LIKE 'Engine Fails%'")
        diagnostician.begin(ctx, f["id"], "engine fails to start")
        top = max(ctx.state["diag"]["hyps"], key=lambda h: h["p"])
        assert "battery" in top["check"].lower()


def test_safety_verifier():
    src = {"S1": "Tighten the filter cover bolts to 25 lb-ft (34 Nm)."}
    out = safety.verify([{"text": "Tighten the filter cover bolts to 25 lb-ft.", "source": "S1"},
                         {"text": "Tighten the filter cover bolts to 40 lb-ft.", "source": "S1"},
                         {"text": "Replace the turbocharger.", "source": "S1"}], src)
    assert out["supported"] == 1 and len(out["removed"]) == 2


def test_researcher_drops_unsupported_claims(env):
    def responder(messages, schema):
        if schema and "steps" in schema.get("properties", {}):
            import re
            body = messages[-1]["content"]
            sid = re.findall(r'<excerpt id="(S\d+)"', body[: body.index("filter wrench")])[-1]
            return {"found": True, "summary": "Fuel filter replacement",
                    "steps": [{"text": "Remove the fuel filter element using a filter wrench.", "source": sid},
                              {"text": "Tighten the cover bolts to 99 lb-ft.", "source": sid}]}
        return None
    env["llm"].responder = responder
    with db.session() as conn:
        ctx = _ctx(conn, env)
        r = researcher.handle(ctx, "how to replace the fuel filter")
        assert "filter wrench" in r["text"]
        assert "99" not in r["text"].split("Exact values")[0]
        assert r["data"]["verification"]["supported"] == 1
        assert any("flammable" in w["text"] for w in r["warnings"])
    env["llm"].responder = None


def test_readiness_plan(env):
    with db.session() as conn:
        db.insert(conn, "work_order", {"asset_id": env["asset_id"], "title": "fix", "est_hours": 4, "status": "approved",
                                       "parts": [{"name": "FILTER", "in_stock": False, "lead_time_days": 3, "swap_from": []}]})
        p = planner.readiness_plan(conn, target_ready=2, horizon_days=5)
        assert p["ready_now"] == 1 and p["needed"] == 1
        assert p["plan"][0]["ready_by_day"] >= 3 and p["meets_target"]
        p2 = planner.readiness_plan(conn, target_ready=2, horizon_days=2)
        assert not p2["meets_target"]
