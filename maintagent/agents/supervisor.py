"""Supervisor: routes each message to a specialist agent (LangGraph state machine).

route ─┬─ diagnose        (new fault description → guided troubleshooting)
       ├─ diagnose_answer (technician's result for the pending check)
       ├─ research        (procedures, specs, general manual questions)
       ├─ logistics       (parts, stock, where-used)
       ├─ planner         (readiness targets)
       └─ fleet           (patterns, failure risk)
             ↓
          finalize (fallbacks, audit, persistence)
"""

from __future__ import annotations

import json
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from maintagent.agents import diagnostician, logistics, planner, researcher
from maintagent.agents.base import Ctx, reply
from maintagent.analytics import fleet, predict
from maintagent.core import db
from maintagent.core.llm import LLMError
from maintagent.core.security import append_audit

INTENTS = ["diagnose", "research", "logistics", "planner", "fleet"]
ROUTE_SCHEMA = {"type": "object", "properties": {"intent": {"type": "string", "enum": INTENTS}}, "required": ["intent"]}
ROUTE_PROMPT = """Classify a maintenance technician's message into one intent:
- diagnose: describes a fault/symptom/problem with the equipment
- research: asks how to do a procedure, a specification value, or something in the manual
- logistics: asks about parts, stock, part numbers, where a part is used
- planner: asks to plan readiness / how many units can be ready by a date
- fleet: asks about fleet-wide patterns, trends, failure risk, which units are likely to fail
Message: {text}"""

_RULES = [
    ("planner", re.compile(r"\b(ready by|readiness plan|need \d+ .*ready|plan .*ready|how many .*ready)\b", re.I)),
    ("fleet", re.compile(r"\b(pattern|trend|fleet|likely to fail|failure risk|risk|predict|cluster|common cause)\b", re.I)),
    ("logistics", re.compile(r"\b(stock|in stock|nsn|part number|spare|inventory|where (is|are) .* used|which .* use|\d{4}-\d{2}-\d{3}-\d{4})\b", re.I)),
    ("diagnose", re.compile(r"\b(won'?t|will not|doesn'?t|does not|fails?|failing|not (starting|working)|leak|smoke|noise|overheat|"
                            r"vibrat|stall|no power|low power|dead|warning light|fault code|error|knock|misfir|hard start)", re.I)),
    ("research", re.compile(r"^(how (do|to|should)|what (is|are) the|what's the|where is|procedure|steps to|torque|specification|capacity|explain)\b|\?$", re.I)),
]


class State(TypedDict, total=False):
    ctx: Ctx
    text: str
    intent: str
    reply: dict


def classify(ctx: Ctx, text: str) -> str:
    if ctx.state.get("diag", {}).get("pending") is not None:
        return "diagnose_answer"
    if ctx.state.get("diag_choices") and diagnostician.pick_choice(ctx, text) is not None:
        return "diagnose_choose"
    for intent, rx in _RULES:
        if rx.search(text):
            return intent
    try:
        return ctx.llm.chat([{"role": "user", "content": ROUTE_PROMPT.format(text=text)}], schema=ROUTE_SCHEMA, max_tokens=20)["intent"]
    except (LLMError, KeyError, TypeError):
        return "research"


def _route(state: State) -> State:
    return {"intent": classify(state["ctx"], state["text"])}


def _diagnose(state: State) -> State:
    ctx, text = state["ctx"], state["text"]
    if state["intent"] == "diagnose_answer":
        return {"reply": diagnostician.answer(ctx, text)}
    if state["intent"] == "diagnose_choose":
        return {"reply": diagnostician.begin(ctx, diagnostician.pick_choice(ctx, text), ctx.state.get("diag_description", ""))}
    r = diagnostician.start(ctx, text)
    return {"reply": r} if r else {"reply": researcher.handle(ctx, text), "intent": "research"}


def _research(state: State) -> State:
    return {"reply": researcher.handle(state["ctx"], state["text"])}


def _logistics(state: State) -> State:
    return {"reply": logistics.handle(state["ctx"], state["text"])}


def _planner(state: State) -> State:
    text = state["text"]
    nums = [int(n) for n in re.findall(r"\b(\d{1,3})\b", text)]
    days = 7
    m = re.search(r"(\d+)\s*(day|days|d)\b", text, re.I)
    if m:
        days = int(m.group(1))
    elif re.search(r"tomorrow", text, re.I):
        days = 1
    elif re.search(r"next week|by (mon|tue|wed|thu|fri|sat|sun)", text, re.I):
        days = 7
    target = next((n for n in nums if not m or n != int(m.group(1))), 1)
    ctx = state["ctx"]
    p = planner.readiness_plan(ctx.conn, target, days, ctx.model_id)
    lines = [p["summary"]]
    lines += [f"- {e['tag']}: {e['est_hours']} h by {e['technician']}, ready ~{e['ready_by']}" + ("" if e["feasible"] else " ⚠ not in time")
              for e in p["plan"][:8]]
    if p["risks"]:
        lines.append("\n**Risks:**")
        lines += [f"- {r}" for r in p["risks"][:6]]
    return {"reply": reply("planner", "\n".join(lines), "plan", data=p)}


def _fleet(state: State) -> State:
    conn = state["ctx"].conn
    if re.search(r"risk|likely to fail|predict", state["text"], re.I):
        risk = predict.failure_risk(conn)[:8]
        lines = ["**Highest failure risk (next 100 h):**"] + [
            f"- {r['tag']} ({r['model']}): {r['risk']:.0%}" + (f"; overdue: {r['overdue_services'][0]['task'][:60]}" if r["overdue_services"] else "")
            for r in risk]
        return {"reply": reply("fleet", "\n".join(lines), "table", data={"risk": risk})}
    pats = fleet.patterns(conn)
    if not pats:
        return {"reply": reply("fleet", "No repeated fault pattern across units in the last 60 days.", "answer", data={"patterns": []})}
    lines = ["**Fleet fault patterns (last 60 days):**"] + [
        f"- {p['symptom']}: {p['events']} events on {', '.join(p['assets'])}. {p['assessment']}" for p in pats[:5]]
    return {"reply": reply("fleet", "\n".join(lines), "table", data={"patterns": pats})}


def _finalize(state: State) -> State:
    ctx = state["ctx"]
    r = state["reply"]
    r["intent"] = state.get("intent")
    append_audit(ctx.conn, ctx.user["username"], f"agent.{r['agent']}", f"session:{ctx.session_id}",
                 {"intent": r["intent"], "kind": r["kind"], "citations": [(c["manual_id"], c["page"]) for c in r["citations"]]})
    return {"reply": r}


def _pick(state: State) -> str:
    return {"diagnose_answer": "diagnose", "diagnose_choose": "diagnose"}.get(state["intent"], state["intent"])


def build_graph():
    g = StateGraph(State)
    g.add_node("route", _route)
    for name, fn in [("diagnose", _diagnose), ("research", _research), ("logistics", _logistics),
                     ("planner", _planner), ("fleet", _fleet), ("finalize", _finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "route")
    g.add_conditional_edges("route", _pick, {i: i for i in INTENTS})
    for i in INTENTS:
        g.add_edge(i, "finalize")
    g.add_edge("finalize", END)
    return g.compile()


_GRAPH = None


def handle_message(ctx: Ctx, text: str) -> dict:
    """Run one technician message through the agent graph and persist the exchange."""
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    db.insert(ctx.conn, "chat_message", {"session_id": ctx.session_id, "role": "user", "content": text})
    out: dict[str, Any] = _GRAPH.invoke({"ctx": ctx, "text": text})
    r = out["reply"]
    db.insert(ctx.conn, "chat_message", {"session_id": ctx.session_id, "role": "assistant", "content": r["text"],
                                         "meta": json.loads(json.dumps({k: v for k, v in r.items() if k != "text"}, default=str))})
    db.update(ctx.conn, "chat_session", ctx.session_id, {"state": json.loads(json.dumps(ctx.state, default=str))})
    return r
