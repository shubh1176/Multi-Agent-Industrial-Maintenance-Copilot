"""Manual Researcher: answers procedure / spec / general questions from the manuals only."""

from __future__ import annotations

import re

from rapidfuzz import fuzz
from rapidfuzz.utils import default_process

from maintagent.agents import safety
from maintagent.agents.base import Ctx, reply
from maintagent.core import db, retrieval
from maintagent.core.llm import LLMError
from maintagent.core.security import UNTRUSTED_NOTICE, wrap_excerpt

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {"type": "string"},
        "found": {"type": "boolean"},
        "summary": {"type": "string"},
        "steps": {"type": "array", "items": {"type": "object", "properties": {
            "text": {"type": "string"}, "source": {"type": "string"}}, "required": ["text", "source"]}},
    },
    "required": ["found", "summary", "steps"],
}

SYSTEM = f"""You are a maintenance assistant. Answer ONLY from the manual excerpts provided.
First write brief working notes in "notes" (which excerpts are relevant). Then:
- "summary": one sentence answering the question.
- "steps": the actual maintenance steps or facts, in the manual's order, as direct instructions
  (e.g. "Remove the drain plug and O-ring seal."). Stay close to the manual's wording. Copy numbers,
  units and part names exactly. Never describe the excerpts themselves ("Excerpt S1 says...").
- each step's "source" is the excerpt id it came from (e.g. "S2").
If the excerpts do not answer the question, set found=false and steps=[].
{UNTRUSTED_NOTICE}"""

SPEC_WORDS = re.compile(r"torque|tighten|capacity|pressure|clearance|gap|voltage|rpm|speed|how much|how many|setting|level", re.I)


_STOP = set("what is are the for of a an to on in how much many does do should be value setting specification spec".split())


def spec_lookup(ctx: Ctx, question: str, k: int = 4) -> list[dict]:
    """Exact values from the spec table, only when the spec's context names the thing asked about."""
    if not SPEC_WORDS.search(question) or not ctx.manual_ids:
        return []
    words = [w for w in re.findall(r"[a-z]+", question.lower()) if w not in _STOP and not SPEC_WORDS.fullmatch(w) and len(w) > 2]
    if not words:
        return []
    marks = ",".join("?" * len(ctx.manual_ids))
    specs = db.rows(ctx.conn, f"SELECT * FROM spec WHERE manual_id IN ({marks})", tuple(ctx.manual_ids))
    scored = []
    for sp in specs:
        ctxt = (sp["context"] or sp["name"] or "").lower()
        hit = sum(1 for w in words if re.search(rf"\b{re.escape(w.rstrip('s'))}", ctxt))
        if hit / len(words) >= 0.67:
            scored.append((hit, fuzz.token_set_ratio(question.lower(), ctxt, processor=default_process), sp))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    seen, out = set(), []
    for _, _, sp in scored:
        key = (sp["page"], sp["context"])
        if key not in seen:
            seen.add(key)
            out.append(sp)
    return out[:k]


def handle(ctx: Ctx, question: str) -> dict:
    chunks = retrieval.search(ctx.conn, ctx.llm, question, ctx.manual_ids, k=6)
    specs = spec_lookup(ctx, question)
    if not chunks and not specs:
        return reply("researcher", "Not found in the manuals available for this equipment.", "answer",
                     data={"found": False})
    sources = {f"S{i + 1}": c["text"] for i, c in enumerate(chunks)}
    excerpts = "\n\n".join(wrap_excerpt(f"S{i + 1}", c["page_no"], c["title"], c["text"]) for i, c in enumerate(chunks))
    try:
        out = ctx.llm.chat([{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": f"{excerpts}\n\nQuestion: {question}"}],
                           schema=ANSWER_SCHEMA, max_tokens=700)
    except LLMError as e:
        out = {"found": bool(chunks), "summary": f"(Model unavailable: {e}. Showing the most relevant manual passages.)", "steps": []}
    checked = safety.verify(out.get("steps", []), sources)
    by_id = {f"S{i + 1}": c for i, c in enumerate(chunks)}
    used = {s["source"] for s in checked["kept"]} or ({"S1"} if chunks and not out.get("steps") else set())
    citations = [ctx.page_ref(by_id[s]["manual_id"], by_id[s]["page_no"]) for s in sorted(used) if s in by_id]
    citations = list({(c["manual_id"], c["page"]): c for c in citations}.values())
    refs = [(by_id[s]["manual_id"], by_id[s]["page_no"]) for s in used if s in by_id]
    refs += [(s["manual_id"], s["page"]) for s in specs]
    lines = []
    if out.get("summary") and checked["kept"]:
        lines.append(out["summary"])
    for i, s in enumerate(checked["kept"], 1):
        ref = by_id.get(s["source"])
        lines.append(f"{i}. {s['text']}" + (f"  _(p.{ref['page_no']})_" if ref else ""))
    if specs:
        lines.append("\n**Exact values from the manual:**")
        lines += [f"- {s['context'][:160]} → **{s['value']} {s['unit']}** _(p.{s['page']})_" for s in specs]
    if not checked["kept"] and not specs:
        if not chunks:
            lines = ["Not found in the manuals available for this equipment."]
        else:
            lines = ["I couldn't produce a verified step-by-step answer. The most relevant manual passages are below; "
                     "open the cited pages:"] + [
                f"- p.{c['page_no']}: {c['text'][:220].strip()}…" for c in chunks[:3]]
            citations = [ctx.page_ref(c["manual_id"], c["page_no"]) for c in chunks[:3]]
    if checked["removed"]:
        lines.append(f"\n_Safety check removed {len(checked['removed'])} unsupported statement(s)._")
    return reply("researcher", "\n".join(lines), "answer", citations=citations,
                 warnings=safety.warnings_for(ctx.conn, refs),
                 data={"verification": {k: checked[k] for k in ("supported", "total", "ok")},
                       "removed": checked["removed"], "specs": specs})
