"""Photo understanding with a local vision model: nameplates, fault displays, visible damage."""

from __future__ import annotations

import sqlite3

from rapidfuzz import fuzz

from maintagent.config import get_settings
from maintagent.core import db
from maintagent.core.llm import LLM, LLMError

SCHEMAS = {
    "nameplate": {"type": "object", "properties": {
        "model": {"type": "string"}, "serial": {"type": "string"}, "nsn": {"type": "string"}, "other_text": {"type": "string"}},
        "required": ["model", "serial"]},
    "display": {"type": "object", "properties": {
        "codes": {"type": "array", "items": {"type": "string"}}, "messages": {"type": "array", "items": {"type": "string"}}},
        "required": ["codes", "messages"]},
    "damage": {"type": "object", "properties": {
        "component": {"type": "string"}, "findings": {"type": "array", "items": {"type": "string"}},
        "severity": {"type": "string", "enum": ["none", "minor", "moderate", "severe"]}, "suggested_symptom": {"type": "string"}},
        "required": ["component", "findings", "severity"]},
}
PROMPTS = {
    "nameplate": "Read this equipment identification plate. Copy the model, serial number and NSN exactly as printed.",
    "display": "Read this control panel or diagnostic display. List any fault codes and status messages exactly as shown.",
    "damage": "Inspect this photo of a machine part. Name the component and list visible damage (cracks, leaks, corrosion, "
              "wear, burns, loose or missing parts). Be literal; do not guess what is not visible.",
}


class VisionUnavailable(RuntimeError):
    pass


def analyze(conn: sqlite3.Connection, llm: LLM, image: bytes, task: str) -> dict:
    if task not in SCHEMAS:
        raise ValueError(f"task must be one of {list(SCHEMAS)}")
    model = get_settings().vision_model
    installed = getattr(llm, "installed_models", lambda: [model])()
    if installed and not any(m.startswith(model.split(":")[0]) for m in installed):
        raise VisionUnavailable(f"Vision model '{model}' is not installed. Run: ollama pull {model}")
    try:
        out = llm.chat([{"role": "user", "content": PROMPTS[task]}], schema=SCHEMAS[task], images=[image], model=model, max_tokens=400)
    except LLMError as e:
        raise VisionUnavailable(str(e)) from e
    result = {"task": task, "extracted": out}
    if task == "nameplate":
        assets = db.rows(conn, "SELECT a.id, a.tag, a.serial, m.name model FROM asset a JOIN equipment_model m ON m.id = a.model_id")
        best = max(assets, key=lambda a: fuzz.ratio((a["serial"] or "").lower(), (out.get("serial") or "").lower()), default=None)
        if best and fuzz.ratio((best["serial"] or "").lower(), (out.get("serial") or "").lower()) >= 85:
            result["matched_asset"] = best
    return result
