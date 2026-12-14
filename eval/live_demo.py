"""Drive the running API with the real local model: one conversation per agent.

    ./scripts/run.sh   (or just the API)  then   uv run python eval/live_demo.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
API = os.environ.get("MA_API_URL", "http://127.0.0.1:8000")
tokens = json.loads((ROOT / "data" / "tokens.json").read_text())
c = httpx.Client(base_url=API, timeout=900)


def as_(user: str) -> dict:
    return {"Authorization": f"Bearer {tokens[user]}"}


def say(sid: int, text: str, user: str = "tech_ali") -> dict:
    t = time.time()
    r = c.post(f"/sessions/{sid}/messages", json={"text": text}, headers=as_(user)).json()
    print(f"\n> {text}\n[{r.get('agent')}/{r.get('kind')} {time.time() - t:.1f}s]\n{r.get('text', r)[:900]}")
    if r.get("citations"):
        print("  cites:", [(x["page"], x.get("label")) for x in r["citations"]])
    if r.get("warnings"):
        print("  warnings:", len(r["warnings"]), "| first:", r["warnings"][0]["text"][:100])
    v = (r.get("data") or {}).get("verification")
    if v:
        print("  verification:", v, "removed:", len(r["data"].get("removed", [])))
    return r


def session_for(prefix: str) -> int:
    asset = next(a for a in c.get("/assets", headers=as_("tech_ali")).json() if a["tag"].startswith(prefix))
    return c.post("/sessions", json={"asset_id": asset["id"]}, headers=as_("tech_ali")).json()["session_id"]


def main() -> None:
    print("health:", c.get("/health").json())
    sid = session_for(sys.argv[1] if len(sys.argv) > 1 else "ENG")
    r = say(sid, "engine cranks but will not start")
    n = 0
    while r.get("kind") in ("question", "choose") and n < 8:
        if r["kind"] == "choose":
            r = say(sid, "1")
            continue
        n += 1
        r = say(sid, "not ok, fuel is not reaching the injectors" if n == 3 else "checked, that is fine")
    say(sid, "what is the procedure to replace the fuel filter?")
    say(sid, "what is the torque for the cylinder head bolts?")
    say(sid, "do we have the fuel injection pump in stock?")
    say(sid, "which units are likely to fail soon?", user="sgt_rao")
    say(sid, "show me fleet fault patterns", user="sgt_rao")
    say(sid, "I need 20 units ready in 5 days, make a plan", user="sgt_rao")
    print("\naudit:", c.get("/audit/verify", headers=as_("admin")).json())


if __name__ == "__main__":
    main()
