"""Simulated-technician evaluation of guided troubleshooting on the ingested real manuals.

For every troubleshooting entry with >= 3 testable checks, and for every listed cause as the
true cause, a simulated technician answers each check truthfully ("not ok" only for the true
cause), optionally with answer noise. We measure:

  - accuracy: the agent's concluded cause is the true cause
  - checks asked, vs. the baseline of walking the manual's list in order (true cause at
    position k costs k+1 checks)

Conditions:
  manual  : priors from manual order only (case memory off)
  learned : 3 past repairs of this symptom with this cause exist (tests learning from repairs)
  noisy   : manual priors, each answer flipped with probability 0.1

Uses a deterministic fake LLM (answers are parsed by keywords), so no model is needed.
Everything runs inside a transaction that is rolled back; the database is not changed.

    uv run python eval/diagnosis_eval.py [--max-faults 200]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from maintagent.agents import diagnostician  # noqa: E402
from maintagent.agents.base import Ctx  # noqa: E402
from maintagent.core import db, memory  # noqa: E402
from maintagent.core.llm import FakeLLM  # noqa: E402


def run_case(ctx: Ctx, fault_id: int, true_check_id: int, noise: float, rng: random.Random) -> tuple[bool, int, bool]:
    ctx.state = {}
    r = diagnostician.begin(ctx, fault_id)
    asked = 0
    while r["kind"] == "question" and asked < 50:
        pending = ctx.state["diag"]["pending"]
        found = pending == true_check_id
        if rng.random() < noise:
            found = not found
        asked += 1
        r = diagnostician.answer(ctx, "not ok, problem found" if found else "ok")
    concl = ctx.state["diag"].get("conclusion", {})
    return concl.get("check_id") == true_check_id, asked, concl.get("check_id") == diagnostician.OTHER


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-faults", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "eval" / "results_diagnosis.json"))
    args = ap.parse_args()
    rng = random.Random(7)
    llm = FakeLLM()
    conn = db.connect()
    faults = db.rows(conn, """
        SELECT f.id, f.symptom, m.title, m.model_id FROM fault_entry f JOIN manual m ON m.id = f.manual_id
        WHERE m.status = 'active' AND f.status = 'ok'
          AND (SELECT COUNT(*) FROM fault_check c WHERE c.fault_id = f.id AND c.check_text != '(no test listed)') >= 3
        ORDER BY f.id""")[: args.max_faults]
    user = db.row(conn, "SELECT * FROM users WHERE role = 'technician' LIMIT 1") or {"id": 0, "username": "eval"}
    results: dict[str, list[dict]] = {"manual": [], "learned": [], "noisy": []}
    real_similar = memory.similar_cases
    for f in faults:
        checks = db.rows(conn, "SELECT id, seq FROM fault_check WHERE fault_id = ? AND check_text != '(no test listed)' ORDER BY seq", (f["id"],))
        for pos, c in enumerate(checks):
            ctx = Ctx(conn=conn, llm=llm, user=user, asset=None, session_id=0, state={})
            memory.similar_cases = lambda *a, **k: []  # noqa: E731
            for cond, noise in (("manual", 0.0), ("noisy", 0.1)):
                ok, asked, esc = run_case(ctx, f["id"], c["id"], noise, rng)
                results[cond].append({"fault": f["id"], "pos": pos, "n": len(checks), "ok": ok, "asked": asked, "escalated": esc})
            memory.similar_cases = real_similar
            conn.execute("SAVEPOINT learn")
            chk = db.row(conn, "SELECT check_text, corrective_action FROM fault_check WHERE id = ?", (c["id"],))
            for _ in range(3):
                memory.add_case(conn, llm, f["model_id"], f["symptom"], chk["check_text"], chk["corrective_action"] or "")
            ok, asked, esc = run_case(ctx, f["id"], c["id"], 0.0, rng)
            results["learned"].append({"fault": f["id"], "pos": pos, "n": len(checks), "ok": ok, "asked": asked, "escalated": esc})
            conn.execute("ROLLBACK TO learn")
            conn.execute("RELEASE learn")
    conn.rollback()

    def summarize(rows: list[dict]) -> dict:
        if not rows:
            return {}
        base = statistics.mean(r["pos"] + 1 for r in rows)
        return {"cases": len(rows), "accuracy": round(statistics.mean(r["ok"] for r in rows), 3),
                "escalated": round(statistics.mean(r["escalated"] for r in rows), 3),
                "mean_checks_agent": round(statistics.mean(r["asked"] for r in rows), 2),
                "mean_checks_manual_order": round(base, 2),
                "mean_checks_listed": round(statistics.mean(r["n"] for r in rows), 2)}

    out = {"faults": len(faults), "manuals": sorted({f["title"][:60] for f in faults}),
           **{k: summarize(v) for k, v in results.items()}}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
