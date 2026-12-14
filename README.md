# Multi-Agent Industrial Maintenance Copilot

An offline maintenance assistant for workshops that look after generators, trucks and other heavy equipment.
You give it the equipment manuals as PDFs. It reads them, then walks a technician through a fault one check at
a time, answers questions with page references, checks parts and drafts work orders for a supervisor to
approve. It runs on a laptop (I tested on an Apple M2 with 8 GB RAM) with no internet and no paid APIs.

![Guided troubleshooting](docs/images/troubleshoot.png)

*A technician describes a fault. The diagnostician matches it to the manual's symptom on page 32, ranks the
possible causes using past repairs on that unit and asks for the single most useful next check.*

## What it does

- **Learns any manual.** The ingestion agent parses the PDF and strips running headers. It pulls out
  troubleshooting trees (from flowing text and from tables), parts with NSNs, specs, warnings and service
  intervals. It checks itself against the manual's own symptom index and uses the model to repair entries it
  is unsure of. A repair is kept only if it is grounded in the page text. Whatever it still can't resolve
  becomes a question for an admin.
- **Troubleshoots like a careful technician.** The diagnostician keeps a probability for every cause and
  updates it after each answer (Bayes). It picks the check that gives the most information for the least
  effort and stops when one cause passes 80%.
- **Answers only from the manual.** The researcher uses hybrid keyword and semantic search over the manual
  pages. A safety officer then checks every sentence against the page it cites: numbers must appear in the
  source, and unsupported sentences are cut. WARNING and CAUTION text from the cited pages is always shown.
- **Handles parts and planning.** It checks stock, suggests substitutes and finds units already down that
  carry the part (a controlled exchange, which always needs supervisor approval). It also plans readiness,
  for example "8 trucks ready in 5 days".
- **Keeps a human in the loop.** Agents never close the loop on their own. They draft work orders, and a
  supervisor approves or rejects each one. Access is role-based (technician, stores, supervisor, admin), with
  clearance levels on manuals. Every action goes to a tamper-evident, hash-chained audit log.

<table>
<tr><td><img src="docs/images/work-orders.png" alt="Work orders"/></td><td><img src="docs/images/fleet.png" alt="Fleet"/></td></tr>
<tr><td><em>An agent-drafted work order waiting for a supervisor</em></td><td><em>Fleet readiness and the readiness planner</em></td></tr>
<tr><td><img src="docs/images/parts.png" alt="Parts"/></td><td><img src="docs/images/manuals.png" alt="Manuals"/></td></tr>
<tr><td><em>Stock and reorder suggestions</em></td><td><em>Manual ingestion and the admin review queue</em></td></tr>
</table>

## Architecture

```mermaid
flowchart LR
    T[Technician / supervisor<br/>Streamlit UI] --> API[FastAPI + RBAC]
    API --> S{Supervisor<br/>LangGraph router}
    S --> DG[Diagnostician<br/>Bayesian next-best-test]
    S --> RS[Manual researcher<br/>hybrid search]
    S --> LG[Parts & logistics]
    S --> PL[Readiness planner]
    S --> FL[Fleet analyst<br/>patterns, Weibull risk]
    S --> VI[Vision<br/>nameplates, displays]
    DG & RS & LG & PL & FL --> SO[Safety officer<br/>sentence-level citation check]
    SO --> API
    DG -->|draft| WO{{Work order<br/>supervisor approves / rejects}}
    WO --> AU[(Hash-chained audit)]
    ING[Ingestion agent<br/>PDF → structure → self-check<br/>→ LLM repair → admin questions] --> DB[(SQLite + vectors<br/>+ knowledge graph)]
    DB --> DG & RS & LG
```

The model is `qwen3:4b` through Ollama, with `nomic-embed-text` for embeddings. To use a GPU server or a paid
API instead, change four environment variables. Nothing else in the code changes.

## Results

![Diagnosis evaluation](docs/images/diagnosis_eval.png)

**Guided troubleshooting.** I took 136 real troubleshooting trees from the manuals, each with at least 3
checks. A simulated technician then answered checks with every listed cause in turn as the true one, giving
915 cases.

| Condition | Accuracy | Escalated | Checks asked |
|---|---|---|---|
| Cold start, manual order as the prior | 99.5% | 0.5% | 5.27 (walking the manual in order: 5.26) |
| After 3 past repairs of that cause | 100% | 0% | 2.84, which is 46% fewer |
| 10% of the technician's answers wrong | 63.6% | 4.2% | 4.09 |

How to read this:

- **Cold start.** Without history the agent does no better than following the manual, as expected, since its
  priors are the manual's order.
- **After past repairs.** The gain comes from learning from earlier repairs.
- **Wrong answers.** These hurt a lot, which is why the UI always shows the ranking and the checks so far.
- **Simulated cases.** The true cause is drawn uniformly. That's a simulation choice, not field data.

**Ingestion of four real manuals** (US Army technical manuals, public release):

| Manual | Pages | Time | Fault trees | Symptom-index coverage | Chunks |
|---|---|---|---|---|---|
| Generator TM 9-6115-671-14 | 542 | 59 s | 65 | 53 / 54 | 1,231 |
| Truck TM 9-2320-273-20 | 1,504 | 104 s | 140 | no index | 1,964 |
| Engine TM 9-2815-260-24 | 356 | 34 s | 27 | 27 / 27 | 792 |
| Aviation hydraulic test stand TM 1-4920-446-13&P | 239 | 60 s | 19 | no index | 458 |

The evaluation also caught two bugs: the agent kept testing after a check had found the fault, and the "cause isn't in the manual" option escalated too early on long fault trees. Both are fixed.

## Data

The manuals come from govinfo.gov and are marked *Distribution Statement A: approved for public release*.
The fleet (units, stock, fault history) is synthetic. Everything the agents say about procedures, specs and
parts comes from the real manuals.

The diagnostician and the manual extractors (`diagnostician.py`, `extract.py`, `tables.py`) aren't in this
public repo.

## Limits

- Scanned manuals without a text layer need OCR first, which isn't included.
- Extraction is rule-based with model repair. Odd layouts produce admin questions rather than silent errors, but coverage varies by manual. The truck manual's boxed graphic warnings are missed, for example.
- The 4B local model takes from a few seconds to a minute per answer on 8 GB of RAM. The safety check removes what it can't support rather than guessing.
- Failure-risk numbers on the demo fleet come from synthetic history and mean nothing operationally.

```
maintagent/
  ingest/     PDF parsing, extraction, table layouts, ingestion agent
  core/       db, llm (Ollama / OpenAI-compatible / fake), retrieval, knowledge graph, memory, security, work orders
  agents/     supervisor, diagnostician, researcher, logistics, planner, safety, vision
  analytics/  fleet patterns, failure risk
  api/        FastAPI app        ui/  Streamlit app
eval/         diagnosis evaluation       scripts/  seed, run       tests/  14 tests
```
