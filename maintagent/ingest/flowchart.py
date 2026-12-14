"""Troubleshooting flowcharts (boxes joined by OK / NOT OK arrows).

Reading-order text scrambles these: the action for a failed check is often printed beside
or below a different box. Here each "Not OK" label is attached to the nearest check box,
and leads to the nearest action box, using positions on the page.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import pymupdf

from maintagent.ingest.extract import ACTION_START, CHECK_START, FaultDraft

_NOT_OK = re.compile(r"^(not ok|fail(ed)?)$", re.I)  # bare Yes/No branches are ambiguous: left alone
_OK = re.compile(r"^(ok|yes|no|pass(ed)?)$", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.)])\s+(?=[A-Z])")


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    kind: str = "other"

    def dist(self, x: float, y: float) -> float:
        dx = max(self.x0 - x, 0, x - self.x1)
        dy = max(self.y0 - y, 0, y - self.y1)
        return math.hypot(dx, dy)


def _lines(page: pymupdf.Page) -> list[tuple[float, float, float, float, str]]:
    out = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            t = "".join(s["text"] for s in ln["spans"]).strip()
            if t:
                out.append((*ln["bbox"], t))
    return out


def _boxes(lines: list) -> tuple[list[Box], list[tuple[float, float]]]:
    """Group text lines into boxes; return boxes and the positions of 'Not OK' labels."""
    labels, rest = [], []
    for x0, y0, x1, y1, t in lines:
        if _NOT_OK.match(t):
            labels.append(((x0 + x1) / 2, (y0 + y1) / 2))
        elif not _OK.match(t):
            rest.append([x0, y0, x1, y1, t])
    rest.sort(key=lambda r: (r[1], r[0]))
    boxes: list[Box] = []
    for x0, y0, x1, y1, t in rest:
        for b in reversed(boxes):
            if 0 <= y0 - b.y1 <= 8 and abs(x0 - b.x0) <= 30:
                b.y1, b.x0, b.x1 = y1, min(b.x0, x0), max(b.x1, x1)
                b.text += " " + t
                break
        else:
            boxes.append(Box(x0, y0, x1, y1, t))
    # a box may hold "action. Check ..." (an action followed by the next check): split it
    split: list[Box] = []
    for b in boxes:
        parts = _SENT_SPLIT.split(b.text)
        cut = next((i for i, p in enumerate(parts) if i and CHECK_START.match(p) and ACTION_START.match(parts[0])), None)
        if cut is None:
            split.append(b)
            continue
        h = (b.y1 - b.y0) * cut / len(parts)
        split.append(Box(b.x0, b.y0, b.x1, b.y0 + h, " ".join(parts[:cut])))
        split.append(Box(b.x0, b.y0 + h, b.x1, b.y1, " ".join(parts[cut:])))
    for b in split:
        b.kind = "check" if CHECK_START.match(b.text) else "action" if ACTION_START.match(b.text) else "other"
    return split, labels


def flow_actions(pdf_path: str, page_nos: list[int]) -> dict[int, list[tuple[str, str]]]:
    """page -> [(check text, action on 'Not OK')] for pages that are flowcharts."""
    out: dict[int, list[tuple[str, str]]] = {}
    with pymupdf.open(pdf_path) as doc:
        for pno in page_nos:
            if not 1 <= pno <= doc.page_count:
                continue
            boxes, labels = _boxes(_lines(doc[pno - 1]))
            if len(labels) < 2:
                continue
            checks = [b for b in boxes if b.kind == "check"]
            actions = [b for b in boxes if b.kind == "action"]
            pairs = []
            for lx, ly in labels:
                if not checks or not actions:
                    break
                chk = min(checks, key=lambda b: b.dist(lx, ly))
                below = [a for a in actions if a.y0 >= chk.y0 - 2]  # flowcharts run downward
                if not below:
                    continue
                act = min(below, key=lambda b: b.dist(lx, ly))
                if chk.dist(lx, ly) <= 60 and act.dist(lx, ly) <= 120:
                    pairs.append((chk.text, act.text))
            if pairs:
                out[pno] = pairs
    return out


def apply_flowcharts(pdf_path: str, faults: list[FaultDraft]) -> int:
    """Correct check->action pairing on flowchart pages. Returns the number of checks corrected."""
    from rapidfuzz import fuzz
    from rapidfuzz.utils import default_process

    pages = sorted({c.page for d in faults for c in d.checks})
    flows = flow_actions(pdf_path, pages)
    fixed = 0
    for d in faults:
        for c in d.checks:
            pairs = flows.get(c.page)
            if not pairs or c.check == "(no test listed)":
                continue
            best = max(pairs, key=lambda p: fuzz.ratio(c.check, p[0], processor=default_process))
            if fuzz.ratio(c.check, best[0], processor=default_process) >= 85 and c.action != best[1]:
                c.action = best[1]
                fixed += 1
        if any(c.page in flows for c in d.checks):
            # "(no test listed)" rows were orphaned actions created by reading order; drop them once paired
            assigned = {c.action for c in d.checks if c.check != "(no test listed)"}
            d.checks = [c for c in d.checks if not (c.check == "(no test listed)" and
                        any(fuzz.partial_ratio(c.action or "", a or "") >= 90 for a in assigned))] or d.checks
    return fixed
