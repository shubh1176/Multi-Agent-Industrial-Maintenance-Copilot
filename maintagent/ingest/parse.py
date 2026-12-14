"""PDF → clean pages. Manual-agnostic: learns each document's own boilerplate."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

PAGE_LABEL_RE = re.compile(r"^\s*([A-Z]?-?\d{1,3}-\d{1,4}(\.\d+)?|[A-Z]-\d{1,3}|\d{1,4}|[ivxlc]{1,6})\s*$", re.I)
DOTTED_LEADER_RE = re.compile(r"\.{5,}")
DISTRIBUTION_RE = re.compile(r"DISTRIBUTION STATEMENT\s*:?\s*([A-F])\b", re.I)
PUBLIC_RELEASE_RE = re.compile(r"approved for public release", re.I)
MARKING_RE = re.compile(r"^\s*(TOP SECRET|SECRET|CONFIDENTIAL|RESTRICTED)\s*$", re.M)
DOC_ID_RE = re.compile(r"\b(TM|TO|FM|ATP|NAVSEA|T\.O\.)\s?[\dA-Z][\dA-Z.\-&/ ]{4,30}", re.I)


@dataclass
class Page:
    page_no: int  # 1-based PDF page index
    text: str  # cleaned text (boilerplate removed)
    raw: str
    label: str | None = None  # printed page number, e.g. "3-8"
    kind: str = "other"


@dataclass
class ParsedDoc:
    path: Path
    pages: list[Page]
    title: str
    doc_id: str | None
    distribution: str | None
    suggested_classification: int
    notes: list[str] = field(default_factory=list)


def _norm_line(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _boilerplate(raw_pages: list[str]) -> set[str]:
    """Lines repeated on many pages (running headers/footers) are boilerplate for *this* manual."""
    counts: Counter[str] = Counter()
    for raw in raw_pages:
        lines = [_norm_line(x) for x in raw.splitlines() if _norm_line(x)]
        edge = set(lines[:6] + lines[-4:])
        counts.update(edge)
    threshold = max(3, int(0.25 * len(raw_pages)))
    return {ln for ln, c in counts.items() if c >= threshold and len(ln) > 2}


def _page_label(lines: list[str]) -> str | None:
    for ln in lines[:8] + lines[-4:]:
        m = PAGE_LABEL_RE.match(ln)
        if m:
            return m.group(1)
    return None


def parse_pdf(path: str | Path, max_pages: int | None = None) -> ParsedDoc:
    path = Path(path)
    doc = pymupdf.open(path)
    n = doc.page_count if max_pages is None else min(max_pages, doc.page_count)
    raw_pages = [doc[i].get_text("text") for i in range(n)]
    boiler = _boilerplate(raw_pages)
    pages: list[Page] = []
    for i, raw in enumerate(raw_pages):
        lines = [_norm_line(x) for x in raw.splitlines()]
        label = _page_label([x for x in lines if x])
        kept = [x for x in lines if x and x not in boiler and not (label and x == label)]
        pages.append(Page(page_no=i + 1, text="\n".join(kept), raw=raw, label=label))

    front = "\n".join(p.raw for p in pages[:6])
    dist_m = DISTRIBUTION_RE.search(front)
    distribution = None
    if dist_m:
        distribution = f"Distribution Statement {dist_m.group(1).upper()}"
    elif PUBLIC_RELEASE_RE.search(front):
        distribution = "Approved for public release"

    notes: list[str] = []
    marking = MARKING_RE.search(front)
    if marking:
        level = {"RESTRICTED": 1, "CONFIDENTIAL": 2, "SECRET": 3, "TOP SECRET": 3}[marking.group(1)]
        notes.append(f"Security marking '{marking.group(1)}' found on front pages.")
    elif distribution and ("A" == distribution[-1] or "public release" in distribution.lower()):
        level = 0
    elif distribution:
        level = 1
        notes.append(f"{distribution} limits distribution; suggested RESTRICTED.")
    else:
        level = 1
        notes.append("No distribution statement found; defaulting to RESTRICTED until an admin confirms.")

    id_m = DOC_ID_RE.search(front)
    doc_id = _norm_line(id_m.group(0)) if id_m else None
    title = _guess_title(pages[0].raw if pages else "", doc_id, path)
    meta_title = (doc.metadata or {}).get("title") or ""
    if meta_title and len(meta_title) > 8 and not meta_title.lower().endswith((".doc", ".pdf")):
        title = meta_title.strip()
    return ParsedDoc(path, pages, title, doc_id, distribution, level, notes)


def _guess_title(first_raw: str, doc_id: str | None, path: Path) -> str:
    lines = [_norm_line(x) for x in first_raw.splitlines() if len(_norm_line(x)) > 12]
    caps = [x for x in lines if x.isupper() and not DISTRIBUTION_RE.search(x)][:3]
    if caps:
        return (doc_id + " — " if doc_id else "") + " ".join(caps)[:160]
    return doc_id or path.stem
