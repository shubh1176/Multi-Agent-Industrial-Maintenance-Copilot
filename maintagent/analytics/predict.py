"""Predictive maintenance: failure risk per asset from usage between past failures,
plus services overdue against the intervals extracted from the manuals."""

from __future__ import annotations

import math
import sqlite3

import numpy as np
from scipy import stats

from maintagent.core import db


def _fit(intervals: list[float]) -> tuple[str, float, float]:
    """Weibull (shape k, scale lam) when there is enough data, else exponential."""
    x = np.array([v for v in intervals if v > 0])
    if len(x) >= 5:
        k, _, lam = stats.weibull_min.fit(x, floc=0)
        return "weibull", float(k), float(lam)
    mean = float(x.mean()) if len(x) else 500.0
    return "exponential", 1.0, mean


def _cond_fail_prob(k: float, lam: float, t: float, h: float) -> float:
    """P(fail in (t, t+h] | survived to t) for Weibull(k, lam)."""
    s = lambda u: math.exp(-((max(u, 0) / lam) ** k))  # noqa: E731
    st = s(t)
    return 0.0 if st <= 0 else max(0.0, min(1.0, 1 - s(t + h) / st))


def failure_risk(conn: sqlite3.Connection, horizon_hours: float = 100) -> list[dict]:
    assets = db.rows(conn, "SELECT a.*, m.name model FROM asset a JOIN equipment_model m ON m.id = a.model_id")
    events = db.rows(conn, "SELECT asset_id, usage_hours FROM fault_event WHERE usage_hours IS NOT NULL ORDER BY asset_id, usage_hours")
    per_asset: dict[int, list[float]] = {}
    for e in events:
        per_asset.setdefault(e["asset_id"], []).append(e["usage_hours"])
    per_model: dict[int, list[float]] = {}
    for a in assets:
        hs = per_asset.get(a["id"], [])
        gaps = [b - a_ for a_, b in zip([0.0] + hs[:-1], hs)]
        per_model.setdefault(a["model_id"], []).extend(gaps)
    fits = {m: _fit(g) for m, g in per_model.items()}

    intervals = db.rows(conn, "SELECT m.model_id, s.task, s.interval_value, s.interval_unit, s.page, s.manual_id FROM service_interval s "
                              "JOIN manual m ON m.id = s.manual_id WHERE m.status = 'active' AND s.interval_unit = 'hours'")
    out = []
    for a in assets:
        kind, k, lam = fits.get(a["model_id"], ("exponential", 1.0, 500.0))
        last = per_asset.get(a["id"], [0.0])[-1]
        since = max(0.0, a["usage_hours"] - last)
        p = _cond_fail_prob(k, lam, since, horizon_hours)
        overdue = []
        since_service = a["usage_hours"] - (a["last_service_hours"] or 0)
        for iv in intervals:
            if iv["model_id"] == a["model_id"] and since_service > iv["interval_value"]:
                overdue.append({"task": iv["task"][:140], "interval_h": iv["interval_value"], "page": iv["page"],
                                "manual_id": iv["manual_id"], "over_by_h": round(since_service - iv["interval_value"])})
        overdue = sorted(overdue, key=lambda o: -o["over_by_h"])[:3]
        risk = min(1.0, p + (0.15 if overdue else 0))
        out.append({"asset_id": a["id"], "tag": a["tag"], "model": a["model"], "status": a["status"],
                    "hours": a["usage_hours"], "hours_since_last_failure": round(since), "model_fit": kind,
                    "shape_k": round(k, 2), "scale_h": round(lam), "p_fail_next": round(p, 3), "risk": round(risk, 3),
                    "overdue_services": overdue,
                    "level": "high" if risk >= 0.5 else "medium" if risk >= 0.25 else "low"})
    return sorted(out, key=lambda r: -r["risk"])
