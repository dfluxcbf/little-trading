"""What ranks the companies the focus books buy: momentum, or the stored scores of an AI scorer.

The AI scores are the lab's forward scores (`<data dir>/lab/service/services/<id>/service.db`, table `shadow_scores`),
read only. The lab does the heavy work (torch, pretrained weights) after each close; the server stays standard library
only and never imports it. Scores older than `MAX_AGE` weekdays are not used.
"""
from __future__ import annotations

import os
import sqlite3
from datetime import date, timedelta

MOMENTUM, ENSEMBLE = "momentum", "ensemble"
MAX_AGE = 3  # weekdays: a weekend, a holiday or one missed lab run
# ranker -> (lab services, model name in their shadow_scores, what it is). Where two services run the same model side by
# side (the older one is kept), the newer session wins and the first listed wins a tie.
SOURCES = {
    "trees": (("shadow-champion",), "trees", "gradient-boosted trees on 18 price features, trained here"),
    "chronos": (("h-f1-chronos-4g", "h-f1-chronos"), "chronos", "Amazon Chronos-2, pretrained price forecaster"),
    "kronos": (("h-f1-kronos-4g", "h-f1-kronos"), "kronos", "Kronos-small, pretrained on candlesticks from 45+ exchanges"),
    "finbert": (("finbert-shadow",), "finbert", "FinBERT, pretrained financial news sentiment"),
    "rl": (("rl-shadow",), "rl", "reinforcement learning (policy gradient), trained here"),
}
NAMES = (MOMENTUM, *SOURCES, ENSEMBLE)


def _age(asof: date, today: date) -> int:
    n, d = 0, asof
    while d < today and n <= MAX_AGE:
        d += timedelta(days=1)
        n += d.weekday() < 5
    return n


def _latest(path: str, model: str) -> list[tuple]:
    """(session, symbol, score) rows of the newest session one service stored; empty when it has none."""
    if not os.path.exists(path):
        return []
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
        try:
            return con.execute("SELECT asof, symbol, score FROM shadow_scores WHERE model = ? AND asof = "
                               "(SELECT MAX(asof) FROM shadow_scores WHERE model = ?)", (model, model)).fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        return []


def _source(directory: str, name: str, today: date) -> tuple[str, dict[str, float]] | None:
    services, model, _ = SOURCES[name]
    found = [rows for s in services
             if (rows := _latest(os.path.join(directory, "lab", "service", "services", s, "service.db"), model))]
    rows = max(found, key=lambda rows: rows[0][0], default=None)
    if not rows or _age(date.fromisoformat(rows[0][0]), today) > MAX_AGE:
        return None
    return rows[0][0], {s: float(v) for _, s, v in rows if v is not None}


def _percentiles(scores: dict[str, float]) -> dict[str, float]:
    order = sorted(scores, key=scores.get)
    return {s: (i + 0.5) / len(order) for i, s in enumerate(order)}


def scores(directory: str, name: str, today: date) -> tuple[str, dict[str, float]] | None:
    """(session scored, score by symbol; higher is better) of an AI ranker, or None when it has nothing fresh.
    The ensemble is the mean percentile over the fresh sources, for companies at least two of them scored."""
    if name in SOURCES:
        return _source(directory, name, today)
    if name != ENSEMBLE:
        raise ValueError(f"unknown ranker {name!r}: choose one of {', '.join(NAMES)}")
    found = [f for n in SOURCES if (f := _source(directory, n, today))]
    ranks: dict[str, list[float]] = {}
    for _, s in found:
        for sym, p in _percentiles(s).items():
            ranks.setdefault(sym, []).append(p)
    out = {s: sum(v) / len(v) for s, v in ranks.items() if len(v) >= 2}
    return (min(a for a, _ in found), out) if out else None
