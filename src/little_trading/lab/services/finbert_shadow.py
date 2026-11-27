"""Service `finbert-shadow`: pretrained FinBERT (ProsusAI/finbert) news sentiment as a forward scorer.

A company's score on the newest session of the snapshot is the sum of P(positive) - P(negative) over its headlines of
the last `days` days, divided by the number of headlines plus `shrink`, so one headline does not outrank twenty.
Companies with fewer than `min_headlines` get no score. Forward only: nothing is back-filled.
"""
from __future__ import annotations

import sqlite3
import time
from datetime import date, timedelta

import numpy as np

from little_trading.lab import forward_log
from little_trading.lab.panel import Panel
from little_trading.lab.service.context import Skip

DEFAULTS = {"days": 3, "min_headlines": 3, "max_headlines": 30, "shrink": 3.0, "model_id": "ProsusAI/finbert",
            "revision": None}
SCHEMA = """
CREATE TABLE IF NOT EXISTS shadow_scores (asof TEXT, model TEXT, symbol TEXT, score REAL, rank INTEGER, snapshot TEXT,
                                          PRIMARY KEY (asof, model, symbol));
"""


def headlines(path: str, symbols: list[str], asof: date, days: int, cap: int) -> dict[str, list[str]]:
    """Each company's newest headlines dated within the `days` days up to `asof`; nothing later is read."""
    lo, hi = (asof - timedelta(days=days - 1)).isoformat(), (asof + timedelta(days=1)).isoformat()
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    rows = con.execute("SELECT symbol, title FROM news WHERE published >= ? AND published < ? ORDER BY published DESC",
                       (lo, hi)).fetchall()
    con.close()
    out: dict[str, list[str]] = {s: [] for s in symbols}
    for sym, title in rows:
        if sym in out and len(out[sym]) < cap:
            out[sym].append(title)
    return out


def score(texts: dict[str, list[str]], tone, min_headlines: int, shrink: float) -> dict[str, float]:
    kept = {s: t for s, t in texts.items() if len(t) >= min_headlines}
    flat = [t for ts in kept.values() for t in ts]
    values = iter(tone(flat)) if flat else iter(())
    return {s: sum(next(values) for _ in ts) / (len(ts) + shrink) for s, ts in kept.items()}


def finbert_tone(model_id: str, revision: str | None, threads: int):
    def tone(texts: list[str]) -> list[float]:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.set_num_threads(max(1, threads))
        tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision,
                                                                   use_safetensors=True).eval()
        out: list[float] = []
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i + 64], padding=True, truncation=True, max_length=64, return_tensors="pt")
            with torch.no_grad():
                p = torch.softmax(model(**enc).logits, dim=-1).numpy()  # positive, negative, neutral
            out.extend((p[:, 0] - p[:, 1]).tolist())
        return out
    return tone


def run(ctx, tone=None) -> None:
    cfg = {**DEFAULTS, **ctx.config}
    manifest = ctx.manifest()
    panel = Panel.from_db(str(ctx.snapshot_path))
    last = len(panel.dates) - 1
    asof = panel.dates[last].isoformat()
    if asof != manifest["asof"]:
        raise RuntimeError(f"the snapshot says {manifest['asof']} but its last session is {asof}")
    db = ctx.db()
    db.executescript(SCHEMA)
    if db.execute("SELECT 1 FROM shadow_scores WHERE asof=? AND model='finbert'", (asof,)).fetchone():
        raise Skip(f"{asof} is already scored")
    first = db.execute("SELECT COUNT(*) FROM shadow_scores").fetchone()[0] == 0
    names = forward_log.scorable(panel, last)
    symbols = [s for s, ok in zip(panel.symbols, names) if ok]
    t0 = time.time()
    texts = headlines(str(ctx.snapshot_path), symbols, panel.dates[last], int(cfg["days"]), int(cfg["max_headlines"]))
    got = score(texts, tone or finbert_tone(cfg["model_id"], cfg["revision"], ctx.threads), int(cfg["min_headlines"]),
                float(cfg["shrink"]))
    if not got:
        raise Skip(f"no company has {cfg['min_headlines']} headlines up to {asof}")
    ordered = sorted(got, key=lambda s: -got[s])
    db.executemany("INSERT OR REPLACE INTO shadow_scores VALUES (?,?,?,?,?,?)",
                   [(asof, "finbert", s, float(got[s]), r + 1, ctx.snapshot_dir.name) for r, s in enumerate(ordered)])
    forward_log.record_coverage(db, asof, "finbert", len(got), panel, last, ctx.snapshot_dir.name, ctx.run_id)
    db.commit()
    ctx.log(f"{asof} finbert: {len(got)} companies scored in {time.time() - t0:.0f}s")
    ctx.result(metrics={"asof": asof, "names": int(np.size(list(got.values())))}, variants=1 if first else 0,
               message=f"scored {asof} with finbert", data_hash=manifest.get("hash"))
