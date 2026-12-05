"""Service `rotation-switches` (lab project RotationSwitches): every permutation of the rotation's improvement switches.

The switches (`lab/switches.py`): which signal (price, or price plus news with a generic or a finance word list), how many
staggered start phases are averaged, the rebalance band, the shrink toward equal weight, skipping stocks that just jumped, cash
scaled with market volatility, and a margin the candidate must beat the sold company by. Each permutation is replayed on the same
base variants (one broker per market, starting cash, P and N), so any two permutations that differ in one switch are a matched
pair. The result is a JSON file and a self-contained HTML report (`lab/rotation_switches_report.py`). Nothing is trained or
selected; the saved models score as in `rotation_grid`, so the same look-ahead caveat holds for every number.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from datetime import date

from little_trading.lab import rotation as R, rotation_switches_report, saved_models, switches as W
from little_trading.lab.panel import Panel
from little_trading.lab.service.context import Skip
from little_trading.lab.services.rotation_grid import window

SERVICE_ID = "rotation-switches"
MARKETS = {"us": "avanza-mini", "se": "avanza-start-se"}
CASH = (10_000, 20_000, 30_000)
PERIODS = (14, 30, 45, 60, 100)
NS = (4, 6, 8)
SLICES = (3_000,)
YEARS = 5

_DATA: dict = {}


def _one(task):
    base, perm, i = task
    v = W.variant_of(base, perm)
    d = _DATA[v.universe]
    m = R.metrics(R.run(v, d), d, v)
    return i, {k: m[k] for k in W.METRICS if k in m}


def simulate(data: dict, bases: list, news: bool, workers: int) -> list[dict]:
    """Every base x permutation of the market: rows {universe, base, perm, m}."""
    global _DATA
    _DATA = data
    tasks, meta = [], []
    for u in data:
        for bi, b in enumerate(x for x in bases if x["universe"] == u):
            for p in W.permutations(u, news):
                tasks.append((b, p, len(meta)))
                meta.append({"universe": u, "base": bi, "perm": p})
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            results = list(pool.imap_unordered(_one, tasks, chunksize=40))
    else:
        results = [_one(t) for t in tasks]
    for i, m in results:
        meta[i]["m"] = m
    return meta


def run(ctx, models=None, data: dict | None = None, bases: list | None = None, workers: int | None = None) -> None:
    """`models`, `data` ({universe: R.Data}) and `bases` replace the saved models, the panels and the base grid, for tests."""
    t0 = time.time()
    cfg = ctx.config
    news = True
    if data is None:
        if models is None:
            directory = cfg.get("models_dir") or str(ctx.lab_root.parent.parent)
            models = saved_models.load(directory)
            if models is None:
                raise Skip(f"no trained models in {directory}/models: train them first")
        data = {"us": window(Panel.from_db(str(ctx.snapshot_path), min_bars=70), models, YEARS, "us", str(ctx.snapshot_path))}
        if cfg.get("stockholm_path"):
            data["se"] = window(Panel.from_db(str(cfg["stockholm_path"]), min_bars=70), models, YEARS, "se")
        ctx.log(f"scored {', '.join(f'{k}: {len(d.symbols)} companies x {len(d.dates)} sessions' for k, d in data.items())}"
                f" in {time.time() - t0:.0f} s")
    if bases is None:
        bases = W.bases({u: MARKETS[u] for u in data}, CASH, PERIODS, NS, SLICES)
    workers = workers or int(cfg.get("workers") or min(8, os.cpu_count() or 1))
    rows = simulate(data, bases, news, workers)
    W.add_dsr(rows)
    analysis = W.analyse(rows)
    decay = {}
    for u, d in data.items():
        decay[u] = {"price": W.signal_decay(d.scores, d.open, d.close)}
        if d.news_scores is not None:
            decay[u]["news"] = W.signal_decay(d.news_scores, d.open, d.close)
        if d.fin_scores is not None:
            decay[u]["fin"] = W.signal_decay(d.fin_scores, d.open, d.close)
    first = next(iter(data.values()))
    results = {
        "generated": date.today().isoformat(), "years": YEARS, "window": [first.dates[1].isoformat(), first.dates[-1].isoformat()],
        "markets": MARKETS, "analysis": analysis, "decay": decay, "bases": {u: [b for b in bases if b["universe"] == u] for u in data},
        "switches": {k: {"values": list(v[0]), "baseline": v[1], "label": W.LABELS[k],
                         "value_labels": {str(x): W.value_label(k, x) for x in v[0]}} for k, v in W.SWITCHES.items()},
        "runs": len(rows), "universes": {u: {"companies": len(d.symbols)} for u, d in data.items()},
        "models": sorted(models.models) if models else [],
    }
    path = ctx.service_dir / "rotation_switches.json"
    path.write_text(json.dumps(results, separators=(",", ":"), default=lambda o: None if o != o else str(o)))
    html = ctx.service_dir / "rotation_switches_report.html"
    html.write_text(rotation_switches_report.build(results), encoding="utf-8")
    msg = f"{len(rows)} runs over {', '.join(data)} in {time.time() - t0:.0f} s; report {html}"
    ctx.log(msg)
    ctx.result(metrics={"runs": len(rows), "report": str(html)}, variants=len(rows), message=msg)
