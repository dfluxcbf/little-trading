"""Service `rl-shadow`: a reinforcement-learned stock-picking policy as a forward scorer.

The policy holds each company with probability softmax(features . weights) and is trained by gradient ascent on the
expected reward of that choice: the company's return over the next `horizon` sessions minus the market's (a contextual
bandit with the exact policy gradient; trading costs and the books' own exits are not part of the reward). It learns
from sessions whose labels were known before the scored one, and is refitted on every run. Forward only.
"""
from __future__ import annotations

import time

import numpy as np

from little_trading.lab import forward_log
from little_trading.lab.panel import Panel
from little_trading.lab.service.context import Skip

DEFAULTS = {"horizon": 5, "steps": 300, "lr": 0.05, "l2": 1e-3}
SCHEMA = """
CREATE TABLE IF NOT EXISTS shadow_scores (asof TEXT, model TEXT, symbol TEXT, score REAL, rank INTEGER, snapshot TEXT,
                                          PRIMARY KEY (asof, model, symbol));
"""


def states(panel: Panel) -> np.ndarray:
    """(T, N, F): the ranked features (already centred on 0), unknown values 0."""
    return np.nan_to_num(panel.ranked(), nan=0.0)


def train(x: np.ndarray, reward: np.ndarray, steps: int, lr: float, l2: float) -> np.ndarray:
    """Policy weights from states (T, N, F) and rewards (T, N; NaN: the company could not be picked)."""
    ok = np.isfinite(reward)
    keep = ok.sum(axis=1) >= 2
    x, ok, y = x[keep], ok[keep], np.nan_to_num(reward[keep]).astype(np.float32)
    w = np.zeros(x.shape[2], dtype=np.float32)
    if not len(x):
        return w
    m, v = np.zeros_like(w), np.zeros_like(w)
    for step in range(1, steps + 1):
        logits = np.where(ok, x @ w, -np.inf)
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        expected = (p * y).sum(axis=1, keepdims=True)
        grad = np.einsum("tn,tnf->f", (p * (y - expected)).astype(np.float32), x) / len(x)
        # scaled to percent so the l2 pull and the step size do not depend on the size of returns
        grad = 100.0 * grad - l2 * w
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad * grad
        w = w + lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
    return w


def scores_at(panel: Panel, row: int, cfg: dict) -> np.ndarray:
    """(N,) scores of session `row`, from labels that ended before it."""
    h = int(cfg["horizon"])
    x = states(panel)
    end = max(0, row - h)  # labels of sessions up to row - 1 - h end before `row`
    reward = np.where(panel.tradable[:end], panel.label(h, "relative")[:end], np.nan)
    w = train(x[:end], reward, int(cfg["steps"]), float(cfg["lr"]), float(cfg["l2"]))
    return x[row] @ w


def run(ctx) -> None:
    cfg = {**DEFAULTS, **ctx.config}
    manifest = ctx.manifest()
    panel = Panel.from_db(str(ctx.snapshot_path))
    last = len(panel.dates) - 1
    asof = panel.dates[last].isoformat()
    if asof != manifest["asof"]:
        raise RuntimeError(f"the snapshot says {manifest['asof']} but its last session is {asof}")
    db = ctx.db()
    db.executescript(SCHEMA)
    if db.execute("SELECT 1 FROM shadow_scores WHERE asof=? AND model='rl'", (asof,)).fetchone():
        raise Skip(f"{asof} is already scored")
    first = db.execute("SELECT COUNT(*) FROM shadow_scores").fetchone()[0] == 0
    t0 = time.time()
    values = scores_at(panel, last, cfg)
    ok = np.where(forward_log.scorable(panel, last) & np.isfinite(values))[0]
    order = ok[np.argsort(-values[ok], kind="stable")]
    db.executemany("INSERT OR REPLACE INTO shadow_scores VALUES (?,?,?,?,?,?)",
                   [(asof, "rl", panel.symbols[i], float(values[i]), r + 1, ctx.snapshot_dir.name)
                    for r, i in enumerate(order)])
    forward_log.record_coverage(db, asof, "rl", len(order), panel, last, ctx.snapshot_dir.name, ctx.run_id)
    db.commit()
    ctx.log(f"{asof} rl: {len(order)} companies scored in {time.time() - t0:.0f}s")
    ctx.result(metrics={"asof": asof, "names": int(len(order))}, variants=1 if first else 0,
               message=f"scored {asof} with rl", data_hash=manifest.get("hash"))
