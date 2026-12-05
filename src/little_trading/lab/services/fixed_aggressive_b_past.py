"""Service `fixed-aggressive-b-past` (lab project FixedAgressiveBPast, REQ-000000051): the FixedAgressive daily swap replayed from
2025-01-01, on every company of the snapshot, to see what it would have earned had it started two years ago.

It is not a training or selection experiment: nothing is tuned, no variant is counted, the holdout is not read and no order is
placed. One run replays the book session by session with the rule of `fixed_aggressive.plan_day` and the book mechanics of
service `fixed-aggressive` (`fill`, `mark`, `mature`: broker cost model, fills at the next open), but with no fixed list: every
scored company of the snapshot may be held. Each decision at session t scores the companies with rows up to t only; the trees
(or the momentum rule) are refitted every `refit_every` sessions on rows whose labels were known before t. The book starts with
`account` SEK on the last session before `start`. A run drops the service's previous replay and writes a new one in service.db,
in the tables `fixed-aggressive` uses, so the tab shows it with the same view. Its card is docs/lab/cards/fixed-aggressive-b-past.md.
"""
from __future__ import annotations

import json
import time
from datetime import date

import numpy as np

from little_trading.lab import fixed_aggressive as fa, forward_log
from little_trading.lab.panel import Panel
from little_trading.lab.service import catalog, settings
from little_trading.lab.service.context import Skip
from little_trading.lab.services import fixed_aggressive as book_mod
from little_trading.lab.services.fixed_aggressive_view import view  # noqa: F401 - the tab's view

SERVICE_ID = "fixed-aggressive-b-past"
START = "2025-01-01"
TABLES = ("book_state", "book_runs", "book_scores", "book_orders", "book_equity", "book_swaps", "book_suggestions")


def config(raw: dict) -> dict:
    cfg = settings.apply(catalog.FIXED_AGGRESSIVE_B_PAST_SETTINGS, raw)
    settings.validate(catalog.FIXED_AGGRESSIVE_B_PAST_SETTINGS,
                      {k: cfg[k] for k in catalog.FIXED_AGGRESSIVE_B_PAST_SETTINGS if k in cfg})
    cfg["start"] = date.fromisoformat(str(raw.get("start") or START)).isoformat()
    return cfg


def run(ctx, make=None) -> None:
    """`make(name, cfg)` replaces the model maker, for tests without scikit-learn."""
    t0 = time.time()
    cfg = config(ctx.config)
    panel = Panel.from_db(str(ctx.snapshot_path), min_bars=int(cfg.get("min_bars", 70)))
    before = [i for i, d in enumerate(panel.dates) if d.isoformat() < cfg["start"]]
    if not before:
        raise Skip(f"the snapshot has no session before {cfg['start']}")
    first, last = before[-1], len(panel.dates) - 1
    if first >= last:
        raise Skip(f"the snapshot ends before {cfg['start']}")
    db = ctx.db()
    db.executescript("".join(f"DROP TABLE IF EXISTS {t};" for t in TABLES))
    db.executescript(book_mod.SCHEMA)
    book = book_mod.new_book(db, cfg, panel, first, list(panel.symbols))
    pred, fitted, refits = None, None, 0
    horizon = 5
    for t in range(first, last + 1):
        asof = panel.dates[t].isoformat()
        book_mod.fill(db, book, panel, t)
        row = book_mod.mark(db, book, panel, t, [])
        if pred is None or (cfg["model"] == "trees" and t - fitted >= int(cfg["refit_every"])):
            pred = (make or book_mod.make_model)(cfg["model"], cfg)
            horizon = int(getattr(pred, "horizon", 5))
            if hasattr(pred, "fit") and cfg["model"] == "trees":
                pred.fit(panel, t - 1 - horizon)
                refits += 1
            fitted = t
        raw = np.asarray(pred.predict(panel, np.array([t])), dtype=float)[0]
        ok = np.nonzero(forward_log.scorable(panel, t) & np.isfinite(raw))[0]
        scores = {panel.symbols[i]: float(raw[i]) for i in ok}
        held = list(book["positions"])
        order = sorted(scores, key=lambda s: (-scores[s], s))
        rank = {s: r + 1 for r, s in enumerate(order)}
        db.executemany("INSERT OR REPLACE INTO book_scores VALUES (?,?,?,?,?,?)",  # the top 30 and the holdings, not every name
                       [(asof, s, scores[s], rank[s], 1, int(s in held)) for s in order if rank[s] <= 30 or s in held])
        sell, buy = fa.plan_day(scores, scores, held, int(cfg["holdings"]), int(cfg["swaps_per_day"]), bool(cfg["forced"]))
        if t < last:  # the last session's orders would fill at an open the snapshot does not have
            db.executemany("INSERT OR REPLACE INTO book_orders (book, decided, symbol, side, score) VALUES (?,?,?,?,?)",
                           [(book["id"], asof, s, side, scores.get(s))
                            for side, names in (("SELL", sell), ("BUY", buy)) for s in names])
            if sell or buy:
                db.execute("INSERT OR REPLACE INTO book_swaps (book, decided, sold, bought) VALUES (?,?,?,?)",
                           (book["id"], asof, json.dumps(sell), json.dumps(buy)))
        db.execute("INSERT OR REPLACE INTO book_runs VALUES (?,?,?,?,?,?,?,?)",
                   (asof, ctx.run_id, book["id"], len(scores), len(scores), cfg["model"], 0.0, "{}"))
    book_mod.mature(db, panel, last, int(cfg["horizon"]))
    book_mod._put(db, "book", book)
    db.commit()
    db.close()
    msg = (f"replayed {panel.dates[first].isoformat()} to {panel.dates[last].isoformat()}: {book['account']:.0f} SEK became "
           f"{row['equity']:.0f} SEK ({row['equity'] / book['account'] - 1:+.1%}), SPY {row['spy'] / book['start_spy'] - 1:+.1%}, "
           f"{refits} model fits in {time.time() - t0:.0f} s")
    ctx.log(msg)
    try:
        data_hash = ctx.manifest().get("hash")
    except (OSError, ValueError):
        data_hash = None
    ctx.result(metrics={"start": cfg["start"], "end": panel.dates[last].isoformat(), "account": book["account"],
                        "equity": round(row["equity"], 2), "return": round(row["equity"] / book["account"] - 1, 4),
                        "spy_return": round(row["spy"] / book["start_spy"] - 1, 4), "fits": refits}, message=msg, data_hash=data_hash)
