"""Service `fixed-aggressive` (lab project FixedAgressive, REQ-000000050): the daily swap as a forward paper book.

Runs after each close (a scorer: forward only, never back-filled). One run, for the newest session t of the snapshot:

1. fills the orders decided after the previous run at the open of the first session after their decision (sells first, then
   each buy gets an equal part of the cash), with the broker cost model of `broker.py` in SEK;
2. marks the book at t's close, beside SPY and an equal-weight index of the fixed list;
3. scores every company of the snapshot (the fixed list, the pool, the daily picks: nothing is left out) with the configured
   model, refitted on rows whose labels were known before t (`Trees`, or the 20-session momentum rule);
4. decides the next open's orders inside the fixed list only (`fixed_aggressive.plan_day`: sell the weakest holding, at least
   one a day, and buy the best fixed company not held, never one already owned), and
5. records the swap suggestions (`fixed_aggressive.suggestions`): companies outside the fixed list scored above a fixed one,
   paired with the fixed one each would replace; each swap and suggestion is judged `horizon` sessions later.

Settings (`catalog.FIXED_AGGRESSIVE_SETTINGS`) are changed from the project's tab in the web app; the number of companies held,
the sales per day and the rest apply from the next run. A new starting cash or broker starts a new book; the old one stays in
the database. It never sees the live database, places no order and reads no evaluation window (forward only).
"""
from __future__ import annotations

import json
import time

import numpy as np

from little_trading import broker as brokers, universe
from little_trading.lab import fixed_aggressive as fa, forward_log
from little_trading.lab.panel import Panel
from little_trading.lab.service import catalog, settings
from little_trading.lab.service.context import Skip
from little_trading.lab.services.fixed_aggressive_view import view  # noqa: F401 - the tab's view, standard library only

SERVICE_ID = "fixed-aggressive"
SCHEMA = """
CREATE TABLE IF NOT EXISTS book_state (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS book_runs (asof TEXT PRIMARY KEY, run_id TEXT, book INTEGER, names INTEGER, fixed_names INTEGER,
                                      model TEXT, seconds REAL, config TEXT);
CREATE TABLE IF NOT EXISTS book_scores (asof TEXT, symbol TEXT, score REAL, rank INTEGER, fixed INTEGER, held INTEGER,
                                        PRIMARY KEY (asof, symbol));
CREATE TABLE IF NOT EXISTS book_orders (book INTEGER, decided TEXT, symbol TEXT, side TEXT, score REAL, filled TEXT, qty INTEGER,
                                        price REAL, fee REAL, cash REAL, note TEXT, PRIMARY KEY (book, decided, symbol, side));
CREATE TABLE IF NOT EXISTS book_equity (book INTEGER, day TEXT, cash REAL, value REAL, equity REAL, spy REAL, fixed_index REAL,
                                        holdings TEXT, PRIMARY KEY (book, day));
CREATE TABLE IF NOT EXISTS book_swaps (book INTEGER, decided TEXT, sold TEXT, bought TEXT, matured TEXT, sold_ret REAL,
                                       bought_ret REAL, PRIMARY KEY (book, decided));
CREATE TABLE IF NOT EXISTS book_suggestions (asof TEXT, add_symbol TEXT, drop_symbol TEXT, add_score REAL, drop_score REAL,
                                             edge REAL, matured TEXT, add_ret REAL, drop_ret REAL, PRIMARY KEY (asof, add_symbol));
"""


def config(raw: dict) -> dict:
    cfg = settings.apply(catalog.FIXED_AGGRESSIVE_SETTINGS, raw)
    settings.validate(catalog.FIXED_AGGRESSIVE_SETTINGS,
                      {k: cfg[k] for k in catalog.FIXED_AGGRESSIVE_SETTINGS if k in cfg})
    return cfg


def make_model(name: str, cfg: dict):
    from little_trading.lab.predictors import FeatureRule
    if name == "momentum":
        return FeatureRule(0, "ret_20", 1.0)
    if name == "trees":
        from little_trading.lab.alternatives import Trees
        return Trees(0, **cfg.get("trees_params", {}))
    raise ValueError(f"unknown model {name!r}")


def _get(db, key, default=None):
    row = db.execute("SELECT value FROM book_state WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def _put(db, key, value) -> None:
    db.execute("INSERT OR REPLACE INTO book_state VALUES (?, ?)", (key, json.dumps(value)))


def _last_close(panel: Panel, t: int, j: int) -> float | None:
    col = panel.close[:t + 1, j]
    ok = np.nonzero(np.isfinite(col))[0]
    return float(col[ok[-1]]) if len(ok) else None


def _ret(panel: Panel, sym: str, t: int, h: int) -> float | None:
    """Return from the open after session t to the close h sessions after t (the label the models predict)."""
    if sym not in panel.symbols or t + h >= len(panel.dates):
        return None
    j = panel.symbols.index(sym)
    o, c = panel.open[t + 1, j], panel.close[t + h, j]
    return float(c / o - 1) if np.isfinite(o) and np.isfinite(c) and o > 0 else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def new_book(db, cfg: dict, panel: Panel, t: int, fixed: list[str]) -> dict:
    old = _get(db, "book")
    if old:
        db.execute("UPDATE book_orders SET filled='cancelled', note='a new book started' WHERE book=? AND filled IS NULL",
                   (old["id"],))
    start = {s: float(panel.close[t, panel.symbols.index(s)]) for s in fixed
             if s in panel.symbols and np.isfinite(panel.close[t, panel.symbols.index(s)])}
    book = {"id": (old["id"] + 1) if old else 1, "started": panel.dates[t].isoformat(), "account": float(cfg["account"]),
            "broker": cfg["broker"], "cash": float(cfg["account"]), "positions": {}, "start_spy": float(panel.market_close[t]),
            "start_fixed": start}
    _put(db, "book", book)
    return book


def fill(db, book: dict, panel: Panel, last: int) -> list[dict]:
    """Fills the book's open orders at the open of the first session after their decision. Returns the fills."""
    bk = brokers.get(book["broker"])
    rows = db.execute("SELECT decided, symbol, side, score FROM book_orders WHERE book=? AND filled IS NULL "
                      "ORDER BY decided, side DESC, score DESC", (book["id"],)).fetchall()  # SELL sorts before BUY
    done = []
    by_day: dict[str, list] = {}
    for r in rows:
        by_day.setdefault(r[0], []).append(r)
    for decided, orders in sorted(by_day.items()):
        later = [i for i, d in enumerate(panel.dates) if d.isoformat() > decided]
        if not later or later[0] > last:
            continue
        f = later[0]
        day, fx = panel.dates[f].isoformat(), float(panel.usdsek[f])
        buys_left = sum(1 for o in orders if o[2] == "BUY")
        for _, sym, side, score in orders:
            j = panel.symbols.index(sym) if sym in panel.symbols else None
            price = float(panel.open[f, j]) if j is not None and np.isfinite(panel.open[f, j]) else None
            note = ""
            if price is None and j is not None and np.isfinite(panel.close[f, j]):
                price, note = float(panel.close[f, j]), "no open price: filled at the close"
            pos = book["positions"].get(sym)
            if side == "SELL":
                if not pos:
                    db.execute("UPDATE book_orders SET filled='cancelled', note='not held' WHERE book=? AND decided=? "
                               "AND symbol=? AND side='SELL'", (book["id"], decided, sym))
                    continue
                if price is None:
                    db.execute("UPDATE book_orders SET filled='cancelled', note='no price that session' WHERE book=? "
                               "AND decided=? AND symbol=? AND side='SELL'", (book["id"], decided, sym))
                    continue
                out = bk.sell(pos["qty"], price, fx)
                book["cash"] += out["cash"]
                del book["positions"][sym]
                fill_row = {"day": day, "symbol": sym, "side": side, "qty": pos["qty"], "price": price, "fee": out["fee"],
                            "cash": out["cash"], "pnl": out["cash"] - pos["cost"], "note": note}
            else:
                qty = bk.quantity(book["cash"] / max(1, buys_left), price, fx) if price is not None else 0
                buys_left -= 1  # each buy gets an equal part of the cash still free
                if sym in book["positions"] or qty <= 0:
                    why = "already held" if sym in book["positions"] else "no price that session" if price is None \
                        else "too little cash for one share"
                    db.execute("UPDATE book_orders SET filled='cancelled', note=? WHERE book=? AND decided=? AND symbol=? "
                               "AND side='BUY'", (why, book["id"], decided, sym))
                    continue
                out = bk.buy(qty, price, fx)
                book["cash"] -= out["cash"]
                book["positions"][sym] = {"qty": qty, "cost": out["cash"], "price": price, "opened": day}
                fill_row = {"day": day, "symbol": sym, "side": side, "qty": qty, "price": price, "fee": out["fee"],
                            "cash": -out["cash"], "pnl": None, "note": note}
            db.execute("UPDATE book_orders SET filled=?, qty=?, price=?, fee=?, cash=?, note=? WHERE book=? AND decided=? "
                       "AND symbol=? AND side=?", (day, fill_row["qty"], price, fill_row["fee"], fill_row["cash"], note,
                                                   book["id"], decided, sym, side))
            done.append(fill_row)
    return done


def mark(db, book: dict, panel: Panel, t: int, fixed: list[str]) -> dict:
    fx = float(panel.usdsek[t])
    holdings, value = {}, 0.0
    for sym, pos in book["positions"].items():
        px = _last_close(panel, t, panel.symbols.index(sym)) if sym in panel.symbols else None
        px = px if px is not None else pos["price"]
        v = pos["qty"] * px * fx
        value += v
        holdings[sym] = {"qty": pos["qty"], "price": px, "value": v, "cost": pos["cost"], "opened": pos["opened"]}
    ratios = [panel.close[t, panel.symbols.index(s)] / p0 for s, p0 in book["start_fixed"].items()
              if s in panel.symbols and np.isfinite(panel.close[t, panel.symbols.index(s)]) and p0 > 0]
    row = {"cash": book["cash"], "value": value, "equity": book["cash"] + value, "spy": float(panel.market_close[t]),
           "fixed_index": float(np.mean(ratios)) if ratios else None, "holdings": holdings}
    db.execute("INSERT OR REPLACE INTO book_equity VALUES (?,?,?,?,?,?,?,?)",
               (book["id"], panel.dates[t].isoformat(), row["cash"], row["value"], row["equity"], row["spy"],
                row["fixed_index"], json.dumps(holdings)))
    return row


def mature(db, panel: Panel, last: int, horizon: int) -> None:
    """Judges swaps and suggestions whose horizon has passed: open after the decision to the close `horizon` sessions on."""
    index = {d.isoformat(): i for i, d in enumerate(panel.dates)}
    for book, decided, sold, bought in db.execute(
            "SELECT book, decided, sold, bought FROM book_swaps WHERE matured IS NULL").fetchall():
        t = index.get(decided)
        if t is None or t + horizon > last:
            continue
        db.execute("UPDATE book_swaps SET matured=?, sold_ret=?, bought_ret=? WHERE book=? AND decided=?",
                   (panel.dates[t + horizon].isoformat(), _mean(_ret(panel, s, t, horizon) for s in json.loads(sold)),
                    _mean(_ret(panel, s, t, horizon) for s in json.loads(bought)), book, decided))
    for asof, add, drop in db.execute(
            "SELECT asof, add_symbol, drop_symbol FROM book_suggestions WHERE matured IS NULL").fetchall():
        t = index.get(asof)
        if t is None or t + horizon > last:
            continue
        db.execute("UPDATE book_suggestions SET matured=?, add_ret=?, drop_ret=? WHERE asof=? AND add_symbol=?",
                   (panel.dates[t + horizon].isoformat(), _ret(panel, add, t, horizon), _ret(panel, drop, t, horizon),
                    asof, add))


def run(ctx, make=None) -> None:
    """`make(name, cfg)` replaces the model maker, for tests without scikit-learn."""
    t0 = time.time()
    cfg = config(ctx.config)
    fixed_all = list(cfg.get("symbols") or universe.FIXED)
    panel = Panel.from_db(str(ctx.snapshot_path), min_bars=int(cfg.get("min_bars", 70)))
    last = len(panel.dates) - 1
    if last < 1:
        raise Skip("the snapshot has no sessions")
    asof = panel.dates[last].isoformat()
    db = ctx.db()
    db.executescript(SCHEMA)
    if db.execute("SELECT 1 FROM book_runs WHERE asof=?", (asof,)).fetchone():
        raise Skip(f"{asof} is already decided")
    fixed = [s for s in fixed_all if s in panel.symbols]
    book = _get(db, "book")
    if book is None or book["account"] != float(cfg["account"]) or book["broker"] != cfg["broker"]:
        book = new_book(db, cfg, panel, last, fixed)
        ctx.log(f"book {book['id']} starts on {asof} with {book['account']:.0f} SEK at {book['broker']}")
    fills = fill(db, book, panel, last)
    row = mark(db, book, panel, last, fixed)

    pred = (make or make_model)(cfg["model"], cfg)
    if hasattr(pred, "fit") and cfg["model"] == "trees":
        pred.fit(panel, last - 1 - int(getattr(pred, "horizon", 5)))
    raw = np.asarray(pred.predict(panel, np.array([last])), dtype=float)[0]
    ok = np.nonzero(forward_log.scorable(panel, last) & np.isfinite(raw))[0]
    scores = {panel.symbols[i]: float(raw[i]) for i in ok}
    held = list(book["positions"])
    order = sorted(scores, key=lambda s: (-scores[s], s))
    db.executemany("INSERT OR REPLACE INTO book_scores VALUES (?,?,?,?,?,?)",
                   [(asof, s, scores[s], r + 1, int(s in fixed_all), int(s in held)) for r, s in enumerate(order)])

    sell, buy = fa.plan_day(scores, fixed, held, int(cfg["holdings"]), int(cfg["swaps_per_day"]), bool(cfg["forced"]))
    db.executemany("INSERT OR REPLACE INTO book_orders (book, decided, symbol, side, score) VALUES (?,?,?,?,?)",
                   [(book["id"], asof, s, side, scores.get(s)) for side, names in (("SELL", sell), ("BUY", buy)) for s in names])
    if sell or buy:
        db.execute("INSERT OR REPLACE INTO book_swaps (book, decided, sold, bought) VALUES (?,?,?,?)",
                   (book["id"], asof, json.dumps(sell), json.dumps(buy)))
    sug = fa.suggestions(scores, fixed_all, int(cfg["suggestions"]))
    db.executemany("INSERT OR REPLACE INTO book_suggestions (asof, add_symbol, drop_symbol, add_score, drop_score, edge) "
                   "VALUES (?,?,?,?,?,?)", [(asof, x["add"], x["drop"], x["add_score"], x["drop_score"], x["edge"]) for x in sug])
    mature(db, panel, last, int(cfg["horizon"]))
    _put(db, "book", book)
    db.execute("INSERT INTO book_runs VALUES (?,?,?,?,?,?,?,?)",
               (asof, ctx.run_id, book["id"], len(scores), sum(1 for s in scores if s in fixed_all), cfg["model"],
                round(time.time() - t0, 2), json.dumps({k: cfg[k] for k in catalog.FIXED_AGGRESSIVE_SETTINGS})))
    db.commit()
    db.close()
    msg = (f"{asof}: equity {row['equity']:.0f} SEK, {len(fills)} fills; next open sells {', '.join(sell) or 'nothing'}"
           f" and buys {', '.join(buy) or 'nothing'}; {len(scores)} companies scored, {len(sug)} swap suggestions")
    ctx.log(msg)
    try:
        data_hash = ctx.manifest().get("hash")
    except (OSError, ValueError):
        data_hash = None
    ctx.result(metrics={"asof": asof, "book": book["id"], "equity": round(row["equity"], 2), "fills": len(fills),
                        "sell": sell, "buy": buy, "scored": len(scores), "suggestions": len(sug)},
               message=msg, data_hash=data_hash)

