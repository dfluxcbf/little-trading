"""What the FixedAgressive project tab shows (REQ-000000050), read from service `fixed-aggressive`'s own database.

Standard library only: the live web app imports it (named by the catalog entry's `view`), and the live server's
environment has no numpy. It only reads.
"""
from __future__ import annotations

import json
import sqlite3


def _get(db, key, default=None):
    row = db.execute("SELECT value FROM book_state WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def _pct(a, b):
    return None if a is None or b in (None, 0) else a / b - 1


def view(db: sqlite3.Connection) -> dict:
    """Statistics, the return against SPY and the fixed list, holdings, the next open's orders, every company's latest
    score, swap suggestions and their record, swaps and fills."""
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "book_state" not in tables:
        return {"empty": "The book has not run yet: it runs after each close once the service is started."}
    book = _get(db, "book")
    if not book:
        return {"empty": "The book has not run yet."}
    bid = book["id"]
    eq = db.execute("SELECT day, cash, value, equity, spy, fixed_index, holdings FROM book_equity WHERE book=? ORDER BY day",
                    (bid,)).fetchall()
    latest = eq[-1] if eq else None
    peak, mdd = None, 0.0
    for r in eq:
        peak = r[3] if peak is None else max(peak, r[3])
        if peak:
            mdd = min(mdd, r[3] / peak - 1)
    trades = db.execute("SELECT filled, symbol, side, qty, price, fee, cash, note FROM book_orders WHERE book=? AND filled "
                        "IS NOT NULL AND filled != 'cancelled' ORDER BY filled DESC, side DESC", (bid,)).fetchall()
    cancelled = db.execute("SELECT decided, symbol, side, note FROM book_orders WHERE book=? AND filled='cancelled' "
                           "ORDER BY decided DESC", (bid,)).fetchall()
    fees = sum(t[5] or 0 for t in trades)
    swaps = db.execute("SELECT decided, sold, bought, matured, sold_ret, bought_ret FROM book_swaps WHERE book=? "
                       "ORDER BY decided DESC", (bid,)).fetchall()
    judged = [s for s in swaps if s[4] is not None and s[5] is not None]
    sugs = db.execute("SELECT asof, add_symbol, drop_symbol, add_score, drop_score, edge, matured, add_ret, drop_ret FROM "
                      "book_suggestions ORDER BY asof DESC, edge DESC").fetchall()
    sug_judged = [s for s in sugs if s[7] is not None and s[8] is not None]
    asof = db.execute("SELECT MAX(asof) FROM book_scores").fetchone()[0]
    ranking = db.execute("SELECT rank, symbol, score, fixed, held FROM book_scores WHERE asof=? ORDER BY rank",
                         (asof,)).fetchall() if asof else []
    pending = db.execute("SELECT decided, side, symbol, score FROM book_orders WHERE book=? AND filled IS NULL "
                         "ORDER BY side DESC, score DESC", (bid,)).fetchall()
    runs = db.execute("SELECT COUNT(*), MAX(asof) FROM book_runs WHERE book=?", (bid,)).fetchone()
    spy_ret = _pct(latest[4], book["start_spy"]) if latest else None
    fixed_ret = (latest[5] - 1) if latest and latest[5] is not None else None
    ret = _pct(latest[3], book["account"]) if latest else None

    def won(rows, a, b):
        return (sum(1 for r in rows if r[a] > r[b]) / len(rows)) if rows else None

    stats = [
        {"label": "Book", "value": f"{bid} since {book['started']}", "kind": "text"},
        {"label": "Sessions decided", "value": runs[0], "kind": "int"},
        {"label": "Equity (SEK)", "value": latest[3] if latest else book["account"], "kind": "money"},
        {"label": "Return", "value": ret, "kind": "pct"},
        {"label": "SPY over the same days", "value": spy_ret, "kind": "pct"},
        {"label": "Fixed list, equal weight", "value": fixed_ret, "kind": "pct"},
        {"label": "Ahead of SPY", "value": None if ret is None or spy_ret is None else ret - spy_ret, "kind": "pct"},
        {"label": "Worst fall from a high", "value": mdd, "kind": "pct"},
        {"label": "Fills / fees (SEK)", "value": f"{len(trades)} / {fees:,.2f}", "kind": "text"},
        {"label": "Swaps won (bought beat sold)", "value": won(judged, 5, 4), "kind": "pct0", "note": f"{len(judged)} judged"},
        {"label": "Suggestions won (outsider beat the fixed one)", "value": won(sug_judged, 7, 8), "kind": "pct0",
         "note": f"{len(sug_judged)} judged"},
    ]
    series = []
    if eq:
        series = [{"name": "book", "points": [[r[0], r[3] / book["account"] - 1] for r in eq]},
                  {"name": "SPY", "points": [[r[0], r[4] / book["start_spy"] - 1] for r in eq if r[4]]},
                  {"name": "fixed list, equal weight", "points": [[r[0], r[5] - 1] for r in eq if r[5] is not None]}]
    plans = db.execute("SELECT decided, status, plan, outcome FROM book_plans WHERE book=? ORDER BY decided DESC LIMIT 60",
                       (bid,)).fetchall() if "book_plans" in tables else []
    holdings = json.loads(latest[6]) if latest else {}
    sections = [
        {"title": "Holdings", "note": f"Marked at the close of {latest[0]}." if latest else "",
         "columns": [["Symbol", "text"], ["Shares", "int"], ["Price (USD)", "money"], ["Value (SEK)", "money"],
                     ["Cost (SEK)", "money"], ["P/L", "pct"], ["Since", "text"]],
         "rows": [[s, h["qty"], h["price"], h["value"], h["cost"], _pct(h["value"], h["cost"]), h["opened"]]
                  for s, h in sorted(holdings.items())]},
        {"title": "Orders for the next open", "note": "Decided after the last close; filled at the next session's open.",
         "columns": [["Decided", "text"], ["Side", "text"], ["Symbol", "text"], ["Score", "score"]],
         "rows": [list(p) for p in pending]},
        *([{"title": "Plans", "note": "Each plan is approved after a close, before any order exists, then adapted at the open "
            "where it cannot be followed. Budgets are SEK per company to buy.",
            "columns": [["Decided", "text"], ["Status", "text"], ["Sell", "text"], ["Buy (budget)", "text"],
                        ["Kept back (SEK)", "money"], ["Adapted at the open", "text"]],
            "rows": [[p[0], p[1], ", ".join(json.loads(p[2])["sell"]),
                      ", ".join(f"{b['symbol']} {b['budget']:,.0f}" for b in json.loads(p[2])["buy"]),
                      json.loads(p[2])["reserve"], "; ".join(json.loads(p[3] or "{}").get("notes", [])) or
                      ("; ".join(json.loads(p[2]).get("checks", [])) if p[1] == "rejected" else "")] for p in plans]}]
          if plans else []),
        {"title": "Swap suggestions", "note": "Companies outside the fixed list scored above a fixed company, each paired with "
         "the fixed one it would replace. Not traded: judged over the horizon to show whether the fixed list should change.",
         "columns": [["Day", "text"], ["Add", "text"], ["Replace", "text"], ["Score gap", "score"],
                     ["Add returned", "pct"], ["Replaced returned", "pct"]],
         "rows": [[s[0], s[1], s[2], s[5], s[7], s[8]] for s in sugs[:60]]},
        {"title": f"Every company scored on {asof}" if asof else "Scores",
         "note": "All companies of the snapshot; only the fixed ones are traded.",
         "columns": [["Rank", "int"], ["Symbol", "text"], ["Score", "score"], ["Fixed", "text"], ["Held", "text"]],
         "rows": [[r[0], r[1], r[2], "yes" if r[3] else "", "yes" if r[4] else ""] for r in ranking]},
        {"title": "Swaps", "columns": [["Decided", "text"], ["Sold", "text"], ["Bought", "text"], ["Judged on", "text"],
                                       ["Sold returned", "pct"], ["Bought returned", "pct"]],
         "rows": [[s[0], ", ".join(json.loads(s[1])), ", ".join(json.loads(s[2])), s[3] or "", s[4], s[5]] for s in swaps[:60]]},
        {"title": "Fills", "columns": [["Day", "text"], ["Symbol", "text"], ["Side", "text"], ["Shares", "int"],
                                       ["Price (USD)", "money"], ["Fee (SEK)", "money"], ["Cash (SEK)", "money"], ["Note", "text"]],
         "rows": [list(t) for t in trades[:100]]},
        {"title": "Orders not filled", "note": "For example a share that costs more than the cash its place gets: raise the "
         "starting cash or lower the companies held.",
         "columns": [["Decided", "text"], ["Symbol", "text"], ["Side", "text"], ["Why", "text"]],
         "rows": [list(c) for c in cancelled[:60]]},
    ]
    return {"stats": stats, "series": series, "sections": sections, "asof": runs[1]}
