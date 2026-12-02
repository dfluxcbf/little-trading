"""What the web app shows about the held and the fixed companies: every fixed company's coverage, with why it has no
decision (REQ-000000047), and the held companies against the fixed ones over a period (REQ-000000048)."""
from __future__ import annotations

from datetime import date

from . import features as F

MARKET = "SPY"
PERIODS = {"1w": 5, "1m": 21, "3m": 63, "6m": 126, "1y": 252, "start": None}  # sessions; `start`: since the dry run began
MAX_POINTS = 260


def name_of(names: dict, sym: str) -> str | None:
    """Yahoo's long and short names are stored as "long / short"; one is enough when they are the same."""
    n = names.get(sym)
    if not n:
        return None
    parts = list(dict.fromkeys(x.strip() for x in n.split(" / ") if x.strip()))
    return " / ".join(parts)


def _latest_decisions(store, symbols: list[str]) -> dict[str, dict]:
    if not symbols:
        return {}
    marks = ",".join("?" * len(symbols))
    rows = store.query(f"SELECT symbol, ts, action, score, price, outcome, detail FROM decisions WHERE id IN"
                       f" (SELECT MAX(id) FROM decisions WHERE symbol IN ({marks}) GROUP BY symbol)", symbols)
    return {r["symbol"]: r for r in rows}


def coverage(store, fixed: list[str], watched: list[str], held: list[str]) -> list[dict]:
    """Each watched company, fixed ones first: history stored, last close, held or not, its latest decision, and why
    there is none (too little history, no price stored)."""
    symbols = list(dict.fromkeys([*fixed, *watched, *held]))
    if not symbols:
        return []
    marks = ",".join("?" * len(symbols))
    hist = {r["symbol"]: r for r in store.query(
        f"SELECT symbol, COUNT(*) AS n, MAX(day) AS last FROM prices WHERE symbol IN ({marks}) GROUP BY symbol", symbols)}
    closes = {r["symbol"]: r["close"] for r in store.query(
        f"SELECT p.symbol, p.close FROM prices p JOIN (SELECT symbol, MAX(day) AS d FROM prices WHERE symbol IN ({marks})"
        f" GROUP BY symbol) m ON p.symbol = m.symbol AND p.day = m.d", symbols)}
    latest = _latest_decisions(store, symbols)
    last_round = store.query("SELECT MAX(ts) AS ts FROM decisions")[0]["ts"]
    names = store.get_meta("names", {}) or {}
    out = []
    for sym in symbols:
        n = hist[sym]["n"] if sym in hist else 0
        d = latest.get(sym)
        if n == 0:
            why = "no price stored yet"
        elif n < F.WARMUP:
            why = f"only {n} sessions of history; decisions need {F.WARMUP}"
        elif d is None:
            why = "no decision yet: rounds run while the US market is open"
        elif last_round and d["ts"][:10] < last_round[:10]:
            why = f"last decided {d['ts'][:10]}, not in the latest rounds"
        else:
            why = None
        out.append({"symbol": sym, "name": name_of(names, sym), "fixed": sym in fixed, "held": sym in held,
                    "sessions": n, "last_day": hist[sym]["last"] if sym in hist else None, "close": closes.get(sym),
                    "decision": d, "why": why})
    return out


def _drawdown(closes: list[float]) -> float:
    peak, worst = closes[0], 0.0
    for c in closes:
        peak = max(peak, c)
        worst = min(worst, c / peak - 1.0)
    return worst


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def compare(store, fixed: list[str], held_positions: dict, period: str, started: str | None,
            positions: list[dict] | None = None) -> dict:
    """The held and the fixed companies over `period`: each one's price change from the period's first session to its
    latest price (the stored close, or the latest round's price when that is newer), its worst fall from a high in the
    period and its change per session for the chart; the equal-weight mean of each group against SPY, and the dry run's
    equity over the same period."""
    if period not in PERIODS:
        raise ValueError(f"period must be one of {', '.join(PERIODS)}")
    held = list(held_positions)
    symbols = list(dict.fromkeys([*held, *fixed]))
    n = PERIODS[period]
    if period == "start":
        start_day = date.fromisoformat(started[:10]) if started else None
    else:  # the same first session for every company: n sessions of the market back
        ref = store.bars(MARKET, since=None)
        start_day = ref[-1 - n].time.date() if len(ref) > n else None
    latest = _latest_decisions(store, [*symbols, MARKET])
    gains = {p["symbol"]: p for p in positions or []}
    names = store.get_meta("names", {}) or {}
    rows = []

    def measure(sym: str) -> dict | None:
        bars = store.bars(sym)
        if not bars:
            return None
        days = [b.time.date() for b in bars]
        closes = [b.close for b in bars]
        d = latest.get(sym)
        if d and d["price"] and d["ts"][:10] > days[-1].isoformat():  # today's price from the latest round
            days.append(date.fromisoformat(d["ts"][:10]))
            closes.append(d["price"])
        if start_day is not None:
            i = next((k for k, day in enumerate(days) if day >= start_day), len(days) - 1)
            partial = days[0] > start_day
        elif n is None:
            i, partial = 0, False
        else:
            i = max(0, len(days) - 1 - n)
            partial = len(days) - 1 < n
        days, closes = days[i:], closes[i:]
        step = max(1, len(days) // MAX_POINTS)
        idx = list(range(0, len(days), step))
        if idx[-1] != len(days) - 1:
            idx.append(len(days) - 1)
        return {"symbol": sym, "name": name_of(names, sym), "from": days[0].isoformat(), "to": days[-1].isoformat(),
                "start_price": closes[0], "price": closes[-1], "change": closes[-1] / closes[0] - 1.0,
                "drawdown": _drawdown(closes), "partial": partial, "sessions": len(days) - 1,
                "series": [[days[k].isoformat(), round(closes[k] / closes[0] - 1.0, 5)] for k in idx]}

    for sym in symbols:
        m = measure(sym)
        if m is None:
            rows.append({"symbol": sym, "name": name_of(names, sym), "held": sym in held, "fixed": sym in fixed,
                         "change": None, "series": [], "missing": "no price stored"})
            continue
        pos = held_positions.get(sym)
        g = gains.get(sym, {})
        rows.append({**m, "held": sym in held, "fixed": sym in fixed,
                     "position": {"qty": pos["qty"], "avg_price": pos["avg_price"], "opened_day": pos.get("opened_day"),
                                  "since_buy": g.get("unrealised"), "gain": g.get("gain"), "gain_share": g.get("gain_share")}
                     if pos else None})
    market = measure(MARKET)
    held_changes = [r["change"] for r in rows if r["held"] and r["change"] is not None]
    fixed_changes = [r["change"] for r in rows if r["fixed"] and r["change"] is not None]
    first = min((r["from"] for r in rows if r.get("from")), default=None)
    eq = store.query("SELECT ts, equity FROM equity WHERE ts >= ? ORDER BY ts", [first or "0000"]) if rows else []
    return {"period": period, "periods": list(PERIODS), "rows": rows, "market": market,
            "summary": {"held_mean": _mean(held_changes), "held_n": len(held_changes),
                        "fixed_mean": _mean(fixed_changes), "fixed_n": len(fixed_changes),
                        "market": market["change"] if market else None,
                        "equity": eq[-1]["equity"] / eq[0]["equity"] - 1.0 if len(eq) > 1 and eq[0]["equity"] else None,
                        "equity_from": eq[0]["ts"] if eq else None}}
