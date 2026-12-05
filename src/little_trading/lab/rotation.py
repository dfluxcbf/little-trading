"""The rotation strategies: hold N companies and, every P calendar days, force-swap one (sell the weakest-scored holding, buy
the best-scored company not held). A fast, database-free simulation over precomputed scores, so a grid of thousands of variants
runs in minutes (the lab service `rotation-grid`, and the report built from it).

One variant (`Variant`) is: a universe, a broker cost model, the starting cash, P (days between swaps, counted in calendar days
and executed at the first session on or after the date), and N (a fixed number of companies, or adaptive: as many companies as
the equity allows at `slice` SEK each, never more than `CEILING`). The money follows the plan of `fixed_aggressive_b_past`:
10 % of the equity is never spent, a purchase is split by expected growth (the score) with a ceiling on one company, a company
whose share the budget cannot buy is replaced by the next candidate, and a swap that cannot be bought is not made (nothing is
sold without something to buy). Decisions use scores of the close before the session; fills are at that session's open through
the broker's cost model, and the Start class of Avanza ends at 500 orders in 12 months or 50,000 SEK, for good.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from .. import broker as brokers

CEILING = 10
RESERVE, MAX_POSITION, SPARES = 0.10, 0.40, 15
TRADING_DAYS = 252


@dataclass(frozen=True)
class Variant:
    universe: str
    broker: str
    cash: float
    period: int  # days between swaps
    n: int = 4  # companies held; 0 = adaptive
    slice: float = 0.0  # SEK per company when adaptive

    @property
    def n_label(self) -> str:
        return str(self.n) if self.n else f"A{int(self.slice)}"

    @property
    def key(self) -> str:
        return f"{self.universe}|{self.broker}|{int(self.cash)}|P{self.period}|N{self.n_label}"


@dataclass
class Data:
    """One universe over the replay window: (T,) dates and fx, (T,S) open, close and scores (NaN = not scorable)."""
    name: str
    dates: list[date]
    symbols: list[str]
    open: np.ndarray
    close: np.ndarray
    scores: np.ndarray
    fx: np.ndarray
    spy: np.ndarray  # SPY close in USD, to compare in SEK

    def __post_init__(self):
        c = self.close.copy()
        for t in range(1, len(c)):
            m = np.isnan(c[t])
            c[t, m] = c[t - 1, m]
        self.ffill = np.nan_to_num(c)


def weights_for(scores: list[float]) -> list[float]:
    """Shares of the cash to spend, proportional to the expected growth; at least half an equal share each."""
    n = len(scores)
    if n == 0:
        return []
    pos = [max(0.0, s) for s in scores]
    total = sum(pos)
    share = [p / total for p in pos] if total > 0 else [1.0 / n] * n
    share = [max(s, 0.5 / n) for s in share]
    z = sum(share)
    return [s / z for s in share]


def event_sessions(dates: list[date], period: int) -> list[int]:
    """Session indexes of the swaps: the first session on or after start + k * period days, each once, after the first."""
    out, last, k = [], 0, 1
    while True:
        target = dates[0] + timedelta(days=period * k)
        if target > dates[-1]:
            return out
        i = next((i for i in range(last + 1, len(dates)) if dates[i] >= target), None)
        if i is None:
            return out
        out.append(i)
        last, k = i, k + 1 + (dates[i] - target).days // period  # a long gap skips the periods it covered


class _Book:
    def __init__(self, v: Variant, data: Data):
        self.v, self.d = v, data
        self.cash = float(v.cash)
        self.qty: dict[int, int] = {}
        self.cost: dict[int, float] = {}
        self.fees = 0.0
        self.fills: list[date] = []  # one date per order
        self.mini = False
        self.skipped = 0
        self.adapted = 0
        self.swaps: list[tuple[int, int, int]] = []  # (session, sold, bought)
        self.states: list[tuple[int, float, dict]] = []  # (session, cash, qty) after each trade session

    def broker(self, t: int, orders: int, equity: float):
        if self.v.broker != "avanza-start-se":
            return brokers.get(self.v.broker)
        if self.mini:
            return brokers.get("avanza-mini-se")
        day = self.d.dates[t]
        made = sum(1 for f in self.fills if f > day - timedelta(days=365))
        if made + orders > brokers.START_ORDERS or equity >= brokers.START_SAVINGS:
            self.mini = True
            return brokers.get("avanza-mini-se")
        return brokers.get("avanza-start-se")

    def price(self, t: int, j: int):
        p = self.d.open[t, j]
        return float(p) if np.isfinite(p) and p > 0 else None

    def equity(self, t: int, at_open: bool = False) -> float:
        fx = float(self.d.fx[t])
        total = self.cash
        for j, q in self.qty.items():
            p = self.d.open[t, j] if at_open and np.isfinite(self.d.open[t, j]) else self.d.ffill[t, j]
            total += q * p * fx
        return total

    def sell(self, t: int, j: int, bk) -> bool:
        p = self.price(t, j)
        if p is None or j not in self.qty:
            return False
        out = bk.sell(self.qty[j], p, float(self.d.fx[t]))
        self.cash += out["cash"]
        self.fees += out["fee"]
        self.fills.append(self.d.dates[t])
        del self.qty[j], self.cost[j]
        return True

    def buy_plan(self, t: int, slots: int, spendable: float, cap: float, bk, exclude: set) -> list[tuple[int, int]]:
        """(company, shares) for up to `slots` purchases of the best candidates the budgets can buy, or fewer."""
        row = self.d.scores[t - 1]
        order = [int(j) for j in np.argsort(-np.where(np.isfinite(row), row, -np.inf), kind="stable")
                 if np.isfinite(row[j]) and int(j) not in self.qty and int(j) not in exclude][:slots + SPARES]
        order = [j for j in order if self.price(t, j) is not None]
        fx = float(self.d.fx[t])
        chosen, pool = order[:slots], order[slots:]
        while chosen:
            w = weights_for([float(row[j]) for j in chosen])
            plan = [(j, bk.quantity(min(spendable * wi, cap), self.price(t, j), fx)) for j, wi in zip(chosen, w)]
            bad = [j for j, q in plan if q < 1]
            if not bad:
                return plan
            self.adapted += 1  # the plan is adapted: what cannot be bought is replaced by the next candidate
            chosen = [j for j in chosen if j not in bad]
            take = min(len(bad), len(pool))
            chosen += pool[:take]
            pool = pool[take:]
        return []


def n_target(v: Variant, equity: float) -> int:
    if v.n:
        return v.n
    return max(2, min(CEILING, int(equity // v.slice)))


def run(v: Variant, data: Data) -> dict:
    """Simulates one variant. Returns the daily equity (SEK) and the book's counters."""
    T = len(data.dates)
    book = _Book(v, data)
    events = event_sessions(data.dates, v.period)
    start = 1  # the first session decides on the scores of session 0 and buys at session 1's open
    eq = np.zeros(T)
    trades: list[int] = [start] + events
    states = [(0, float(v.cash), {})]

    def trade(t: int, first: bool) -> None:
        equity = book.equity(t, at_open=True)
        bk = book.broker(t, 2, equity)
        target = n_target(v, equity)
        sells: list[int] = []
        slots = target
        if not first:
            row = data.scores[t - 1]
            held = sorted(book.qty, key=lambda j: (row[j] if np.isfinite(row[j]) else -np.inf, j))
            held = [j for j in held if book.price(t, j) is not None]
            extra = max(0, len(book.qty) - target)
            sells = held[:extra] if extra else held[:1]  # fewer companies wanted: sell the extra weakest; else swap one
            slots = 0 if extra else target - len(book.qty) + 1
            if not sells:
                book.skipped += 1
                return
        est = sum(bk.sell(book.qty[j], book.price(t, j), float(data.fx[t]))["cash"] for j in sells)
        reserve = RESERVE * equity
        spendable = max(0.0, book.cash + est - reserve)
        plan = book.buy_plan(t, slots, spendable, MAX_POSITION * equity, bk, set(sells)) if slots else []
        if slots and not plan:
            book.skipped += 1  # nothing affordable to buy: nothing is sold either
            return
        for j in sells:
            book.sell(t, j, bk)
        fx = float(data.fx[t])
        for j, q in plan:
            out = bk.buy(q, book.price(t, j), fx)
            if out["cash"] > book.cash - reserve + 1e-6:
                continue  # never spend into the reserve (fees moved it): the order is dropped
            book.cash -= out["cash"]
            book.fees += out["fee"]
            book.qty[j] = q
            book.cost[j] = out["cash"]
            book.fills.append(data.dates[t])
        if sells and plan:
            book.swaps.append((t, sells[0], plan[0][0]))
        states.append((t, book.cash, dict(book.qty)))

    for i, t in enumerate(trades):
        if t < T:
            trade(t, i == 0)
    # the daily equity, piecewise between trade sessions
    held_days = np.zeros(T)
    cash_share = np.zeros(T)
    for k, (t0, cash, qty) in enumerate(states):
        t1 = states[k + 1][0] if k + 1 < len(states) else T
        if t1 <= t0:
            continue
        idx = list(qty)
        value = (data.ffill[t0:t1][:, idx] @ np.array([qty[j] for j in idx], float)) if idx else np.zeros(t1 - t0)
        value = value * data.fx[t0:t1]
        eq[t0:t1] = cash + value
        held_days[t0:t1] = len(qty)
        cash_share[t0:t1] = cash / np.maximum(eq[t0:t1], 1e-9)
    eq[0] = v.cash
    return {"equity": eq, "fees": book.fees, "orders": len(book.fills), "swaps": book.swaps, "skipped": book.skipped,
            "adapted": book.adapted, "held": held_days, "cash_share": cash_share, "book": book}


def metrics(res: dict, data: Data, v: Variant) -> dict:
    eq, T = res["equity"], len(res["equity"])
    r = np.diff(eq) / np.maximum(eq[:-1], 1e-9)
    years = max(1e-9, (data.dates[-1] - data.dates[0]).days / 365.25)
    final = float(eq[-1])
    peak = np.maximum.accumulate(eq)
    dd = eq / np.maximum(peak, 1e-9) - 1.0
    under = 0
    longest = 0
    for x in dd:
        under = under + 1 if x < -1e-9 else 0
        longest = max(longest, under)
    vol = float(np.std(r) * np.sqrt(TRADING_DAYS)) if len(r) > 1 else 0.0
    cagr = (final / v.cash) ** (1 / years) - 1 if final > 0 else -1.0
    mdd = float(dd.min())
    by_year: dict[str, float] = {}
    ys = {}
    for i, d in enumerate(data.dates):
        ys.setdefault(d.year, []).append(i)
    prev = float(v.cash)
    for y, ix in sorted(ys.items()):
        by_year[str(y)] = float(eq[ix[-1]] / prev - 1)
        prev = float(eq[ix[-1]])
    # the replay cut into equal blocks of about a year: first, last and average yearly return (equity already pays every fee)
    n_y = max(1, round(years))
    span = (data.dates[-1] - data.dates[0]).days
    cuts = [0] + [next(i for i, d in enumerate(data.dates) if (d - data.dates[0]).days >= span * k / n_y)
                  for k in range(1, n_y)] + [T - 1]
    blocks = [float(eq[b] / max(eq[a], 1e-9) - 1) for a, b in zip(cuts, cuts[1:])]
    book = res["book"]
    wins = []
    for t, sold, bought in res["swaps"]:
        h = min(T - 1, t + max(1, v.period))
        if t + 1 < T and all(np.isfinite(data.open[t, j]) and np.isfinite(data.close[h, j]) for j in (sold, bought)):
            wins.append(data.close[h, bought] / data.open[t, bought] > data.close[h, sold] / data.open[t, sold])
    down = r[r < 0]
    sortino = float(np.mean(r) / np.std(down) * np.sqrt(TRADING_DAYS)) if len(down) > 1 and np.std(down) > 0 else 0.0
    return {
        "final": final, "return": final / v.cash - 1, "cagr": cagr, "mdd": mdd, "vol": vol,
        "sharpe": float(np.mean(r) / np.std(r) * np.sqrt(TRADING_DAYS)) if len(r) > 1 and np.std(r) > 0 else 0.0,
        "sortino": sortino, "calmar": float(cagr / abs(mdd)) if mdd < -1e-9 else 0.0,
        "fees": res["fees"], "fees_pct": res["fees"] / v.cash, "orders": res["orders"], "swaps": len(res["swaps"]),
        "skipped": res["skipped"], "adapted": res["adapted"],
        "avg_held": float(np.mean(res["held"][1:])) if T > 1 else 0.0, "avg_cash": float(np.mean(res["cash_share"][1:])),
        "swap_win": float(np.mean(wins)) if wins else None, "under_days": longest,
        "best_year": max(by_year.values()) if by_year else 0.0, "worst_year": min(by_year.values()) if by_year else 0.0,
        "first_year": blocks[0], "last_year": blocks[-1], "avg_year": float(np.mean(blocks)), "year_blocks": blocks,
        "years": by_year, "mini": book.mini,
        "best_day": float(r.max()) if len(r) else 0.0, "worst_day": float(r.min()) if len(r) else 0.0,
    }


def monthly(eq: np.ndarray, dates: list[date]) -> tuple[list[str], list[float]]:
    """Month-end equity (the first and last sessions included), for the report's curves."""
    days, vals = [dates[0].isoformat()], [float(eq[0])]
    for i in range(1, len(dates)):
        if i == len(dates) - 1 or dates[i + 1].month != dates[i].month:
            days.append(dates[i].isoformat())
            vals.append(float(eq[i]))
    return days, vals
