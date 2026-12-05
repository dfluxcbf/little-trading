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
TAX = 0.30  # on a positive profit, as asked (an ISK actually pays a yearly levy on its value instead)
REBALANCE_BAND = 0.25  # a kept company is trimmed only when it is this far above its target share ...
REDISTRIBUTE = True  # False: the whole cash of a sale goes to the new company, as before the balanced rule
WORTH = 20.0  # ... and any extra order is placed only when its fee is under 1/WORTH of what it moves
TRADING_DAYS = 252


@dataclass(frozen=True)
class Variant:
    universe: str
    broker: str
    cash: float
    period: int  # days between swaps
    n: int = 4  # companies held; 0 = adaptive
    slice: float = 0.0  # SEK per company when adaptive
    signal: str = "price"  # "news": the price score plus what the headlines said (lab/news_signal.py)

    @property
    def n_label(self) -> str:
        return str(self.n) if self.n else f"A{int(self.slice)}"

    @property
    def key(self) -> str:
        return f"{self.universe}|{self.broker}|{int(self.cash)}|P{self.period}|N{self.n_label}" + ("|news" if self.signal == "news" else "")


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
    news_scores: np.ndarray | None = None  # the scores with the news blended in, where there are headlines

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
        self.scores = data.news_scores if v.signal == "news" and data.news_scores is not None else data.scores
        self.cash = float(v.cash)
        self.qty: dict[int, int] = {}
        self.cost: dict[int, float] = {}
        self.fees = 0.0
        self.sum_buy = 0.0  # value of the shares bought and sold, in SEK before fees
        self.sum_sell = 0.0
        self.fills: list[date] = []  # one date per order
        self.mini = False
        self.held_at_end: dict[int, int] = {}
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

    def sell(self, t: int, j: int, bk, qty: int | None = None) -> bool:
        """Sells the whole holding, or `qty` shares of it."""
        p = self.price(t, j)
        if p is None or j not in self.qty:
            return False
        q = self.qty[j] if qty is None else min(qty, self.qty[j])
        fx = float(self.d.fx[t])
        out = bk.sell(q, p, fx)
        self.cash += out["cash"]
        self.fees += out["fee"]
        self.sum_sell += q * p * fx
        self.fills.append(self.d.dates[t])
        if q >= self.qty[j]:
            del self.qty[j], self.cost[j]
        else:
            self.qty[j] -= q
        return True

    def buy(self, t: int, j: int, q: int, bk, reserve: float) -> bool:
        fx = float(self.d.fx[t])
        p = self.price(t, j)
        out = bk.buy(q, p, fx)
        if out["cash"] > self.cash - reserve + 1e-6:
            return False  # never spend into the reserve (fees moved it): the order is dropped
        self.cash -= out["cash"]
        self.fees += out["fee"]
        self.sum_buy += q * p * fx
        self.qty[j] = self.qty.get(j, 0) + q
        self.cost[j] = self.cost.get(j, 0.0) + out["cash"]
        self.fills.append(self.d.dates[t])
        return True

    def plan(self, t: int, slots: int, spendable: float, invest: float, equity: float, bk, sells: list) -> tuple | None:
        """The orders of one round: (trims, buys), each a list of (company, shares), or None when no new company is affordable.

        The new companies and the kept ones get target shares of `invest` proportional to their expected growth (the score,
        with at least half an equal share each, one company at most MAX_POSITION of the equity). The cash from the sale is
        spread over whoever is below target, the new company first: when the new company is expected to grow less than the
        kept ones they get their share of the cash too. Only when the cash cannot fill the gaps, a kept company far above
        its target is trimmed, and only when the order is worth its fee."""
        row, fx = self.scores[t - 1], float(self.d.fx[t])
        kept = [j for j in self.qty if j not in sells and self.price(t, j) is not None]
        order = [int(j) for j in np.argsort(-np.where(np.isfinite(row), row, -np.inf), kind="stable")
                 if np.isfinite(row[j]) and int(j) not in self.qty and int(j) not in sells][:slots + SPARES]
        order = [j for j in order if self.price(t, j) is not None]
        chosen, pool = order[:slots], order[slots:]
        sc = lambda j: float(row[j]) if np.isfinite(row[j]) else 0.0  # noqa: E731
        while chosen:
            members = (kept if REDISTRIBUTE else []) + chosen
            w = weights_for([sc(j) for j in members])
            target = {j: min(wi * (invest if REDISTRIBUTE else spendable), MAX_POSITION * equity) for j, wi in zip(members, w)}
            value = {j: self.qty[j] * self.price(t, j) * fx for j in kept}
            kept_in = kept if REDISTRIBUTE else []
            gap = {j: max(0.0, target[j] - value.get(j, 0.0)) for j in members}
            trims, pot = [], spendable
            need = sum(gap.values()) - pot
            if need > 0:  # not enough cash: trim the companies far above their target, if it is worth the fee
                over = sorted(((value[j] - target[j], j) for j in kept_in if value[j] - target[j] > REBALANCE_BAND * target[j]),
                              reverse=True)
                for excess, j in over:
                    if need <= 0:
                        break
                    q = int(min(excess, need) / (self.price(t, j) * fx))
                    if q >= 1 and bk.sell(q, self.price(t, j), fx)["fee"] * WORTH <= q * self.price(t, j) * fx:
                        trims.append((j, q))
                        got = bk.sell(q, self.price(t, j), fx)["cash"]
                        pot += got
                        need -= got
            total = sum(gap.values())
            scale = min(1.0, pot / total) if total > 0 else 0.0
            buys = [(j, bk.quantity(gap[j] * scale, self.price(t, j), fx)) for j in chosen]
            bad = [j for j, q in buys if q < 1]
            if bad:
                self.adapted += 1  # the plan is adapted: what cannot be bought is replaced by the next candidate
                chosen = [j for j in chosen if j not in bad]
                take = min(len(bad), len(pool))
                chosen += pool[:take]
                pool = pool[take:]
                continue
            for j in kept_in:  # top-ups of the kept companies, only when worth their fee
                q = bk.quantity(gap[j] * scale, self.price(t, j), fx)
                if q >= 1 and bk.buy(q, self.price(t, j), fx)["fee"] * WORTH <= q * self.price(t, j) * fx:
                    buys.append((j, q))
            return trims, buys
        return None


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
            row = book.scores[t - 1]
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
        plan = book.plan(t, slots, spendable, equity - reserve, equity, bk, sells) if slots else ([], [])
        if slots and plan is None:
            book.skipped += 1  # nothing affordable to buy: nothing is sold either
            return
        trims, buys = plan
        for j in sells:
            book.sell(t, j, bk)
        for j, q in trims:
            book.sell(t, j, bk, q)
        placed = [book.buy(t, j, q, bk, reserve) for j, q in buys]
        if sells and buys and placed[0]:
            book.swaps.append((t, sells[0], buys[0][0]))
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
    # sell everything at the last close, so every figure is what the strategy really leaves after its fees
    last = T - 1
    book.held_at_end = dict(book.qty)
    bk = book.broker(last, len(book.qty), float(eq[last]))
    for j in list(book.qty):
        p, fx = float(data.ffill[last, j]), float(data.fx[last])
        if p > 0:
            out = bk.sell(book.qty[j], p, fx)
            book.cash += out["cash"]
            book.fees += out["fee"]
            book.sum_sell += book.qty[j] * p * fx
        del book.qty[j]
    eq[last] = book.cash
    return {"equity": eq, "fees": book.fees, "orders": len(book.fills), "swaps": book.swaps, "skipped": book.skipped,
            "adapted": book.adapted, "states": states, "held": held_days, "cash_share": cash_share, "book": book}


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
    avg_eq = float(np.mean(eq[1:])) if T > 1 else float(v.cash)
    profit_sek = final - v.cash  # = sell - buy - fees: the strategy ends fully sold, so nothing is left unrealised
    tax = TAX * max(0.0, profit_sek)
    gross = profit_sek + res["fees"]
    blocks_best, blocks_worst = max(blocks), min(blocks)
    return {
        "final": final, "return": profit_sek / v.cash, "profit_after_tax": (profit_sek - tax) / v.cash, "tax": tax,
        "fee_share": res["fees"] / gross if gross > 0 else None, "avg_equity": avg_eq, "cagr": cagr, "mdd": mdd, "vol": vol,
        "sharpe": float(np.mean(r) / np.std(r) * np.sqrt(TRADING_DAYS)) if len(r) > 1 and np.std(r) > 0 else 0.0,
        "sortino": sortino, "calmar": float(cagr / abs(mdd)) if mdd < -1e-9 else 0.0,
        "fees": res["fees"], "fees_pct": res["fees"] / avg_eq / years, "orders": res["orders"], "swaps": len(res["swaps"]),
        "skipped": res["skipped"], "adapted": res["adapted"],
        "avg_held": float(np.mean(res["held"][1:])) if T > 1 else 0.0, "avg_cash": float(np.mean(res["cash_share"][1:])),
        "swap_win": float(np.mean(wins)) if wins else None, "under_days": longest,
        "best_year": blocks_best, "worst_year": blocks_worst,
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
