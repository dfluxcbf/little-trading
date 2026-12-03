"""Lab project FixedAgressive (REQ-000000050): swap the weakest holding for the strongest candidate, every day, inside the fixed list.

The rule, as a decision layer `(ctx, t, cur) -> target weights` like `decision.d1`, so it runs on the same broker cost model
(`decision.backtest_weights`) as every other layer. After the close of session t the model's scores are known (rows up to t
only); `backtest_weights` fills the target at the open of t+1, which is "predict right before the market opens, trade as it
opens". At each decision:

- the held name with the lowest score (the lowest predicted improvement) is sold: `n_swap` names, at least one a day;
- the best-scored name that is not held takes its place (a company already owned is never bought, and a name sold today is
  not bought back today); free slots are filled from the top;
- only the companies of the fixed list are in the panel (`universe.FIXED`, or the config's `symbols`), and a restricted
  issuer is dropped when the panel is built (`restricted.py`).

`forced=True` is the rule as asked: one sale every day whatever the scores say. `forced=False` is the control that swaps only
when the newcomer is scored above the name it replaces, which shows what the forced daily sale costs. Held names are never
resized (`never_resize`), so no trade happens except the swap. Equal weight over `k` names.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .. import universe
from . import decision, hypothesis

FAMILY = "decision layer"
HOLDINGS = (3, 4, 6)  # the portfolio sizes of the grid (design: a book of about four holdings)
FORCED = (True, False)


def fixed_symbols(config: dict | None = None) -> tuple[str, ...]:
    return tuple((config or {}).get("symbols") or universe.FIXED)


def swap_daily(k: int = 4, n_swap: int = 1, forced: bool = True) -> Callable:
    """Hold `k` names equal weight; each decision sells the `n_swap` lowest-scored held names and buys the best-scored names
    not held (never one already owned). With `forced=False` a swap is made only where the newcomer scores above the name sold."""
    def f(ctx, t, cur):
        cur = np.nan_to_num(np.asarray(cur, float))
        valid = ctx.panel.tradable[t] & ~np.isnan(ctx.scores[t])
        s = np.where(valid, np.asarray(ctx.scores[t], float), np.nan)
        held = [int(c) for c in np.nonzero(cur > 0)[0]]
        weakest = sorted((h for h in held if valid[h]), key=lambda h: s[h])  # lowest predicted improvement first
        cands = [int(c) for c in np.argsort(-np.where(valid, s, -np.inf), kind="stable") if valid[c] and cur[c] <= 0]
        keep = [h for h in held if valid[h]]  # a name with no score or not tradable is let go like any sale
        sold = 0
        for h in weakest[:n_swap]:
            if sold >= len(cands) or (not forced and s[cands[sold]] <= s[h]):
                break
            keep.remove(h)
            sold += 1
        keep = sorted(keep, key=lambda h: -s[h])[:k]
        chosen = keep + cands[:max(0, k - len(keep))]
        w = np.zeros(len(cur))
        w[chosen] = 1.0 / k
        return w
    f.never_resize = True
    return f


def variants(account: float = 10_000.0, broker="avanza-mini", slippage: float = 0.0005) -> dict:
    """The pre-registered grid: portfolio size x (forced sale every day | swap only when better), against the champion layer."""
    from .layers_b import baseline
    out = {hypothesis.BASELINE_LAYER: baseline()}
    for k in HOLDINGS:
        for forced in FORCED:
            out[f"FA k={k} {'forced' if forced else 'if-better'}"] = (swap_daily(k, 1, forced), 1)
    return out


# --- the forward book (service `fixed-aggressive`): the same rule on symbols, one session at a time -------------------
def _finite(x) -> bool:
    return x is not None and x == x and x not in (float("inf"), float("-inf"))


def plan_day(scores: dict[str, float], fixed, held, k: int = 4, swaps: int = 1,
             forced: bool = True) -> tuple[list[str], list[str]]:
    """(sell, buy) for the next open. `scores` holds every company scored this session, inside the fixed list or not; only
    fixed companies are bought or kept. The `swaps` lowest-scored holdings are sold (with `forced` even when no candidate
    scores higher: at least one sale a day while a fixed company is not held), the best-scored fixed companies not held fill
    the free places up to `k`, a company already owned is never bought, and one sold today is not bought back today. A
    holding with no score, or no longer on the fixed list, is sold; a book above `k` sells its weakest extra holdings."""
    fixed = set(fixed)
    s = {sym: float(v) for sym, v in scores.items() if sym in fixed and _finite(v)}
    held = list(dict.fromkeys(held))
    sell = [h for h in held if h not in s]
    keep = sorted((h for h in held if h in s), key=lambda h: (-s[h], h))
    sell += keep[k:]  # the number of holdings went down: the weakest extras go first
    keep = keep[:k]
    cands = sorted((c for c in s if c not in held), key=lambda c: (-s[c], c))
    swapped = 0
    for h in sorted(keep, key=lambda h: (s[h], h)):
        if swapped >= max(1, swaps) or swapped >= len(cands):
            break
        if not forced and s[cands[swapped]] <= s[h]:
            break
        keep.remove(h)
        sell.append(h)
        swapped += 1
    buy = cands[:max(0, k - len(keep))]  # never held, so never one sold today
    return sell, buy


def suggestions(scores: dict[str, float], fixed, n: int = 5) -> list[dict]:
    """Swaps of the fixed list worth looking at: the best-scored companies outside it, each paired with the weakest fixed
    company left, while the outsider scores higher. Every company scored is read; none of these is traded."""
    fixed = set(fixed)
    s = {sym: float(v) for sym, v in scores.items() if _finite(v)}
    outside = sorted((c for c in s if c not in fixed), key=lambda c: (-s[c], c))
    inside = sorted((c for c in s if c in fixed), key=lambda c: (s[c], c))
    out = []
    for o, i in zip(outside, inside):
        if len(out) >= n or s[o] <= s[i]:
            break
        out.append({"add": o, "drop": i, "add_score": s[o], "drop_score": s[i], "edge": s[o] - s[i]})
    return out
