"""The comparison of the rotation switches (service `rotation-switches`): the permutations, the paired effect of each switch,
the interaction of every pair, the Deflated Sharpe Ratio and the decay of the score's signal over horizons.

Every switch has a baseline value (the rule as it was). A permutation is one value for each switch; it is simulated on the same
base variants (broker, starting cash, P, N) as every other, so two permutations that differ in one switch are a matched pair and
their difference is that switch's effect. Standard library and numpy only.
"""
from __future__ import annotations

import itertools
import math
from statistics import NormalDist, mean, median

import numpy as np

from . import rotation as R

SWITCHES = {  # name: (values, baseline)
    "signal": (("price", "news", "fin"), "price"),
    "tranches": ((1, 4), 1),
    "band": ((0.10, 0.25, 0.50), 0.25),
    "shrink": ((0.0, 0.5, 1.0), 0.0),
    "skip_hot": ((False, True), False),
    "vol_scale": ((False, True), False),
    "margin": ((0.0, 1.0, 2.0), 0.0),
}
LABELS = {
    "signal": "Signal", "tranches": "Start phases averaged", "band": "Rebalance band", "shrink": "Shrink toward equal weight",
    "skip_hot": "Skip hot stocks", "vol_scale": "Volatility cash scaling", "margin": "Buy/hold margin",
}
VALUE_LABELS = {"signal": {"price": "price only", "news": "price + news (generic words)", "fin": "price + news (finance words)"},
                "skip_hot": {False: "off", True: "on"}, "vol_scale": {False: "off", True: "on"}}
METRICS = ("return", "profit_after_tax", "avg_year", "first_year", "last_year", "sharpe", "mdd", "fees_pct", "eff_n", "orders",
           "skew", "kurt", "n_days")
SHOWN = ("return", "profit_after_tax", "avg_year", "first_year", "last_year", "sharpe", "mdd", "fees_pct", "eff_n", "dsr")
BASELINE = {k: v[1] for k, v in SWITCHES.items()}
HORIZONS = (1, 5, 10, 20, 45, 90)


def value_label(switch: str, value) -> str:
    if switch in VALUE_LABELS:
        return VALUE_LABELS[switch][value]
    if switch == "tranches":
        return "1 phase" if value == 1 else f"{value} phases"
    return f"{value:g}"


def permutations(market: str, news: bool) -> list[dict]:
    names = list(SWITCHES)
    pools = []
    for n in names:
        vals = SWITCHES[n][0]
        if n == "signal" and not (news and market == "us"):
            vals = ("price",)
        pools.append(vals)
    return [dict(zip(names, combo)) for combo in itertools.product(*pools)]


def perm_id(p: dict) -> str:
    return "|".join(f"{k}={p[k]}" for k in SWITCHES)


def variant_of(base: dict, p: dict) -> R.Variant:
    return R.Variant(base["universe"], base["broker"], float(base["cash"]), base["period"], base["n"], base["slice"], **p)


def bases(markets: dict, cash, periods, ns, slices) -> list[dict]:
    """The base variants: one broker per market (the cheapest class that is open to the account), starting cash, P and N."""
    out = []
    for u, broker in markets.items():
        for c in cash:
            for p in periods:
                out += [{"universe": u, "broker": broker, "cash": float(c), "period": p, "n": n, "slice": 0.0} for n in ns]
                out += [{"universe": u, "broker": broker, "cash": float(c), "period": p, "n": 0, "slice": float(s)} for s in slices]
    return out


def _dsr(sr: float, n_days: int, skew: float, kurt: float, sr0: float) -> float:
    den = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if n_days < 3 or den <= 0:
        return float("nan")
    return NormalDist().cdf((sr - sr0) * math.sqrt(n_days - 1) / math.sqrt(den))


def expected_max_sharpe(variance: float, trials: int) -> float:
    """Bailey and Lopez de Prado's expected best Sharpe among `trials` skill-less trials (the Deflated Sharpe's bar)."""
    if trials < 2 or variance <= 0:
        return 0.0
    g = 0.5772156649
    nd = NormalDist()
    return math.sqrt(variance) * ((1 - g) * nd.inv_cdf(1 - 1.0 / trials) + g * nd.inv_cdf(1 - 1.0 / (trials * math.e)))


def add_dsr(rows: list[dict]) -> None:
    """Adds `dsr` to each row: the chance its Sharpe beats what the best of all the rows' trials would show by luck alone."""
    by = {}
    for r in rows:
        by.setdefault(r["universe"], []).append(r)
    for rs in by.values():
        daily = [r["m"]["sharpe"] / math.sqrt(R.TRADING_DAYS) for r in rs]
        var = float(np.var(daily)) if len(daily) > 1 else 0.0
        sr0 = expected_max_sharpe(var, len(rs))
        for r, sr in zip(rs, daily):
            r["m"]["dsr"] = _dsr(sr, int(r["m"]["n_days"]), r["m"]["skew"], r["m"]["kurt"], sr0)


def _stat(xs: list[float]) -> dict:
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    if not xs:
        return {"mean": None, "median": None, "wins": None, "n": 0}
    return {"mean": mean(xs), "median": median(xs), "n": len(xs)}


def analyse(rows: list[dict]) -> dict:
    """Per market: the permutations (means over the base variants), every switch value's paired effect against its
    baseline, and the grid of every pair of switches. Each row: {universe, base, perm, m: {metric: value}}."""
    out = {}
    for u in sorted({r["universe"] for r in rows}):
        rs = [r for r in rows if r["universe"] == u]
        idx = {(r["base"], perm_id(r["perm"])): r for r in rs}
        names = [n for n in SWITCHES if len({r["perm"][n] for r in rs}) > 1]
        base_ids = sorted({r["base"] for r in rs})
        perms = {}
        for r in rs:
            perms.setdefault(perm_id(r["perm"]), []).append(r)
        base_perm = {**BASELINE}
        base_by = {r["base"]: r for r in perms.get(perm_id(base_perm), [])}
        plist = []
        for pid, group in perms.items():
            p = group[0]["perm"]
            row = {"perm": {k: p[k] for k in SWITCHES}, "n": len(group)}
            for k in SHOWN:
                row[k] = _stat([g["m"].get(k) for g in group])["mean"]
            if base_by:
                better = [g["m"]["sharpe"] > base_by[g["base"]]["m"]["sharpe"] for g in group if g["base"] in base_by]
                bp = [g["m"]["return"] > base_by[g["base"]]["m"]["return"] for g in group if g["base"] in base_by]
                row["beats_sharpe"] = sum(better) / len(better) if better else None
                row["beats_profit"] = sum(bp) / len(bp) if bp else None
            row["worst_profit"] = min(g["m"]["return"] for g in group)
            row["dsr_median"] = _stat([g["m"].get("dsr") for g in group])["median"]
            plist.append(row)
        effects = []
        for n in names:
            for val in SWITCHES[n][0]:
                if val == SWITCHES[n][1] or not any(r["perm"][n] == val for r in rs):
                    continue
                deltas = {k: [] for k in SHOWN}
                wins = {k: [] for k in SHOWN}
                for r in rs:
                    if r["perm"][n] != val:
                        continue
                    ref = idx.get((r["base"], perm_id({**r["perm"], n: SWITCHES[n][1]})))
                    if ref is None:
                        continue
                    for k in SHOWN:
                        a, b = r["m"].get(k), ref["m"].get(k)
                        if a is not None and b is not None and math.isfinite(a) and math.isfinite(b):
                            deltas[k].append(a - b)
                            wins[k].append(a > b)  # a higher mdd (closer to 0) is better too; fee drag is inverted below
                eff = {"switch": n, "value": val, "baseline": SWITCHES[n][1], "pairs": len(deltas["return"]),
                       "same": (sum(abs(x) < 1e-12 for x in deltas["return"]) / len(deltas["return"])) if deltas["return"] else None}
                for k in SHOWN:
                    st = _stat(deltas[k])
                    st["wins"] = (sum(wins[k]) / len(wins[k])) if wins[k] else None
                    if k == "fees_pct" and wins[k]:
                        st["wins"] = 1.0 - st["wins"]  # lower fee drag is the win
                    eff[k] = st
                effects.append(eff)
        inter = []
        for a, b in itertools.combinations(names, 2):
            cells = {}
            for r in rs:
                cells.setdefault((r["perm"][a], r["perm"][b]), []).append(r["m"])
            inter.append({"a": a, "b": b, "cells": [{"va": va, "vb": vb, **{k: _stat([m.get(k) for m in ms])["mean"] for k in SHOWN}}
                                                    for (va, vb), ms in cells.items()]})
        out[u] = {"switches": names, "bases": len(base_ids), "permutations": plist, "effects": effects, "interactions": inter,
                  "baseline": next((p for p in plist if p["perm"] == base_perm), None),
                  "trials": len(rs)}
    return out


def signal_decay(scores: np.ndarray, open_: np.ndarray, close: np.ndarray, horizons=HORIZONS) -> dict:
    """Mean rank correlation between the scores known at a close and the return from the next open to the close `h` sessions
    later, for each horizon: how fast the signal's information fades."""
    T = scores.shape[0]
    out = {}
    for h in horizons:
        ics = []
        for t in range(0, T - h - 1, 3):  # every third session: the returns overlap, so more would add nothing
            ret = close[t + h] / open_[t + 1] - 1.0
            sig = scores[t]
            m = np.isfinite(sig) & np.isfinite(ret)
            if m.sum() < 15:
                continue
            a = sig[m].argsort().argsort()
            b = ret[m].argsort().argsort()
            ics.append(float(np.corrcoef(a, b)[0, 1]))
        out[str(h)] = {"ic": float(np.mean(ics)) if ics else None, "n": len(ics),
                       "t": float(np.mean(ics) / (np.std(ics) / math.sqrt(len(ics)))) if len(ics) > 2 and np.std(ics) > 0 else None}
    return out
