"""Service `fixed-aggressive-b-past` (lab project FixedAgressiveBPast, REQ-000000051): the FixedAgressive daily swap replayed from
2025-01-01, on every company of the snapshot, to see what it would have earned had it started two years ago.

Not a training or selection experiment: it fits nothing and changes no model. The scores are those of the models the live engine
already trained and saved (`<data dir>/models/current.json`, `lab.saved_models`), read as they are: each day every company is
scored exactly as `engine.Trader.decide` scores it (skill-weighted vote of the price models; the news models need headlines the
replay does not have, so they are left out) from bars up to that close. Those models were trained on data that includes 2025, so
the replay is optimistic: it shows the rule's mechanics and costs, not an out-of-sample result.

Money, per decision (the rule of `fixed_aggressive.plan_day` picks what to sell and how many companies to buy):
1. a PLAN is made after the close and approved before any order exists (`approve`): the cash kept back (`reserve` of the equity,
   never spent), what each company to buy gets (its share of the spendable cash proportional to its expected growth, the model
   score, at least half an equal share and at most `max_position` of the equity), and spare companies to fall back on. A plan
   that fails a check is rejected and nothing is traded;
2. at the next open the plan is executed with the real prices and ADAPTED where it cannot be followed: a company with no price
   or whose share costs more than its budget is replaced by the next spare, the budgets are re-split by the same proportions,
   and cash left over goes to the plan's companies by weight, always keeping the reserve. The outcome of each plan is stored.

A run replays from the last session before `start` with `account` SEK and replaces the service's previous replay in service.db,
in the tables `fixed-aggressive` uses plus `book_plans`. Card: docs/lab/cards/fixed-aggressive-b-past.md.
"""
from __future__ import annotations

import json
import time
from bisect import bisect_right
from datetime import date, datetime

import numpy as np

from little_trading import broker as brokers, features as F
from little_trading.horizons import spec_for
from little_trading.jeff import features as jeff_features
from little_trading.lab import fixed_aggressive as fa, forward_log, saved_models
from little_trading.lab.panel import Panel
from little_trading.lab.service import catalog, settings
from little_trading.lab.service.context import Skip
from little_trading.lab.services import fixed_aggressive as book_mod
from little_trading.lab.services.fixed_aggressive_view import view  # noqa: F401 - the tab's view
from little_trading.models import Bar

SERVICE_ID = "fixed-aggressive-b-past"
START = "2025-01-01"
TABLES = ("book_state", "book_runs", "book_scores", "book_orders", "book_equity", "book_swaps", "book_suggestions", "book_plans")
SCHEMA = book_mod.SCHEMA + """
CREATE TABLE IF NOT EXISTS book_plans (book INTEGER, decided TEXT, status TEXT, plan TEXT, outcome TEXT, PRIMARY KEY (book, decided));
"""
VOTE_UNIT, HISTORY, SPARES = 0.10, 300, 5


def config(raw: dict) -> dict:
    schema = catalog.FIXED_AGGRESSIVE_B_PAST_SETTINGS
    cfg = settings.apply(schema, raw)
    settings.validate(schema, {k: cfg[k] for k in schema if k in cfg})
    cfg["start"] = date.fromisoformat(str(raw.get("start") or START)).isoformat()
    cfg["min_bars"] = int(raw.get("min_bars", 70))
    cfg["prices_path"] = raw.get("prices_path") or None
    return cfg


def order_broker(db, book: dict, day: str, orders: int, equity: float):
    """The cost model of one execution. `avanza-start-se` is the Start class while the account has made fewer than
    `START_ORDERS` orders in the 12 months to `day` (counting this plan's) and its savings are under `START_SAVINGS`; once
    either is passed the account is Mini (`avanza-mini-se`) for good, as Avanza moves it. Any other broker is itself."""
    if book["broker"] != "avanza-start-se":
        return brokers.get(book["broker"]), ""
    if book.get("mini"):
        return brokers.get("avanza-mini-se"), ""
    since = date.fromisoformat(day).replace(year=date.fromisoformat(day).year - 1).isoformat() if day[5:] != "02-29" else day
    made = db.execute("SELECT COUNT(*) FROM book_orders WHERE book=? AND filled IS NOT NULL AND filled != 'cancelled' "
                      "AND filled > ?", (book["id"], since)).fetchone()[0]
    if made + orders > brokers.START_ORDERS or equity >= brokers.START_SAVINGS:
        book["mini"] = True
        why = "over 500 orders in 12 months" if made + orders > brokers.START_ORDERS else "savings over 50,000 SEK"
        return brokers.get("avanza-mini-se"), f"the Start class ends ({why}): Mini from now on"
    return brokers.get("avanza-start-se"), ""


# --- scoring with the models already trained ---------------------------------------------------------------------------
class Scorer:
    """Scores every company on a panel session with a saved `ModelSet`, from bars up to that session, as `Trader.decide` does."""

    def __init__(self, models, panel: Panel, spec=None):
        self.models, self.panel, self.spec = models, panel, spec or spec_for("week")
        self.active = {n: m for n, m in models.models.items() if m.group == "price" and m.weight > 0}
        p = panel
        self.rows, self.bars = [], []
        for j in range(len(p.symbols)):
            ok = np.nonzero(np.isfinite(p.open[:, j]) & np.isfinite(p.close[:, j]))[0]
            self.rows.append([int(i) for i in ok])
            self.bars.append([Bar(datetime.combine(p.dates[i], datetime.min.time()), float(p.open[i, j]), float(p.high[i, j]),
                                  float(p.low[i, j]), float(p.close[i, j]), float(np.nan_to_num(p.volume[i, j]))) for i in ok])
        mk = np.nonzero(np.isfinite(p.market_close))[0]
        self.mrows = [int(i) for i in mk]
        self.mbars = [Bar(datetime.combine(p.dates[i], datetime.min.time()), float(p.market_close[i]), float(p.market_close[i]),
                          float(p.market_close[i]), float(p.market_close[i])) for i in mk]

    def score(self, t: int) -> dict[str, float]:
        """Skill-weighted vote in [-1, 1] (the engine's `model_score`, before conviction, which every company shares)."""
        if not self.active:
            return {}
        p = self.panel
        mp = bisect_right(self.mrows, t)
        market = self.mbars[max(0, mp - HISTORY):mp]
        out = {}
        for j in np.nonzero(forward_log.scorable(p, t))[0]:
            rows = self.rows[j]
            pos = bisect_right(rows, t)
            if pos < F.WARMUP or rows[pos - 1] != t:
                continue
            bars = self.bars[j][max(0, pos - HISTORY):pos]
            closes = [b.close for b in bars]
            inputs = {"jeff": jeff_features(closes, self.spec), "technical": None, "price-logistic": F.price_features(bars, market or None)}
            inputs["technical"] = inputs["jeff"]
            votes, weights = {}, {}
            for name, m in self.active.items():
                inp = inputs.get(name) or F.pattern(bars)
                prob = m.model.predict(inp)
                base = m.details.get("train_base_rate", m.metrics.get("base_rate", 0.5))
                votes[name] = max(-1.0, min(1.0, (prob - base) / VOTE_UNIT))
                weights[name] = m.weight
            out[p.symbols[j]] = sum(votes[k] * w for k, w in weights.items()) / sum(weights.values())
        return out


# --- the plan --------------------------------------------------------------------------------------------------------
def weights_for(scores: list[float]) -> list[float]:
    """Shares of the spendable cash, proportional to the expected growth (the score) of the companies to buy; a company that is
    not expected to grow still gets half an equal share, and all-zero scores split equally."""
    n = len(scores)
    if n == 0:
        return []
    pos = [max(0.0, s) for s in scores]
    total = sum(pos)
    share = [p / total for p in pos] if total > 0 else [1.0 / n] * n
    share = [max(s, 0.5 / n) for s in share]
    z = sum(share)
    return [s / z for s in share]


def make_plan(scores: dict[str, float], book: dict, panel: Panel, t: int, cfg: dict, bk) -> dict:
    """The plan for the next open from the scores of session t: what to sell, what each company to buy gets, the reserve."""
    fx = float(panel.usdsek[t])
    held = list(book["positions"])
    sell, buy = fa.plan_day(scores, scores, held, int(cfg["holdings"]), int(cfg["swaps_per_day"]), bool(cfg["forced"]))
    px = lambda s: book_mod._last_close(panel, t, panel.symbols.index(s))  # noqa: E731
    value = {s: book["positions"][s]["qty"] * (px(s) or book["positions"][s]["price"]) * fx for s in held}
    proceeds = sum(bk.sell(book["positions"][s]["qty"], px(s) or book["positions"][s]["price"], fx)["cash"] for s in sell if s in value)
    equity = book["cash"] + sum(value.values())
    reserve = float(cfg["reserve"]) * equity
    spendable = max(0.0, book["cash"] + proceeds - reserve)
    cap = float(cfg["max_position"]) * equity
    taken = set(sell) | set(held)
    cands = [c for c in sorted(scores, key=lambda s: (-scores[s], s)) if c not in taken]
    affordable = [c for c in cands if (px(c) or 0) > 0 and bk.quantity(min(spendable, cap), px(c), fx) >= 1]
    chosen = [c for c in buy if c in affordable]
    chosen += [c for c in affordable if c not in chosen][:max(0, len(buy) - len(chosen))]
    share = weights_for([scores[c] for c in chosen])
    plan = {"asof": panel.dates[t].isoformat(), "sell": sell, "equity": equity, "reserve": reserve, "spendable": spendable,
            "cap": cap, "reserve_frac": float(cfg["reserve"]), "max_position": float(cfg["max_position"]),
            "buy": [{"symbol": c, "score": scores[c], "weight": w, "budget": min(spendable * w, cap)} for c, w in zip(chosen, share)],
            "spares": [c for c in affordable if c not in chosen][:SPARES], "min_holdings": min(2, int(cfg["holdings"]))}
    return plan


def approve(plan: dict, held: list[str]) -> list[str]:
    """The checks a plan must pass before any order exists; returns the failures (empty: approved)."""
    bad = []
    budgets = [b["budget"] for b in plan["buy"]]
    if sum(budgets) > plan["spendable"] + 1e-6:
        bad.append("the budgets exceed the spendable cash")
    if plan["equity"] > 0 and plan["spendable"] > plan["equity"] - plan["reserve"] + 1e-6:
        bad.append("the plan spends the reserve")
    if any(b > plan["cap"] + 1e-6 for b in budgets):
        bad.append("a company gets more than the largest position")
    syms = [b["symbol"] for b in plan["buy"]]
    if len(set(syms)) != len(syms) or set(syms) & set(held):
        bad.append("a company is bought twice or already owned")
    after = len(set(held) - set(plan["sell"])) + len(syms)
    if plan["buy"] and after < plan["min_holdings"]:
        bad.append("the book would hold fewer companies than the minimum")
    return bad


# --- the execution, adapting the plan ---------------------------------------------------------------------------------
def execute(db, book: dict, panel: Panel, last: int) -> list[dict]:
    """Executes the approved plans whose next session is known, at that session's open, adapting each to what it finds."""
    done = []
    index = {d.isoformat(): i for i, d in enumerate(panel.dates)}
    for decided, status, raw in db.execute("SELECT decided, status, plan FROM book_plans WHERE book=? AND outcome IS NULL "
                                           "ORDER BY decided", (book["id"],)).fetchall():
        t = index.get(decided)
        if t is None or t + 1 > last:
            continue
        f, plan, notes = t + 1, json.loads(raw), []
        day, fx = panel.dates[f].isoformat(), float(panel.usdsek[f])
        spot = sum(pos["qty"] * pos["price"] * fx for pos in book["positions"].values())
        bk, why_class = order_broker(db, book, day, len(plan["sell"]) + len(plan["buy"]), book["cash"] + spot)
        if why_class:
            notes.append(why_class)

        def price(sym):
            if sym not in panel.symbols:
                return None
            j = panel.symbols.index(sym)
            if np.isfinite(panel.open[f, j]):
                return float(panel.open[f, j]), ""
            if np.isfinite(panel.close[f, j]):
                return float(panel.close[f, j]), "no open price: filled at the close"
            return None

        def cancel(sym, side, why):
            db.execute("UPDATE book_orders SET filled='cancelled', note=? WHERE book=? AND decided=? AND symbol=? AND side=?",
                       (why, book["id"], decided, sym, side))
            notes.append(f"{side.lower()} {sym} cancelled: {why}")

        def record(sym, side, qty, px, out, note):
            db.execute("UPDATE book_orders SET filled=?, qty=?, price=?, fee=?, cash=?, note=? WHERE book=? AND decided=? "
                       "AND symbol=? AND side=?", (day, qty, px, out["fee"], out["cash"] if side == "SELL" else -out["cash"],
                                                   note, book["id"], decided, sym, side))
            done.append({"day": day, "symbol": sym, "side": side, "qty": qty, "price": px})

        if status != "approved":
            db.execute("UPDATE book_plans SET outcome=? WHERE book=? AND decided=?", (json.dumps({"notes": ["not executed"]}),
                                                                                       book["id"], decided))
            continue
        for sym in plan["sell"]:
            pos, p = book["positions"].get(sym), price(sym)
            if not pos:
                cancel(sym, "SELL", "not held")
            elif p is None:
                cancel(sym, "SELL", "no price that session")
            else:
                out = bk.sell(pos["qty"], p[0], fx)
                book["cash"] += out["cash"]
                del book["positions"][sym]
                record(sym, "SELL", pos["qty"], p[0], out, p[1])
        values = {s: pos["qty"] * ((price(s) or (pos["price"],))[0]) * fx for s, pos in book["positions"].items()}
        equity = book["cash"] + sum(values.values())
        reserve = plan["reserve_frac"] * equity
        spendable = max(0.0, book["cash"] - reserve)
        cap = plan["max_position"] * equity
        active = [dict(b) for b in plan["buy"]]
        spares = list(plan["spares"])
        while True:  # replace what cannot be bought, then split again by the plan's proportions
            total = sum(a["weight"] for a in active) or 1.0
            bad = []
            for a in active:
                p = price(a["symbol"])
                a["px"] = p[0] if p else None
                a["note"] = p[1] if p else ""
                a["budget"] = min(spendable * a["weight"] / total, cap)
                a["qty"] = bk.quantity(a["budget"], a["px"], fx) if p else 0
                if a["qty"] < 1:
                    bad.append(a)
            if not bad:
                break
            for a in bad:
                active.remove(a)
                why = "no price that session" if a["px"] is None else "its budget buys no whole share"
                cancel(a["symbol"], "BUY", why)
                while spares:
                    s = spares.pop(0)
                    if s in book["positions"] or not price(s):
                        continue
                    sc = next((b["score"] for b in plan["buy"] if b["symbol"] == a["symbol"]), 0.0)
                    db.execute("INSERT OR REPLACE INTO book_orders (book, decided, symbol, side, score) VALUES (?,?,?,?,?)",
                               (book["id"], decided, s, "BUY", sc))
                    active.append({"symbol": s, "weight": a["weight"], "score": sc})
                    notes.append(f"{s} replaces {a['symbol']} ({why})")
                    break
            if not active:
                break
        spent = sum(bk.buy(a["qty"], a["px"], fx)["cash"] for a in active)
        left = spendable - spent
        for a in sorted(active, key=lambda a: -a["weight"]):  # cash left over goes to the plan's companies by weight
            extra = bk.quantity(min(a["budget"] + left, cap), a["px"], fx)
            if extra > a["qty"]:
                cost = bk.buy(extra, a["px"], fx)["cash"] - bk.buy(a["qty"], a["px"], fx)["cash"]
                if cost <= left + 1e-9:
                    left -= cost
                    a["qty"] = extra
        for a in active:
            out = bk.buy(a["qty"], a["px"], fx)
            book["cash"] -= out["cash"]
            book["positions"][a["symbol"]] = {"qty": a["qty"], "cost": out["cash"], "price": a["px"], "opened": day}
            record(a["symbol"], "BUY", a["qty"], a["px"], out, a["note"])
        if len(book["positions"]) < plan["min_holdings"] and plan["buy"]:
            notes.append("the book holds fewer companies than the minimum: nothing more could be bought")
        db.execute("UPDATE book_plans SET status=?, outcome=? WHERE book=? AND decided=?",
                   ("adapted" if notes else "executed", json.dumps({"filled": day, "notes": notes, "reserve": reserve,
                                                                    "cash_after": book["cash"]}), book["id"], decided))
    return done


def run(ctx, models=None) -> None:
    """`models` replaces the saved models, for tests."""
    t0 = time.time()
    cfg = config(ctx.config)
    if models is None:
        directory = cfg.get("models_dir") or str(ctx.lab_root.parent.parent)
        models = saved_models.load(directory)
        if models is None:
            raise Skip(f"no trained models in {directory}/models: train them first")
    panel = Panel.from_db(str(cfg["prices_path"] or ctx.snapshot_path), min_bars=cfg["min_bars"])
    before = [i for i, d in enumerate(panel.dates) if d.isoformat() < cfg["start"]]
    if not before or before[-1] >= len(panel.dates) - 1:
        raise Skip(f"the snapshot has no sessions around {cfg['start']}")
    first, last = before[-1], len(panel.dates) - 1
    scorer = Scorer(models, panel)
    if not scorer.active:
        raise Skip("no saved model has skill: the engine would not trade either")
    bk = brokers.get("avanza-mini-se" if cfg["broker"] == "avanza-start-se" else cfg["broker"])  # plans count the dearer fee
    db = ctx.db()
    db.executescript("".join(f"DROP TABLE IF EXISTS {t};" for t in TABLES))
    db.executescript(SCHEMA)
    book = book_mod.new_book(db, cfg, panel, first, list(panel.symbols))
    rejected = 0
    for t in range(first, last + 1):
        asof = panel.dates[t].isoformat()
        execute(db, book, panel, t)
        row = book_mod.mark(db, book, panel, t, [])
        scores = scorer.score(t)
        held = list(book["positions"])
        order = sorted(scores, key=lambda s: (-scores[s], s))
        rank = {s: r + 1 for r, s in enumerate(order)}
        db.executemany("INSERT OR REPLACE INTO book_scores VALUES (?,?,?,?,?,?)",  # the top 30 and the holdings
                       [(asof, s, scores[s], rank[s], 1, int(s in held)) for s in order if rank[s] <= 30 or s in held])
        if t < last:  # the last session's orders would fill at an open the snapshot does not have
            plan = make_plan(scores, book, panel, t, cfg, bk)
            problems = approve(plan, held)
            rejected += bool(problems)
            plan["checks"] = problems or ["approved"]
            db.execute("INSERT INTO book_plans (book, decided, status, plan) VALUES (?,?,?,?)",
                       (book["id"], asof, "rejected" if problems else "approved", json.dumps(plan)))
            if not problems and (plan["sell"] or plan["buy"]):
                buys = [b["symbol"] for b in plan["buy"]]
                db.executemany("INSERT OR REPLACE INTO book_orders (book, decided, symbol, side, score) VALUES (?,?,?,?,?)",
                               [(book["id"], asof, s, side, scores.get(s))
                                for side, names in (("SELL", plan["sell"]), ("BUY", buys)) for s in names])
                db.execute("INSERT OR REPLACE INTO book_swaps (book, decided, sold, bought) VALUES (?,?,?,?)",
                           (book["id"], asof, json.dumps(plan["sell"]), json.dumps(buys)))
        db.execute("INSERT OR REPLACE INTO book_runs VALUES (?,?,?,?,?,?,?,?)",
                   (asof, ctx.run_id, book["id"], len(scores), len(scores), "saved engine models", 0.0, "{}"))
    book_mod.mature(db, panel, last, int(cfg["horizon"]))
    book_mod._put(db, "book", book)
    db.commit()
    db.close()
    ret = row["equity"] / book["account"] - 1
    msg = (f"replayed {panel.dates[first].isoformat()} to {panel.dates[last].isoformat()} with the saved models "
           f"({', '.join(scorer.active)}): {book['account']:.0f} SEK became {row['equity']:.0f} SEK ({ret:+.1%}), SPY "
           f"{row['spy'] / book['start_spy'] - 1:+.1%}, {rejected} plans rejected, {time.time() - t0:.0f} s")
    ctx.log(msg)
    try:
        data_hash = ctx.manifest().get("hash")
    except (OSError, ValueError):
        data_hash = None
    ctx.result(metrics={"start": cfg["start"], "end": panel.dates[last].isoformat(), "account": book["account"],
                        "equity": round(row["equity"], 2), "return": round(ret, 4),
                        "spy_return": round(row["spy"] / book["start_spy"] - 1, 4), "plans_rejected": rejected},
               message=msg, data_hash=data_hash)
