"""Service `s8-shareholder-yield`: three 5-name strategies ranked by net payout yield from XBRL cash flows (card
docs/lab/cards/s8-shareholder-yield.md, REQ-000000044).

Data. SEC XBRL companyfacts, one document per company, through the lab's EDGAR client (contact from the lab's local config
only, under its rate limit) into this service's cache, parsed with `fundamentals_i2.parse_facts` and cut to the facts filed by
the last span's end (`strategies.filed_by`), so nothing filed later is read. Restricted issuers leave the panel before any
request but the ticker map, and the client refuses their CIKs on its own.

Legs, annual cash flows only (period of 350 to 380 days; companyfacts carries no dimensional facts):
- dividends: PaymentsOfDividendsCommonStock, else PaymentsOfDividends;
- repurchases: PaymentsForRepurchaseOfCommonStock, else PaymentsForRepurchaseOfEquity;
- issuance: ProceedsFromIssuanceOfCommonStock, and ProceedsFromStockOptionsExercised as a leg of its own.
The period read at a session is the latest annual period with any of these facts, or with
NetCashProvidedByUsedInFinancingActivities, known from filings dated before that session (a fact counts from the close of the
first session after its filing date). A restatement replaces a value from its own filing date on and changes nothing before.
A leg missing for that period is 0 only if the period's financing total is known by then; otherwise the name has no score. A
period whose end is more than `fundamentals_i2.MAX_AGE_DAYS` before the session gives no score.

Market value: the rolled float of docs/plans/strategies.md section 6 fix 1 (`strategies.panel_value`'s `mcap`, the public
float as filed x close(t) / close(float date)), so a later split or filing cannot move it.

Scores, higher is better:
- S8-NPY: (dividends + repurchases - issuance - options) / market value;
- S8-NBY: (repurchases - issuance - options) / market value, so a missing dividend leg does not matter to it;
- S8-NPYQ: the equal rank average of S8-NPY and M-Q (rank of roa), both required (`strategies.blend`).
The score handed to the layer is the order among the tradable names with a score, ties broken by a fixed hash of (ticker,
session date) with seed 8, as a rank in [-0.5, 0.5]; a name with no score is NaN, which `l5` counts as outside the top 15.

Layer and verdict: unchanged from docs/plans/strategies.md, through `strategies.l5` at 10,000 SEK; the bar is the fixed champion
cell (D1 top-10 monthly on the Stage-1 trees); equal weight, noise and planted arms as on the s1-strategies card. S8-NPYQ is
credited as together only if its paired difference to its best member (S8-NPY, or M-Q through `l5`, which is reported and not
counted here: it was counted on the s1-strategies card as S2-QUALITY) has a 90 % interval above 0 on both spans.

Checks run before any strategy is scored: the run stops, with no variant counted and no look taken, if a companyfacts fetch
failed for a reason that could pass (after the client's 2 retries), or if at any review of the spans fewer than 80 % of the
tradable names with a CIK have an S8-NPY score.
"""
from __future__ import annotations

import bisect
import json
import zlib
from datetime import date

import numpy as np

from little_trading import restricted
from little_trading.lab import edgar, hypothesis, label_horizon_o1 as O1, layers_b
from little_trading.lab import fundamentals_i2 as F
from little_trading.lab import strategies as S
from little_trading.lab.panel import Panel
from little_trading.lab.service.context import Skip
from little_trading.lab.services.k1_edge_needed import make_cost
from little_trading.lab.services.s1_strategies import COST_CASES, MAX_FAILS_IN_A_ROW, dropped_from_panel, without

SERVICE_ID = "s8-shareholder-yield"
FAMILY = S.FAMILY
STRATEGIES = ("S8-NPY", "S8-NBY", "S8-NPYQ")
VARIANTS = len(STRATEGIES)
MEMBER = "M-Q"  # S8-NPYQ's other member, run through l5 for the together check only; counted on the s1-strategies card
TRANSPORT = None  # url -> bytes; tests replace it, None is the network
CLOCK = None
SLEEP = None
PERIOD = (350, 380)  # days from start to end of an annual cash flow
TIE_SEED = 8
COVERAGE_SHARE = 0.80
MIN_BARS = 300  # Panel.from_db's own rule, applied again after the cut
LEGS = ("dividends", "repurchases", "issuance", "options")
PAYOUT_FIELDS = {
    "dividends": ("us-gaap", ("PaymentsOfDividendsCommonStock", "PaymentsOfDividends"), "USD", True),
    "repurchases": ("us-gaap", ("PaymentsForRepurchaseOfCommonStock", "PaymentsForRepurchaseOfEquity"), "USD", True),
    "issuance": ("us-gaap", ("ProceedsFromIssuanceOfCommonStock",), "USD", True),
    "options": ("us-gaap", ("ProceedsFromStockOptionsExercised",), "USD", True),
    "financing": ("us-gaap", ("NetCashProvidedByUsedInFinancingActivities",), "USD", True),
}
FIELDS = {**S.FIELDS, **PAYOUT_FIELDS}
DEFAULTS = {**layers_b.DEFAULTS, "accounts": [10_000, 50_000, 250_000], "planted_ics": [0.05, 0.10, 0.30], "noise_runs": 200,
            "planted_runs": 5, "rate": 5.0, "facts_max_age_hours": 24 * 7, "costs": COST_CASES}

SCHEMA = """
CREATE TABLE IF NOT EXISTS s8_fetch (run_id TEXT, symbol TEXT, cik INTEGER, facts INTEGER, status TEXT);
CREATE TABLE IF NOT EXISTS s8_coverage (run_id TEXT, day TEXT, eligible INTEGER, covered INTEGER, share REAL, ok INTEGER);
CREATE TABLE IF NOT EXISTS s8_report (run_id TEXT, section TEXT, key TEXT, detail TEXT);
"""


# --- the payout of one company ------------------------------------------------------------------------------------------------
def payout_numerators(facts: dict[str, list[tuple]], sessions: list[date], max_age_days: int = F.MAX_AGE_DAYS) -> np.ndarray:
    """(T, 2): net payout and net buyback in USD at each session, from the latest annual period known from filings dated before
    the session, as last filed by then. NaN when no period is known, it is too old, or a leg is missing without the period's
    financing total. Net buyback needs only the repurchase and issuance legs."""
    T = len(sessions)
    out = np.full((T, 2), np.nan)
    rows = []
    for field in LEGS + ("financing",):
        for end, start, val, filed in facts.get(field, []):
            if start is not None and PERIOD[0] <= end - start <= PERIOD[1] and np.isfinite(val):
                rows.append((filed, end, start, field, float(val)))
    if not rows:
        return out
    rows.sort()
    state: dict[str, dict[int, float]] = {f: {} for f in LEGS + ("financing",)}
    marks, snaps = [], []
    for i, (filed, end, _start, field, val) in enumerate(rows):
        state[field][end] = val
        if i + 1 < len(rows) and rows[i + 1][0] == filed:
            continue  # apply every fact of one filing date before taking the snapshot
        latest = max(e for f in state.values() for e in f)
        closed = latest in state["financing"]
        leg = {k: state[k].get(latest, 0.0 if closed else np.nan) for k in LEGS}
        npy = leg["dividends"] + leg["repurchases"] - leg["issuance"] - leg["options"]
        nby = leg["repurchases"] - leg["issuance"] - leg["options"]
        marks.append(filed)
        snaps.append((latest, npy, nby))
    for t, d in enumerate(sessions):
        o = d.toordinal()
        k = bisect.bisect_left(marks, o) - 1  # filed strictly before the session
        if k >= 0 and o - snaps[k][0] <= max_age_days:
            out[t] = snaps[k][1:]
    return out


def yields(panel: Panel, facts_by_symbol: dict[str, dict], value: np.ndarray, max_age_days: int = F.MAX_AGE_DAYS) -> dict[str, np.ndarray]:
    """S8-NPY and S8-NBY as yields (T, N) over the rolled float (value column `mcap`), NaN where a name is not tradable or has
    no score."""
    T, N = panel.close.shape
    num = np.full((T, N, 2), np.nan)
    for j, s in enumerate(panel.symbols):
        if facts_by_symbol.get(s):
            num[:, j, :] = payout_numerators(facts_by_symbol[s], panel.dates, max_age_days)
    mcap = value[..., S.VALUE_COLUMNS.index("mcap")]
    with np.errstate(all="ignore"):
        cap = np.where(mcap > 0, mcap, np.nan)
        out = {"S8-NPY": num[..., 0] / cap, "S8-NBY": num[..., 1] / cap}
    return {k: np.where(panel.tradable & np.isfinite(v), v, np.nan) for k, v in out.items()}


def raw_scores(panel: Panel, facts_by_symbol: dict[str, dict], value: np.ndarray) -> dict[str, np.ndarray]:
    y = yields(panel, facts_by_symbol, value)
    roa = value[..., S.VALUE_COLUMNS.index("roa")]
    return {**y, "S8-NPYQ": S.blend(panel, y["S8-NPY"], roa), MEMBER: S.m_q(panel, value)}


def tie_hash(symbol: str, day: date, seed: int = TIE_SEED) -> float:
    return zlib.crc32(f"{seed}|{symbol}|{day.isoformat()}".encode()) / 2 ** 32


def ranked(panel: Panel, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Each score as the order among the tradable names that have it, higher first, ties by the hash, as a rank in [-0.5, 0.5].
    NaN where a name has no score."""
    T, N = panel.close.shape
    out = {k: np.full((T, N), np.nan) for k in raw}
    for t in range(T):
        h = None
        for k, r in raw.items():
            cols = np.nonzero(panel.tradable[t] & np.isfinite(r[t]))[0]
            if not len(cols):
                continue
            if h is None:
                h = np.array([tie_hash(s, panel.dates[t]) for s in panel.symbols])
            order = np.lexsort((-h[cols], -r[t, cols]))  # last key first: higher score, then the hash
            rank = np.empty(len(cols))
            rank[order] = np.arange(len(cols))[::-1]
            out[k][t, cols] = rank / (len(cols) - 1) - 0.5 if len(cols) > 1 else 0.0
    return out


def scores(panel: Panel, facts_by_symbol: dict[str, dict], value: np.ndarray | None = None) -> dict[str, dict[str, np.ndarray]]:
    """Variant (and the member M-Q) -> {"primary": the untied score, "score": the order handed to the layer}, (T, N) each."""
    if value is None:
        value = S.panel_value(panel.dates, panel.symbols, panel.close, facts_by_symbol)
    raw = raw_scores(panel, facts_by_symbol, value)
    order = ranked(panel, raw)
    return {k: {"primary": raw[k], "score": order[k]} for k in raw}


def review_rows(panel: Panel, spans: dict, every: int = S.EVERY) -> list[int]:
    return [t for a, b in hypothesis.span_rows(panel, spans).values() for t in range(a, b + 1, every)]


def coverage(panel: Panel, ciks: dict[str, int], npy: np.ndarray, reviews: list[int]) -> list[dict]:
    """Per review: of the tradable names with a CIK, how many have an S8-NPY score."""
    with_cik = np.array([s in ciks for s in panel.symbols], dtype=bool)
    out = []
    for t in reviews:
        eligible = panel.tradable[t] & with_cik
        covered = eligible & np.isfinite(npy[t])
        n = int(eligible.sum())
        share = float(covered.sum() / n) if n else None
        out.append({"day": panel.dates[t].isoformat(), "eligible": n, "covered": int(covered.sum()), "share": share,
                    "ok": share is not None and share >= COVERAGE_SHARE})
    return out


# --- the service ----------------------------------------------------------------------------------------------------------------
def cut_universe(panel: Panel, min_bars: int = MIN_BARS) -> Panel:
    """The panel without the names that have fewer than `min_bars` closes up to its last session. `Panel.from_db` counts bars
    over the whole snapshot, so a name listed late in the spans would otherwise join them on the strength of later bars."""
    short = [s for j, s in enumerate(panel.symbols) if np.isfinite(panel.close[:, j]).sum() < min_bars]
    return without(panel, short)


def collect(ctx, cfg: dict, panel: Panel, client: edgar.Client, last: date) -> tuple[dict, dict, list[tuple], list[str]]:
    """(facts as filed by `last` per symbol, CIK per symbol, a log row per symbol, the symbols whose fetch failed for a reason
    that could pass). A company SEC has no facts for is a fact, not a failure."""
    facts_by, ciks, log, failed = {}, {}, [], []
    age = float(cfg["facts_max_age_hours"]) * 3600
    in_a_row = 0
    for sym in panel.symbols:
        cik = client.cik_for(sym)
        if cik is None:
            log.append((sym, None, 0, "no CIK in the ticker map"))
            continue
        ciks[sym] = cik
        if in_a_row >= MAX_FAILS_IN_A_ROW:
            failed.append(sym)
            log.append((sym, cik, 0, "not asked: too many failed fetches in a row"))
            continue
        answered = len(client.fetched)
        try:
            facts = S.filed_by(F.parse_facts(client.companyfacts(cik, age), FIELDS), last)
        except restricted.RestrictedSymbolError:
            raise
        except edgar.NotFound:
            log.append((sym, cik, 0, "no facts"))
            continue
        except edgar.TRANSIENT as exc:
            in_a_row += 1
            failed.append(sym)
            log.append((sym, cik, 0, f"failed: {type(exc).__name__}"))
            continue
        except (ValueError, KeyError, TypeError, AttributeError) as exc:  # a document whose shape cannot be read
            log.append((sym, cik, 0, f"unreadable: {type(exc).__name__}"))
            continue
        if len(client.fetched) > answered:
            in_a_row = 0
        facts_by[sym] = facts
        log.append((sym, cik, sum(len(v) for v in facts.values()), "ok"))
    return facts_by, ciks, log, failed


def run(ctx) -> dict:
    cfg = {**DEFAULTS, **ctx.config}
    win = ctx.window_dates(FAMILY)  # refuses what `window` would; the look itself is taken just before the first score
    default_spans = S.SPANS if cfg.get("window", "development") == "development" else hypothesis.spans_for(win)
    spans = hypothesis.spans_in_window(cfg.get("spans") or default_spans, win)
    chosen = list(cfg.get("strategies") or STRATEGIES)
    if unknown := set(chosen) - set(STRATEGIES):
        raise ValueError(f"not on the card: {sorted(unknown)}")
    start = date.fromisoformat(min(a for a, _ in spans.values()))
    end = date.fromisoformat(max(b for _, b in spans.values()))
    panel = Panel.from_db(str(ctx.snapshot_path), restrictions=restricted.load())
    if not panel.symbols:
        raise Skip("the snapshot has no usable companies")
    panel = cut_universe(O1.until(panel, end))
    client = edgar.client_for(ctx, TRANSPORT, CLOCK, SLEEP, rate=float(cfg["rate"]))
    gone = dropped_from_panel(panel, client)
    panel = without(panel, gone)
    facts, ciks, log, failed = collect(ctx, cfg, panel, client, end)
    db = ctx.db()
    db.executescript(SCHEMA)
    db.executemany("INSERT INTO s8_fetch VALUES (?,?,?,?,?)", [(ctx.run_id, *row) for row in log])
    db.commit()
    data = {"companies": len(panel.symbols), "with_cik": len(ciks), "with_facts": len(facts), "restricted_dropped": sorted(gone),
            "requests": len(client.fetched), "fetch_failed": failed}
    stop = None
    cover: list[dict] = []
    if failed:
        shown = ", ".join(failed[:10]) + (", ..." if len(failed) > 10 else "")
        stop = ("fetch errors", f"fetching failed for {len(failed)} companies ({shown}); run it again, a failure is not cached")
    else:
        value = S.panel_value(panel.dates, panel.symbols, panel.close, facts)
        npy = yields(panel, facts, value)["S8-NPY"]
        cover = coverage(panel, ciks, npy, review_rows(panel, spans))
        db.executemany("INSERT INTO s8_coverage VALUES (?,?,?,?,?,?)",
                       [(ctx.run_id, c["day"], c["eligible"], c["covered"], c["share"], int(c["ok"])) for c in cover])
        db.commit()
        if short := [c for c in cover if not c["ok"]]:
            stop = ("coverage", f"fewer than {COVERAGE_SHARE:.0%} of the tradable names with a CIK have a score at "
                    + ", ".join(c["day"] for c in short))
    data["coverage"] = cover
    if stop:
        msg = f"{SERVICE_ID}: stopped before scoring: {stop[1]}"
        ctx.log(msg)
        ctx.result(metrics=layers_b._jsonable({"service": SERVICE_ID, "stopped": stop[0], **data}), variants=0,
                   window=str(cfg.get("window", "development")), data_hash=ctx.manifest().get("hash"), message=msg)
        return {"stopped": True, "coverage": cover}

    ctx.window(FAMILY)  # records the one look at the selection window; nothing reported so far holds an outcome from it
    metrics, report = evaluate(ctx, cfg, panel, facts, value, spans, start, end, chosen)
    db.executemany("INSERT INTO s8_report VALUES (?,?,?,?)",
                   [(ctx.run_id, section, key, json.dumps(layers_b._jsonable(detail))) for section, key, detail in report])
    db.commit()
    metrics = layers_b._jsonable({**metrics, **data})
    json.dumps(metrics)
    new = len(chosen) if cfg.get("window", "development") == "development" else 0  # a confirming look tries nothing new
    ctx.result(metrics=metrics, variants=new, window=str(cfg.get("window", "development")), data_hash=ctx.manifest().get("hash"),
               message=f"{SERVICE_ID}: {metrics['summary']} at {int(S.DESIGN_ACCOUNT)} SEK; "
                       f"eligible for a selection look: {', '.join(metrics['eligible']) or 'none'}")
    return metrics


def together(cells: list[dict], combo: str, members: list[str], label: str, account: float) -> dict | None:
    """The combination's paired difference to each member and to its best member (highest mean daily net return over the
    spans); credited only if that interval is above 0 on every span."""
    daily = {(c["variant"], c["span"]): c["daily"] for c in cells if c["scores"] == label and c["account"] == account}
    spans = sorted({s for _, s in daily})
    if not spans or not all((v, s) in daily for v in [combo, *members] for s in spans):
        return None  # every member is required: a missing one must not let the combination be credited
    pairs = {m: {s: S.paired_interval(daily[(combo, s)], daily[(m, s)]) for s in spans} for m in members}
    best = max(members, key=lambda m: np.mean([np.mean(daily[(m, s)]) for s in spans]))
    return {"members": pairs, "best_member": best, "credited": S.above_zero(pairs[best])}


def evaluate(ctx, cfg: dict, panel: Panel, facts: dict, value: np.ndarray, spans: dict, start: date, end: date, chosen: list[str]):
    seeds, refit = tuple(cfg["seeds"]), int(cfg["refit_every"])
    design = S.DESIGN_ACCOUNT
    accounts = tuple(float(a) for a in cfg["accounts"])
    if design not in accounts:
        raise ValueError(f"the pass rule is read at {int(design)} SEK, and it is not among the accounts {accounts}")
    true_price = value[..., S.VALUE_COLUMNS.index("true_price")]
    ctx.log(f"{SERVICE_ID}: payout scores and the Stage-1 scores ({cfg['learner']}) to {end}")
    sc = scores(panel, facts, value)
    stage1 = hypothesis.real_scores(panel, layers_b.stage1_maker(cfg), start, end, seeds, refit, cache=str(ctx.run_dir / "stage1.npz"))
    layer = (S.l5(None, true_price), S.EVERY, S.BAND)
    variants = {v: (sc[v]["score"], layer) for v in chosen}
    costs = {name: make_cost(spec) for name, spec in cfg["costs"].items()}
    if "net" not in costs:
        raise ValueError("the pass rule is read on the net cost case, and it is not among the costs")
    champion = hypothesis.BASELINE_LAYER
    cells, extra = [], []
    for case, (broker, slip) in costs.items():
        label = "real" if case == "net" else f"real {case}"
        cells += S.cells_of(panel, champion, label, stage1, S.champion_spec(), spans, accounts, broker, slip)
        for sid, (score, spec) in variants.items():
            cells += S.cells_of(panel, sid, label, score, spec, spans, accounts, broker, slip)
        if case == "net":
            for sid, (score, _) in variants.items():
                extra += S.cells_of(panel, f"{sid} through D1", "real, champion layer", score, S.champion_spec(),
                                    spans, accounts, broker, slip)
            if "S8-NPYQ" in variants:
                extra += S.cells_of(panel, MEMBER, "real, member", sc[MEMBER]["score"], layer, spans, (design,), broker, slip)
    verdicts = hypothesis.decision_verdicts(cells, judge_on="real")
    hypothesis.store_decision(ctx, FAMILY, cells + extra, verdicts)

    ew = S.ew_daily(panel, spans)
    vs_ew = S.against_ew([c for c in cells if c["variant"] != champion], ew)
    net_broker, net_slip = costs["net"]
    bar = {c["span"]: c["daily"] for c in cells if c["variant"] == champion and c["scores"] == "real" and c["account"] == design}
    noise = S.noise_arms(panel, int(cfg["noise_runs"]), spans, true_price, bar, ew, design, net_broker, net_slip)
    planted = S.planted_arms(panel, tuple(cfg["planted_ics"]), int(cfg["planted_runs"]), spans, true_price, bar, ew, design,
                             net_broker, net_slip)
    t1 = {v["variant"]: v for v in verdicts if v["judged"] and v["account"] == design}
    eligible = {sid: S.eligibility(t1[sid]["passes"], vs_ew[(sid, "real", design)], noise) for sid in variants}
    combo = None
    if "S8-NPYQ" in variants:
        member_cells = [{**c, "scores": "real"} for c in extra if c["variant"] == MEMBER]
        design_real = [c for c in cells if c["scores"] == "real" and c["account"] == design]
        combo = together(design_real + member_cells, "S8-NPYQ", ["S8-NPY", MEMBER], "real", design)
    ic = {sid: S.rank_ic(panel, score, spans) for sid, (score, _) in variants.items()}
    reviews = review_rows(panel, spans)
    scored = {}
    for sid in variants:
        p, ok = sc[sid]["primary"][reviews], panel.tradable[reviews]
        scored[sid] = float(np.isfinite(p).sum() / max(1, ok.sum()))
    design_cells = [c for c in cells if c["scores"] == "real" and c["account"] == design]
    judged = [t1[sid] for sid in variants]
    spy = S.spy_returns(panel, spans, design, net_broker)
    report = [("eligibility", k, v) for k, v in eligible.items()]
    report += [("rank_ic_63", k, v) for k, v in ic.items()]
    report += [("scored_share", k, v) for k, v in scored.items()]
    report += [("noise", k, v) for k, v in noise.items()]
    report += [("planted", k, v) for k, v in planted.items()]
    report += [("against_equal_weight", f"{v} | {s} | {int(a)}", row) for (v, s, a), row in vs_ew.items()]
    report += [("spy", "bought once", spy)]
    report += [("together", "S8-NPYQ", combo)] if combo else []
    report += [("fees_per_year", f"{c['variant']} | {c['span']}", S.fees_per_year(c)) for c in design_cells]
    metrics = {
        "service": SERVICE_ID, "design_account": design, "variants": VARIANTS, "bar": f"{champion} on Stage-1 scores",
        "summary": hypothesis.summary_line(judged), "passing_t1": [v["variant"] for v in judged if v["passes"]],
        "eligible": [k for k, v in eligible.items() if v["eligible"]], "eligibility": eligible, "rank_ic_63": ic,
        "t1": {v["variant"]: v["spans"] for v in judged}, "scored_share": scored, "together": combo,
        "equal_weight": {sid: vs_ew[(sid, "real", design)] for sid in variants}, "noise": noise, "planted": planted,
        "spy": spy, "fees_per_year": {f"{c['variant']} | {c['span']}": S.fees_per_year(c) for c in design_cells},
        "cells": len(cells) + len(extra),
        "cannot_be_bought": [panel.symbols[j] for j in range(len(panel.symbols)) if panel.tradable[:, j].any()
                             and not np.isfinite(true_price[panel.tradable[:, j], j]).any()],
    }
    return metrics, report
