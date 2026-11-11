"""Service `s7-insider`: three 5-name strategies ranked by insider buying and selling on Form 4 (card docs/lab/cards/s7-insider.md).

Data. SEC's Insider Transactions Data Sets: one zip of Forms 3, 4 and 5 per calendar quarter of filing, with the tables
SUBMISSION, REPORTINGOWNER and NONDERIV_TRANS. Only Form 4 and 4/A, the non-derivative table, codes P (open-market purchase)
and S (open-market sale), of the panel's own issuers, matched by the issuer CIK. The zips come through the lab's EDGAR client
(contact from the lab's local config only, under its rate limit) into this service's `edgar-cache`. A quarter's file never
changes once published, so the cache keeps it.

Which quarters. From the first quarter of the third calendar year before the first span's start (to classify insiders) to the
quarter that holds the last span's end, and never a quarter that starts after the window `Ctx.window_dates` grants. The panel is
cut at the end of the spans too, so no transaction filed after them is placed. Quarters before the window are older data, not
the selection window or the holdout; they feed the classification and the lookback of the first reviews.

Timing. A transaction is known from the close of the first session after its filing date (the data sets give the date, not the
time), whatever its transaction date. An amendment (4/A) is a filing of its own, known from its own filing date: it adds its
rows from then on and changes nothing before. The original's rows stay, so an amended trade can count twice in the sale value
after the amendment; distinct-insider counts are unaffected.

Scores, at each session t over the transactions known in the 126 sessions up to and including t:
- S7-NPR: (distinct buying insiders - distinct selling insiders) / (both), all insiders.
- S7-OPP: the same over opportunistic insiders only.
- S7-BUY: the number of distinct opportunistic insiders who bought.
An insider (reporting-owner CIK; each owner of a joint filing counts) is routine at t if they traded P or S in the same calendar
month in each of the 3 calendar years before t's year, on filings known by t; opportunistic if they traded in each of those years
and are not routine; unclassified otherwise (Cohen, Malloy and Pomorski 2012). A name with nothing counted scores 0. Ties break
by lower insider sale value in the lookback over the name's dollar volume in the same 126 sessions, then by a fixed hash of
(ticker, session date) with seed 7. The score handed to the layer is that order as a rank in [-0.5, 0.5]; `primary` keeps the
untied value, which the report uses for the share of non-zero scores.

Layer and verdict: unchanged from docs/plans/strategies.md, through `strategies.l5` at 10,000 SEK; the bar is the fixed champion
cell (D1 top-10 monthly on the Stage-1 trees), equal weight and noise as on the s1-strategies card. The whole-share check needs a
true price, so the company facts are fetched as s1-strategies does (as filed by the window's end).

Restricted issuers leave the panel before any request; rows of a restricted issuer in a quarter file are dropped while it is
read, before any score. Checks run before any score: the run stops, with no variant counted and no look taken, if a quarter's
file failed (after the client's 2 retries; a quarter SEC does not serve is a hole, so it fails too), or if in any year of the
spans fewer than 80 % of the panel's names with a CIK, tradable that year, have a Form 4 filed that year.
"""
from __future__ import annotations

import bisect
import csv
import io
import json
import zipfile
import zlib
from datetime import date, datetime

import numpy as np

from little_trading import restricted
from little_trading.lab import edgar, hypothesis, label_horizon_o1 as O1, layers_b
from little_trading.lab import fundamentals_i2 as F
from little_trading.lab import strategies as S
from little_trading.lab.panel import Panel
from little_trading.lab.service.context import Skip
from little_trading.lab.services.k1_edge_needed import make_cost
from little_trading.lab.services.s1_strategies import COST_CASES, dropped_from_panel, without

SERVICE_ID = "s7-insider"
FAMILY = S.FAMILY
STRATEGIES = ("S7-NPR", "S7-OPP", "S7-BUY")
VARIANTS = len(STRATEGIES)
TRANSPORT = None  # url -> bytes; tests replace it, None is the network
CLOCK = None
SLEEP = None
QUARTER_URL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip"
LOOKBACK = 126
CLASSIFY_YEARS = 3
FORMS = ("4", "4/A")
CODES = {"P": 1, "S": -1}
TIE_SEED = 7
COVERAGE_SHARE, COVERAGE_SESSIONS = 0.80, 63
DEFAULTS = {**layers_b.DEFAULTS, "accounts": [10_000, 50_000, 250_000], "planted_ics": [0.05, 0.10, 0.30], "noise_runs": 200,
            "planted_runs": 5, "rate": 5.0, "facts_max_age_hours": 24 * 7, "costs": COST_CASES}

SCHEMA = """
CREATE TABLE IF NOT EXISTS s7_fetch (run_id TEXT, quarter TEXT, transactions INTEGER, form4 INTEGER, status TEXT);
CREATE TABLE IF NOT EXISTS s7_coverage (run_id TEXT, year INTEGER, eligible INTEGER, covered INTEGER, share REAL, ok INTEGER);
CREATE TABLE IF NOT EXISTS s7_report (run_id TEXT, section TEXT, key TEXT, detail TEXT);
"""


# --- which files ---------------------------------------------------------------------------------------------------------------
def quarters(first_review: date, last: date, window_end: date) -> list[tuple[int, int]]:
    """(year, quarter) from Q1 of `CLASSIFY_YEARS` years before `first_review` to the quarter holding `last`, none starting after
    `window_end`."""
    stop = min(last, window_end)
    out, y, q = [], first_review.year - CLASSIFY_YEARS, 1
    while date(y, 3 * q - 2, 1) <= stop:
        out.append((y, q))
        y, q = (y, q + 1) if q < 4 else (y + 1, 1)
    return out


def quarter_url(y: int, q: int) -> str:
    return QUARTER_URL.format(y=y, q=q)


TABLES = ("SUBMISSION", "REPORTINGOWNER", "NONDERIV_TRANS")


def is_zip(body: bytes) -> bool:
    """True only for a whole zip whose members all read back and that holds the three tables, so a cut or damaged body is
    neither cached nor read from the cache."""
    if len(body) <= 22 or body[:2] != b"PK":
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as zf:
            names = {m.rsplit("/", 1)[-1].upper() for m in zf.namelist()}
            return all(f"{t}.TSV" in names for t in TABLES) and zf.testzip() is None
    except (zipfile.BadZipFile, zlib.error, OSError, EOFError, ValueError, NotImplementedError):
        return False


# --- reading a quarter's file ------------------------------------------------------------------------------------------------------
def parse_date(text: str) -> date | None:
    text = (text or "").strip()
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(text.title() if fmt == "%d-%b-%Y" else text, fmt).date()
        except ValueError:
            continue
    return None


def _table(zf: zipfile.ZipFile, name: str):
    member = next((m for m in zf.namelist() if m.rsplit("/", 1)[-1].upper() == f"{name}.TSV"), None)
    if member is None:
        raise ValueError(f"no {name}.tsv in the quarter's file")
    with zf.open(member) as raw:
        yield from csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"), delimiter="\t",
                                  quoting=csv.QUOTE_NONE)


def _float(text) -> float:
    try:
        v = float(text)
    except (TypeError, ValueError):
        return 0.0
    return v if np.isfinite(v) else 0.0


def _value(shares, price) -> float:
    """|shares| x |price|, or 0 when that is not a finite number: a sale never counts as negative selling."""
    v = abs(_float(shares)) * abs(_float(price))
    return v if np.isfinite(v) else 0.0


def read_quarter(body: bytes, wanted: set[int], refused: set[int], restrictions: restricted.Restrictions) -> tuple[list[dict], list[tuple]]:
    """(transactions, form 4 filings) of the issuers in `wanted`. A transaction: issuer CIK, filing date, transaction date,
    code, value (shares x price), owners, amendment. A form 4 filing: (issuer CIK, filing date), any code. Issuers in `refused`
    or named by the restricted list are dropped here, whatever `wanted` says."""
    zf = zipfile.ZipFile(io.BytesIO(body))
    subs: dict[str, tuple] = {}
    form4: list[tuple] = []
    for row in _table(zf, "SUBMISSION"):
        kind = (row.get("DOCUMENT_TYPE") or "").strip()
        if kind not in FORMS:
            continue
        try:
            cik = int(row.get("ISSUERCIK") or 0)
        except ValueError:
            continue
        if cik not in wanted or cik in refused or restrictions.reason((row.get("ISSUERTRADINGSYMBOL") or "").strip(),
                                                                       (row.get("ISSUERNAME") or "").strip()):
            continue
        filed = parse_date(row.get("FILING_DATE"))
        if filed is None:
            continue
        subs[row["ACCESSION_NUMBER"]] = (cik, filed, kind == "4/A")
        form4.append((cik, filed))
    owners: dict[str, list[int]] = {}
    for row in _table(zf, "REPORTINGOWNER"):
        acc = row.get("ACCESSION_NUMBER")
        if acc in subs:
            try:
                owners.setdefault(acc, []).append(int(row.get("RPTOWNERCIK") or 0))
            except ValueError:
                continue
    tx = []
    for row in _table(zf, "NONDERIV_TRANS"):
        acc = row.get("ACCESSION_NUMBER")
        code = (row.get("TRANS_CODE") or "").strip().upper()
        if acc not in subs or code not in CODES or not owners.get(acc):
            continue
        cik, filed, amended = subs[acc]
        tx.append({"cik": cik, "filed": filed, "trans": parse_date(row.get("TRANS_DATE")), "code": code,
                   "value": _value(row.get("TRANS_SHARES"), row.get("TRANS_PRICEPERSHARE")),
                   "owners": tuple(sorted(set(owners[acc]))), "amendment": amended, "accession": acc})
    return tx, form4


# --- placing transactions on the panel's sessions -------------------------------------------------------------------------------
def place(tx: list[dict], dates: list[date], col_of_cik: dict[int, int]) -> dict[str, np.ndarray]:
    """One row per (transaction, owner), sorted by the session from whose close it is known: the first session after its filing
    date. Rows filed on or after the panel's last session are not placed. The value sits on the first owner's row only."""
    rows = []
    for x in tx:
        cols = col_of_cik.get(x["cik"])
        known = bisect.bisect_right(dates, x["filed"])
        if cols is None or known >= len(dates):
            continue
        when = x["trans"] or x["filed"]
        for col in ([cols] if isinstance(cols, int) else cols):  # listings that share a CIK are one company: each gets its rows
            for i, owner in enumerate(x["owners"]):
                rows.append((known, col, owner, CODES[x["code"]], when.year, when.month, x["value"] if i == 0 else 0.0))
    rows.sort(key=lambda r: r[0])
    a = np.array(rows, dtype=float).reshape(-1, 7)
    return {"known": a[:, 0].astype(int), "col": a[:, 1].astype(int), "owner": a[:, 2].astype(np.int64),
            "code": a[:, 3].astype(int), "year": a[:, 4].astype(int), "month": a[:, 5].astype(int), "value": a[:, 6]}


class Classifier:
    """Routine, opportunistic or unclassified, per owner at a session, from the owner's trades known by then."""

    def __init__(self, ev: dict[str, np.ndarray]):
        self.hist: dict[int, tuple[list[int], list[tuple[int, int]]]] = {}
        for k, o, y, m in zip(ev["known"], ev["owner"], ev["year"], ev["month"]):
            h = self.hist.setdefault(int(o), ([], []))
            h[0].append(int(k))
            h[1].append((int(y), int(m)))
        self.memo: dict[tuple, str] = {}

    def __call__(self, owner: int, t: int, year: int) -> str:
        known, trades = self.hist.get(owner, ([], []))
        n = bisect.bisect_right(known, t)
        key = (owner, year, n)
        if key not in self.memo:
            months = {y: set() for y in range(year - CLASSIFY_YEARS, year)}
            for y, m in trades[:n]:
                if y in months:
                    months[y].add(m)
            if not all(months.values()):
                self.memo[key] = "unclassified"
            else:
                self.memo[key] = "routine" if set.intersection(*months.values()) else "opportunistic"
        return self.memo[key]


def tie_hash(symbol: str, day: date, seed: int = TIE_SEED) -> float:
    return zlib.crc32(f"{seed}|{symbol}|{day.isoformat()}".encode()) / 2 ** 32


def scores(panel: Panel, ev: dict[str, np.ndarray], lookback: int = LOOKBACK) -> dict[str, dict[str, np.ndarray]]:
    """Variant -> {"primary": the untied score, "score": the order with the tie-break, as a rank in [-0.5, 0.5]}, (T, N) each,
    NaN where a name is not tradable. Row t reads only rows known by t and closes and volumes up to t."""
    T, N = panel.close.shape
    dates, years = panel.dates, [d.year for d in panel.dates]
    dv = np.nan_to_num(panel.close * panel.volume)
    cum = np.vstack([np.zeros((1, N)), np.cumsum(dv, axis=0)])
    classify = Classifier(ev)
    primary = {v: np.full((T, N), np.nan) for v in STRATEGIES}
    final = {v: np.full((T, N), np.nan) for v in STRATEGIES}
    known = ev["known"]
    for t in range(T):
        lo, hi = np.searchsorted(known, t - lookback + 1, "left"), np.searchsorted(known, t, "right")
        buy_all, sell_all, buy_opp, sell_opp = (np.zeros(N) for _ in range(4))
        sale = np.zeros(N)
        seen: set[tuple] = set()
        for i in range(lo, hi):
            c, o, code = int(ev["col"][i]), int(ev["owner"][i]), int(ev["code"][i])
            if code < 0:
                sale[c] += ev["value"][i]
            if (c, o, code) in seen:
                continue
            seen.add((c, o, code))
            opp = classify(o, t, years[t]) == "opportunistic"
            if code > 0:
                buy_all[c] += 1
                buy_opp[c] += opp
            else:
                sell_all[c] += 1
                sell_opp[c] += opp
        with np.errstate(invalid="ignore", divide="ignore"):
            raw = {"S7-NPR": np.where(buy_all + sell_all > 0, (buy_all - sell_all) / (buy_all + sell_all), 0.0),
                   "S7-OPP": np.where(buy_opp + sell_opp > 0, (buy_opp - sell_opp) / (buy_opp + sell_opp), 0.0),
                   "S7-BUY": buy_opp.copy()}
            volume = cum[t + 1] - cum[max(0, t + 1 - lookback)]
            ratio = np.where(volume > 0, sale / volume, np.where(sale > 0, np.inf, 0.0))
        ok = panel.tradable[t]
        cols = np.nonzero(ok)[0]
        if not len(cols):
            continue
        h = np.array([tie_hash(panel.symbols[j], dates[t]) for j in cols])
        for v, r in raw.items():
            primary[v][t, cols] = r[cols]
            order = np.lexsort((-h, ratio[cols], -r[cols]))  # last key first: higher score, then lower selling, then the hash
            rank = np.empty(len(cols))
            rank[order] = np.arange(len(cols))[::-1]
            final[v][t, cols] = rank / max(1, len(cols) - 1) - 0.5 if len(cols) > 1 else 0.0
    return {v: {"primary": primary[v], "score": final[v]} for v in STRATEGIES}


def coverage(panel: Panel, ciks: dict[str, int], form4: list[tuple], start: date, end: date) -> list[dict]:
    """Per year of the spans: of the names with a CIK and tradable on at least `COVERAGE_SESSIONS` sessions that year, how many
    had a Form 4 filed that year. A filing after the panel's last session is not counted: the last quarter fetched runs past it."""
    last = panel.dates[-1] if panel.dates else end
    filed = {(cik, d.year) for cik, d in form4 if d <= min(end, last)}
    years = np.array([d.year for d in panel.dates])
    out = []
    for y in range(start.year, end.year + 1):
        rows = years == y
        eligible = [s for s in ciks if s in panel.symbols and rows.any()
                    and panel.tradable[rows, panel.symbols.index(s)].sum() >= COVERAGE_SESSIONS]
        covered = sum(1 for s in eligible if (ciks[s], y) in filed)
        share = covered / len(eligible) if eligible else None
        out.append({"year": y, "eligible": len(eligible), "covered": covered, "share": share,
                    "ok": share is None or share >= COVERAGE_SHARE})
    return out


def review_rows(panel: Panel, spans: dict, every: int = S.EVERY) -> list[int]:
    return [t for a, b in hypothesis.span_rows(panel, spans).values() for t in range(a, b + 1, every)]


# --- the service ----------------------------------------------------------------------------------------------------------------
def fetch_quarters(client: edgar.Client, wanted: set[int], qs: list[tuple[int, int]]) -> tuple[list[dict], list[tuple], list[tuple], list[str]]:
    tx, form4, log, failed = [], [], [], []
    client.tickers()
    for y, q in qs:
        name = f"{y}Q{q}"
        try:
            body = client.get(quarter_url(y, q), check=is_zip)
            rows, filings = read_quarter(body, wanted, client._restricted_ciks, client.restrictions)
        except restricted.RestrictedSymbolError:
            raise
        except edgar.TRANSIENT as exc:  # NotFound is one too: SEC publishes every quarter, so a missing one is a hole
            failed.append(name)
            log.append((name, 0, 0, f"failed: {type(exc).__name__}"))
            continue
        except (ValueError, KeyError, zipfile.BadZipFile, csv.Error) as exc:
            failed.append(name)
            log.append((name, 0, 0, f"unreadable: {type(exc).__name__}"))
            continue
        tx += rows
        form4 += filings
        log.append((name, len(rows), len(filings), "ok"))
    return tx, form4, log, failed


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
    panel = O1.until(panel, end)
    client = edgar.client_for(ctx, TRANSPORT, CLOCK, SLEEP, rate=float(cfg["rate"]))
    gone = dropped_from_panel(panel, client)
    panel = without(panel, gone)
    ciks = {s: c for s in panel.symbols if (c := client.cik_for(s)) is not None}
    qs = quarters(start, end, win[1])
    tx, form4, log, failed = fetch_quarters(client, set(ciks.values()), qs)
    cover = coverage(panel, ciks, form4, start, end)
    db = ctx.db()
    db.executescript(SCHEMA)
    db.executemany("INSERT INTO s7_fetch VALUES (?,?,?,?,?)", [(ctx.run_id, *row) for row in log])
    db.executemany("INSERT INTO s7_coverage VALUES (?,?,?,?,?,?)",
                   [(ctx.run_id, c["year"], c["eligible"], c["covered"], c["share"], int(c["ok"])) for c in cover])
    db.commit()
    data = {"companies": len(panel.symbols), "with_cik": len(ciks), "quarters": [f"{y}Q{q}" for y, q in qs],
            "transactions": len(tx), "form4_filings": len(form4), "restricted_dropped": sorted(gone),
            "requests": len(client.fetched), "coverage": cover, "fetch_failed": failed}
    stop = None
    if failed:
        stop = ("fetch errors", f"{len(failed)} quarter files failed ({', '.join(failed)}); run it again, a failure is not cached")
    elif short := [c for c in cover if not c["ok"]]:
        stop = ("coverage", f"fewer than {COVERAGE_SHARE:.0%} of names with a CIK have a Form 4 in "
                + ", ".join(str(c["year"]) for c in short))
    if stop:
        msg = f"{SERVICE_ID}: stopped before scoring: {stop[1]}"
        ctx.log(msg)
        ctx.result(metrics=layers_b._jsonable({"service": SERVICE_ID, "stopped": stop[0], **data}), variants=0,
                   window=str(cfg.get("window", "development")), data_hash=ctx.manifest().get("hash"), message=msg)
        return {"stopped": True, "coverage": cover}

    facts = company_facts(ctx, cfg, panel, client, ciks, end)
    ctx.window(FAMILY)  # records the one look at the selection window; nothing reported so far holds an outcome from it
    col_of_cik: dict[int, list[int]] = {}
    for s, c in ciks.items():
        col_of_cik.setdefault(c, []).append(panel.symbols.index(s))
    ev = place(tx, panel.dates, col_of_cik)
    metrics, report = evaluate(ctx, cfg, panel, facts, ev, spans, start, end, chosen)
    db.executemany("INSERT INTO s7_report VALUES (?,?,?,?)",
                   [(ctx.run_id, section, key, json.dumps(layers_b._jsonable(detail))) for section, key, detail in report])
    db.commit()
    metrics = layers_b._jsonable({**metrics, **data, "placed_rows": int(len(ev["known"]))})
    json.dumps(metrics)
    new = VARIANTS if cfg.get("window", "development") == "development" else 0  # a confirming look tries nothing new
    ctx.result(metrics=metrics, variants=new, window=str(cfg.get("window", "development")), data_hash=ctx.manifest().get("hash"),
               message=f"{SERVICE_ID}: {metrics['summary']} at {int(S.DESIGN_ACCOUNT)} SEK; "
                       f"eligible for a selection look: {', '.join(metrics['eligible']) or 'none'}")
    return metrics


def company_facts(ctx, cfg: dict, panel: Panel, client: edgar.Client, ciks: dict[str, int], last: date) -> dict:
    """The facts as filed by `last`, for the true price of the whole-share check. A name whose facts cannot be had gets no true
    price, and `l5` does not buy it: that is reported, not a stop."""
    out, age = {}, float(cfg["facts_max_age_hours"]) * 3600
    for sym, cik in ciks.items():
        try:
            out[sym] = S.filed_by(F.parse_facts(client.companyfacts(cik, age), S.FIELDS), last)
        except restricted.RestrictedSymbolError:
            raise
        except (edgar.TRANSIENT, ValueError, KeyError) as exc:
            ctx.log(f"{SERVICE_ID}: no facts for {sym}: {type(exc).__name__}")
    return out


def evaluate(ctx, cfg: dict, panel: Panel, facts: dict, ev: dict, spans: dict, start: date, end: date, chosen: list[str]):
    seeds, refit = tuple(cfg["seeds"]), int(cfg["refit_every"])
    design = S.DESIGN_ACCOUNT
    accounts = tuple(float(a) for a in cfg["accounts"])
    if design not in accounts:
        raise ValueError(f"the pass rule is read at {int(design)} SEK, and it is not among the accounts {accounts}")
    value = S.panel_value(panel.dates, panel.symbols, panel.close, facts)
    true_price = value[..., S.VALUE_COLUMNS.index("true_price")]
    ctx.log(f"{SERVICE_ID}: insider scores and the Stage-1 scores ({cfg['learner']}) to {end}")
    sc = scores(panel, ev)
    stage1 = hypothesis.real_scores(panel, layers_b.stage1_maker(cfg), start, end, seeds, refit, cache=str(ctx.run_dir / "stage1.npz"))
    variants = {v: (sc[v]["score"], (S.l5(None, true_price), S.EVERY, S.BAND)) for v in chosen}
    costs = {name: make_cost(spec) for name, spec in cfg["costs"].items()}
    if "net" not in costs:
        raise ValueError("the pass rule is read on the net cost case, and it is not among the costs")
    champion = hypothesis.BASELINE_LAYER
    cells, through_champion = [], []
    for case, (broker, slip) in costs.items():
        label = "real" if case == "net" else f"real {case}"
        cells += S.cells_of(panel, champion, label, stage1, S.champion_spec(), spans, accounts, broker, slip)
        for sid, (score, spec) in variants.items():
            cells += S.cells_of(panel, sid, label, score, spec, spans, accounts, broker, slip)
        if case == "net":
            for sid, (score, _) in variants.items():
                through_champion += S.cells_of(panel, f"{sid} through D1", "real, champion layer", score, S.champion_spec(),
                                               spans, accounts, broker, slip)
    verdicts = hypothesis.decision_verdicts(cells, judge_on="real")
    hypothesis.store_decision(ctx, FAMILY, cells + through_champion, verdicts)

    ew = S.ew_daily(panel, spans)
    vs_ew = S.against_ew([c for c in cells if c["variant"] != champion], ew)
    net_broker, net_slip = costs["net"]
    bar = {c["span"]: c["daily"] for c in cells if c["variant"] == champion and c["scores"] == "real" and c["account"] == design}
    noise = S.noise_arms(panel, int(cfg["noise_runs"]), spans, true_price, bar, ew, design, net_broker, net_slip)
    planted = S.planted_arms(panel, tuple(cfg["planted_ics"]), int(cfg["planted_runs"]), spans, true_price, bar, ew, design,
                             net_broker, net_slip)
    t1 = {v["variant"]: v for v in verdicts if v["judged"] and v["account"] == design}
    eligible = {sid: S.eligibility(t1[sid]["passes"], vs_ew[(sid, "real", design)], noise) for sid in variants}
    ic = {sid: S.rank_ic(panel, score, spans) for sid, (score, _) in variants.items()}
    reviews = review_rows(panel, spans)
    nonzero = {}
    for sid in variants:
        p = sc[sid]["primary"][reviews]
        nonzero[sid] = float((np.nan_to_num(p) != 0).sum() / max(1, np.isfinite(p).sum()))
    design_cells = [c for c in cells if c["scores"] == "real" and c["account"] == design]
    judged = [t1[sid] for sid in variants]
    spy = S.spy_returns(panel, spans, design, net_broker)
    report = [("eligibility", k, v) for k, v in eligible.items()]
    report += [("rank_ic_63", k, v) for k, v in ic.items()]
    report += [("nonzero_share", k, v) for k, v in nonzero.items()]
    report += [("noise", k, v) for k, v in noise.items()]
    report += [("planted", k, v) for k, v in planted.items()]
    report += [("against_equal_weight", f"{v} | {s} | {int(a)}", row) for (v, s, a), row in vs_ew.items()]
    report += [("spy", "bought once", spy)]
    report += [("fees_per_year", f"{c['variant']} | {c['span']}", S.fees_per_year(c)) for c in design_cells]
    metrics = {
        "service": SERVICE_ID, "design_account": design, "variants": VARIANTS, "bar": f"{champion} on Stage-1 scores",
        "summary": hypothesis.summary_line(judged), "passing_t1": [v["variant"] for v in judged if v["passes"]],
        "eligible": [k for k, v in eligible.items() if v["eligible"]], "eligibility": eligible, "rank_ic_63": ic,
        "t1": {v["variant"]: v["spans"] for v in judged}, "nonzero_share": nonzero,
        "equal_weight": {sid: vs_ew[(sid, "real", design)] for sid in variants}, "noise": noise, "planted": planted,
        "spy": spy, "fees_per_year": {f"{c['variant']} | {c['span']}": S.fees_per_year(c) for c in design_cells},
        "cells": len(cells) + len(through_champion),
        "cannot_be_bought": [panel.symbols[j] for j in range(len(panel.symbols)) if panel.tradable[:, j].any()
                             and not np.isfinite(true_price[panel.tradable[:, j], j]).any()],
    }
    return metrics, report
