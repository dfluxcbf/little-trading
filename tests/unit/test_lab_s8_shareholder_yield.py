"""S8, strategies from net payout yield (REQ-000000044, card docs/lab/cards/s8-shareholder-yield.md): the leak tests the card
names, the payout legs, restricted issuers, a planted edge, and the service end to end on a fabricated EDGAR."""
from __future__ import annotations

import bisect
import contextlib
import io
import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from little_trading import restricted
from little_trading.lab import cards, compare, edgar, hypothesis as H, leakcheck
from little_trading.lab import strategies as S
from little_trading.lab.panel import Panel
from little_trading.lab.service import catalog, isolation
from little_trading.lab.service.context import LookRefused
from little_trading.lab.service.layout import Layout
from little_trading.lab.services import s8_shareholder_yield as S8

from test_lab import business_days
from test_lab_info import FakeClock
from test_lab_service import ctx_for, make_live_db
from test_lab_strategies import CONTACT, FakeEdgar, new_lab

REQ = "REQ-000000044"
ROOT = Path(__file__).resolve().parents[2]
VARIANTS_AND_MEMBER = S8.STRATEGIES + (S8.MEMBER,)


def o(d: date) -> int:
    return d.toordinal()


def company_facts(rng, years=range(2015, 2024), day: int = 10, legs=S8.LEGS, financing: bool = True,
                  yields: dict | None = None) -> dict:
    """Parsed facts of one company, one 10-K a year filed in February: value inputs, the float, and the payout legs."""
    rows = {k: [] for k in S8.FIELDS}
    for y in years:
        filed, end, start = o(date(y + 1, 2, day)), o(date(y, 12, 31)), o(date(y, 1, 1))
        base = 1e9 * (1 + rng.uniform(0, 4))
        flt = base * rng.uniform(3, 8)
        rows["net_income"].append((end, start, base * rng.uniform(-0.05, 0.2), filed))
        rows["assets"].append((end, None, base * 2, filed))
        rows["equity"].append((end, None, base * rng.uniform(0.3, 1.2), filed))
        rows["shares"].append((o(date(y + 1, 1, 31)), None, 1e8, filed))
        rows["public_float"].append((o(date(y, 6, 30)), None, flt, filed))
        if yields is not None:
            rows["dividends"].append((end, start, yields[y] * flt, filed))
            rows["financing"].append((end, start, -yields[y] * flt, filed))
            continue
        for leg in legs:
            rows[leg].append((end, start, base * rng.uniform(0, 0.08), filed))
        if financing:
            rows["financing"].append((end, start, -base * rng.uniform(0, 0.1), filed))
    return rows


def prices(T: int, N: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, (T, N)), axis=0))
    return close, np.full((T, N), 1e7)


def panel_of(dates, syms, close, volume) -> Panel:
    return Panel.from_arrays(dates, syms, close, close * 1.01, close * 0.99, close, volume, np.nanmean(close, axis=1),
                             usdsek=np.full(len(dates), 10.0))


# --- leak tests the card names --------------------------------------------------------------------------------------------------
class World:
    """Prices and as-filed facts of N companies. `fact_scale` (T,) scales, or when NaN deletes, every fact whose filing date falls
    on or just before that session, so a perturbation after a cut changes what was filed after it, as it does the prices."""

    def __init__(self, T: int = 1100, N: int = 16, seed: int = 4):
        rng = np.random.default_rng(seed)
        self.dates = business_days(date(2016, 1, 4), T)
        self.ords = [o(d) for d in self.dates]
        self.syms = [f"S{j}" for j in range(N)]
        self.facts = {}
        for j, s in enumerate(self.syms):
            legs = S8.LEGS if j % 4 else ("dividends", "repurchases")  # a quarter of them lean on the financing total
            self.facts[s] = company_facts(rng, range(2015, 2021), day=10 + j % 5, legs=legs)
            # a restatement of an older year filed mid-year, and a 10-Q-like partial period that is never read
            y = 2016 + j % 3
            self.facts[s]["repurchases"].append((o(date(y, 12, 31)), o(date(y, 1, 1)), 7e8, o(date(y + 1, 8, 1 + j))))
            self.facts[s]["dividends"].append((o(date(y + 1, 6, 30)), o(date(y + 1, 1, 1)), 9e9, o(date(y + 1, 8, 5))))
        close, volume = prices(T, N, seed)
        self.arrays = {"close": close, "volume": volume, "fact_scale": np.ones(T)}

    def filed(self, a: dict) -> dict:
        T, scale = len(a["close"]), a["fact_scale"]
        out = {}
        for s, fields in self.facts.items():
            out[s] = {}
            for k, rows in fields.items():
                kept = []
                for end, start, val, filed in rows:
                    r = bisect.bisect_left(self.ords, filed)
                    if r < T and np.isfinite(scale[r]):
                        kept.append((end, start, val * scale[r], filed))
                out[s][k] = kept
        return out

    def compute(self, a: dict) -> np.ndarray:
        panel = panel_of(self.dates[: len(a["close"])], self.syms, a["close"], a["volume"])
        sc = S8.scores(panel, self.filed(a))
        return np.stack([sc[v][k] for v in VARIANTS_AND_MEMBER for k in ("primary", "score")], axis=-1)


@pytest.fixture(scope="module")
def world():
    return World()


@pytest.mark.requirement(REQ)
def test_a_score_does_not_change_when_facts_filed_after_the_review_are_changed_or_deleted(world):
    leakcheck.assert_no_lookahead(world.compute, world.arrays, cuts=(330, 560, 800, 1000))
    full = world.compute(world.arrays)
    assert np.isfinite(full[600, :, 0]).sum() >= 12  # the check compared real scores
    assert len(np.unique(np.round(full[600, :, 0][np.isfinite(full[600, :, 0])], 12))) >= 10


@pytest.mark.requirement(REQ)
def test_a_fact_counts_only_from_the_session_after_its_filing_date():
    sessions = business_days(date(2020, 1, 2), 120)
    filed = sessions[40]
    facts = {leg: [(o(date(2019, 12, 31)), o(date(2019, 1, 1)), v, o(filed))] for leg, v in
             zip(S8.LEGS, (10.0, 20.0, 3.0, 1.0))}
    got = S8.payout_numerators(facts, sessions)
    assert np.isnan(got[:41]).all() and got[41].tolist() == [26.0, 16.0]
    saturday = next(d for d in (sessions[60] + timedelta(days=k) for k in range(1, 7)) if d.weekday() == 5)
    late = S8.payout_numerators({k: [(r[0], r[1], r[2], o(saturday))] for k, r in ((k, v[0]) for k, v in facts.items())}, sessions)
    first = next(t for t, d in enumerate(sessions) if d > saturday)
    assert np.isnan(late[:first]).all() and np.isfinite(late[first]).all()  # a weekend filing counts from Monday's close
    old = S8.payout_numerators(facts, business_days(date(2021, 8, 2), 5))
    assert np.isnan(old).all()  # a period ended more than MAX_AGE_DAYS before gives no score
    quarter = {k: [(r[0], o(date(2019, 10, 1)), r[2], r[3])] for k, r in ((k, v[0]) for k, v in facts.items())}
    assert np.isnan(S8.payout_numerators(quarter, sessions)).all()  # only annual periods


@pytest.mark.requirement(REQ)
def test_a_restatement_changes_nothing_before_its_own_filing_date():
    sessions = business_days(date(2020, 1, 2), 300)
    end, start = o(date(2019, 12, 31)), o(date(2019, 1, 1))
    first = {leg: [(end, start, 10.0, o(sessions[30]))] for leg in S8.LEGS}
    restated = {k: v + ([(end, start, 50.0, o(sessions[150]))] if k == "repurchases" else []) for k, v in first.items()}
    a, b = S8.payout_numerators(first, sessions), S8.payout_numerators(restated, sessions)
    np.testing.assert_array_equal(a[:151], b[:151])
    assert a[151, 0] == 0.0 + 10.0 + 10.0 - 10.0 - 10.0 and b[151, 0] == 40.0 and b[151, 1] == 30.0
    # a later year's 10-K re-files the comparative: the newer period is read, the restated older one no longer matters
    newer = {k: v + [(o(date(2020, 12, 31)), o(date(2020, 1, 1)), 1.0, o(sessions[250]))] for k, v in restated.items()}
    c = S8.payout_numerators(newer, sessions)
    np.testing.assert_array_equal(c[:251], b[:251])
    assert c[251].tolist() == [0.0, -1.0]


@pytest.mark.requirement(REQ)
def test_a_missing_leg_is_zero_only_when_the_financing_total_is_known():
    sessions = business_days(date(2020, 3, 2), 30)
    end, start, filed = o(date(2019, 12, 31)), o(date(2019, 1, 1)), o(date(2020, 2, 20))
    two = {"dividends": [(end, start, 5.0, filed)], "repurchases": [(end, start, 7.0, filed)]}
    assert np.isnan(S8.payout_numerators(two, sessions)).all()
    closed = {**two, "financing": [(end, start, -12.0, filed)]}
    assert S8.payout_numerators(closed, sessions)[0].tolist() == [12.0, 7.0]
    other = {**two, "financing": [(o(date(2018, 12, 31)), o(date(2018, 1, 1)), -12.0, filed)]}
    assert np.isnan(S8.payout_numerators(other, sessions)).all()  # the total of another period closes nothing
    nothing = {"financing": [(end, start, 3.0, filed)]}
    assert S8.payout_numerators(nothing, sessions)[0].tolist() == [0.0, 0.0]  # a company that paid and raised nothing


@pytest.mark.requirement(REQ)
def test_the_score_does_not_change_when_prices_are_split_adjusted_after_the_review(world):
    review, split = 640, 760
    a = {k: np.array(v, copy=True) for k, v in world.arrays.items()}
    for j in (0, 3, 9):  # a 4-for-1 split on session `split`: the vendor rescales every earlier bar
        a["close"][:split, j] /= 4.0
        a["volume"][:split, j] *= 4.0
    base, adjusted = world.compute(world.arrays), world.compute(a)
    np.testing.assert_allclose(adjusted[: review + 1], base[: review + 1], rtol=1e-9, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(adjusted[:split], base[:split], rtol=1e-9, atol=1e-12, equal_nan=True)
    assert np.isfinite(base[review, [0, 3, 9], 0]).all()


@pytest.mark.requirement(REQ)
def test_restricted_issuers_are_dropped_before_any_request_and_any_score(tmp_path, monkeypatch):
    run = service_run(tmp_path, monkeypatch, restricted_names="S3\nname: blocked example\n")
    m, fake = run["metrics"], run["fake"]
    assert m["restricted_dropped"] == ["S7"] and m["companies"] == 12  # S3 left with the snapshot's restricted list, S7 by name
    first_other = next(i for i, u in enumerate(fake.calls) if u != edgar.TICKERS_URL)
    assert all(u == edgar.TICKERS_URL for u in fake.calls[:first_other])
    for i in (3, 7):
        assert not any(f"CIK{FakeEdgar.cik(i):010d}" in u for u in fake.calls)
    assert run["scored"] and run["scored"].isdisjoint({"S3", "S7"})


@pytest.mark.requirement(REQ)
def test_a_planted_payout_edge_is_found_and_noise_is_not():
    T, N = 2100, 40
    dates = business_days(date(2016, 1, 4), T)
    rng = np.random.default_rng(21)
    u = {j: {y: float(rng.uniform(0.0, 0.1)) for y in range(2015, 2024)} for j in range(N)}
    facts = {f"S{j}": company_facts(np.random.default_rng(100 + j), day=10 + j % 5, yields=u[j]) for j in range(N)}
    known = np.full((T, N), np.nan)  # the yield as filed, known from the session after the filing
    for j in range(N):
        for y in range(2015, 2024):
            known[[t for t, d in enumerate(dates) if d > date(y + 1, 2, 10 + j % 5)], j] = u[j][y]
    rank = np.argsort(np.argsort(np.nan_to_num(known, nan=0.05), axis=1), axis=1) / (N - 1)
    for planted, check in ((True, lambda r: r["mean"] > 0.05 and r["t"] > 2), (False, lambda r: abs(r["t"]) < 2.5)):
        noise = np.random.default_rng(5 if planted else 6).normal(0.0003, 0.015, (T, N))
        drift = 0.003 * (rank - 0.5) if planted else 0.0
        close = 100 * np.exp(np.cumsum(noise + drift, axis=0))
        panel = S.O1.until(panel_of(dates, [f"S{j}" for j in range(N)], close, np.full((T, N), 1e7)), date(2023, 12, 29))
        sc = S8.scores(panel, facts)["S8-NPY"]["score"]
        ic = S.rank_ic(panel, sc, S.SPANS)
        assert set(ic) == set(S.SPANS) and all(check(r) for r in ic.values()), (planted, ic)


@pytest.mark.requirement(REQ)
def test_only_the_development_window_is_scored_without_a_granted_look(tmp_path, monkeypatch):
    run = service_run(tmp_path, monkeypatch)
    r = run["ctx"]._result
    assert r["window"] == "development" and r["variants"] == 3
    assert run["last_day"] <= date(2023, 12, 29) and run["last_filed"] <= date(2023, 12, 29)
    looks = sqlite3.connect(run["root"] / "looks.db")
    try:
        tables = {row[0] for row in looks.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "looks" not in tables or looks.execute("SELECT COUNT(*) FROM looks").fetchone()[0] == 0
    finally:
        looks.close()
    with pytest.raises(LookRefused):
        service_run(tmp_path / "again", monkeypatch, config={**FAST, "window": "holdout"})


# --- the service end to end --------------------------------------------------------------------------------------------------------
class FakeS8(FakeEdgar):
    """FakeEdgar's ticker map and facts, plus annual cash-flow payout facts for every year up to 2024."""

    def __init__(self, n: int, broken: tuple = (), bare: bool = False):
        super().__init__(n)
        self.broken, self.bare = broken, bare

    def facts(self, i: int) -> dict:
        out = super().facts(i)
        if self.bare:
            return out
        rng = np.random.default_rng(500 + i)
        gaap = out["facts"]["us-gaap"]
        concepts = ("PaymentsOfDividends" if i % 2 else "PaymentsOfDividendsCommonStock", "PaymentsForRepurchaseOfCommonStock",
                    "ProceedsFromIssuanceOfCommonStock", "ProceedsFromStockOptionsExercised",
                    "NetCashProvidedByUsedInFinancingActivities")
        for c in concepts:
            gaap[c] = {"units": {"USD": []}}
        for y in range(2015, self.last_year):
            filed = f"{y + 1}-02-1{i % 5}"
            for c in concepts:
                if c == "ProceedsFromStockOptionsExercised" and i % 3 == 0:
                    continue  # left to the financing total
                gaap[c]["units"]["USD"].append({"start": f"{y}-01-01", "end": f"{y}-12-31", "val": 1e8 * rng.uniform(0.1, 3),
                                                "filed": filed})
        return out

    def __call__(self, url: str) -> bytes:
        if "companyfacts" in url and int(url.rsplit("CIK", 1)[-1][:10]) - 1000000000 in self.broken:
            self.calls.append(url)
            raise ConnectionResetError("reset by peer")
        return super().__call__(url)


FAST = {"learner": "ridge", "seeds": [0], "accounts": [10_000], "noise_runs": 2, "planted_runs": 1, "planted_ics": [0.30],
        "costs": {"net": S8.COST_CASES["net"]}}


def service_run(tmp_path, monkeypatch, restricted_names: str = "", config: dict | None = None, broken: tuple = (),
                bare: bool = False) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    live = tmp_path / "live.db"
    make_live_db(live, T=2450, N=14, extra=(), start=date(2016, 1, 4))
    (tmp_path / "restricted.txt").write_text(restricted_names)
    root = new_lab(tmp_path / "lab", live)
    fake = FakeS8(14, broken, bare)
    clock = FakeClock()
    monkeypatch.setenv(restricted.USER_FILE_ENV, str(tmp_path / "restricted.txt"))
    monkeypatch.setattr(S8, "TRANSPORT", fake)
    monkeypatch.setattr(S8, "CLOCK", clock)
    monkeypatch.setattr(S8, "SLEEP", clock.sleep)
    seen = {}
    real_scores = S8.scores

    def spy_scores(panel, facts, value=None):
        seen["scored"] = set(panel.symbols)
        seen["last_day"] = panel.dates[-1]
        seen["last_filed"] = date.fromordinal(max(r[3] for f in facts.values() for rows in f.values() for r in rows))
        return real_scores(panel, facts, value)

    monkeypatch.setattr(S8, "scores", spy_scores)
    ctx = ctx_for(root, S8.SERVICE_ID, config or FAST, "run1")
    with contextlib.redirect_stdout(io.StringIO()):
        S8.run(ctx)
    return {"root": root, "fake": fake, "ctx": ctx, "metrics": ctx._result["metrics"], **seen}


@pytest.mark.requirement(REQ)
def test_the_service_scores_three_variants_against_the_fixed_champion(tmp_path, monkeypatch):
    run = service_run(tmp_path, monkeypatch)
    r, m = run["ctx"]._result, run["metrics"]
    assert r["variants"] == S8.VARIANTS == 3 and r["window"] == "development"
    assert set(m["t1"]) == set(S8.STRATEGIES) and m["bar"].startswith(H.BASELINE_LAYER)
    assert m["fetch_failed"] == [] and m["coverage"] and all(c["ok"] for c in m["coverage"])
    assert set(m["scored_share"]) == set(S8.STRATEGIES) and all(0.8 <= v <= 1 for v in m["scored_share"].values())
    assert set(m["eligibility"]) == set(S8.STRATEGIES) and set(m["noise"]) == {"fresh", "slow"}
    assert m["together"]["best_member"] in ("S8-NPY", S8.MEMBER) and set(m["together"]["members"]) == {"S8-NPY", S8.MEMBER}
    db = sqlite3.connect(run["root"] / "services" / S8.SERVICE_ID / "service.db")
    try:
        verdicts = db.execute("SELECT variant, against FROM trial_verdicts WHERE run_id='run1'").fetchall()
        fetched = db.execute("SELECT COUNT(*) FROM s8_fetch WHERE status='ok'").fetchone()[0]
    finally:
        db.close()
    assert {v[0] for v in verdicts} == set(S8.STRATEGIES) and {v[1] for v in verdicts} == {H.BASELINE_LAYER}
    assert fetched == 13  # S11 is not in the ticker map


@pytest.mark.requirement(REQ)
def test_a_failed_fetch_or_thin_coverage_stops_the_run_before_any_score_and_counts_nothing(tmp_path, monkeypatch):
    run = service_run(tmp_path / "a", monkeypatch, broken=(5,))
    r = run["ctx"]._result
    assert r["variants"] == 0 and r["metrics"]["stopped"] == "fetch errors" and r["metrics"]["fetch_failed"] == ["S5"]
    assert "scored" not in run
    run = service_run(tmp_path / "b", monkeypatch, bare=True)
    r = run["ctx"]._result
    assert r["variants"] == 0 and r["metrics"]["stopped"] == "coverage" and "scored" not in run


# --- card, catalog, isolation ----------------------------------------------------------------------------------------------------
@pytest.mark.requirement(REQ)
def test_the_variant_count_equals_the_card_and_the_card_names_its_leak_tests():
    text = (ROOT / "docs" / "lab" / "cards" / "s8-shareholder-yield.md").read_text()
    assert cards.check(text) == []
    f = cards.parse(text)
    assert int(f["variants"]) == S8.VARIANTS == 3 and f["family"] == S8.FAMILY
    assert all(v in f["change"] for v in S8.STRATEGIES)
    named = [w.rstrip(",.") for w in f["leak test"].split() if w.startswith("test_") and not w.endswith(".py")]
    assert len(named) == 8 and all(t in globals() for t in named), named
    assert REQ in f["notes"]


@pytest.mark.requirement(REQ)
def test_the_catalog_entry_fits_the_lab_caps_and_reads_the_development_window(tmp_path):
    d = catalog.definitions(tmp_path)[S8.SERVICE_ID]
    assert d["entry"] == S8.__name__ and d["kind"] == "experiment" and d["schedule"] == {"kind": "none"} and d["env"] == "nn"
    assert d["resources"]["threads"] <= Layout.DEFAULT_CONFIG["threads"] and d["resources"]["memory_mb"] <= Layout.DEFAULT_CONFIG["memory_mb"]
    assert d["config"].get("window", "development") == "development" and "spans" not in d["config"]
    assert CONTACT not in json.dumps(d) and "edgar_contact" not in d["config"]
    assert d["config"]["noise_runs"] == 200 and d["config"]["planted_ics"] == [0.05, 0.1, 0.3]


@pytest.mark.requirement(REQ)
def test_the_service_is_isolated_and_only_asks_sec():
    assert isolation.violations(S8.__name__) == []
    assert S8.TRANSPORT is None and S8.CLOCK is None
    assert compare is not None


@pytest.mark.requirement(REQ)
def test_a_malformed_facts_document_is_logged_unreadable_and_does_not_crash_the_run(tmp_path, monkeypatch):
    real = FakeS8.facts
    monkeypatch.setattr(FakeS8, "facts", lambda self, i: {"facts": {"us-gaap": {"PaymentsOfDividends": {"units": {"USD": "x"}}}}}
                        if i == 5 else real(self, i))
    run = service_run(tmp_path, monkeypatch)
    assert run["ctx"]._result["variants"] == 3 and run["metrics"]["fetch_failed"] == []
    db = sqlite3.connect(run["root"] / "services" / S8.SERVICE_ID / "service.db")
    try:
        status = db.execute("SELECT status FROM s8_fetch WHERE symbol=\x27S5\x27").fetchone()[0]
    finally:
        db.close()
    assert status.startswith("unreadable")


@pytest.mark.requirement(REQ)
def test_the_combination_is_not_credited_when_a_member_is_missing():
    days = np.full(300, 0.001)
    cells = [{"variant": v, "span": s, "scores": "real", "account": 10_000.0, "daily": days * k}
             for v, k in (("S8-NPYQ", 3.0), (S8.MEMBER, 1.0)) for s in S.SPANS]
    assert S8.together(cells, "S8-NPYQ", ["S8-NPY", S8.MEMBER], "real", 10_000.0) is None
    both = cells + [{**c, "variant": "S8-NPY"} for c in cells if c["variant"] == S8.MEMBER]
    assert S8.together(both, "S8-NPYQ", ["S8-NPY", S8.MEMBER], "real", 10_000.0) is not None


@pytest.mark.requirement(REQ)
def test_the_universe_at_the_span_end_does_not_depend_on_later_bars(world):
    T, cut = 1100, 820
    close, volume = prices(T, 17, 9)
    close[:650, 16] = np.nan  # X lists late: 170 bars by the cut, 450 in the whole snapshot
    syms = world.syms + ["X"]
    dates = business_days(date(2016, 1, 4), T)
    full = S8.cut_universe(S.O1.until(panel_of(dates, syms, close, volume), dates[cut]))
    early = panel_of(dates[: cut + 1], world.syms, close[: cut + 1, :16], volume[: cut + 1, :16])
    assert full.symbols == world.syms == early.symbols and full.dates == early.dates
    facts = world.filed(world.arrays)
    a, b = S8.scores(full, facts), S8.scores(early, facts)
    for v in VARIANTS_AND_MEMBER:
        np.testing.assert_array_equal(a[v]["score"], b[v]["score"])
