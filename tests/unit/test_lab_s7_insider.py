"""S7, strategies from insider transactions on Form 4 (REQ-000000039, card docs/lab/cards/s7-insider.md): the leak tests the card
names, the quarter files, restricted issuers, a planted edge, and the service end to end on a fabricated EDGAR."""
from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from little_trading import restricted
from little_trading.lab import cards, compare, edgar, hypothesis as H, leakcheck
from little_trading.lab import strategies as S
from little_trading.lab.panel import Panel
from little_trading.lab.service import catalog, isolation
from little_trading.lab.service.layout import Layout
from little_trading.lab.services import s7_insider as S7

from test_lab import business_days, synthetic
from test_lab_info import FakeClock
from test_lab_service import ctx_for, make_live_db
from test_lab_strategies import CONTACT, FakeEdgar, new_lab

REQ = "REQ-000000039"
ROOT = Path(__file__).resolve().parents[2]
SUB = ("ACCESSION_NUMBER", "FILING_DATE", "PERIOD_OF_REPORT", "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERNAME", "ISSUERTRADINGSYMBOL")
OWN = ("ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNERNAME")
TRN = ("ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "SECURITY_TITLE", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES",
       "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD")


def sec_date(d: date) -> str:
    return d.strftime("%d-%b-%Y").upper()


def build_zip(filings: list[dict]) -> bytes:
    """A quarter file in SEC's layout. A filing: accession, filed, kind, cik, name, ticker, owners, rows of (date, code, shares, price)."""
    sub, own, trn = ["\t".join(SUB)], ["\t".join(OWN)], ["\t".join(TRN)]
    k = 0
    for f in filings:
        sub.append("\t".join([f["acc"], sec_date(f["filed"]), sec_date(f["filed"]), f.get("kind", "4"), str(f["cik"]),
                              f.get("name", "Synthetic Inc"), f.get("ticker", "")]))
        for o in f["owners"]:
            own.append("\t".join([f["acc"], str(o), f"Owner {o}"]))
        for d, code, shares, price in f["rows"]:
            k += 1
            trn.append("\t".join([f["acc"], str(k), "Common Stock", sec_date(d), code, str(shares), str(price),
                                  "A" if code == "P" else "D"]))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr("SUBMISSION.tsv", "\n".join(sub) + "\n")
        zf.writestr("REPORTINGOWNER.tsv", "\n".join(own) + "\n")
        zf.writestr("NONDERIV_TRANS.tsv", "\n".join(trn) + "\n")
        zf.writestr("FORM345_metadata.json", "{}")
    return out.getvalue()


def tx(cik: int, filed: date, code: str = "P", owner: int = 1, trans: date | None = None, value: float = 1e5,
       amendment: bool = False) -> dict:
    return {"cik": cik, "filed": filed, "trans": trans or filed, "code": code, "value": value, "owners": (owner,),
            "amendment": amendment, "accession": "x"}


def small_panel(T: int = 400, N: int = 8, start: date = date(2019, 1, 2), seed: int = 2) -> Panel:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, (T, N)), axis=0))
    return Panel.from_arrays(business_days(start, T), [f"S{j}" for j in range(N)], close, close * 1.01, close * 0.99, close,
                             np.full((T, N), 1e7), close.mean(axis=1), usdsek=np.full(T, 10.0))


def score_of(panel: Panel, rows: list[dict], variant: str = "S7-NPR", key: str = "primary") -> np.ndarray:
    ev = S7.place(rows, panel.dates, {1000 + j: j for j in range(len(panel.symbols))})
    return np.nan_to_num(S7.scores(panel, ev)[variant][key], nan=-9.0)  # -9: not tradable yet (the volume gate's warm-up)


# --- leak tests the card names --------------------------------------------------------------------------------------------------
class World:
    """Prices of N names and M transactions. `filed` (T, M) holds 1 on the session each transaction was filed, so a perturbation
    after a cut scales (changes the value) or deletes (NaN) the filings after it, as it does the prices."""

    def __init__(self, T: int = 900, N: int = 12, M: int = 700, seed: int = 4):
        rng = np.random.default_rng(seed)
        self.dates = business_days(date(2016, 1, 4), T)
        self.syms = [f"S{j}" for j in range(N)]
        close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, (T, N)), axis=0))
        filed = np.zeros((T, M))
        self.tx = []
        for m in range(M):
            f = int(rng.integers(5, T))
            filed[f, m] = 1.0
            lag = int(rng.integers(0, 40))
            self.tx.append({"col": int(rng.integers(0, N)), "owner": int(rng.integers(0, 30)), "lag": lag,
                            "code": "P" if rng.random() < 0.35 else "S", "value": float(rng.uniform(1e4, 1e6))})
        self.arrays = {"close": close, "volume": np.full((T, N), 1e7) * rng.uniform(0.5, 2, (T, N)), "filed": filed}

    def compute(self, a: dict) -> np.ndarray:
        n = len(a["close"])
        dates = self.dates[:n]
        panel = Panel.from_arrays(dates, self.syms, a["close"], a["close"] * 1.01, a["close"] * 0.99, a["close"], a["volume"],
                                  np.nanmean(a["close"], axis=1), usdsek=np.full(n, 10.0))
        rows = []
        for m, x in enumerate(self.tx):
            col = a["filed"][:, m]
            hit = np.nonzero(np.isfinite(col) & (col > 0))[0]
            if len(hit):
                r = int(hit[0])
                rows.append({"cik": 1000 + x["col"], "filed": dates[r], "trans": self.dates[max(0, r - x["lag"])], "code": x["code"],
                             "value": x["value"] * col[r], "owners": (x["owner"],), "amendment": False, "accession": str(m)})
        ev = S7.place(rows, dates, {1000 + j: j for j in range(len(self.syms))})
        out = S7.scores(panel, ev)
        return np.stack([out[v][k] for v in S7.STRATEGIES for k in ("primary", "score")], axis=-1)


@pytest.fixture(scope="module")
def world():
    return World()


@pytest.mark.requirement(REQ)
def test_a_score_does_not_change_when_filings_after_the_review_are_changed_or_deleted(world):
    leakcheck.assert_no_lookahead(world.compute, world.arrays, cuts=(300, 520, 760))
    full = world.compute(world.arrays)
    assert np.isfinite(full[600]).all() and (full[600, :, 0] != 0).any()  # the check compared real, non-zero scores
    opp = full[:, :, 2]
    assert (np.nan_to_num(opp[800:]) != 0).any()  # opportunistic insiders exist once three years of history are known


@pytest.mark.requirement(REQ)
def test_a_filing_counts_only_from_the_session_after_its_filing_date():
    panel = small_panel()
    d = panel.dates
    s = score_of(panel, [tx(1000, d[100])])
    assert (s[:101, 0] <= 0).all() and (s[90:101, 0] == 0).all() and s[101, 0] == 1.0  # filed on session 100, known from the close of 101
    assert s[101 + S7.LOOKBACK - 1, 0] == 1.0 and s[101 + S7.LOOKBACK, 0] == 0.0  # 126 sessions up to and including the review
    weekend = score_of(panel, [tx(1000, d[100] + timedelta(days=1))]) if d[101] - d[100] > timedelta(days=1) else None
    if weekend is not None:
        assert weekend[101, 0] == 1.0
    sold = score_of(panel, [tx(1000, d[100], "S"), tx(1000, d[100], "P", owner=2)])
    assert sold[101, 0] == 0.0  # one buyer and one seller
    ranked = score_of(panel, [tx(1000, d[100])], key="score")
    assert (ranked[101:101 + S7.LOOKBACK, 0] == 0.5).all() and (ranked[90:101, 0] < 0.5).any()  # on top only once it is known


@pytest.mark.requirement(REQ)
def test_a_transaction_date_before_a_late_filing_does_not_move_it_earlier():
    panel = small_panel()
    d = panel.dates
    late = score_of(panel, [tx(1000, d[200], trans=d[20])])
    prompt = score_of(panel, [tx(1000, d[200], trans=d[199])])
    assert (late[90:201, 0] == 0).all() and late[201, 0] == 1.0
    np.testing.assert_array_equal(late[:, 0], prompt[:, 0])  # only the filing date places it


@pytest.mark.requirement(REQ)
def test_routine_classification_reads_only_filings_known_by_the_review():
    dates = business_days(date(2015, 1, 2), 1300)
    col = {1000: 0}
    routine = [tx(1000, date(y, 3, 12), "S", owner=7, trans=date(y, 3, 10)) for y in (2016, 2017)]
    late = tx(1000, date(2019, 3, 20), "S", owner=7, trans=date(2018, 3, 10))  # the 2018 sale, filed a year late
    ev = S7.place(routine + [late], dates, col)
    c = S7.Classifier(ev)
    review = dates.index(next(x for x in dates if x >= date(2019, 2, 15)))
    after = dates.index(next(x for x in dates if x > date(2019, 3, 20)))
    assert c(7, review, 2019) == "unclassified"  # the 2018 trade is not known yet
    assert c(7, after, 2019) == "routine"  # March in each of 2016, 2017 and 2018
    other = [tx(1000, date(y, m, 12), "S", owner=8, trans=date(y, m, 10)) for y, m in ((2016, 1), (2017, 5), (2018, 9))]
    c2 = S7.Classifier(S7.place(other, dates, col))
    assert c2(8, review, 2019) == "opportunistic" and c2(8, review, 2018) == "unclassified"


@pytest.mark.requirement(REQ)
def test_an_amendment_changes_nothing_before_its_own_filing_date():
    panel = small_panel()
    d = panel.dates
    original = {"acc": "0000000001-19-000001", "filed": d[100], "cik": 1000, "owners": [1], "rows": [(d[99], "P", 100, 50.0)]}
    amended = {"acc": "0000000001-19-000002", "filed": d[200], "kind": "4/A", "cik": 1000, "owners": [2],
               "rows": [(d[99], "S", 100, 50.0)]}
    restrictions = restricted.load()
    alone, _ = S7.read_quarter(build_zip([original]), {1000}, set(), restrictions)
    both, _ = S7.read_quarter(build_zip([original, amended]), {1000}, set(), restrictions)
    assert [x["amendment"] for x in both] == [False, True] and both[1]["filed"] == d[200] and both[0]["value"] == 5000.0
    a, b = score_of(panel, alone), score_of(panel, both)
    np.testing.assert_array_equal(a[:201], b[:201])
    assert a[201, 0] == 1.0 and b[201, 0] == 0.0  # from the session after the amendment it counts


@pytest.mark.requirement(REQ)
def test_restricted_issuers_are_dropped_before_any_request_and_any_score(tmp_path, monkeypatch):
    lazr = {"acc": "0000000002-19-000001", "filed": date(2019, 3, 1), "cik": 2000, "name": "LUMINAR TECHNOLOGIES", "ticker": "LAZR",
            "owners": [1], "rows": [(date(2019, 2, 28), "P", 10, 100.0)]}
    named = {"acc": "0000000003-19-000001", "filed": date(2019, 3, 1), "cik": 3000, "name": "Volvo Car AB", "ticker": "XYZ",
             "owners": [1], "rows": [(date(2019, 2, 28), "P", 10, 100.0)]}
    fine = {**lazr, "acc": "0000000004-19-000001", "cik": 4000, "name": "Fine Inc", "ticker": "FINE"}
    rows, form4 = S7.read_quarter(build_zip([lazr, named, fine]), {2000, 3000, 4000}, set(), restricted.load())
    assert {x["cik"] for x in rows} == {4000} and {c for c, _ in form4} == {4000}  # dropped by ticker and by name, CIK wanted or not
    rows, _ = S7.read_quarter(build_zip([fine]), {4000}, {4000}, restricted.load())
    assert rows == []  # a CIK the ticker map refused is dropped too
    # the service: restricted names leave the panel before the first request that is not the ticker map
    run = service_run(tmp_path, monkeypatch, restricted_names="S3\nname: blocked example\n")
    m, fake = run["metrics"], run["fake"]
    assert m["restricted_dropped"] == ["S7"] and m["companies"] == 12  # S3 left with the snapshot's restricted list, S7 by name
    first_other = next(i for i, u in enumerate(fake.calls) if u != edgar.TICKERS_URL)
    assert all(u == edgar.TICKERS_URL for u in fake.calls[:first_other])
    for i in (3, 7):
        assert not any(f"CIK{FakeEdgar.cik(i):010d}" in u for u in fake.calls)
    assert fake.zipped_for_restricted > 0 and run["placed_ciks"].isdisjoint({FakeEdgar.cik(3), FakeEdgar.cik(7)})


@pytest.mark.requirement(REQ)
def test_a_planted_insider_edge_is_found_and_noise_is_not():
    panel = S.O1.until(synthetic(T=1900, N=40, seed=3), date(2023, 12, 29))
    label = panel.label(S.HORIZON, "relative")
    z = S.avg_rank(np.where(panel.tradable, label, np.nan))
    T, N = panel.close.shape
    col = {1000 + j: j for j in range(N)}

    def insiders(planted: bool) -> list[dict]:
        rng = np.random.default_rng(11 if planted else 12)
        rows, owner = [], 0
        for t in range(0, T - 1, 5):
            for j in range(N):
                if rng.random() > 0.25:
                    continue
                owner += 1
                good = np.isfinite(z[t, j]) and z[t, j] > 0.2 if planted else rng.random() < 0.3
                bad = np.isfinite(z[t, j]) and z[t, j] < -0.2 if planted else rng.random() < 0.3
                if good or bad:
                    rows.append(tx(1000 + j, panel.dates[t], "P" if good else "S", owner=owner % 500))
        return rows

    for planted, check in ((True, lambda r: r["mean"] > 0.05 and r["t"] > 2), (False, lambda r: abs(r["t"]) < 2.5)):
        sc = S7.scores(panel, S7.place(insiders(planted), panel.dates, col))["S7-NPR"]["score"]
        ic = S.rank_ic(panel, sc, S.SPANS)
        assert set(ic) == set(S.SPANS) and all(check(r) for r in ic.values()), (planted, ic)


@pytest.mark.requirement(REQ)
def test_only_quarters_inside_the_granted_window_are_fetched_for_scoring(tmp_path, monkeypatch):
    qs = S7.quarters(date(2019, 2, 15), date(2023, 12, 29), date(2023, 12, 31))
    assert qs[0] == (2016, 1) and qs[-1] == (2023, 4) and len(qs) == 32
    assert S7.quarters(date(2019, 2, 15), date(2023, 12, 29), date(2021, 6, 30))[-1] == (2021, 2)
    assert S7.quarters(date(2024, 1, 2), date(2025, 6, 30), date(2025, 6, 30)) == [(y, q) for y in range(2021, 2026) for q in range(1, 5)][:-2]
    run = service_run(tmp_path, monkeypatch)
    zips = [u for u in run["fake"].calls if "insider-transactions" in u]
    assert zips == [S7.quarter_url(y, q) for y, q in qs]  # nothing past 2023 although the fabricated SEC has it
    assert not any(u for u in run["fake"].calls if "companyfacts" not in u and "insider" not in u and u != edgar.TICKERS_URL)


@pytest.mark.requirement(REQ)
def test_a_damaged_quarter_file_is_not_cached_and_odd_values_do_not_rank_a_seller_up():
    good = build_zip([{"acc": "0000000001-19-000001", "filed": date(2019, 3, 1), "cik": 1000, "owners": [1],
                       "rows": [(date(2019, 2, 28), "S", "-5000", "10")]}])
    assert S7.is_zip(good) and not S7.is_zip(good[: len(good) // 2]) and not S7.is_zip(b"PK" + b"\0" * 40)
    rows, _ = S7.read_quarter(good, {1000}, set(), restricted.load())
    assert rows[0]["value"] == 50_000.0 and S7._value("1e200", "1e200") == 0.0
    shared = S7.place([tx(1000, date(2019, 3, 1))], business_days(date(2019, 1, 2), 100), {1000: [0, 1]})
    assert sorted(shared["col"].tolist()) == [0, 1]  # two listings of one CIK both get the insider's rows


@pytest.mark.requirement(REQ)
def test_coverage_counts_no_filing_after_the_spans_end():
    panel = small_panel(T=300, N=5, start=date(2023, 1, 3))
    end = panel.dates[-1]
    ciks = {f"S{j}": 1000 + j for j in range(5)}
    form4 = [(1000, date(2023, 6, 1))] + [(1000 + j, end + timedelta(days=1)) for j in range(1, 5)]
    row = S7.coverage(panel, ciks, form4, date(2023, 1, 3), end)[0]
    assert row["covered"] == 1 and not row["ok"]


# --- the service end to end --------------------------------------------------------------------------------------------------------
class FakeSEC(FakeEdgar):
    """FakeEdgar's ticker map and facts, plus a quarter file of insider filings for every quarter up to 2025."""

    def __init__(self, n: int, missing: tuple = ()):
        super().__init__(n)
        self.missing, self.zipped_for_restricted = missing, 0

    def __call__(self, url: str) -> bytes:
        if "insider-transactions" not in url:
            return super().__call__(url)
        self.calls.append(url)
        name = url.rsplit("/", 1)[-1]
        y, q = int(name[:4]), int(name[5])
        if (y, q) in self.missing:
            raise edgar.NotFound(f"404 {url}")
        rng = np.random.default_rng(y * 10 + q)
        filings, k = [], 0
        for i in range(self.n):
            for _ in range(3):
                k += 1
                day = date(y, 3 * q - 2, 1) + timedelta(days=int(rng.integers(0, 85)))
                code = "P" if rng.random() < 0.3 else "S"
                filings.append({"acc": f"{self.cik(i):010d}-{y % 100:02d}-{k:06d}", "filed": day, "cik": self.cik(i),
                                "name": f"Synthetic {i}", "ticker": f"S{i}", "owners": [int(rng.integers(1, 40)) + 100 * i],
                                "rows": [(day - timedelta(days=2), code, int(rng.integers(100, 5000)), 50.0)]})
                if i in (3, 7):
                    self.zipped_for_restricted += 1
        return build_zip(filings)


def service_run(tmp_path, monkeypatch, restricted_names: str = "", config: dict | None = None, missing: tuple = ()) -> dict:
    live = tmp_path / "live.db"
    make_live_db(live, T=2450, N=14, extra=(), start=date(2016, 1, 4))
    (tmp_path / "restricted.txt").write_text(restricted_names)
    root = new_lab(tmp_path / "lab", live)
    fake = FakeSEC(14, missing)
    clock = FakeClock()
    monkeypatch.setenv(restricted.USER_FILE_ENV, str(tmp_path / "restricted.txt"))
    monkeypatch.setattr(S7, "TRANSPORT", fake)
    monkeypatch.setattr(S7, "CLOCK", clock)
    monkeypatch.setattr(S7, "SLEEP", clock.sleep)
    placed = {}
    real_place = S7.place

    def spy_place(rows, dates, col_of_cik):
        placed["ciks"] = {x["cik"] for x in rows}
        return real_place(rows, dates, col_of_cik)

    monkeypatch.setattr(S7, "place", spy_place)
    cfg = config or {"learner": "ridge", "seeds": [0], "accounts": [10_000], "noise_runs": 2, "planted_runs": 1,
                     "planted_ics": [0.30], "costs": {"net": S7.COST_CASES["net"]}}
    ctx = ctx_for(root, S7.SERVICE_ID, cfg, "run1")
    with contextlib.redirect_stdout(io.StringIO()):
        S7.run(ctx)
    return {"root": root, "fake": fake, "ctx": ctx, "metrics": ctx._result["metrics"], "placed_ciks": placed.get("ciks", set())}


@pytest.mark.requirement(REQ)
def test_the_service_scores_three_variants_against_the_fixed_champion(tmp_path, monkeypatch):
    run = service_run(tmp_path, monkeypatch)
    r, m = run["ctx"]._result, run["metrics"]
    assert r["variants"] == S7.VARIANTS == 3 and r["window"] == "development"
    assert set(m["t1"]) == set(S7.STRATEGIES) and m["bar"].startswith(H.BASELINE_LAYER)
    assert m["fetch_failed"] == [] and all(c["ok"] for c in m["coverage"]) and m["transactions"] > 1000
    assert set(m["nonzero_share"]) == set(S7.STRATEGIES) and 0 < m["nonzero_share"]["S7-NPR"] <= 1
    assert set(m["eligibility"]) == set(S7.STRATEGIES) and set(m["noise"]) == {"fresh", "slow"}
    db = sqlite3.connect(run["root"] / "services" / S7.SERVICE_ID / "service.db")
    try:
        verdicts = db.execute("SELECT variant, against FROM trial_verdicts WHERE run_id='run1'").fetchall()
        fetched = db.execute("SELECT COUNT(*) FROM s7_fetch WHERE status='ok'").fetchone()[0]
    finally:
        db.close()
    assert {v[0] for v in verdicts} == set(S7.STRATEGIES) and {v[1] for v in verdicts} == {H.BASELINE_LAYER}
    assert fetched == 32
    looks = sqlite3.connect(run["root"] / "looks.db")
    try:
        tables = {r[0] for r in looks.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "looks" not in tables or looks.execute("SELECT COUNT(*) FROM looks").fetchone()[0] == 0  # development takes no look
    finally:
        looks.close()


@pytest.mark.requirement(REQ)
def test_a_missing_quarter_stops_the_run_before_any_score_and_counts_nothing(tmp_path, monkeypatch):
    run = service_run(tmp_path, monkeypatch, missing=((2020, 3),))
    r = run["ctx"]._result
    assert r["variants"] == 0 and r["metrics"]["stopped"] == "fetch errors" and r["metrics"]["fetch_failed"] == ["2020Q3"]
    assert "placed_ciks" in run and run["placed_ciks"] == set()  # nothing was placed or scored
    assert not any("companyfacts" in u for u in run["fake"].calls)


# --- card, catalog, isolation ----------------------------------------------------------------------------------------------------
@pytest.mark.requirement(REQ)
def test_the_variant_count_equals_the_card_and_the_card_names_its_leak_tests():
    text = (ROOT / "docs" / "lab" / "cards" / "s7-insider.md").read_text()
    assert cards.check(text) == []
    f = cards.parse(text)
    assert int(f["variants"]) == S7.VARIANTS == 3 and f["family"] == S7.FAMILY
    assert all(v in f["change"] for v in S7.STRATEGIES)
    named = [w.rstrip(",.") for w in f["leak test"].split() if w.startswith("test_") and not w.endswith(".py")]
    assert len(named) == 8 and all(t in globals() for t in named), named
    assert REQ in f["notes"]


@pytest.mark.requirement(REQ)
def test_the_catalog_entry_fits_the_lab_caps_and_reads_the_development_window(tmp_path):
    d = catalog.definitions(tmp_path)[S7.SERVICE_ID]
    assert d["entry"] == S7.__name__ and d["kind"] == "experiment" and d["schedule"] == {"kind": "none"} and d["env"] == "nn"
    assert d["resources"]["threads"] <= Layout.DEFAULT_CONFIG["threads"] and d["resources"]["memory_mb"] <= Layout.DEFAULT_CONFIG["memory_mb"]
    assert d["config"].get("window", "development") == "development" and "spans" not in d["config"]
    assert CONTACT not in json.dumps(d) and "edgar_contact" not in d["config"]
    assert d["config"]["noise_runs"] == 200 and d["config"]["planted_ics"] == [0.05, 0.1, 0.3]


@pytest.mark.requirement(REQ)
def test_the_service_is_isolated_and_only_asks_sec():
    assert isolation.violations(S7.__name__) == []
    assert S7.TRANSPORT is None and S7.CLOCK is None
    assert S7.QUARTER_URL.startswith("https://www.sec.gov/") and "www.sec.gov" in edgar.HOSTS
    assert compare is not None
