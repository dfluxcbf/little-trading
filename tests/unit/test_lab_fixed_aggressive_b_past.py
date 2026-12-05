"""Lab project FixedAgressiveBPast (REQ-000000051): the daily swap replayed from a past date on every company."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from little_trading.lab.service import catalog
from little_trading.lab.services import fixed_aggressive_b_past as PAST
from little_trading.lab_projects import services_of

from test_lab_fixed_aggressive import FakeModel
from test_lab_service import ctx_for, make_live_db

REQ = "REQ-000000051"


@pytest.fixture
def snap(tmp_path):
    live = tmp_path / "live.db"
    days = make_live_db(live, T=200, N=10)
    from little_trading.lab.services import snapshot
    snapshot.run(ctx_for(tmp_path / "lab", "snapshot", {"source": str(live), "keep": 3}, "s1"))
    return SimpleNamespace(root=tmp_path / "lab", days=days)


def cfg(start, **kw):
    return {**catalog.definitions(Path("/nowhere"))["fixed-aggressive-b-past"]["config"], "start": start.isoformat(), **kw}


@pytest.mark.requirement(REQ)
def test_the_catalog_entry_has_no_fixed_list_no_schedule_and_the_projects_title():
    d = catalog.definitions(Path("/nowhere"))["fixed-aggressive-b-past"]
    assert d["project"] == "FixedAgressiveBPast" and d["schedule"] == {"kind": "none"} and "symbols" not in d["config"]
    assert d["config"]["account"] == 10000 and d["config"]["start"] == "2025-01-01"
    assert services_of({"title": "FixedAgressiveBPast"}, {"fixed-aggressive-b-past": d, "fixed-aggressive": {"project": "FixedAgressive"}}) \
        == ["fixed-aggressive-b-past"]


def saved_models(skill=0.02):
    from little_trading import features as F
    from little_trading.lab.saved_models import Logistic as SavedLogistic, Saved, SavedModels
    w = [0.0] * len(F.NAMES)
    w[F.NAMES.index("ret_20")] = 1.0
    lg = SavedLogistic({"weights": w, "bias": 0.0, "mean": [0.0] * len(w), "scale": [0.05] * len(w)})
    return SavedModels({"price-logistic": Saved("price-logistic", lg, 1.0, {"skill": skill, "base_rate": 0.5}, "price")}, "t")


@pytest.mark.requirement(REQ)
def test_the_replay_uses_the_saved_models_starts_on_the_date_and_keeps_cash_back(snap):
    start = snap.days[100]
    PAST.run(ctx_for(snap.root, "fixed-aggressive-b-past", cfg(start, account=1_000_000), "r1"), models=saved_models())
    db = sqlite3.connect(snap.root / "services" / "fixed-aggressive-b-past" / "service.db")
    book = json.loads(db.execute("SELECT value FROM book_state WHERE key='book'").fetchone()[0])
    assert book["started"] == snap.days[99].isoformat()
    first = db.execute("SELECT MIN(filled) FROM book_orders WHERE filled != 'cancelled'").fetchone()[0]
    assert first == start.isoformat()  # decided at the close before the start, filled at the start's open
    assert db.execute("SELECT COUNT(DISTINCT symbol) FROM book_orders WHERE side='BUY' AND filled != 'cancelled'").fetchone()[0] > 4
    for cash, equity in db.execute("SELECT cash, equity FROM book_equity"):  # the reserve is never spent
        assert cash >= 0.099 * equity or cash >= equity - 1  # the first session is all cash
    assert min(len(json.loads(h)) for (h,) in db.execute("SELECT holdings FROM book_equity WHERE day > ?", (snap.days[102].isoformat(),))) >= 2
    PAST.run(ctx_for(snap.root, "fixed-aggressive-b-past", cfg(start, account=1_000_000), "r2"), models=saved_models())
    assert db.execute("SELECT COUNT(DISTINCT run_id) FROM book_runs").fetchone()[0] == 1  # a run replaces the last replay


@pytest.mark.requirement(REQ)
def test_a_score_uses_no_session_after_it(snap):
    from little_trading.lab.panel import Panel
    panel = Panel.from_db(str(snap.root / "snapshots" / (snap.root / "snapshots" / "CURRENT").read_text().strip() / "prices.db"), min_bars=70)
    t = 120
    now = PAST.Scorer(saved_models(), panel).score(t)
    panel.close[t + 1:] *= 3.0  # a different future
    panel.open[t + 1:] *= 3.0
    assert now and now == PAST.Scorer(saved_models(), panel).score(t)


@pytest.mark.requirement(REQ)
def test_money_is_split_by_expected_growth_and_a_plan_that_overspends_is_refused():
    w = PAST.weights_for([0.6, 0.2, 0.2])
    assert sum(w) == pytest.approx(1) and w[0] > w[1] == w[2] and min(w) >= 0.5 / 3 / 1.01
    assert PAST.weights_for([-1, -2]) == pytest.approx([0.5, 0.5]) and PAST.weights_for([]) == []
    plan = {"buy": [{"symbol": "A", "budget": 600}, {"symbol": "B", "budget": 600}], "spendable": 900, "equity": 1000,
            "reserve": 100, "cap": 700, "sell": [], "min_holdings": 2}
    assert "the budgets exceed the spendable cash" in PAST.approve(plan, [])
    plan = {**plan, "buy": [{"symbol": "A", "budget": 450}, {"symbol": "B", "budget": 450}]}
    assert PAST.approve(plan, []) == []
    assert PAST.approve({**plan, "buy": plan["buy"][:1]}, []) != []  # one company only


@pytest.mark.requirement(REQ)
def test_a_plan_is_adapted_when_a_company_cannot_be_bought(snap):
    from little_trading.lab.panel import Panel
    from little_trading import broker
    path = snap.root / "snapshots" / (snap.root / "snapshots" / "CURRENT").read_text().strip() / "prices.db"
    panel = Panel.from_db(str(path), min_bars=70)
    t = 100
    db = sqlite3.connect(":memory:")
    db.executescript(PAST.SCHEMA)
    book = {"id": 1, "broker": "avanza-mini", "cash": 1_000_000.0, "positions": {}, "account": 1_000_000.0}
    j = panel.symbols.index("S1")
    panel.open[t + 1, j] = 1e9  # a share no budget can buy
    plan = {"asof": panel.dates[t].isoformat(), "sell": [], "reserve_frac": 0.1, "max_position": 0.5, "min_holdings": 2,
            "buy": [{"symbol": s, "score": 1.0, "weight": 1 / 3, "budget": 300_000} for s in ("S1", "S2", "S3")], "spares": ["S4", "S5"]}
    db.execute("INSERT INTO book_plans VALUES (1, ?, 'approved', ?, NULL)", (plan["asof"], json.dumps(plan)))
    for s in ("S1", "S2", "S3"):
        db.execute("INSERT INTO book_orders (book, decided, symbol, side, score) VALUES (1, ?, ?, 'BUY', 1.0)", (plan["asof"], s))
    PAST.execute(db, book, panel, t + 1)
    assert "S1" not in book["positions"] and "S4" in book["positions"] and len(book["positions"]) == 3  # the spare took its place
    status, out = db.execute("SELECT status, outcome FROM book_plans").fetchone()
    assert status == "adapted" and any("S4 replaces S1" in n for n in json.loads(out)["notes"])
    assert book["cash"] >= 0.1 * 1_000_000 - 1  # the reserve survived the execution


@pytest.mark.requirement(REQ)
def test_the_saved_models_on_disk_predict_as_the_engine_models_do(tmp_path):
    import json as _json
    from little_trading import features as F
    from little_trading.learners import Calibrated, Logistic, TechnicalRule
    from little_trading.lab import saved_models
    inner = Logistic(F.NAMES, [0.3] * len(F.NAMES), 0.1, [0.0] * len(F.NAMES), [0.1] * len(F.NAMES))
    cal = Calibrated(inner, Logistic(["logit"], [0.8], -0.1))
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "current.json").write_text(_json.dumps({"trained_at": "t", "models": {
        n: {"model": m.to_json(), "weight": 1.0, "metrics": {}, "group": "price", "details": {}}
        for n, m in {"price-logistic": cal, "technical": TechnicalRule(), "pattern-knn": TechnicalRule()}.items()}}))
    loaded = saved_models.load(str(tmp_path))
    x = [0.1 * i for i in range(len(F.NAMES))]
    assert loaded.models["price-logistic"].model.predict(x) == pytest.approx(cal.predict(x))
    assert loaded.models["technical"].model.predict([0.2, -0.1, 0.3]) == pytest.approx(TechnicalRule().predict([0.2, -0.1, 0.3]))
    assert saved_models.load(str(tmp_path / "none")) is None


@pytest.mark.requirement(REQ)
def test_the_start_class_is_free_until_500_orders_in_12_months_or_50000_sek_and_then_mini_for_good():
    from little_trading import broker
    db = sqlite3.connect(":memory:")
    db.executescript(PAST.SCHEMA)
    book = {"id": 1, "broker": "avanza-start-se"}
    start = broker.get("avanza-start-se")
    assert start.buy(10, 250.0, 1.0)["fee"] == 0.0 and broker.get("avanza-mini-se").buy(10, 250.0, 1.0)["fee"] == pytest.approx(6.25)
    for i in range(499):  # 499 orders filled in the last 12 months
        db.execute("INSERT INTO book_orders (book, decided, symbol, side, filled) VALUES (1, 'x', ?, 'BUY', '2026-06-01')", (f"S{i}",))
    bk, why = PAST.order_broker(db, book, "2026-06-10", 1, 20_000.0)
    assert bk.name == "avanza-start-se" and why == ""
    bk, why = PAST.order_broker(db, book, "2026-06-10", 2, 20_000.0)  # the plan would be the 501st order
    assert bk.name == "avanza-mini-se" and "500 orders" in why
    assert PAST.order_broker(db, book, "2030-01-01", 1, 20_000.0)[0].name == "avanza-mini-se"  # never back to Start
    assert PAST.order_broker(db, {"id": 2, "broker": "avanza-start-se"}, "2026-06-10", 1, 50_000.0)[0].name == "avanza-mini-se"
    assert PAST.order_broker(db, {"id": 3, "broker": "avanza-mini"}, "2026-06-10", 1, 1.0)[0].name == "avanza-mini"


@pytest.mark.requirement(REQ)
def test_the_replay_reads_the_price_file_it_is_given_and_never_a_restricted_company(snap, tmp_path):
    import shutil
    path = tmp_path / "other.db"
    shutil.copy(next((snap.root / "snapshots").glob("*/prices.db")), path)
    path.chmod(0o600)  # the snapshot is read-only
    con = sqlite3.connect(path)
    con.execute("UPDATE prices SET symbol='ERIC-B.ST' WHERE symbol='S3'")  # a Stockholm name in a file of its own
    con.commit()
    con.close()
    PAST.run(ctx_for(snap.root, "fixed-aggressive-b-past", cfg(snap.days[100], account=1_000_000, prices_path=str(path),
                                                              broker="avanza-start-se"), "r1"), models=saved_models())
    db = sqlite3.connect(snap.root / "services" / "fixed-aggressive-b-past" / "service.db")
    assert db.execute("SELECT COUNT(*) FROM book_scores WHERE symbol='ERIC-B.ST'").fetchone()[0] > 0
    notes = [o for (o,) in db.execute("SELECT outcome FROM book_plans WHERE outcome LIKE '%Start class ends%'")]
    assert len(notes) == 1 and "savings over 50,000 SEK" in notes[0]  # 1,000,000 SEK is Mini from the first order
