"""Lab project FixedAgressive (REQ-000000050): the forward paper book that trades only the fixed list and scores every
company, its settings, the supervisor command that changes them, and the project's own tab in Lab."""
from __future__ import annotations

import json
import sqlite3
import threading
import urllib.request
from datetime import timedelta
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from little_trading.lab import cards, fixed_aggressive as FA
from little_trading.lab.service import catalog, isolation, settings
from little_trading.lab.service.layout import Layout
from little_trading.lab.service.supervisor import Supervisor
from little_trading.lab.services import fixed_aggressive as BOOK
from little_trading.lab_projects import ProjectError, Projects, services_of
from little_trading.web import Api, make_handler
from little_trading.webpage import PAGE

from test_holdings_projects import Clock, FakeRunner, post, store  # noqa: F401 - the store fixture
from test_lab_service import add_day, ctx_for, make_live_db

REQ = "REQ-000000050"
ROOT = Path(__file__).resolve().parents[2]
FIXED = [f"S{i}" for i in range(6)]
SCHEMA = catalog.FIXED_AGGRESSIVE_SETTINGS


# --- the rule --------------------------------------------------------------------------------------------------------
@pytest.mark.requirement(REQ)
def test_it_sells_the_weakest_holding_and_buys_the_best_fixed_company_not_held():
    scores = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0, "E": 5.0, "F": 6.0, "OUT": 99.0}
    sell, buy = FA.plan_day(scores, "ABCDEF", ["A", "C", "D", "E"], k=4)
    assert sell == ["A"] and buy == ["F"]  # OUT scores best but is not on the fixed list: never bought
    sell, buy = FA.plan_day(scores, "ABCDEF", [], k=4)
    assert sell == [] and buy == ["F", "E", "D", "C"]  # an empty book fills its places from the top


@pytest.mark.requirement(REQ)
def test_the_number_of_holdings_is_a_setting_and_four_by_default():
    assert SCHEMA["holdings"]["default"] == 4 and catalog.definitions(Path("/nowhere"))["fixed-aggressive"]["config"]["holdings"] == 4
    scores = {s: float(i) for i, s in enumerate("ABCDEF")}
    sell, buy = FA.plan_day(scores, "ABCDEF", [], k=2)
    assert buy == ["F", "E"]
    sell, buy = FA.plan_day(scores, "ABCDEF", ["B", "C", "D", "E"], k=2)  # the setting went down: the weakest extras go
    assert set(sell) == {"B", "C", "D"} and buy == ["F"]


@pytest.mark.requirement(REQ)
def test_it_sells_every_day_unless_told_to_swap_only_for_a_better_company():
    scores = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0, "E": 5.0, "F": 0.5}
    held = ["B", "C", "D", "E"]
    sell, buy = FA.plan_day(scores, "ABCDEF", held, k=4, forced=True)
    assert sell == ["B"] and buy == ["A"]  # at least one sale a day, never buying back what it sells
    assert FA.plan_day(scores, "ABCDEF", held, k=4, forced=False) == ([], [])
    sell, buy = FA.plan_day(scores, "ABCDEF", held, k=4, swaps=2, forced=True)
    assert sell == ["B", "C"] and buy == ["A", "F"]


@pytest.mark.requirement(REQ)
def test_a_holding_without_a_score_or_off_the_list_is_sold_and_nothing_owned_is_bought_again():
    scores = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}
    sell, buy = FA.plan_day(scores, "ABCD", ["A", "Z"], k=2)
    assert "Z" in sell and "A" in sell and set(buy) <= {"B", "C", "D"} and "A" not in buy
    sell, buy = FA.plan_day(scores, "ABCD", ["A", "B", "C", "D"], k=4)  # every fixed company is held: nothing to swap to
    assert (sell, buy) == ([], [])


@pytest.mark.requirement(REQ)
def test_outsiders_scored_above_a_fixed_company_are_suggested_in_its_place():
    scores = {"A": 1.0, "B": 2.0, "C": 3.0, "X": 2.5, "Y": 4.0, "Z": 0.1}
    sug = FA.suggestions(scores, "ABC", n=5)
    assert [(s["add"], s["drop"]) for s in sug] == [("Y", "A"), ("X", "B")]  # Z scores below every fixed company
    assert FA.suggestions(scores, "ABC", n=1)[0]["edge"] == pytest.approx(3.0)
    assert FA.suggestions(scores, "ABC", n=0) == []


# --- settings --------------------------------------------------------------------------------------------------------
@pytest.mark.requirement(REQ)
def test_settings_are_checked_against_the_schema():
    assert settings.validate(SCHEMA, {"holdings": "3", "forced": "off", "model": "momentum"}) == \
        {"holdings": 3, "forced": False, "model": "momentum"}
    for bad in ({"holdings": 0}, {"holdings": 2.5}, {"model": "magic"}, {"nope": 1}, {"account": "x"},
                {"swaps_per_day": 5}):
        with pytest.raises(settings.SettingsError):
            settings.validate(SCHEMA, bad)
    assert settings.validate(SCHEMA, {"swaps_per_day": 5}, {"holdings": 6}) == {"swaps_per_day": 5}
    form = {f["key"]: f["value"] for f in settings.form(SCHEMA, {"holdings": 6})}
    assert form["holdings"] == 6 and form["forced"] is True


@pytest.mark.requirement(REQ)
def test_the_supervisor_changes_only_declared_settings(tmp_path):
    sup = Supervisor(Layout(str(tmp_path / "data")), allow_any_entry=True)
    try:
        d = catalog.definitions(sup.layout.data_dir)["fixed-aggressive"]
        sup.reg.add_service({"id": "fixed-aggressive", "title": "t", "hypothesis": "h", "kind": "scorer", "entry": d["entry"],
                             "config": d["config"], "env": "stdlib", "schedule": d["schedule"], "resources": d["resources"]})
        r = sup.handle("service.configure", {"id": "fixed-aggressive", "config": {"holdings": 6, "forced": False}})
        assert r["ok"] and r["changed"] == {"holdings": 6, "forced": False}
        cfg = sup.reg.service("fixed-aggressive")["config"]
        assert cfg["holdings"] == 6 and cfg["forced"] is False and cfg["trees_params"] == d["config"]["trees_params"]
        assert not sup.handle("service.configure", {"id": "fixed-aggressive", "config": {"holdings": 99}})["ok"]
        assert not sup.handle("service.configure", {"id": "fixed-aggressive", "config": {"entry": "x"}})["ok"]
        sup.reg.add_service({"id": "other", "title": "t", "hypothesis": "h", "kind": "job", "entry": "x", "config": {},
                             "env": "stdlib", "schedule": {"kind": "none"}, "resources": {}})
        assert "no settings" in sup.handle("service.configure", {"id": "other", "config": {}})["error"]
        assert any("settings: holdings=6" in e["message"] for e in sup.reg.events())
    finally:
        sup.reg.close()


# --- the forward book ------------------------------------------------------------------------------------------------
class FakeModel:
    """Scores by the 20-session return and records what it was fitted on."""
    horizon = 5

    def __init__(self):
        self.fit_end = None

    def fit(self, panel, train_end):
        self.fit_end = train_end

    def predict(self, panel, idx):
        return panel.features["ret_20"][idx]


@pytest.fixture
def book(tmp_path):
    live = tmp_path / "live.db"
    days = make_live_db(live, T=200, N=10)
    from little_trading.lab.services import snapshot
    snap = lambda run: snapshot.run(ctx_for(tmp_path / "lab", "snapshot", {"source": str(live), "keep": 3}, run))  # noqa: E731
    snap("s1")
    return SimpleNamespace(root=tmp_path / "lab", live=live, days=days, snap=snap)


def cfg(**kw):
    return {**catalog.definitions(Path("/nowhere"))["fixed-aggressive"]["config"], "symbols": FIXED, "model": "trees", **kw}


@pytest.mark.requirement(REQ)
def test_a_decision_uses_no_session_after_it(book):
    model = FakeModel()
    ctx = ctx_for(book.root, "fixed-aggressive", cfg(), "r1")
    BOOK.run(ctx, make=lambda name, c: model)
    last = len(book.days) - 1
    assert model.fit_end is not None and model.fit_end + model.horizon < last  # labels known before the scored session
    db = sqlite3.connect(book.root / "services" / "fixed-aggressive" / "service.db")
    assert db.execute("SELECT MAX(asof) FROM book_scores").fetchone()[0] == book.days[-1].isoformat()


@pytest.mark.requirement(REQ)
def test_the_book_scores_every_company_trades_only_the_fixed_list_and_fills_at_the_next_open(book):
    model = FakeModel()
    run = lambda rid, **kw: BOOK.run(ctx_for(book.root, "fixed-aggressive", cfg(account=1_000_000, **kw), rid),  # noqa: E731
                                     make=lambda n, c: model)
    run("r1")
    db = sqlite3.connect(book.root / "services" / "fixed-aggressive" / "service.db")
    scored = {r[0]: r[1] for r in db.execute("SELECT symbol, fixed FROM book_scores")}
    assert set(scored) == {f"S{i}" for i in range(10)} and "LAZR" not in scored  # every company read, restricted ones not
    pending = db.execute("SELECT side, symbol FROM book_orders WHERE filled IS NULL").fetchall()
    assert len(pending) == 4 and {s for _, s in pending} <= set(FIXED) and {side for side, _ in pending} == {"BUY"}
    sug = db.execute("SELECT add_symbol, drop_symbol FROM book_suggestions").fetchall()
    assert all(a not in FIXED and d in FIXED for a, d in sug)
    with pytest.raises(Exception, match="already decided"):
        run("r1b")

    nxt = book.days[-1] + timedelta(days=3 if book.days[-1].weekday() == 4 else 1)
    add_day(book.live, nxt)
    book.snap("s2")
    run("r2")
    fills = db.execute("SELECT filled, symbol, side, qty, price FROM book_orders WHERE filled = ?", (nxt.isoformat(),)).fetchall()
    assert len(fills) == 4 and all(f[3] > 0 for f in fills)
    live = sqlite3.connect(book.live)
    for _, sym, _, _, price in fills:  # filled at that session's open
        assert price == pytest.approx(live.execute("SELECT open FROM prices WHERE symbol=? AND day=?", (sym, nxt.isoformat())).fetchone()[0])
    state = json.loads(db.execute("SELECT value FROM book_state WHERE key='book'").fetchone()[0])
    assert len(state["positions"]) == 4 and 0 <= state["cash"] < 0.01 * 1_000_000
    eq = db.execute("SELECT equity FROM book_equity ORDER BY day").fetchall()
    assert len(eq) == 2 and eq[0][0] == pytest.approx(1_000_000)
    nxt_orders = db.execute("SELECT side, symbol FROM book_orders WHERE filled IS NULL").fetchall()
    sells = [s for side, s in nxt_orders if side == "SELL"]
    buys = [s for side, s in nxt_orders if side == "BUY"]
    assert len(sells) >= 1 and set(sells) <= set(state["positions"]) and not set(buys) & set(state["positions"])

    v = BOOK.view(sqlite3.connect(f"file:{book.root / 'services' / 'fixed-aggressive' / 'service.db'}?mode=ro", uri=True))
    labels = {s["label"]: s["value"] for s in v["stats"]}
    assert labels["Sessions decided"] == 2 and labels["Equity (SEK)"] == pytest.approx(eq[-1][0])
    titles = [s["title"] for s in v["sections"]]
    assert titles[:3] == ["Holdings", "Orders for the next open", "Swap suggestions"]
    assert len(v["sections"][0]["rows"]) == 4 and {x["name"] for x in v["series"]} >= {"book", "SPY"}


@pytest.mark.requirement(REQ)
def test_a_new_starting_cash_starts_a_new_book_and_keeps_the_old_one(book):
    model = FakeModel()
    BOOK.run(ctx_for(book.root, "fixed-aggressive", cfg(), "r1"), make=lambda n, c: model)
    nxt = book.days[-1] + timedelta(days=3 if book.days[-1].weekday() == 4 else 1)
    add_day(book.live, nxt)
    book.snap("s2")
    BOOK.run(ctx_for(book.root, "fixed-aggressive", cfg(account=50_000, holdings=2), "r2"), make=lambda n, c: model)
    db = sqlite3.connect(book.root / "services" / "fixed-aggressive" / "service.db")
    state = json.loads(db.execute("SELECT value FROM book_state WHERE key='book'").fetchone()[0])
    assert state["id"] == 2 and state["cash"] == 50_000 and state["positions"] == {}
    assert db.execute("SELECT COUNT(*) FROM book_orders WHERE book=1 AND filled='cancelled'").fetchone()[0] == 4
    assert db.execute("SELECT COUNT(*) FROM book_orders WHERE book=2 AND filled IS NULL AND side='BUY'").fetchone()[0] == 2


@pytest.mark.requirement(REQ)
def test_it_is_a_scheduled_scorer_isolated_from_the_trading_code_with_a_complete_card(tmp_path):
    d = catalog.definitions(tmp_path)["fixed-aggressive"]
    assert d["kind"] == "scorer" and d["schedule"]["kind"] == "daily_after_close" and d["settings"] is SCHEMA
    assert d["project"] == "FixedAgressive" == catalog.definitions(tmp_path)["fixed-aggressive-backtest"]["project"]
    assert isolation.violations(BOOK.__name__) == []
    text = (ROOT / "docs" / "lab" / "cards" / "fixed-aggressive.md").read_text()
    assert cards.check(text) == [] and cards.parse(text)["leak test"].split("::")[-1] in globals()


@pytest.mark.requirement(REQ)
def test_the_tab_reads_the_view_with_the_standard_library_only(tmp_path):
    """The web app imports the module the catalog entry names in `view`; the live server's environment has no numpy."""
    import os
    import subprocess
    import sys
    entry = catalog.definitions(tmp_path)["fixed-aggressive"]["view"]
    assert entry == "little_trading.lab.services.fixed_aggressive_view" and BOOK.view.__module__ == entry
    code = (f"import sys, {entry} as m; assert callable(m.view); "
            "assert not {'numpy', 'torch', 'sklearn'} & set(sys.modules), sorted(sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert out.returncode == 0, out.stderr


# --- the project's tab -----------------------------------------------------------------------------------------------
class FakeLab:
    def __init__(self):
        self.calls, self.reply = [], {"ok": True}

    def __call__(self, layout, cmd, args):
        self.calls.append((cmd, args))
        return dict(self.reply)


@pytest.fixture
def projects(tmp_path):
    p = Projects(str(tmp_path / "data"), runner=FakeRunner(), clock=Clock(), lab_request=FakeLab())
    return p


@pytest.mark.requirement(REQ)
def test_an_implemented_project_lists_its_services_from_the_catalog_and_its_report(projects):
    defs = projects.definitions()
    assert services_of({"title": "FixedAgressive"}, defs) == ["fixed-aggressive", "fixed-aggressive-backtest"]
    assert services_of({"title": "Other", "report": "run `little-trading lab service create h-t5-recency --catalog`"},
                       defs) == ["h-t5-recency"]
    assert services_of({"title": "Other", "report": "lab service create not-in-catalog"}, defs) == []
    p = projects.create("FixedAgressive", "goals")
    assert projects.list()[0]["services"] == ["fixed-aggressive", "fixed-aggressive-backtest"]
    tab = projects.tab(p["id"])
    s = tab["services"][0]
    assert s["id"] == "fixed-aggressive" and not s["registered"] and s["runs"] == []
    assert {f["key"]: f["value"] for f in s["settings"]}["holdings"] == 4
    assert tab["lab"]["state"] == "not created"


@pytest.mark.requirement(REQ)
def test_the_tab_starts_stops_and_configures_only_its_own_services(projects):
    p = projects.create("FixedAgressive", "goals")
    projects.service(p["id"], "fixed-aggressive", "settings", {"holdings": "5", "forced": False})
    assert projects.lab_request.calls[-1] == ("service.configure", {"id": "fixed-aggressive",
                                                                     "config": {"holdings": 5, "forced": False}})
    projects.service(p["id"], "fixed-aggressive", "create")
    assert [c[0] for c in projects.lab_request.calls[-2:]] == ["service.create", "service.start"]
    assert projects.lab_request.calls[-2][1] == {"id": "fixed-aggressive", "catalog_entry": True}
    projects.service(p["id"], "fixed-aggressive", "stop")
    assert projects.lab_request.calls[-1] == ("service.stop", {"id": "fixed-aggressive"})
    for bad in (("shadow-champion", "start", None), ("fixed-aggressive", "delete", None),
                ("fixed-aggressive", "settings", {"holdings": 0})):
        with pytest.raises(ProjectError):
            projects.service(p["id"], *bad)
    projects.lab_request.reply = {"ok": False, "error": "no room"}
    with pytest.raises(ProjectError, match="no room"):
        projects.service(p["id"], "fixed-aggressive", "start")


@pytest.mark.requirement(REQ)
def test_the_web_app_serves_the_tab_and_its_actions(store, tmp_path):  # noqa: F811 - the fixture
    server = SimpleNamespace(store=store, config=SimpleNamespace(symbols=FIXED), watched=lambda: FIXED)
    lab = FakeLab()
    api = Api(server, projects=Projects(store.directory, runner=FakeRunner(), clock=Clock(), lab_request=lab))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(api))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        code, p = post(base + "/api/lab_projects/create", {"title": "FixedAgressive", "goals": "g"})
        tab = json.loads(urllib.request.urlopen(base + f"/api/lab_project?id={p['id']}").read())
        assert [s["id"] for s in tab["services"]] == ["fixed-aggressive", "fixed-aggressive-backtest"]
        code, out = post(base + "/api/lab_projects/service", {"id": p["id"], "service": "fixed-aggressive",
                                                               "action": "settings", "values": {"holdings": 3}})
        assert code == 200 and lab.calls[-1][1]["config"] == {"holdings": 3}
        assert post(base + "/api/lab_projects/service", {"id": p["id"], "service": "fixed-aggressive", "action": "settings",
                                                          "values": {"holdings": 40}})[0] == 400
        assert post(base + "/api/lab_projects/service", {"id": p["id"], "service": "snapshot", "action": "start"})[0] == 400
        assert store.query("SELECT message FROM events WHERE kind='lab'")[0]["message"].endswith("settings fixed-aggressive")
    finally:
        httpd.shutdown()
    assert "labProjectTab" in PAGE and "data-svc-action" in PAGE and "Save settings" in PAGE
