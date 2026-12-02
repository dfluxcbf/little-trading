"""Every fixed company in the web app (REQ-000000047), the held companies against the fixed ones (REQ-000000048) and the
Lab's experimentation projects run by Claude through little-workshop (REQ-000000049)."""
import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from little_trading import holdings
from little_trading.data import SyntheticMarketData
from little_trading.horizons import spec_for
from little_trading.lab_projects import BRIEF, ProjectError, Projects
from little_trading.models import Bar
from little_trading.store import Store
from little_trading.web import Api, make_handler
from little_trading.webpage import PAGE
from http.server import ThreadingHTTPServer

DAY0 = datetime(2025, 1, 6, 20, 0, tzinfo=timezone.utc)


def bars(n, start=100.0, step=1.0, first=DAY0):
    out, day, price = [], first, start
    while len(out) < n:
        if day.weekday() < 5:
            out.append(Bar(day, price, price, price, price, 1e6))
            price += step
        day += timedelta(days=1)
    return out


def synthetic(n=320, seed=1, symbol="AAA"):
    raw = SyntheticMarketData(n_bars=n, seed=seed).get_bars(symbol, spec_for("week"))
    return [Bar(DAY0 + timedelta(days=i), b.open, b.high, b.low, b.close, b.volume) for i, b in enumerate(raw)]


@pytest.fixture
def store(tmp_path):
    s = Store(str(tmp_path / "data"))
    s.save_bars("AAA", bars(300, 100, 1.0))   # fixed and held, rising
    s.save_bars("BBB", bars(300, 200, -0.2))  # fixed, falling
    s.save_bars("NEW", bars(8, 50, 1.0, first=DAY0 + timedelta(days=400)))  # fixed, listed lately
    s.save_bars("HHH", bars(300, 10, 0.0))    # held only, flat
    s.save_bars("SPY", bars(300, 400, 0.5))
    last = s.bars("AAA")[-1].time
    for sym, price in (("AAA", 399.0), ("BBB", 140.2), ("HHH", 10.0)):
        s.add_decision({"ts": (last - timedelta(hours=2)).isoformat(), "round": 1, "symbol": sym, "price": price,
                        "action": "HOLD", "score": 0.0, "components": {}, "inputs": {}, "outcome": "held",
                        "detail": "", "software": "test"})
    s.set_meta("portfolio", {"starting": 10000, "cash": 1000, "currency": "SEK", "started": last.isoformat(),
                             "positions": {"AAA": {"qty": 2, "avg_price": 380.0, "cost": 8000.0, "buy_fee": 5,
                                                   "opened_day": "2025-12-01"},
                                           "HHH": {"qty": 10, "avg_price": 10.0, "cost": 1100.0, "buy_fee": 5,
                                                   "opened_day": "2025-12-01"}}})
    s.set_meta("usdsek", 10.0)
    s.set_meta("names", {"AAA": "Aaa Inc / Aaa Inc", "BBB": "Bbb Corporation / Bbb Corp"})
    yield s
    s.close()


FIXED = ["AAA", "BBB", "NEW"]


# --- REQ-000000047: every fixed company is shown, with why it has no decision ---------------------------------------
@pytest.mark.requirement("REQ-000000047")
def test_coverage_lists_every_fixed_company_and_why_one_has_no_decision(store):
    cov = holdings.coverage(store, FIXED, [*FIXED, "HHH"], ["AAA", "HHH"])
    by = {c["symbol"]: c for c in cov}
    assert [c["symbol"] for c in cov][:3] == FIXED and set(by) == {"AAA", "BBB", "NEW", "HHH"}
    assert by["AAA"]["fixed"] and by["AAA"]["held"] and by["AAA"]["decision"]["action"] == "HOLD" and by["AAA"]["why"] is None
    assert by["NEW"]["decision"] is None and by["NEW"]["sessions"] == 8 and "only 8 sessions" in by["NEW"]["why"]
    assert not by["HHH"]["fixed"] and by["HHH"]["held"]
    assert by["BBB"]["close"] == pytest.approx(200 - 0.2 * 299)
    assert by["AAA"]["name"] == "Aaa Inc" and by["BBB"]["name"] == "Bbb Corporation / Bbb Corp"


@pytest.mark.requirement("REQ-000000047")
def test_coverage_says_when_no_price_is_stored(store):
    cov = holdings.coverage(store, ["ZZZ"], ["ZZZ"], [])
    assert cov[0]["sessions"] == 0 and cov[0]["why"] == "no price stored yet"


# --- REQ-000000048: held companies against the fixed ones over a period ---------------------------------------------
@pytest.mark.requirement("REQ-000000048")
def test_compare_measures_each_company_and_group_over_the_period(store):
    pf = store.get_meta("portfolio")
    positions = [{"symbol": "AAA", "unrealised": 0.05, "gain": 100.0, "gain_share": 0.0125}]
    c = holdings.compare(store, FIXED, pf["positions"], "1m", pf["started"], positions)
    by = {r["symbol"]: r for r in c["rows"]}
    assert set(by) == {"AAA", "HHH", "BBB", "NEW"}
    aaa = by["AAA"]  # 21 sessions back: close 378, now 399
    assert aaa["held"] and aaa["fixed"] and aaa["sessions"] == 21 and not aaa["partial"]
    assert aaa["change"] == pytest.approx(399 / 378 - 1)
    assert aaa["position"]["gain"] == 100.0 and aaa["position"]["opened_day"] == "2025-12-01"
    assert by["HHH"]["held"] and not by["HHH"]["fixed"] and by["HHH"]["change"] == pytest.approx(0)
    assert by["BBB"]["position"] is None and by["BBB"]["change"] < 0 and by["BBB"]["drawdown"] < 0
    assert by["NEW"]["partial"] and by["NEW"]["sessions"] == 7  # less history than the period: from its first session
    assert by["NEW"]["series"][0][1] == 0 and len(aaa["series"]) == 22
    assert aaa["from"] == by["BBB"]["from"] == c["market"]["from"]  # one first session for every company and SPY
    s = c["summary"]
    assert s["held_n"] == 2 and s["fixed_n"] == 3
    assert s["held_mean"] == pytest.approx((aaa["change"] + 0) / 2)
    assert s["fixed_mean"] == pytest.approx((aaa["change"] + by["BBB"]["change"] + by["NEW"]["change"]) / 3)
    assert s["market"] == pytest.approx(c["market"]["change"]) and s["market"] > 0


@pytest.mark.requirement("REQ-000000048")
def test_compare_uses_the_latest_round_price_when_it_is_newer_than_the_stored_close(store):
    last = store.bars("AAA")[-1].time
    store.add_decision({"ts": (last + timedelta(days=1)).isoformat(), "round": 2, "symbol": "AAA", "price": 500.0,
                        "action": "HOLD", "score": 0.0, "components": {}, "inputs": {}, "outcome": "held", "detail": "",
                        "software": "test"})
    pf = store.get_meta("portfolio")
    c = holdings.compare(store, FIXED, pf["positions"], "1w", pf["started"])
    aaa = next(r for r in c["rows"] if r["symbol"] == "AAA")
    assert aaa["price"] == 500.0 and aaa["to"] == (last + timedelta(days=1)).date().isoformat()


@pytest.mark.requirement("REQ-000000048")
def test_compare_since_the_start_and_refuses_an_unknown_period(store):
    pf = store.get_meta("portfolio")
    c = holdings.compare(store, FIXED, pf["positions"], "start", pf["started"])
    aaa = next(r for r in c["rows"] if r["symbol"] == "AAA")
    assert aaa["from"] == pf["started"][:10] and aaa["sessions"] == 0
    assert holdings.compare(store, [], {}, "1y", None)["rows"] == []
    with pytest.raises(ValueError):
        holdings.compare(store, FIXED, {}, "2y", None)


# --- REQ-000000049: Lab projects run by Claude through little-workshop ----------------------------------------------
class FakeRunner:
    def __init__(self):
        self.started, self.listed, self.fail, self.runs_out = [], 0, None, []
        self.job = {"id": "job-1", "status": "running", "result": {"dispatched": True, "run_id": "run-1"}}

    def start(self, title, description):
        if self.fail:
            raise ProjectError(self.fail)
        self.started.append((title, description))
        return dict(self.job)

    def runs(self):
        self.listed += 1
        return self.runs_out


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


@pytest.fixture
def projects(tmp_path):
    return Projects(str(tmp_path / "data"), runner=FakeRunner(), clock=Clock())


@pytest.mark.requirement("REQ-000000049")
def test_a_project_is_created_edited_and_sent_to_claude_with_a_lab_brief(projects, tmp_path):
    p = projects.create("  Earnings drift  ", "Does post-earnings drift help the month book?")
    assert p["status"] == "draft" and p["title"] == "Earnings drift"
    assert (tmp_path / "data" / "lab" / "projects.db").exists()
    p = projects.update(p["id"], "Earnings drift", "Test post-earnings drift on the month book, 2005-2018.")
    p = projects.run(p["id"])
    assert p["status"] == "running" and p["run_id"] == "run-1" and p["job_id"] == "job-1"
    title, brief = projects.runner.started[0]
    assert title == "Lab project: Earnings drift"
    assert "Test post-earnings drift on the month book, 2005-2018." in brief
    assert "src/little_trading/lab/services/" in brief and "Never change the live engine" in brief
    assert "restricted" in brief and "holdout" in brief


@pytest.mark.requirement("REQ-000000049")
def test_a_project_cannot_change_or_run_twice_while_its_run_is_going(projects):
    p = projects.run(projects.create("A", "goals")["id"])
    for call in (lambda: projects.update(p["id"], "A", "new goals"), lambda: projects.run(p["id"]),
                 lambda: projects.delete(p["id"])):
        with pytest.raises(ProjectError):
            call()
    assert len(projects.runner.started) == 1


@pytest.mark.requirement("REQ-000000049")
def test_the_run_status_branch_and_summary_are_read_back_from_little_workshop(projects):
    projects.runner.job = {"id": "job-9", "status": "queued", "result": None}  # not dispatched yet: no run id
    p = projects.run(projects.create("A", "goals")["id"])
    assert p["status"] == "queued" and p["run_id"] is None
    projects.runner.runs_out = [{"id": "run-9", "job_id": "job-9", "status": "awaiting_finish",
                                 "branch": "feature/lab-a", "summary": "Built it.", "report": "## Change report"}]
    p = projects.list()[0]
    assert (p["status"], p["run_id"], p["branch"], p["summary"]) == ("awaiting_finish", "run-9", "feature/lab-a", "Built it.")
    assert p["runs"][0]["run_id"] == "run-9"
    projects.runner.runs_out[0]["status"] = "finished"
    projects.list()
    assert projects.runner.listed == 1  # read at most every REFRESH_SECONDS
    projects.clock.t = 60
    assert projects.list()[0]["status"] == "finished"
    projects.clock.t = 200
    projects.list()
    assert projects.runner.listed == 2  # nothing active: little-workshop is not asked
    projects.delete(p["id"])
    assert projects.list() == []


@pytest.mark.requirement("REQ-000000049")
def test_a_refused_run_and_bad_input_are_reported(projects):
    with pytest.raises(ProjectError):
        projects.create("", "goals")
    with pytest.raises(ProjectError):
        projects.create("t", "x" * 20_001)
    with pytest.raises(ProjectError):
        projects.run(999)
    p = projects.create("A", "goals")
    projects.runner.fail = "little-workshop could not be reached"
    with pytest.raises(ProjectError):
        projects.run(p["id"])
    p = projects.list()[0]
    assert p["status"] == "error" and "could not be reached" in p["error"]
    projects.runner.fail, projects.runner.job = None, {"id": "j", "status": "failed", "error": "policy refused"}
    with pytest.raises(ProjectError, match="policy refused"):
        projects.run(p["id"])
    assert projects.list()[0]["status"] == "error"


def test_the_brief_names_the_goals_and_project():
    text = BRIEF.format(title="T", id=3, goals="G")
    assert '"T" (project 3' in text and "\nG\n" in text


# --- the web app ----------------------------------------------------------------------------------------------------
@pytest.fixture
def web(store, tmp_path):
    server = SimpleNamespace(store=store, config=SimpleNamespace(symbols=FIXED),
                             watched=lambda: [*FIXED, "HHH"])
    api = Api(server, projects=Projects(store.directory, runner=FakeRunner(), clock=Clock()))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(api))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", api
    httpd.shutdown()


def post(url, body, headers=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-Little-Trading": "1", **(headers or {})})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


@pytest.mark.requirement("REQ-000000047")
@pytest.mark.requirement("REQ-000000048")
def test_web_api_serves_coverage_and_the_comparison(web):
    base, _ = web
    cov = json.loads(urllib.request.urlopen(base + "/api/coverage").read())
    assert [c["symbol"] for c in cov if c["fixed"]] == FIXED
    c = json.loads(urllib.request.urlopen(base + "/api/compare?period=3m").read())
    assert c["period"] == "3m" and {r["symbol"] for r in c["rows"]} == {"AAA", "BBB", "NEW", "HHH"}
    gain = next(r for r in c["rows"] if r["symbol"] == "AAA")["position"]["gain"]
    assert gain == pytest.approx(399 * 2 * 10 - 8000)  # the account's gain from the positions view, in SEK
    assert json.loads(urllib.request.urlopen(base + "/api/compare?period=bad").read())["period"] == "1m"
    assert "Holdings vs fixed" in PAGE and "Fixed companies" in PAGE and "No decision: " in PAGE


@pytest.mark.requirement("REQ-000000049")
def test_web_app_creates_and_runs_projects_only_from_its_own_page(web):
    base, api = web
    code, p = post(base + "/api/lab_projects/create", {"title": "A", "goals": "find out"})
    assert code == 200 and p["status"] == "draft"
    assert post(base + "/api/lab_projects/create", {"title": "", "goals": "x"})[0] == 400
    req = urllib.request.Request(base + "/api/lab_projects/create", data=b'{"title": "x", "goals": "y"}', method="POST")
    with pytest.raises(urllib.error.HTTPError) as no_header:
        urllib.request.urlopen(req)
    assert no_header.value.code == 403
    assert post(base + "/api/lab_projects/create", {"title": "x", "goals": "y"}, {"Origin": "https://evil.example"})[0] == 403
    assert post(base + "/api/nothing", {})[0] == 404
    code, p = post(base + "/api/lab_projects/run", {"id": p["id"]})
    assert code == 200 and p["status"] == "running"
    listed = json.loads(urllib.request.urlopen(base + "/api/lab_projects").read())["projects"]
    assert [x["title"] for x in listed] == ["A"]
    assert api.store.query("SELECT message FROM events WHERE kind = 'lab'")[0]["message"].startswith("lab project")
    assert post(base + "/api/lab_projects/delete", {"id": p["id"]})[0] == 400  # its run is going
    assert "data-labsub" in PAGE and "Ask Claude to implement" in PAGE
