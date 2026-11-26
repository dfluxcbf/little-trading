"""The focus strategy: never SPY, a few strong companies, a minimum of them fixed."""
from datetime import datetime, timedelta, timezone

import pytest

from little_trading import restricted, universe
from little_trading.engine import FOCUS, Trader, TraderConfig, momentum_of
from little_trading.horizons import spec_for
from little_trading.models import Bar
from little_trading.store import Store

NOW = datetime(2026, 11, 25, 16, 0, tzinfo=timezone.utc)
REQ = "REQ-000000045"


def bars(growth, price=50.0, n=200, now=NOW):
    out = []
    for i in range(n):
        close = price * (1 + growth) ** (i - n + 1)
        out.append(Bar(now - timedelta(days=n - 1 - i), close, close, close, close, 1e6))
    return out


def trader(tmp_path, fixed=("F1", "F2", "F3", "F4")):
    config = TraderConfig(starting=20_000, broker="avanza-mini", strategy=FOCUS, fixed=fixed)
    return Trader(Store(str(tmp_path), echo=False), spec_for("week"), config, restricted.Restrictions())


def history(growths, now=NOW):
    return {s: bars(g, now=now) for s, g in growths.items()}


GROWTH = {"F1": 0.001, "F2": 0.002, "F3": 0.0005, "F4": -0.001, "P1": 0.006, "P2": 0.005, "P3": 0.004, "SPY": 0.01}


def held(t):
    return {p["book"]: s for s, p in t.portfolio["positions"].items()}


@pytest.mark.requirement(REQ)
def test_one_company_per_book_three_fixed_and_never_spy(tmp_path):
    t = trader(tmp_path)
    t.round(history(GROWTH), bars(0.01), NOW, 10.0)
    assert held(t) == {"month": "F2", "year": "F1", "week": "F3", "month-any": "P1"}
    assert t.portfolio["cash"] >= 0


@pytest.mark.requirement(REQ)
def test_a_fall_from_the_high_sells_on_the_daily_close(tmp_path):
    t = trader(tmp_path)
    t.round(history(GROWTH), bars(0.01), NOW, 10.0)
    later = NOW + timedelta(days=2)
    h = history(GROWTH, later)
    year = h["F1"]
    low = year[-2].close * 0.6
    h["F1"] = [*year[:-2], Bar(year[-2].time, low, low, low, low, 1e6), Bar(later, low, low, low, low, 1e6)]
    t.round(h, bars(0.01, now=later), later, 10.0)
    assert "F1" not in t.portfolio["positions"]
    assert set(held(t)) == {"month", "year", "week", "month-any"}  # the empty book bought again


@pytest.mark.requirement(REQ)
def test_each_book_sells_at_its_longest_hold(tmp_path):
    t = trader(tmp_path)
    t.round(history(GROWTH), bars(0.01), NOW, 10.0)
    later = NOW + timedelta(days=30)  # past the week book's 20 sessions only
    t.round(history(GROWTH, later), bars(0.01, now=later), later, 10.0)
    sells = [r["symbol"] for r in t.store.query("SELECT symbol FROM trades WHERE side = 'SELL'")]
    assert sells == ["F3"]


@pytest.mark.requirement(REQ)
def test_a_share_too_dear_for_its_slot_is_passed_over(tmp_path):
    t = trader(tmp_path)
    h = history(GROWTH)
    h["F2"] = bars(0.002, price=2_000.0)
    t.round(h, bars(0.01), NOW, 10.0)
    assert "F2" not in t.portfolio["positions"] and held(t)["month"] == "F1"


@pytest.mark.requirement(REQ)
def test_the_day_book_buys_a_sharp_fall_with_leftover_cash_and_sells_next_session(tmp_path):
    t = trader(tmp_path)
    h = history(GROWTH)
    dip = bars(0.004, n=260)
    low = dip[-3].close * 0.85
    h["D1"] = [*dip[:-2], Bar(dip[-2].time, low, low, low, low, 1e6), Bar(NOW, low, low, low, low, 1e6)]
    t.round(h, bars(0.01), NOW, 10.0)
    assert held(t)["day"] == "D1" and len(held(t)) == 5 and t.portfolio["cash"] >= 0
    later = NOW + timedelta(days=1)
    h2 = {s: [*b, Bar(later, b[-1].close, b[-1].close, b[-1].close, b[-1].close, 1e6)] for s, b in h.items()}
    t.round(h2, bars(0.01, now=later), later, 10.0)
    assert "D1" not in t.portfolio["positions"]


@pytest.mark.requirement(REQ)
def test_momentum_ignores_today_and_needs_history():
    series = bars(0.01, n=140)
    expected = 1.01 ** (126 - 21) - 1
    assert momentum_of(series, NOW, 126, 21) == pytest.approx(expected)
    assert momentum_of(series[-100:], NOW, 126, 21) is None


@pytest.mark.requirement(REQ)
def test_the_lists_hold_the_users_companies():
    assert len(universe.FIXED) == 12 and {"NVDA", "GOOGL", "ANT"} <= set(universe.FIXED)
    assert {"AAPL", "SNOW", "MDB"} <= set(universe.POOL) and not set(universe.FIXED) & set(universe.POOL)
    restricted.Restrictions().check([*universe.FIXED, *universe.POOL])
