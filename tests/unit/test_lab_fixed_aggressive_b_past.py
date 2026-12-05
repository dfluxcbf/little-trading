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


@pytest.mark.requirement(REQ)
def test_the_replay_starts_on_the_start_date_trades_any_company_and_uses_no_later_session(snap):
    start = snap.days[100]
    model = FakeModel()
    ctx = ctx_for(snap.root, "fixed-aggressive-b-past", cfg(start, model="trees", refit_every=30, account=1_000_000), "r1")
    PAST.run(ctx, make=lambda n, c: model)
    db = sqlite3.connect(snap.root / "services" / "fixed-aggressive-b-past" / "service.db")
    book = json.loads(db.execute("SELECT value FROM book_state WHERE key='book'").fetchone()[0])
    assert book["account"] == 1_000_000 and book["started"] == snap.days[99].isoformat()
    days = [r[0] for r in db.execute("SELECT day FROM book_equity ORDER BY day")]
    assert days[0] == snap.days[99].isoformat() and days[-1] == snap.days[-1].isoformat()
    first_fill = db.execute("SELECT MIN(filled) FROM book_orders WHERE filled != 'cancelled'").fetchone()[0]
    assert first_fill == start.isoformat()  # decided at the close before the start, filled at the start's open
    held = {r[0] for r in db.execute("SELECT symbol FROM book_orders WHERE side='BUY' AND filled != 'cancelled'")}
    assert len(held) > 4  # the daily swap rotates through companies, none of them a fixed list
    assert model.fit_end is not None and model.fit_end < len(snap.days) - 1
    PAST.run(ctx_for(snap.root, "fixed-aggressive-b-past", cfg(start, model="trees"), "r2"), make=lambda n, c: FakeModel())
    assert db.execute("SELECT COUNT(DISTINCT run_id) FROM book_runs").fetchone()[0] == 1  # a run replaces the last replay
