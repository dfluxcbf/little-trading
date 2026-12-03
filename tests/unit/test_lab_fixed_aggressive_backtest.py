"""Lab project FixedAgressive (REQ-000000050): the daily swap layer and its backtest service on the development window."""
from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from little_trading import universe
from little_trading.lab import cards, decision, fixed_aggressive as FA, hypothesis, leakcheck
from little_trading.lab.panel import Panel
from little_trading.lab.service import catalog, isolation
from little_trading.lab.services import fixed_aggressive_backtest as SVC

from test_lab import synthetic
from test_lab_b_layers import CUTS, DEV_START, N_LEAK, fake_ctx, leak_arrays, targets
from test_lab_service import ctx_for, make_live_db

REQ = "REQ-000000050"
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.requirement(REQ)
def test_the_swap_targets_never_depend_on_later_data():
    base, arrays = leak_arrays()
    for forced in (True, False):
        f = targets(base, FA.swap_daily(4, 1, forced), stateful=True)
        leakcheck.assert_no_lookahead(f, arrays, cuts=CUTS)
        assert (f(arrays)[CUTS[-1]] > 0).sum() == 4


@pytest.mark.requirement(REQ)
def test_it_sells_the_lowest_scored_holding_and_buys_the_best_not_held():
    N = 8
    scores = np.tile(np.arange(N, dtype=float), (3, 1))  # name 7 best, 0 worst
    ctx = fake_ctx(scores)
    cur = np.zeros(N)
    cur[[1, 2, 3, 4]] = 0.25
    w = FA.swap_daily(4, 1, True)(ctx, 2, cur)
    assert set(np.nonzero(w)[0]) == {2, 3, 4, 7}  # 1 (weakest held) out, 7 (best not held) in
    assert np.allclose(w[w > 0], 0.25)


@pytest.mark.requirement(REQ)
def test_it_sells_at_least_one_a_day_and_never_buys_what_it_owns():
    N = 6
    scores = np.tile(np.arange(N, dtype=float), (2, 1))
    ctx = fake_ctx(scores)
    cur = np.zeros(N)
    cur[[2, 3, 4, 5]] = 0.25  # already holds the four best
    forced = FA.swap_daily(4, 1, True)(ctx, 1, cur)
    assert forced[2] == 0 and forced[5] > 0 and (forced > 0).sum() == 4  # sold the weakest, bought the best not held (1 or 0)
    assert forced[1] > 0 and forced[0] == 0  # 1 is the best of those not held
    held = FA.swap_daily(4, 1, False)(ctx, 1, cur)
    assert np.allclose(held, cur)  # the control keeps them when no newcomer scores higher


@pytest.mark.requirement(REQ)
def test_a_name_without_a_score_is_let_go_and_empty_slots_fill_from_the_top():
    N = 6
    scores = np.tile(np.arange(N, dtype=float), (2, 1))
    scores[1, 3] = np.nan
    ctx = fake_ctx(scores)
    cur = np.zeros(N)
    cur[[3, 4]] = 0.25
    w = FA.swap_daily(4, 1, True)(ctx, 1, cur)
    assert w[3] == 0 and (w > 0).sum() == 4 and w[5] > 0


@pytest.mark.requirement(REQ)
def test_the_fixed_list_is_the_default_and_a_config_can_name_another():
    assert FA.fixed_symbols({}) == universe.FIXED
    assert FA.fixed_symbols({"symbols": ["A", "B"]}) == ("A", "B")
    assert SVC.VARIANTS == 6 == len(FA.variants()) - 1


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    root = tmp_path_factory.mktemp("lab-fa")
    live = root / "live.db"
    days = make_live_db(live, T=900, N=14, start=DEV_START)
    from little_trading.lab.services import snapshot
    snapshot.run(ctx_for(root / "lab", "snapshot", {"source": str(live), "keep": 2}, "r1"))
    return root / "lab", days


@pytest.mark.requirement(REQ)
def test_the_service_trades_only_the_fixed_list_and_counts_every_variant(lab):
    root, days = lab
    fixed = [f"S{i}" for i in range(10)]
    spans = {"a": [days[450].isoformat(), days[600].isoformat()], "b": [days[601].isoformat(), days[780].isoformat()]}
    cfg = {"learner": "ridge", "accounts": [10_000], "spans": spans, "planted_ics": [0.30], "symbols": fixed}
    ctx = ctx_for(root, "fixed-aggressive-backtest", cfg, "run1")
    SVC.run(ctx)
    db = sqlite3.connect(root / "services" / "fixed-aggressive-backtest" / "service.db")
    cells = db.execute("SELECT variant, scores, span FROM trial_cells WHERE run_id='run1'").fetchall()
    assert len(cells) == (SVC.VARIANTS + 1) * 3 * 2  # (variants + champion) x (real, planted, noise) x spans
    assert ctx._result["variants"] == SVC.VARIANTS and ctx._result["window"] == "development"
    panel = Panel.from_db(str(ctx.snapshot_path), symbols=fixed)
    assert set(panel.symbols) == set(fixed)  # S10..S13 and the restricted issuer are not in the panel
    text = (ROOT / "docs" / "lab" / "cards" / "fixed-aggressive-backtest.md").read_text()
    assert int(cards.parse(text)["variants"]) == SVC.VARIANTS


@pytest.mark.requirement(REQ)
def test_the_service_never_reads_the_holdout(lab):
    from little_trading.lab.service.context import LookRefused
    root, _ = lab
    with pytest.raises(LookRefused):
        SVC.run(ctx_for(root, "fixed-aggressive-backtest", {"window": "holdout"}, "bad"))


@pytest.mark.requirement(REQ)
def test_the_card_is_complete_and_names_its_leak_test():
    text = (ROOT / "docs" / "lab" / "cards" / "fixed-aggressive-backtest.md").read_text()
    assert cards.check(text) == []
    fields = cards.parse(text)
    assert fields["leak test"].split("::")[-1] in globals() and fields["window"].startswith("development 2019-2023")


@pytest.mark.requirement(REQ)
def test_it_is_in_the_catalog_and_isolated_from_the_trading_code(tmp_path):
    d = catalog.definitions(tmp_path)["fixed-aggressive-backtest"]
    assert d["entry"] == SVC.__name__ and d["kind"] == "experiment" and "window" not in d["config"]
    assert isolation.violations(SVC.__name__) == [] and isolation.violations("little_trading.lab.fixed_aggressive") == []
