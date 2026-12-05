"""Lab project RotationGrid (REQ-000000052): the rotation engine, the grid and the report."""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from little_trading.lab import news_signal, rotation as R, rotation_report
from little_trading.lab.services import rotation_grid as G

REQ = "REQ-000000052"
REQ53 = "REQ-000000053"


def make_data(T=420, S=14, seed=1, fx=10.0, price=100.0):
    rng = np.random.default_rng(seed)
    dates = [date(2023, 1, 2) + timedelta(days=i) for i in range(T)]
    close = price * np.exp(np.cumsum(rng.standard_normal((T, S)) * 0.01, axis=0))
    scores = rng.standard_normal((T, S))
    return R.Data("us", dates, [f"S{i}" for i in range(S)], close * 1.001, close, scores, np.full(T, fx), close[:, 0])


@pytest.mark.requirement(REQ)
def test_swaps_fall_on_the_first_session_on_or_after_each_calendar_period_and_count_closed_days():
    dates = [date(2023, 1, 2) + timedelta(days=i) for i in range(100) if (date(2023, 1, 2) + timedelta(days=i)).weekday() < 5]
    ev = R.event_sessions(dates, 7)
    assert all(dates[i].weekday() < 5 for i in ev) and [dates[i] for i in ev][:3] == [date(2023, 1, 9), date(2023, 1, 16), date(2023, 1, 23)]
    ev10 = R.event_sessions(dates, 10)  # day 10 is a Thursday-or-later session: the first on or after it
    assert dates[ev10[0]] >= date(2023, 1, 12) and (dates[ev10[0]] - date(2023, 1, 12)).days <= 3
    assert R.event_sessions(dates, 400) == []


@pytest.mark.requirement(REQ)
def test_a_book_holds_n_companies_swaps_one_per_period_and_keeps_the_reserve():
    d = make_data()
    v = R.Variant("us", "avanza-mini", 1_000_000.0, 30, 5)
    res = R.run(v, d)
    book = res["book"]
    assert len(book.held_at_end) == 5 and len(res["swaps"]) == len(R.event_sessions(d.dates, 30)) - res["skipped"]
    assert res["equity"][0] == 1_000_000.0 and res["cash_share"][5:].min() >= 0.0
    assert min(res["cash_share"][2:]) >= 0.05  # the 10 % reserve was never spent into (fees and prices move it a little)
    assert all(sold != bought for _, sold, bought in res["swaps"])


@pytest.mark.requirement(REQ)
def test_a_decision_uses_only_scores_of_the_previous_close():
    d = make_data()
    v = R.Variant("us", "avanza-mini", 1_000_000.0, 14, 4)
    base = R.run(v, d)["equity"]
    t = 200
    d2 = make_data()
    d2.scores[t:] = np.random.default_rng(9).standard_normal(d2.scores[t:].shape)  # a different future of scores
    other = R.run(v, d2)["equity"]
    assert np.allclose(base[:t], other[:t])  # nothing before the changed scores moves
    assert not np.allclose(base[t + 20:], other[t + 20:])


@pytest.mark.requirement(REQ)
def test_start_class_is_free_then_mini_and_adaptive_n_grows_with_the_equity_up_to_ten():
    d = make_data(price=2.0, fx=1.0)  # cheap shares in SEK
    free = R.run(R.Variant("se", "avanza-start-se", 30_000.0, 7, 4), d)
    mini = R.run(R.Variant("se", "avanza-mini-se", 30_000.0, 7, 4), d)
    assert free["fees"] < mini["fees"] and free["book"].mini is False
    big = R.run(R.Variant("se", "avanza-start-se", 49_000.0, 7, 4), make_data(price=2.0, fx=1.0))
    assert big["fees"] >= 0
    assert R.n_target(R.Variant("us", "x", 10_000.0, 7, 0, 2500.0), 10_000.0) == 4
    assert R.n_target(R.Variant("us", "x", 10_000.0, 7, 0, 2500.0), 1_000_000.0) == 10
    assert R.n_target(R.Variant("us", "x", 10_000.0, 7, 0, 5000.0), 6_000.0) == 2
    a = R.run(R.Variant("us", "avanza-mini", 200_000.0, 30, 0, 20_000.0), make_data())
    assert 2 <= a["held"][5:].min() and a["held"].max() <= R.CEILING


@pytest.mark.requirement(REQ)
def test_a_swap_with_nothing_affordable_is_skipped_and_nothing_is_sold():
    d = make_data(price=5000.0)  # 50,000 SEK a share: no budget buys one
    res = R.run(R.Variant("us", "avanza-mini", 10_000.0, 14, 4), d)
    assert res["orders"] == 0 and res["equity"][-1] == pytest.approx(10_000.0) and res["skipped"] >= 1


@pytest.mark.requirement(REQ)
def test_the_grid_covers_the_asked_ranges_and_the_report_is_one_self_contained_file(tmp_path):
    g = G.grid()
    assert len(g) == 16_500 and {v.universe for v in g} == {"us", "se"}
    assert min(v.cash for v in g) == 10_000 and max(v.cash for v in g) == 30_000
    assert min(v.period for v in g) == 7 and max(v.period for v in g) == 400 and any(v.period == 100 for v in g)
    assert {v.n for v in g} == {0, 4, 5, 6, 7, 8, 9, 10} and max(G.SLICES) > 0
    assert {"avanza-mini", "avanza-start-se", "avanza-mini-se"} <= {v.broker for v in g}
    brokers_in = {v.broker for v in g}  # only brokers that file the tax of a Swedish resident, every Avanza class included
    assert not {b for b in brokers_in if "ibkr" in b}
    assert {"avanza-start-se", "avanza-mini-se", "avanza-small-se", "avanza-medium-se", "avanza-fast-se", "avanza-mini",
            "avanza-small", "avanza-medium", "avanza-fast"} <= brokers_in
    data = {"us": make_data(), "se": make_data(seed=3)}
    data["se"].name = "se"
    ctx = SimpleNamespace(config={}, service_dir=tmp_path, log=lambda m: None, result=lambda **k: None)
    small = G.grid(cash=(10_000,), periods=(7, 100), ns=(4,), slices=(3000,), brokers={"us": ("avanza-mini",), "se": ("avanza-start-se",)})
    G.run(ctx, models=SimpleNamespace(models={"m": 1}), data=data, variants=small)
    html = (tmp_path / "rotation_report.html").read_text()
    payload = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1)
    results = json.loads(payload.replace("<\\/", "</"))
    assert len(results["variants"]) == len(small) == 12 and "__DATA__" not in html
    assert {"SPY (SEK)", "Equal weight of the universe"} <= set(results["benchmarks"]["us"])
    assert "<script src" not in html and "http://" not in html.replace("http://www.w3.org/2000/svg", "")
    assert results["variants"][0]["metrics"]["fees"] >= 0 and len(results["variants"][0]["curve"]) == len(results["days"])


@pytest.mark.requirement(REQ)
def test_year_returns_and_fee_loss_are_net_of_fees():
    d = make_data()
    v = R.Variant("us", "avanza-mini", 10_000.0, 14, 4)
    res = R.run(v, d)
    m = R.metrics(res, d, v)
    n = max(1, round((d.dates[-1] - d.dates[0]).days / 365.25))
    assert len(m["year_blocks"]) == n and m["first_year"] == m["year_blocks"][0] and m["last_year"] == m["year_blocks"][-1]
    assert m["avg_year"] == pytest.approx(sum(m["year_blocks"]) / n)
    growth = 1.0
    for b in m["year_blocks"]:
        growth *= 1 + b
    assert growth - 1 == pytest.approx(m["return"])  # the yearly blocks chain to the total, which is the equity after fees
    assert m["fees"] > 0 and m["fees_pct"] == pytest.approx(m["fees"] / m["avg_equity"] / (len(d.dates) / 365.25), rel=0.02)


@pytest.mark.requirement(REQ)
def test_profit_is_sell_minus_buy_minus_fees_over_the_starting_cash_and_tax_is_30_percent_of_a_gain():
    d = make_data()
    v = R.Variant("us", "avanza-mini", 20_000.0, 14, 4)
    res = R.run(v, d)
    book = res["book"]
    m = R.metrics(res, d, v)
    assert book.qty == {} and book.held_at_end  # everything is sold at the end
    assert m["return"] == pytest.approx((book.sum_sell - book.sum_buy - res["fees"]) / 20_000.0)
    gain = m["final"] - 20_000.0
    assert m["tax"] == pytest.approx(0.30 * max(0.0, gain)) and m["profit_after_tax"] == pytest.approx((gain - m["tax"]) / 20_000.0)
    assert m["fee_share"] is None or m["fee_share"] == pytest.approx(res["fees"] / (gain + res["fees"]))


@pytest.mark.requirement(REQ)
def test_a_new_company_expected_to_grow_less_than_the_kept_ones_shares_the_cash_with_them():
    d = make_data(S=8)
    d.scores[:] = 0.0
    d.scores[:, 0:4] = 3.0  # four strong companies are bought first
    d.scores[:, 4] = 1.0  # the best outsider is weaker than every kept company
    v = R.Variant("us", "avanza-mini", 1_000_000.0, 30, 4)
    res = R.run(v, d)
    first = [t for t, *_ in res["swaps"]]
    assert first, "a swap was made"
    book = res["book"]
    assert len(book.held_at_end) == 4
    # the kept companies were topped up: no holding is far from the others although the new one started from nothing
    vals = [q * d.close[-1, j] for j, q in book.held_at_end.items()]
    assert max(vals) / min(vals) < 4.0


@pytest.mark.requirement(REQ)
def test_the_year_bars_read_the_replay_year_returns_for_both_their_scale_and_their_bars():
    html = rotation_report.build({"dimensions": {"broker": []}, "variants": [], "benchmarks": {}})
    assert "metrics.years[" not in html  # an old calendar-year lookup gave the axis a 0 % range and bars off the chart
    assert html.count("metrics.year_blocks[yi]") == 2


def _news_db(path, rows):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE news (symbol TEXT, published TEXT, lexicon REAL)")
    con.executemany("INSERT INTO news VALUES (?,?,?)", rows)
    con.commit()
    con.close()


@pytest.mark.requirement(REQ)
def test_a_headline_counts_from_its_own_session_never_before_and_fades(tmp_path):
    d = make_data(T=30, S=8)
    db = str(tmp_path / "n.db")
    day = d.dates[10]
    _news_db(db, [("S1", day.isoformat() + "T08:00:00+00:00", 0.8), ("S1", day.isoformat() + "T09:00:00+00:00", 0.6)])
    sent, count = news_signal.sentiment(db, d.dates, d.symbols)
    assert count[:10].sum() == 0 and sent[:10].sum() == 0  # nothing is known before the day it was published
    assert sent[10, 1] == pytest.approx(1.4 / (2 + 2.0)) and count[10, 1] == 2
    assert 0 < sent[14, 1] < sent[10, 1]  # it fades with the sessions
    assert (sent[:, [0, 2, 3]] == 0).all()


@pytest.mark.requirement(REQ)
def test_the_news_blend_moves_only_companies_with_headlines_and_changes_what_is_bought(tmp_path):
    d = make_data(T=60, S=10)
    d.scores[:] = 0.0
    d.scores[:, 0:5] = np.linspace(0.3, 0.1, 5)  # S0 has the best price score
    rows = [(f"S{j}", d.dates[t].isoformat() + "T08:00:00+00:00", -1.0 if j == 0 else 1.0) for t in range(0, 60, 3) for j in range(5)]
    db = str(tmp_path / "n.db")
    _news_db(db, rows)
    sent, count = news_signal.sentiment(db, d.dates, d.symbols)
    out = news_signal.blend(d.scores, sent, count)
    assert np.array_equal(out[:, 5:], d.scores[:, 5:])  # no headlines: the price score is untouched
    assert out[30, 0] < d.scores[30, 0] and out[30, 4] > d.scores[30, 4]  # bad news lowers the best price pick
    d.news_scores = out
    plain = R.run(R.Variant("us", "avanza-mini", 1_000_000.0, 30, 2), d)
    news = R.run(R.Variant("us", "avanza-mini", 1_000_000.0, 30, 2, signal="news"), d)
    assert 0 in plain["book"].held_at_end and 0 not in news["book"].held_at_end or plain["swaps"] != news["swaps"]


from little_trading.lab import switches as W  # noqa: E402
from little_trading.lab.services import rotation_switches as RS  # noqa: E402


def _stress_data():
    d = make_data(T=500, S=14, seed=5)
    d.news_scores = d.scores.copy()
    d.fin_scores = d.scores.copy()
    return d


@pytest.mark.requirement(REQ53)
def test_every_switch_changes_the_replay_and_its_baseline_is_the_old_rule():
    d = make_data(T=500, S=14, seed=5)
    base = R.Variant("us", "avanza-mini", 1_000_000.0, 21, 5)
    b = R.metrics(R.run(base, d), d, base)
    assert R.Variant("us", "avanza-mini", 1_000_000.0, 21, 5, **W.BASELINE).key == base.key  # the baseline adds nothing to the key
    for name, value in (("tranches", 4), ("band", 0.10), ("shrink", 1.0), ("skip_hot", True), ("margin", 2.5)):
        v = R.Variant("us", "avanza-mini", 1_000_000.0, 21, 5, **{name: value})
        m = R.metrics(R.run(v, d), d, v)
        assert v.key != base.key and (m["return"] != b["return"] or m["orders"] != b["orders"]), name
    assert R.Variant("us", "avanza-mini", 1.0, 21, 5, tranches=4, margin=0.5).key.endswith("|T4|m0.5")


@pytest.mark.requirement(REQ53)
def test_start_phases_are_averaged_and_equal_weight_is_equal():
    d = make_data(T=500, S=14, seed=5)
    v1, v4 = R.Variant("us", "avanza-mini", 1_000_000.0, 30, 4), R.Variant("us", "avanza-mini", 1_000_000.0, 30, 4, tranches=4)
    singles = [R._run_one(v4, d, k / 4)["equity"] for k in range(4)]
    assert np.allclose(R.run(v4, d)["equity"], np.mean(singles, axis=0))
    assert np.allclose(R._run_one(v1, d, 0.0)["equity"], R.run(v1, d)["equity"])
    assert R.weights_for([5.0, 1.0, 0.1], 1.0) == pytest.approx([1 / 3] * 3)
    assert sum(R.weights_for([5.0, 1.0, 0.1], 0.5)) == pytest.approx(1.0)
    assert R.event_sessions(d.dates, 30, 15)[0] != R.event_sessions(d.dates, 30, 0)[0]


@pytest.mark.requirement(REQ53)
def test_skip_hot_never_buys_a_top_decile_riser_and_a_margin_keeps_holdings():
    d = make_data(T=500, S=14, seed=5)
    v = R.Variant("us", "avanza-mini", 1_000_000.0, 14, 4, skip_hot=True)
    res = R.run(v, d)
    for t, sold, bought in res["swaps"]:
        assert not d.ret5[t - 1, bought] > d.hot[t - 1]
    plain = R.run(R.Variant("us", "avanza-mini", 1_000_000.0, 14, 4), d)
    held = R.run(R.Variant("us", "avanza-mini", 1_000_000.0, 14, 4, margin=2.0), d)
    assert held["skipped"] > plain["skipped"] and len(held["swaps"]) < len(plain["swaps"])


@pytest.mark.requirement(REQ53)
def test_volatility_scaling_holds_more_cash_when_the_market_is_stressed():
    d = make_data(T=600, S=14, seed=5)
    d.spy[300:360] = d.spy[300:360] * np.exp(np.cumsum(np.random.default_rng(2).standard_normal(60) * 0.05))  # a violent stretch
    plain = R.run(R.Variant("us", "avanza-mini", 1_000_000.0, 7, 5), d)
    scaled = R.run(R.Variant("us", "avanza-mini", 1_000_000.0, 7, 5, vol_scale=True), d)
    assert scaled["cash_share"][300:400].mean() > plain["cash_share"][300:400].mean()
    assert abs(scaled["cash_share"][100:250].mean() - plain["cash_share"][100:250].mean()) < 0.2


@pytest.mark.requirement(REQ53)
def test_the_finance_word_list_scores_titles_and_deflated_sharpe_falls_with_more_trials():
    assert news_signal.finance_score("Acme beats estimates, raises guidance") == 1.0
    assert news_signal.finance_score("Acme misses and cuts outlook, lawsuit filed") < 0
    assert news_signal.finance_score("Acme opens an office") == 0.0
    sr0_few, sr0_many = W.expected_max_sharpe(0.01, 10), W.expected_max_sharpe(0.01, 10_000)
    assert sr0_many > sr0_few > 0
    assert W._dsr(0.15, 1250, 0.0, 3.0, sr0_few) > W._dsr(0.15, 1250, 0.0, 3.0, sr0_many)


@pytest.mark.requirement(REQ53)
def test_permutations_run_in_matched_pairs_and_the_switch_report_is_one_file(tmp_path):
    data = {"us": _stress_data(), "se": make_data(T=500, S=14, seed=9)}
    data["se"].name = "se"
    assert len(W.permutations("us", True)) == 648 and len(W.permutations("se", True)) == 216
    base = W.bases({"us": "avanza-mini", "se": "avanza-start-se"}, (1_000_000,), (30,), (4,), ())
    ctx = SimpleNamespace(config={}, service_dir=tmp_path, log=lambda m: None, result=lambda **k: None)
    RS.run(ctx, models=SimpleNamespace(models={"m": 1}), data=data, bases=base, workers=1)
    results = json.loads((tmp_path / "rotation_switches.json").read_text())
    us = results["analysis"]["us"]
    assert results["runs"] == 648 + 216 and len(us["permutations"]) == 648 and us["baseline"] is not None
    e = next(x for x in us["effects"] if x["switch"] == "margin" and x["value"] == 2.0)
    assert e["pairs"] == 216 and e["same"] is not None and e["return"]["mean"] is not None  # every margin run has its matched baseline run
    assert set(results["decay"]["us"]) == {"price", "news", "fin"} and set(results["decay"]["se"]) == {"price"}
    html = (tmp_path / "rotation_switches_report.html").read_text()
    assert "__DATA__" not in html and "<script src" not in html and "http://" not in html.replace("http://www.w3.org/2000/svg", "")
