"""The selectable AI rankers: stored scores, their freshness, the focus books using them, and the two new scorers."""
import sqlite3
from datetime import date

import pytest

from little_trading import rankers
from little_trading.cli import main
from little_trading.store import Store
from test_focus import GROWTH, NOW, bars, held, history, trader

pytestmark = pytest.mark.requirement("REQ-000000046")
TODAY = NOW.date()


def put(directory, ranker, scores, asof="2026-11-24", copy=0):
    services, model, _ = rankers.SOURCES[ranker]
    service = services[copy]
    path = directory / "lab" / "service" / "services" / service
    path.mkdir(parents=True)
    con = sqlite3.connect(path / "service.db")
    con.execute("CREATE TABLE shadow_scores (asof TEXT, model TEXT, symbol TEXT, score REAL, rank INTEGER, snapshot TEXT)")
    con.executemany("INSERT INTO shadow_scores VALUES (?,?,?,?,0,'')", [(asof, model, s, v) for s, v in scores.items()])
    con.commit()
    con.close()


def test_only_fresh_scores_are_used(tmp_path):
    put(tmp_path, "chronos", {"A": 0.1}, "2026-11-20")
    put(tmp_path, "rl", {"A": 0.1}, "2026-11-19")
    assert rankers.scores(str(tmp_path), "chronos", TODAY) == ("2026-11-20", {"A": 0.1})
    assert rankers.scores(str(tmp_path), "rl", TODAY) is None
    assert rankers.scores(str(tmp_path), "kronos", TODAY) is None
    with pytest.raises(ValueError):
        rankers.scores(str(tmp_path), "oracle", TODAY)


def test_of_two_services_for_a_model_the_newer_session_wins(tmp_path):
    put(tmp_path, "chronos", {"OLD": 1.0}, "2026-11-24", copy=1)
    assert rankers.scores(str(tmp_path), "chronos", TODAY)[1] == {"OLD": 1.0}
    put(tmp_path, "chronos", {"NEW": 1.0}, "2026-11-23", copy=0)
    assert rankers.scores(str(tmp_path), "chronos", TODAY)[1] == {"OLD": 1.0}
    con = sqlite3.connect(tmp_path / "lab" / "service" / "services" / "h-f1-chronos-4g" / "service.db")
    con.execute("UPDATE shadow_scores SET asof = '2026-11-24'")
    con.commit()
    con.close()
    assert rankers.scores(str(tmp_path), "chronos", TODAY)[1] == {"NEW": 1.0}


def test_the_copies_keep_the_originals_and_have_4_gb(tmp_path):
    from little_trading.lab.service import catalog
    defs = catalog.definitions(tmp_path)
    for model in ("kronos", "chronos"):
        assert defs[f"h-f1-{model}"]["resources"]["memory_mb"] == 2048
        assert defs[f"h-f1-{model}-4g"]["resources"]["memory_mb"] == 4096
    assert "h-f1-kronos-4g" in defs["shadow-eval-ai"]["config"]["sources"]


def test_forecasts_in_groups_keep_every_company_in_order():
    pytest.importorskip("numpy")
    from little_trading.lab import foundation
    sizes = []
    got = foundation.in_chunks(list(range(7)), 3, lambda part: sizes.append(len(part)) or [x * 10 for x in part])
    assert got == [x * 10 for x in range(7)] and sizes == [3, 3, 1]


def test_the_ensemble_averages_ranks_of_companies_two_sources_scored(tmp_path):
    put(tmp_path, "chronos", {"A": 5.0, "B": 1.0, "C": 3.0})
    put(tmp_path, "rl", {"A": 0.2, "B": 0.1})
    _, got = rankers.scores(str(tmp_path), "ensemble", TODAY)
    assert set(got) == {"A", "B"} and got["A"] > got["B"]


def test_the_books_buy_by_the_chosen_ranker(tmp_path):
    t = trader(tmp_path)
    put(tmp_path, "chronos", {"F4": 0.9, "F3": 0.5, "F1": 0.4, "P3": 0.8, "F2": -0.1})
    t.store.set_meta("ranker", "chronos")
    t.round(history(GROWTH), bars(0.01), NOW, 10.0)
    assert held(t) == {"month": "F4", "year": "F3", "week": "F1", "month-any": "P3"}
    assert "chronos score" in t.store.query("SELECT reason FROM trades ORDER BY id LIMIT 1")[0]["reason"]


def test_without_fresh_scores_the_books_rank_by_momentum_and_say_so(tmp_path):
    t = trader(tmp_path)
    t.store.set_meta("ranker", "kronos")
    t.round(history(GROWTH), bars(0.01), NOW, 10.0)
    assert held(t) == {"month": "F2", "year": "F1", "week": "F3", "month-any": "P1"}
    assert t.store.query("SELECT 1 FROM events WHERE level = 'warning' AND message LIKE '%kronos%'")


def test_the_command_chooses_and_lists_rankers(tmp_path, capsys):
    assert main(["ranker", "finbert", "--data-dir", str(tmp_path)]) == 0
    assert "* finbert" in capsys.readouterr().out
    assert Store(str(tmp_path)).get_meta("ranker") == "finbert"


def test_finbert_reads_no_headline_after_the_scored_session(tmp_path):
    pytest.importorskip("numpy")
    from little_trading.lab.services import finbert_shadow as FS
    path = tmp_path / "prices.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE news (symbol TEXT, title TEXT, published TEXT)")
    con.executemany("INSERT INTO news VALUES (?,?,?)", [
        ("A", "good", "2026-11-24T10:00:00+00:00"), ("A", "good", "2026-11-23T10:00:00+00:00"),
        ("A", "later", "2026-11-25T10:00:00+00:00"), ("A", "old", "2026-11-01T10:00:00+00:00"),
        ("B", "bad", "2026-11-24T10:00:00+00:00")])
    con.commit()
    con.close()
    texts = FS.headlines(str(path), ["A", "B"], date(2026, 11, 24), 3, 30)
    assert texts == {"A": ["good", "good"], "B": ["bad"]}
    assert FS.score(texts, lambda t: [1.0] * len(t), 2, 3.0) == {"A": 0.4}


def test_rl_learns_a_planted_edge():
    np = pytest.importorskip("numpy")
    from little_trading.lab.services import rl_shadow as RL
    rng = np.random.default_rng(1)
    x = rng.standard_normal((200, 20, 3)).astype(np.float32)
    reward = 0.01 * x[:, :, 1] + 0.005 * rng.standard_normal((200, 20))
    w = RL.train(x, reward, 100, 0.05, 1e-3)
    assert w[1] > 5 * max(abs(w[0]), abs(w[2]))


def test_rl_scores_do_not_change_when_the_future_does():
    np = pytest.importorskip("numpy")
    from little_trading.lab.services import rl_shadow as RL

    class Fake:
        def __init__(self, cube, labels):
            self.cube, self.labels = cube, labels
            self.tradable = np.ones(labels.shape, bool)

        def ranked(self):
            return self.cube

        def label(self, h, kind):
            return self.labels

    rng = np.random.default_rng(2)
    cube = rng.random((60, 8, 3)).astype(np.float32) - 0.5
    labels = rng.standard_normal((60, 8)) / 100
    changed_cube, changed = cube.copy(), labels.copy()
    changed_cube[41:] = rng.random((19, 8, 3))
    changed[35:] = rng.standard_normal((25, 8))  # labels of session 35 on end after session 40
    cfg = {**RL.DEFAULTS, "steps": 20}
    assert np.allclose(RL.scores_at(Fake(cube, labels), 40, cfg), RL.scores_at(Fake(changed_cube, changed), 40, cfg))
