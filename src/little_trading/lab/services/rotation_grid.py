"""Service `rotation-grid` (lab project RotationGrid): the force-swap rotation strategies over a grid, on a 5-year replay.

Holds N companies and, every P calendar days, sells the weakest-scored holding and buys the best-scored company not held
(`lab/rotation.py`). The grid crosses two universes (the US companies of the snapshot, and the Stockholm companies of the file
`tools/fetch_stockholm_prices.py` writes), their brokers, starting cash from 10,000 to 30,000 SEK, P from 7 to 400 days and N
from 4 to 10 companies or adaptive (as many as the equity allows at a SEK slice each, never more than 10). Every company is
scored once per session by the models the engine already trained (`lab/saved_models.py`), never refitted, from bars up to that
close. The result is a JSON file and a self-contained HTML report (`lab/rotation_report.py`) beside the service's database.
Nothing is trained or selected here, no order is placed and the holdout is not read; the models were trained on data that
includes the replay, so every number is optimistic and the report says so.
"""
from __future__ import annotations

import json
import time
from datetime import date, timedelta

import numpy as np

from little_trading.lab import forward_log, news_signal, rotation as R, rotation_report, saved_models
from little_trading.lab.panel import Panel
from little_trading.lab.service.context import Skip
from little_trading.lab.services.fixed_aggressive_b_past import Scorer

SERVICE_ID = "rotation-grid"
CASH = (10_000, 15_000, 20_000, 25_000, 30_000)
PERIODS = (7, 10, 14, 21, 30, 45, 60, 90, 100, 120, 150, 200, 250, 300, 400)
NS = (4, 5, 6, 7, 8, 9, 10)
SLICES = (2_000, 3_000, 5_000)  # SEK per company of the adaptive variants
BROKERS = {"us": ("avanza-mini", "avanza-small", "avanza-medium", "avanza-fast", "nordnet-mini", "nordnet-small",
                  "nordnet-medium"),
           "se": ("avanza-start-se", "avanza-mini-se", "avanza-small-se", "avanza-medium-se", "avanza-fast-se",
                  "nordnet-mini-se", "nordnet-small-se", "nordnet-medium-se")}
NEWS_MARKETS = ('us',)  # the news table holds the US companies only
YEARS = 5
MAX_P_RECOMMENDED = 100


def grid(universes=("us", "se"), cash=CASH, periods=PERIODS, ns=NS, slices=SLICES, brokers=BROKERS, news=True) -> list[R.Variant]:
    out = []
    for u in universes:
        for sig in (("price", "news") if news and u in NEWS_MARKETS else ("price",)):
            for b in brokers[u]:
                for c in cash:
                    for p in periods:
                        out += [R.Variant(u, b, float(c), p, n, signal=sig) for n in ns]
                        out += [R.Variant(u, b, float(c), p, 0, float(s), sig) for s in slices]
    return out


def window(panel: Panel, models, years: int, name: str, news_db: str | None = None) -> R.Data:
    """The universe over the last `years` years, one session before the first so the first decision has scores."""
    end = panel.dates[-1]
    start = date(end.year - years, end.month, min(end.day, 28))
    first = next(i for i, d in enumerate(panel.dates) if d >= start)
    i0 = max(0, first - 1)
    scorer = Scorer(models, panel)
    rows = []
    for t in range(i0, len(panel.dates)):
        s = scorer.score(t)
        row = np.full(len(panel.symbols), np.nan)
        for sym, v in s.items():
            row[panel.symbols.index(sym)] = v
        rows.append(row)
    sl = slice(i0, None)
    scores = np.array(rows)
    blended = fin = None
    if news_db:
        sent, count = news_signal.sentiment(news_db, panel.dates, list(panel.symbols))
        blended = news_signal.blend(scores, sent[sl], count[sl])
        sent_f, count_f = news_signal.sentiment(news_db, panel.dates, list(panel.symbols), "finance")
        fin = news_signal.blend(scores, sent_f[sl], count_f[sl])
    return R.Data(name, panel.dates[sl], list(panel.symbols), panel.open[sl].copy(), panel.close[sl].copy(), scores,
                  np.asarray(panel.usdsek[sl], float), np.asarray(panel.market_close[sl], float), blended, fin)


def benchmarks(data: R.Data) -> dict:
    """Buy-and-hold curves in SEK from the first session's open: SPY, the equal-weight universe, and cash (flat)."""
    t0 = 1
    fx = data.fx
    spy = data.spy * fx
    spy = np.where(np.isfinite(spy), spy, np.nan)
    base = float(spy[t0])
    spy_c = np.where(np.isnan(spy), 1.0, spy / base)
    ok = np.isfinite(data.open[t0]) & np.isfinite(data.scores[t0 - 1])
    ew = (data.ffill[:, ok] / np.where(data.open[t0, ok] > 0, data.open[t0, ok], 1)).mean(axis=1) * fx / fx[t0]
    out = {}
    for name, curve in (("SPY (SEK)", spy_c), ("Equal weight of the universe", ew)):
        eq = 10_000.0 * np.where(np.arange(len(curve)) < t0, 1.0, curve)
        res = {"equity": eq, "fees": 0.0, "orders": 0, "swaps": [], "skipped": 0, "adapted": 0, "held": np.zeros(len(eq)),
               "cash_share": np.zeros(len(eq)), "book": type("B", (), {"mini": False})()}
        v = R.Variant(data.name, "none", 10_000.0, 0, 0)
        days, vals = R.monthly(eq, data.dates)
        out[name] = {"metrics": R.metrics(res, data, v), "curve": [round(x / 10_000.0, 4) for x in vals], "days": days}
    return out


def run(ctx, models=None, data: dict | None = None, variants: list | None = None) -> None:
    """`models`, `data` ({universe: R.Data}) and `variants` replace the saved models, the panels and the grid, for tests."""
    t0 = time.time()
    cfg = ctx.config
    if data is None:
        if models is None:
            directory = cfg.get("models_dir") or str(ctx.lab_root.parent.parent)
            models = saved_models.load(directory)
            if models is None:
                raise Skip(f"no trained models in {directory}/models: train them first")
        data = {"us": window(Panel.from_db(str(ctx.snapshot_path), min_bars=70), models, YEARS, "us", str(ctx.snapshot_path))}
        if cfg.get("stockholm_path"):
            data["se"] = window(Panel.from_db(str(cfg["stockholm_path"]), min_bars=70), models, YEARS, "se")
        ctx.log(f"scored {', '.join(f'{k}: {len(d.symbols)} companies x {len(d.dates)} sessions' for k, d in data.items())}"
                f" in {time.time() - t0:.0f} s")
    variants = variants if variants is not None else grid(tuple(data))
    out = []
    for i, v in enumerate(variants):
        d = data[v.universe]
        res = R.run(v, d)
        m = R.metrics(res, d, v)
        days, vals = R.monthly(res["equity"], d.dates)
        out.append({"id": i, "key": v.key, "universe": v.universe, "broker": v.broker, "cash": v.cash, "period": v.period,
                    "n": v.n_label, "signal": v.signal, "adaptive": not v.n, "slice": v.slice, "metrics": m,
                    "curve": [round(x / v.cash, 4) for x in vals]})
    first = next(iter(data.values()))
    bench = {u: benchmarks(d) for u, d in data.items()}
    results = {
        "generated": date.today().isoformat(), "years": YEARS, "max_p_recommended": MAX_P_RECOMMENDED,
        "days": R.monthly(np.zeros(len(first.dates)), first.dates)[0], "window": [first.dates[1].isoformat(), first.dates[-1].isoformat()],
        "universes": {u: {"companies": len(d.symbols), "sessions": len(d.dates) - 1,
                          "window": [d.dates[1].isoformat(), d.dates[-1].isoformat()]} for u, d in data.items()},
        "benchmarks": bench, "variants": out, "models": sorted(models.models) if models else [],
        "dimensions": {"cash": sorted({v.cash for v in variants}), "period": sorted({v.period for v in variants}),
                       "n": sorted({v.n_label for v in variants}, key=lambda x: (x[0] == "A", int(x.lstrip("A")))),
                       "broker": sorted({v.broker for v in variants}), "universe": sorted(data), "signal": sorted({v.signal for v in variants})},
    }
    path = ctx.service_dir / "rotation_results.json"
    path.write_text(json.dumps(results, separators=(",", ":")))
    html = ctx.service_dir / "rotation_report.html"
    html.write_text(rotation_report.build(results), encoding="utf-8")
    msg = f"{len(out)} variants over {', '.join(data)} in {time.time() - t0:.0f} s; report {html}"
    ctx.log(msg)
    ctx.result(metrics={"variants": len(out), "report": str(html)}, variants=len(out), message=msg)
