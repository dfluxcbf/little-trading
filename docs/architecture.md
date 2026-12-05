# Architecture

## Components

All under `src/little_trading/`, standard library only.

| Module | Role |
|---|---|
| `data.py` | `MarketData` sources: Yahoo chart API, CSV directory, deterministic synthetic |
| `news.py` | RSS fetch/parse, lexicon sentiment, recency-weighted aggregate |
| `horizons.py` | `Horizon` -> `HorizonSpec` (interval, windows, max hold, stop loss) |
| `indicators.py` | SMA, RSI, momentum |
| `jeff.py` | Features, logistic model, train / save / load as JSON |
| `strategy.py` | `decide()`: technical + news + Jeff -> `Signal` |
| `broker.py` | Broker presets (Avanza, Nordnet): courtage with a minimum, SEK/USD conversion fee, whole shares, tax per year |
| `portfolio.py` | Simulated broker: cash, long-only positions, fees |
| `simulator.py` | Backtest replay and result metrics; optional per-decision event log |
| `recommend.py` | Rank a watchlist |
| `live.py` | One paper-trading round, JSON state |
| `restricted.py` | Restricted issuers: built-in and user list, ticker and name matching, data guard |
| `run.py` | Last-N-days run: fetch, train Jeff on the prior history, trade the window, report after tax, dry-run log and diagnostics |
| `store.py` | Server state: SQLite (prices, news, decisions, trades, equity, model runs, lessons, events) and JSONL logs |
| `features.py` | 18 daily price features with market context, price-pattern shapes, forward returns |
| `learners.py` | Logistic regression, pattern nearest neighbours, news naive Bayes, the lexicon as a model; metrics |
| `training.py` | Look-ahead-free datasets, walk-forward validation, skill weights, `ModelSet`, training lessons |
| `newsfeed.py` | Yahoo and Google News RSS, live and date-range backfill, cross-provider dedupe |
| `engine.py` | The dry-run trader: decision from technical score and skill-weighted votes; holds SPY (`--strategy index`, the default) or trades ranked buys and exits (`--strategy models`) |
| `evaluation.py` | Matured live decisions, round trips, live lessons |
| `rankers.py` | The selectable ranker of the focus books: reads the lab's stored scores, checks their age, builds the ensemble |
| `universe.py` | Fixed companies, candidate pool, Yahoo screener, ranking with hysteresis |
| `server.py` | `serve --dry-run`: catch-up, news, trade, daily and heartbeat loops in threads; the dynamic selection; after the close, the finished session's bars for every stored company |
| `web.py`, `webpage.py` | JSON API (read-only, except the lab's projects) and the single-page web app |
| `holdings.py` | Every watched company's coverage and why it has no decision; held against fixed companies over a period |
| `lab_projects.py` | Lab experimentation projects: their store (`lab/projects.db`) and the little-workshop agent runs that implement them |
| `pwa.py` | What makes the web app installable on a phone: manifest, service worker, icons drawn as PNG |
| `report.py` | Markdown report for Claude |
| `cli.py` | `simulate`, `recommend`, `train`, `live`, `run`, `serve`, `report`, `lab`; `--offline` for synthetic data |
| `labctl.py` | Controls the lab from little-trading (create, start, stop, restart, delete, schedule, status); standard library only |

## Technical decisions

- No third-party dependencies: network-free tests and an easy local install. Jeff is pure-Python
  gradient descent (deterministic), which is enough for four features.
- Network access is behind `Fetcher` callables, so tests inject fixtures.
- Orders fill at the next bar open to avoid look-ahead bias.
- The server is one process: loops are daemon threads, one lock guards model swaps, SQLite runs in WAL mode
  so the web app reads while loops write. Every loop catches and logs its own errors and carries on.
- Restarts: all state is in the data directory. A trading round runs in one SQLite transaction and on a copy
  of the portfolio, so a stop or crash midway leaves nothing half-written; a stop sets an event every loop
  checks between fetches and waits up to a minute for the running steps. A `running` marker, cleared on a
  clean stop, and a one-minute heartbeat tell the next start how and when the previous run ended. The news,
  trade and daily loops wait for the catch-up's `ready` event.
- Models: `models/current.json` is what decides, and what trades under `--strategy models`; `models/history/` keeps each training run (logistic weights,
  calibration, naive Bayes counts; not the neighbours' shapes, which are rebuilt from prices).
- The web page is a Python string (`webpage.py`) so the wheel needs no package data; it uses no CDN and
  escapes everything from feeds before display.

## The lab (a separate service)

The lab (`src/little_trading/lab/`) tests alternatives and improvements on one harness, beside the live system and never
inside it (REQ-000000023, `docs/plans/improvements-lab.md`). The one link back is read only and the user's choice:
`rankers.py` lets the focus strategy rank by a scorer's stored `shadow_scores` (REQ-000000046; `finbert-shadow` and
`rl-shadow` exist for this). `little-trading lab ...` (`labctl.py`) creates, starts, stops,
restarts, deletes and schedules the **lab process**, which is detached from the live server (pid file, heartbeat and an
`exited` marker in `<data dir>/lab/service/`), so a live deploy does not stop running lab jobs and a lab failure does not
touch the live server. The lab manages **services**, one per alternative or improvement, with the same operations
(`little-trading lab service create|start|stop|restart|delete|schedule|status|logs|runs`).

- A service is a module under `lab/services/` with `run(ctx)`, a JSON config, an environment (`stdlib`, the shared `nn`
  environment, or its own with exact pins), a schedule (every N, once, or weekdays after the US close; a missed slot is a
  gap, never run late), resource caps (threads, memory, timeout, low priority) and its own SQLite output.
- The lab process writes the run record and the trial ledger (`lab/service/registry.py`), so a service cannot skip being
  counted. Services read only a published read-only snapshot of prices and news (service `snapshot`), never the live
  database. A check (`lab/service/isolation.py`, run when a service is registered and again in the tests) follows every
  import of a service and refuses it if it can reach the engine, server, store, web or data-fetching code.
- Lab-wide caps: 8 threads and 5 GB by default, at low priority, so the live training round is not starved.
- The live web app has a Lab tab: Services, read-only (`/api/lab`, read from the registry), and Projects (`/api/lab_projects`), where the user's experimentation projects are sent to Claude as little-workshop agent runs (REQ-000000049). An implemented project (its service in the running catalog, by the entry's `project` or the `lab service create <id>` its report names) gets its own tab after Projects (`/api/lab_project?id=`, REQ-000000050): the service's state and runs, what the `view(db)` of the module its entry names in `view` reads from its own `service.db` (read-only; standard library only, as the live server has no numpy), and Start, Stop and a settings form (`POST /api/lab_projects/service`) that reach the lab through its control socket; the supervisor's `service.configure` merges only keys of the entry's `settings` schema (`lab/service/settings.py`). Autostart with the live server is off by
  default and never raises. With the lab down, `lab status` and the Lab tab name the slots already past their grace, which
  a start can only record as gaps (REQ-000000037); `lab gaps` and `lab events` read the registry, so they work then too.
- Foundations (REQ-000000024): `little-trading lab ledger seed` counts each run of the bake-off database as one trial
  (once only; the file is only read). `lab/leakcheck.py` is the future-perturbation test: a feature or score function
  must give the same output up to a cut when the later data is scrambled or deleted. `lab/cards.py` checks the
  experiment card (`docs/lab/cards/TEMPLATE.md`, `little-trading lab card check FILE`) that is committed before a
  variant runs. `Ctx.scratch_copy()` gives a service a writable copy of the snapshot in its own run directory.
- `k1-edge-needed` and `k1-cost-sensitivity` (REQ-000000025 and 026, in the catalog, not created by `lab create`) plant a known edge and find the smallest
  rank IC at which each decision layer beats equal weight, by account size, gross and net of costs.
- `shadow-eval` (S1, REQ-000000027, in the catalog): when a stored forward score's label matures (the snapshot holds session
  t + 5), it records the score's rank IC, the top-10 paper return gross and net of one round trip, and the equal-weight return
  of the same names, reading no price after t + 5; it never rewrites an evaluated session and never fills a gap. It reads the
  `shadow_scores` table of each scorer it is configured with (any later scorer that writes the same table plugs in) and
  writes a weekly paired report (each model against the champion and against equal weight, per ISO week and over all
  sessions) to `shadow_weekly` and `report.md`. `lab/compare.py` holds the paired statistics of the tier rules (daily IC,
  paired t with the overlap correction, Benjamini-Hochberg, the block bootstrap) and `lab/hypothesis.py` the shared
  decision and training families of steps B and T. `Ctx.window(family)` hands a run the development window, or the
  selection window once per family (recorded in `<lab root>/looks.db`), and never the holdout; `Ctx.lab_setting(key)`
  reads the lab's local `config.json`, the only place for a value that must stay off the repository (the EDGAR contact).
- Steps X1, B, T, I and F (REQ-000000028 to 032, in the catalog, each added with `lab service create <id> --catalog`): one
  service per idea of plan section 5, each with a committed card under `docs/lab/cards/`. Decision ideas (`h-d1` to `h-d5`,
  `o1`, `o2`, `o3`) and training ideas (`h-t1` to `h-t6`, `o4`) run through the shared families of `lab/hypothesis.py`
  against one baseline each and store `trial_cells` and `trial_verdicts`; config spans outside `Ctx.window` are refused.
  `x1-qlib-check` compares our trees with Qlib's LightGBM on identical Alpha158 features (`lab/alpha158.py`, an MIT port),
  labels and folds; `x1-qlib-native` runs Qlib itself in a Python 3.12 environment (a pinned environment may name its
  interpreter). `h-i1`, `h-i2` and `h-i3` are studies; the EDGAR client (`lab/edgar.py`) takes its contact only from the
  lab's local config, stays under 10 requests per second and drops restricted issuers before any request. `h-f1-kronos`,
  `h-f1-timesfm` and `h-f1-chronos` are forward-only scorers that write `shadow_scores`, which `shadow-eval` evaluates; no
  historical test of a foundation model counts. `s3-news-shadow` (REQ-000000036) scores S3-NEWS forward with no order placed and
  keeps its own paper book against whole-share SPY and noise, replayed on bars kept as first seen; it is not a `shadow-eval` source.
- `fixed-aggressive` (lab project FixedAgressive, REQ-000000050, a scorer at close + 130 min, card `docs/lab/cards/fixed-aggressive.md`):
  a forward paper book in its own `service.db`. Each run fills the last decision's orders at the open of the session after it
  (broker cost model, SEK), marks the book beside SPY and the equal-weight fixed list, scores every company of the snapshot (trees
  refitted on rows whose labels were known, or momentum), decides inside the fixed list only (`fixed_aggressive.plan_day`: sell the
  weakest holding, at least one a day unless "Sell every day" is off, buy the best fixed company not held, `holdings` 4 by default)
  and records outsiders scored above a fixed company as swap suggestions (`fixed_aggressive.suggestions`); swaps and suggestions are
  judged `horizon` sessions later. Its settings (`catalog.FIXED_AGGRESSIVE_SETTINGS`) are changed on the project's tab; a new starting
  cash or broker starts a new book.
- `fixed-aggressive-backtest` (card `docs/lab/cards/fixed-aggressive-backtest.md`): the same rule on the development window, 3, 4 or
  6 holdings, forced daily sale or swap only if better, against the champion layer through `lab/layers_b.run_family` (T1 rule on the
  real scores, `symbols` and `min_bars` in the config choose the panel). Rule in `lab/fixed_aggressive.py`.
- `fixed-aggressive-b-past` (lab project FixedAgressiveBPast, REQ-000000051, card `docs/lab/cards/fixed-aggressive-b-past.md`): the
  FixedAgressive swap replayed from 2025-01-01 with 10,000 SEK on every scored company (no fixed list), session by session with the
  book code of `fixed-aggressive` (`fill`, `mark`, `mature`) and the same tab view; scored by the engine's saved models (`models/current.json`,
  `lab/saved_models.py`; price models, as `Trader.decide`), never refitted. Each decision is a plan approved before any order exists
  (`approve`: reserve kept, budgets proportional to expected growth, cap per company, at least 2 holdings; table `book_plans`) and
  adapted at the open (`execute`: spares replace what cannot be bought, leftover cash by weight). The `prices_path` setting reads another price file (the Stockholm one written by `tools/fetch_stockholm_prices.py`) and broker `avanza-start-se` models Avanza's Start class (`broker.STOCKHOLM`, `order_broker`). Manual; a run replaces the last replay.
- `rotation-grid` (lab project RotationGrid, REQ-000000052, card `docs/lab/cards/rotation-grid.md`): hold N companies and force-swap
  one every P calendar days, over a grid of universe (US snapshot, or the Stockholm file), broker, starting cash, P and N (fixed or
  adaptive), on a 5-year replay. `lab/rotation.py` is the database-free simulation (the same plan, reserve and adaptation as
  `fixed-aggressive-b-past`), `lab/services/rotation_grid.py` scores once per session with the saved models and runs the grid, and
  `lab/rotation_report.py` writes the self-contained interactive report (`rotation_report.html` beside `rotation_results.json`).
- First services: `snapshot` and `shadow-champion` (forward scores of the control models, the yardstick for every other
  scorer). The bake-off harness (`python -m little_trading.lab`) is unchanged.

## Dependencies

Python >= 3.10. Dev: pytest. Run: `python -m little_trading <command>` with `PYTHONPATH=src`
(or install the package for the `little-trading` script).
