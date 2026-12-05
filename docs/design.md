# Design

## Purpose

little-trading simulates automatic stock trading on real market data. It reads live prices, subscribes to
company news, decides when to buy and sell, and recommends stocks. It is a **paper-trading** tool: it never
places real orders and holds no brokerage credentials.

## Goals

- Read live and historical prices (REQ-000000001) and company news (REQ-000000002).
- Trade on three horizons: day, week, two-week (REQ-000000003).
- Include Jeff, a locally hosted model trained on the user's own data, in every decision (REQ-000000004,
  REQ-000000005).
- Simulate automatic buy/sell with fees, stop loss and holding limits (REQ-000000006).
- Recommend stocks from a watchlist (REQ-000000007), from a CLI that also works offline (REQ-000000008).
- Never touch a restricted issuer (REQ-000000009): see Restricted issuers below.
- Run the strategy over the last N days of real prices from a starting amount and report what it would
  return after fees and tax (REQ-000000010): see Run below.
- Keep running as a dry run on real prices and news with fake money (REQ-000000012), with several trained
  models weighted by measured skill (REQ-000000013), and a web app and logs to follow it and improve the
  software (REQ-000000014), over fixed and dynamically picked companies (REQ-000000015): see Dry-run server
  below.
- Cost every fill as a real Swedish account would, in SEK at Avanza or Nordnet, with the tax of an aktie- och
  fonddepå (REQ-000000021): see Broker costs below.
- Hold the market index by default and keep measuring the models without acting on them (REQ-000000035): see
  Strategy under Dry-run server.

## Non-goals

- Real order execution, shorting, leverage, options.
- Financial advice: simulated results say nothing about future returns.
- Intraday tick data or order-book modelling.

## Core concepts

- **Horizon**: bar interval, indicator windows, max holding period and stop loss (`horizons.py`).
- **Signal**: BUY / SELL / HOLD with a score in [-1, 1] and a rationale.
- **Jeff**: logistic regression predicting P(price is higher after the holding period) (`jeff.py`).
  Assumption: "Jeff" in the task is the name of the local, custom-trained model; it is an interface
  (`predict(features)`), so a larger local model could replace it later.
- **Score**: `0.5 * technical + 0.25 * news + 0.25 * (2 * P_jeff - 1)`; BUY at >= 0.15, SELL at <= -0.15.
  Without Jeff the other two weights are renormalised.

## Focus strategy

The standard strategy of `serve` since 2026-11-26 (user's decision; it replaces holding SPY): never buy SPY; trade
weekly, monthly and yearly books aiming for high profit, with selling judged on daily data and independent of the
period bought for; at least 3 of 4 holdings from the fixed list.

| Book | Companies | Momentum ranked on | Sold below its high since the buy | Longest hold, sessions |
|---|---|---|---|---|
| month | fixed | 63 sessions | 45 % | 63 |
| year | fixed | 126 sessions, skipping 21 | 30 % | 400 |
| week | fixed | 5 sessions | 30 % | 20 |
| month-any | any watched | 63 sessions | 45 % | 63 |
| day (leftover cash only) | any watched, after a one-session fall of 12 % or more while up over 200 sessions | the fall | none | 1 |

The day book lost money in the test: every one of 40 daily-bar day-trade rules lost after costs on 2005-2018 (a round
trip of a 4,000 SEK slot costs about 1 %). The one kept lost least: 33 trades, -0.6 % each; on 2019-2026 54 trades,
-2.2 % each. It is here because the user asked for day trading. It sells in the first round of the next session.

The models' action ranks before momentum. Each book's settings were the best for yearly growth on 2005-2018.

| The four books, 20,000 SEK, with broker costs | Yearly growth | Worst fall | Equal weight of the same companies |
|---|---|---|---|
| 2005-2018 (settings chosen here) | 20 % | -50 % | 22 %, -48 % |
| 2019 to November 2026 | 39 % | -48 % | 32 %, -38 % |

Flattered numbers: the companies were picked today, with hindsight, and Yahoo's most active stocks, which the live
selection also considers, were not tested. The weekly book alone was weak on 2005-2018 (about 9 %/yr). A simpler
monthly 4-company momentum rule did better in both spans (28 % and 44 %/yr) and was not used, because the user asked
for the three periods and daily exits.

The fixed and pool companies and SPY keep all the price history Yahoo has; others keep ten years. The lab's snapshot
still starts at 2016-10-31.

### Rankers

The books' order of buying is selectable (`little-trading ranker NAME`, REQ-000000046), from the next round, without a
redeploy: `momentum` (the standard, described above), `trees`, `chronos`, `kronos`, `finbert`, `rl`, or `ensemble`
(mean percentile over the fresh ones, for companies at least two scored). The AI scores are the lab's forward scores of
the last session, read only (`rankers.py`); none older than 3 weekdays is used, and without one the books rank by
momentum and log a warning. A company the ranker did not score ranks after those it did. Exits and the day book do not
depend on the ranker. All AI scorers rank the next 5 sessions, shorter than most books hold.

| Ranker | What it is | Pretrained |
|---|---|---|
| `trees` | gradient-boosted trees on 18 price features (lab `shadow-champion`) | no |
| `chronos` | Chronos-2 forecast of the close (Apache-2.0) | yes |
| `kronos` | Kronos-small forecast of the candles (MIT) | yes |
| `finbert` | FinBERT sentiment of 3 days of headlines | yes |
| `rl` | softmax policy trained by policy gradient on the market-relative 5-session return | no |

None has a verdict: the pretrained ones cannot be backtested (their training data covers the test years) and the lab
needs 60 matured sessions. `h-f1-kronos-4g` and `h-f1-chronos-4g` are 4 GB copies beside the original services, which are kept (user's
decision, 2026-11-27); a ranker takes the newer session of the two. `shadow-eval-ai` evaluates beside `shadow-eval`.

Left out: TimesFM 3.0 (weights licensed for non-production use only; it stays a lab
shadow); published reinforcement-learning checkpoints (pickled files, which can run code when loaded, with
unverifiable claims); LLM trading agents (they need a paid API or a large local model).

## Restricted issuers

The user works in R&D at Volvo Cars, so the employer, the Geely group and its stakes, and some Volvo Cars
suppliers and partners carry insider-trading risk (EU MAR, Volvo Cars' insider policy). NVIDIA, Alphabet and
Qualcomm are not restricted: the user decided (2026-11-26) that their access to information puts them at no risk
there. For the issuers that are listed the rule is strict (`restricted.py`):

- A built-in list matches ticker roots on any exchange and share class (`VOLCAR` covers `VOLCAR-B.ST`), and
  name patterns match the company name Yahoo reports, so a listing missing from the tickers is still caught.
- Built-in entries cannot be removed, disabled or overridden: there is no flag. A user file
  (`$LITTLE_TRADING_RESTRICTED` or `~/.config/little-trading/restricted.txt`, one ticker or `name: <regex>`
  per line) only adds. A named file that is missing or a bad pattern is an error, never a smaller list.
- Every command checks all its symbols before fetching anything and exits 2 naming the issuer; the data
  source refuses before the network call and again by reported name; `simulate`, `recommend` and `live`
  raise rather than skip; the portfolio refuses to buy; `live` refuses to run while holding one.


Market data + news -> features -> technical score / sentiment / Jeff -> signal -> simulated portfolio.
The backtest decides on bar i's close and fills at bar i+1's open (no look-ahead) and only uses news
published at or before the bar. `live` does one round per interval at the latest price and persists the
portfolio to JSON.

## Run

`run --starting AMOUNT --taxed X --duration DAYS [--broker NAME] [--dry-run]` is the proof of concept end to
end:

- It fetches real daily bars (Yahoo, `period1`/`period2`) for the last DAYS plus 365 days of history,
  aligned to the sessions every symbol traded. The window ends at the latest session, which may still be open.
- Jeff trains on the history only, so no decision sees data from after it; the strategy then trades the
  window at the broker's costs in SEK (see Broker costs; AMOUNT is SEK), deciding on a close and filling at
  the next open. `--taxed` defaults to 30, the aktie- och fonddepå rate.
- Positions open at the end stay open. `holding_value` marks them at the last close; `returned_value` is cash
  plus those holdings sold at the last close, less fees and X% tax on a positive net gain (losses pay none);
  `total_growth` is `returned_value / AMOUNT - 1`. An equal-weight buy and hold over the same window is
  printed beside it as the benchmark.
- Without `--dry-run` a JSON ledger of the trades and the summary goes to `runs/` (or `--ledger`). With it
  the detailed log below goes there instead (or `--log`). No order is ever placed either way.
- Symbols default to a watchlist of large US issuers (`run.DEFAULT_WATCHLIST`), checked against the
  restricted list like any other.

## Dry-run log

The dry-run log (REQ-000000011) is the material for improving the strategy, so it records inputs as well
as results:

- `software`, `config`: version, options, horizon, weights, fees, position size, data source, history used.
- `decisions`: one per symbol and session, with the features, Jeff's probability, the score and its
  components, the action, the open position, the outcome (`bought`, `sold`, `held`, `idle`, `buy_refused`
  with why) and the fill, plus `forward_return`: next open to the close `max_hold` sessions later, so a
  signal can be judged apart from how the portfolio happened to act on it.
- `equity_curve`: cash, equity, invested and the buy-and-hold benchmark per session.
- `diagnostics`: mean forward return and hit rate per action, buy refusals by cause, round trips by exit
  reason, exposure, fees, drawdown, per-symbol results, Jeff's weights and calibration in the window (Brier
  score, accuracy against the up rate), and `observations`: plain-language leads, also printed.

## Dry-run server

`serve --dry-run` acts as the real software would, with fake money. It never places an order. `--dry-run` is
required: without it `serve` refuses, because real trading is not implemented yet (REQ-000000016).

- **Strategy** (`--strategy`, REQ-000000035). The standard, `index`, holds SPY: while the market is open it buys
  whole shares at today's market bar's close plus slippage with the cash that covers them and their costs (on
  10,000 SEK one share, about a quarter stays cash), and adds a share when the cash covers another. With no bar of
  today it buys nothing and a later round retries, because SPY is never sold and a wrong entry would stay. SPY is sold
  by no stop loss, maximum hold or score. Anything else still held is sold at its price of the round; with no price of
  today it stays until a round has one. The models keep training and deciding on the watchlist, and every decision is
  stored and not acted on, with the outcome `not_acted`, or `held`, `bought` or `sold` for a position the index
  strategy itself kept or moved. SPY is decided every round, so the web app has its price from the round it is bought;
  its rows stay out of the live evaluation, since its votes are not stock predictions. Held SPY is watched like any
  held stock, once per refresh; it stays out of the training set, the candidates and the news collection, so the lab's
  data does not change, unless SPY is named as a fixed company, which trains and collects news as any other. The
  benchmark is still fractions of SPY from the first round, so the gap to it is the idle cash, the fees and the
  entry. Both are price return: dividends are not modelled (see Broker costs), which under a hold with no end date
  understates equity every year by the held share's dividends and the benchmark by those of its larger holding (on
  10,000 SEK about 1.3 shares against one), so the gap to the benchmark also looks smaller than it is. `--strategy models`
  is the off switch: it trades as the rest of this section describes, and a SPY position left from `index` then follows
  the same rules. Decision, Acting on a decision and Trading below say what the models do, and they act on money only
  under `models`. The strategy is shown in the web app, the report and each server start.
- **Stopping and starting again** (REQ-000000016). The server can be stopped at any time (Ctrl+C) and started
  again later; it continues with the same portfolio, rounds, news, models and selection. At every start it first
  catches up, and nothing trades, fetches news on schedule or runs daily jobs until that has succeeded: daily
  prices for every session missed while stopped, training with the running code, the dynamic selection, the
  Google News history missed (up to today), the latest headlines, retraining with them, the daily jobs of the
  sessions that closed while it was stopped (run once, for the latest: evaluation, lessons, report), and a look
  at each open position at today's price, noting those the first round will sell. If SPY or a held stock
  has no fresh price, or news history fails for more than a quarter of the companies, the catch-up fails and
  is retried every five minutes. Missed rounds are not replayed: a real trader could not have acted while
  stopped, so under `--strategy models` a stop loss crossed meanwhile is acted on in the first round after the
  catch-up, at the price of then. Rounds keep their 15-minute spacing across a restart. Each downtime (when, how long, complete
  sessions missed, whether the stop was clean) is kept and shown in the web app and the report. The first
  start of a new data directory takes about 15-20 minutes, mostly news history.
- **Starting fresh** (`--start-fresh`, REQ-000000018). When the software changed or its past decisions no
  longer say anything about it, a new dry run starts without them: the whole database is first copied to
  `archive/<UTC time>/little-trading.db`, then the portfolio, rounds, benchmark, decisions, trades, equity,
  lessons and selections are cleared and a new portfolio opens with `--starting`. Prices, news, model runs,
  the event log and server starts stay, so there is no long backfill. The web app and the report list each
  fresh start. Any start refuses while another server uses the data directory (its running marker is set and
  its heartbeat is under two minutes old).

- **Data.** Ten years of daily Yahoo bars (split-adjusted) are backfilled once per symbol and refreshed after every close; during the session
  each round uses the stored history plus today's partial bar. SPY is always loaded as market context. News
  comes from Yahoo Finance RSS and Google News RSS every 15 minutes; Google News date searches backfill about
  four months of headlines before the server acts, and a background loop (`news-history`) deepens the fixed
  companies to two years afterwards (a week per request, resuming after a stop, retraining once when done), stamped with the date only, so they count from the end of that day.
- **Models** (`learners.py`, `training.py`): Jeff (4 features), `technical` (the hand-written rule of short
  momentum, trend and RSI, measured like a model instead of trusted), `price-logistic` (18 price features with market
  context: returns, volatility, RSI, moving-average ratios, MACD, Bollinger %b, 52-week range, volume, gap,
  market and relative returns), `pattern-knn` (the 20-session shape matched against the past) and
  `news-bayes` (naive Bayes over headline words and word pairs, labelled by whether the stock beat SPY over
  the horizon); `news-lexicon`, the old word list, is measured beside them as a reference. Validation is the
  latest quarter of sessions after a horizon-long embargo. Naive Bayes, the neighbours and the word list give
  badly scaled scores (the first live run measured news-bayes at a Brier skill of -0.69), so they are
  calibrated by Platt scaling on the latest fifth of their training sessions; logistic models are calibrated by
  their loss. Training takes seconds, so the server retrains on every start as well as after every close. A model's weight is its Brier skill when positive
  on enough validation samples, else 0. Conviction is the combined skill over 0.02, capped at 1.
- **Learning carries over** (REQ-000000019). Retraining never starts from nothing: Jeff and `price-logistic`
  continue from their previous weights (same standardisation, L2 pulling towards the previous weights rather
  than 0), and every company ever watched keeps training the models after it leaves the picks
  (`known_symbols`). Naive Bayes and the neighbours are their data, which is all kept. Each training run is
  saved to `models/history/` (the newest 60). Validation starts only from weights saved before the validation
  period, so carrying weights over cannot leak validation data into the skill. Restarts and `--start-fresh`
  keep all of this; a fresh start resets the portfolio and its decisions, not what was learned.
- **Decision** (`engine.py`, REQ-000000017): `conviction * skill-weighted model votes`. Only models with
  measured skill vote, so with none the score is 0 and, under `--strategy models`, the trader waits; the first version mixed in the
  unmeasured technical score at 40% or more, which on its first round signalled BUY for 39 of 50 companies and
  spent all the cash at once. A vote is the model's probability against its training base rate in units of 10
  points, clipped to [-1, 1], so a model that only echoes "the market usually rises" does not count as bullish.
  News models vote only with headlines from the last 72 hours, weighted by recency (24-hour half-life).
- **Acting on a decision** (REQ-000000017, `--strategy models` only). A BUY (score at least +0.15) or a SELL by
  score (at most -0.15) must repeat in 3 consecutive rounds, each within 45 minutes of the next, before it is acted on; until then
  the decision is stored as `waiting` ("BUY signal 2/3 rounds, confirming"). At most 1 buy per round and 2 per
  day, so cash goes in gradually; a stock sold is not bought back for 2 sessions. The risk exits, stop loss and
  max hold, act at once. Every decision stores why it was taken, waiting included.
- **Companies** (`universe.py`). 12 fixed companies (`universe.FIXED`, or the ones named on the command line)
  plus 30 picked at start and after every close (`--dynamic`), plus anything still held. Candidates are a
  built-in pool of tech companies (the user's candidate list) plus Yahoo's 100 most active US stocks of the day; restricted
  issuers, non-US listings, stocks under $5 or a $2B market cap and those trading under $20M a day are
  dropped. The rest are ranked by the strategy's own decision score, then by dollar volume (while no model has
  skill every score is 0, and the most traded large companies are picked rather than the most volatile); the best 30 are watched, and a
  previous pick stays while it ranks in the top 45 so the list does not churn. Every day's full ranking is
  stored, and the evaluation compares the picks' next-horizon returns with those of the candidates left out.
  Fixed companies get two years of news history (the first four months before the server acts), new picks one month. Models train on every company whose prices are stored (the watched ones and the whole candidate pool, about
  190, minus restricted ones), each with ten years of prices (every third session) and four months of news
  deepened in the background; at most 12,000 price samples per logistic fit, thinned evenly.
- **Trading.** Rounds every 15 minutes while the US regular session is open (Yahoo's trading period, so
  holidays are skipped). Under `--strategy models`: sells first (stop loss, max hold in sessions, confirmed SELL
  score), then confirmed BUY
  candidates best score first, within the pacing, each up to 20% of equity, at most 6 positions, the broker's
  costs (see Broker costs) and 0.05% slippage per fill. The
  benchmark is SPY bought with the starting amount at the first round and held: with a changing list, the
  market is the fair comparison.
- **Equity curve.** A point per round, after each catch-up and after the close (at closing prices), against
  SPY bought with the starting amount at the first round. With the market closed it does not move.
- **Learning loop.** After each close: final bars, retraining, a new selection, news history for new picks,
  the live evaluation of matured decisions (what
  each action and each model's votes were followed by), lessons, and `reports/<date>.md`.
- **Following it.** The web app (`web.py`, port 8765, localhost by default; read-only for trading) shows equity against
  the benchmark, positions, trades, every decision with its inputs, votes, explanations and headlines, the
  news feed, the model leaderboard and its history, lessons, the live evaluation, the event log, loop status
  and results by software version. Every event also goes to `logs/<date>.jsonl`; `report` (and the web app's
  "Report for Claude" tab) writes the Markdown summary meant to be handed to Claude with the code.
- **Every fixed company** (REQ-000000047). The Universe tab lists each fixed company with its stored history, last
  close, whether it is held and its latest decision, and the Decisions tab lists a watched company with no decision,
  saying why: a company with fewer than 61 sessions of history (such as ANT, listed in November 2026) is skipped by every
  round, since the longest feature needs them.
- **Holdings vs fixed** (REQ-000000048, `holdings.py`). A tab compares the companies held with the fixed ones over 1
  week, 1, 3 or 6 months, a year, or since the dry run started: each one's price change (to the latest round's price
  while the market is open), its worst fall from a high in the period, a held position's account gain since its buy,
  the equal-weight mean of each group against SPY and the dry run's equity, and a chart of each company's change. A
  company with less history than the period is measured from its first session and marked.
- **Lab projects** (REQ-000000049, `lab_projects.py`). Lab > Projects is where the user writes an experimentation
  project: a title and goals. "Ask Claude to implement" starts `lws agent run-task` for little-trading on a new
  feature branch with manual review, with a brief that keeps the work in the lab (a service, its card, network-free
  tests that train, test and evaluate decision making, the lab's windows and trial ledger; never the live engine,
  server, store or portfolio; restricted issuers excluded). The page shows the run's status, branch and Claude's
  summary, read back from `lws agent runs` at most every 20 seconds while a run is active. Nothing reaches `dev` until
  the user finishes the branch in little-workshop. Projects live in `<data dir>/lab/projects.db`, apart from the live
  database. Once a project's service is deployed, the project gets its own tab after Projects (REQ-000000050) with its
  statistics, Start and Stop, and the settings its catalog entry declares, sent to the lab's control socket; these and
  the projects are the web app's only writes, accepted only with the page's own `X-Little-Trading` header and a
  matching Origin, so another site cannot start a run or change a setting. The first is FixedAgressive: a forward
  paper book that trades only the fixed list (4 holdings by default, the weakest sold at every open) while every
  company is scored and outsiders that score higher are suggested as swaps. FixedAgressiveBPast replays that rule from 2025-01-01 on every company, to show what it would have earned two years ago; it trains and selects nothing. Each run uses the user's Claude Code usage, and the page says so
  before starting one.
- **On the phone.** The web app is installable (a PWA, `pwa.py`): a manifest, a service worker and icons, so
  Android installs it from Chrome as an app. The service worker only keeps the page itself for opening while
  offline; the data is live and never cached. little-workshop runs the server (port 8775) and publishes it on
  the tailnet as `svc:little-trade`, which gives it the HTTPS address an installable app needs.
- State lives in `~/.local/share/little-trading/` (`--data-dir`): `little-trading.db` (SQLite), `models/`,
  `logs/`, `reports/`. The portfolio persists across restarts; `--starting` applies to a new data directory.

## Broker costs

The account the software will trade real money in is a Swedish **aktie- och fonddepå in SEK** at Avanza or
Nordnet (not yet decided), so the dry run and `run` cost every fill as that account would (`broker.py`,
REQ-000000021). `--broker` picks a courtage class; the default is `avanza-mini`.

- **Courtage** per order: a percentage with a minimum. Avanza's minimum is in USD on US stocks (Mini 0.25%,
  at least 1 USD); Nordnet's is in SEK (Mini 0.25%, at least 9 SEK). The small and medium classes are presets
  too.
- **Currency conversion**: the SEK is converted to USD on a buy and back on a sell at that day's USD/SEK rate
  (Yahoo `SEK=X`), and each conversion pays 0.25% on top. Equity, cash, fees and gains are SEK; prices per
  share, the stop loss and the gain per share stay in USD. The web app's positions show both results: the USD change
  per share, and the account's gain against the SEK the position cost, fees and exchange rate included, before
  selling costs.
- **Whole shares**: neither broker documents fractional US shares, so a buy is whole shares. With a small
  account the 20% position budget can be less than one share with its costs: the buy is refused and the
  decision says what one share would cost.
- **Tax**: 30% of each calendar year's net realised gain, losses on listed shares offsetting gains in full
  (the 70% deduction against other income lies outside the account). A gain is SEK received less SEK paid,
  fees included, each at its own day's rate, as the tax return counts it. Tax is paid with the next year's
  return, so it is shown as an estimate and not taken from the cash.
- **Benchmark**: SPY bought with the starting SEK at the courtage rate and the conversion fee, in fractions
  (the market, not what a small account could buy), valued at today's rate.
- The web app and the report show fees paid (courtage and conversion), the estimated tax per year, and what the
  same fills would have cost at each preset, which is the comparison for choosing the broker.
- A portfolio keeps the broker it was opened with; `--start-fresh` opens one at another. Portfolios opened
  before brokers were modelled stay the USD account with a flat 0.1% fee. `simulate` and `live` still use it.
- Fees were checked on 2026-10-26 (Nordnet's price list; Avanza's from comparison sites, as its price list
  did not load). Check the broker's current price list before trusting a preset with real money.
- Not modelled: dividends and their 15% US withholding, US regulatory fees (SEC, FINRA) if a broker passes
  them on, the bid-ask spread beyond the slippage, and Nordnet's currency account (0.075%, only for some
  customers).

## Known limits

- Yahoo endpoints are unofficial and may change or rate-limit; sources are injectable. A news request answered
  with HTTP 429 is retried twice (after the Retry-After seconds up to a minute, else 5 then 15 seconds), and a
  failed company keeps the pause before the next one, so a rate limit is not hammered (REQ-000000042).
- Historical news is thin: Google News date searches return up to 100 headlines per query and dates only,
  so `news-bayes` starts from a few thousand labelled headlines and improves as the server collects more.
  `run` and `simulate` still have no historical news.
- Google News RSS is for personal, non-commercial use, which is how this app uses it.
- Sentiment is a word lexicon, not a language model.
