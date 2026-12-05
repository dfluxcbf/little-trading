# Card: fixed-aggressive-b-past

Service `fixed-aggressive-b-past` (`src/little_trading/lab/services/fixed_aggressive_b_past.py`, rule `fixed_aggressive.plan_day`).
Lab project FixedAgressiveBPast (REQ-000000051); its tab is Lab > FixedAgressiveBPast.

Hypothesis: The FixedAgressive daily swap, with no fixed list (every scored company may be held), would have grown 10,000 SEK
  net of fees since 2025-01-01 more than SPY. An illustration of past gains, not a test: nothing is trained for selection.
Change: Replays the book session by session from the last session before 2025-01-01. After each close every company is scored by
  the engine's saved trained models (`models/current.json`, price models, never refitted) from bars up to that close. A plan is
  approved before any order: the weakest holding is sold, the best-scored companies not held are bought, 10 % of the equity is
  kept back, each company gets a share of the rest proportional to its score (at least half an equal share, at most 40 % of the
  equity), at least 2 companies are held. At the next open the plan is executed through the broker cost model and adapted: a
  company with no price or whose budget buys no share is replaced by a spare, and leftover cash goes to the plan's companies.
Family: decision layer
Baseline: SPY and the equal-weight index of every company of the panel over the same sessions.
Metric: Equity in SEK of the book against both baselines.
Pass rule: none. It is a replay and not a candidate for the live engine.
Variants: 1
Window: 2025-01-01 to the newest snapshot session (not the holdout)
Leak test: tests/unit/test_lab_fixed_aggressive_b_past.py::test_the_replay_starts_on_the_start_date_trades_any_company_and_uses_no_later_session
Stockholm variant: set `prices_path` to the file `tools/fetch_stockholm_prices.py` writes (50 large Stockholm companies, SEK bars
  converted to USD at the day's SEK=X, SPY as calendar) and the broker to `avanza-start-se`: no courtage and no currency fee
  until 500 orders in 12 months or 50,000 SEK of savings, then `avanza-mini-se` for good (0.25 %, 1 SEK minimum). The restricted
  list applies as always. Run with it, the replay ended at 10,925 SEK (+9.3 %, 3,807 SEK of Mini fees after the Start class ended
  on 2025-11-14) against 7,710 SEK with Mini all along and 7,816 SEK on the US snapshot at Avanza's US-stock costs.
Notes: The saved models were trained on data up to 2026-11-25, which includes 2025, and the snapshot holds only today's
  companies, so the replay is optimistic. News models are left out (no headline history). Daily trading at 10,000 SEK pays the
  courtage minimum on every fill; read the fees in the tab.
