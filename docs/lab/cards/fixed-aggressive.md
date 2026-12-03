# Card: fixed-aggressive

Service `fixed-aggressive` (`src/little_trading/lab/services/fixed_aggressive.py`, rule `fixed_aggressive.plan_day` and
`fixed_aggressive.suggestions`). Lab project 1, FixedAgressive (REQ-000000050); its tab is Lab > FixedAgressive.

Hypothesis: A paper book that every session sells its lowest-scored holding and buys the best-scored fixed company not held
  beats SPY and an equal-weight book of the fixed list net of fees; and companies outside the fixed list that score above a
  fixed company outperform it over the horizon (evidence that the fixed list should change).
Change: After each close every company of the snapshot is scored (Stage-1 trees refitted on rows whose labels were known, or
  the 20-session momentum rule); only fixed companies are traded at the next open: the weakest holding is sold (at least one a
  day, or only when a better one scores higher with "Sell every day" off), the best fixed company not held is bought, never one
  already owned, with 4 holdings by default (the user's setting). Outsiders scored above a fixed company are recorded as swap
  suggestions and never traded.
Family: decision layer
Baseline: SPY and the equal-weight fixed list over the same sessions; a swap against the company it sold; a suggestion against
  the fixed company it would replace.
Metric: Net return of the book in SEK (broker cost model, avanza-mini by default) against both baselines; share of swaps and of
  suggestions whose bought company beat the other over the horizon (5 sessions by default).
Pass rule: T3 shadow: forward in time, at least 60 sessions, ahead of SPY and of the equal-weight fixed list net of fees, and
  more than half the matured suggestions won; no gate failure.
Variants: 1
Window: forward only (T3 shadow), no historical window
Leak test: tests/unit/test_lab_fixed_aggressive.py::test_a_decision_uses_no_session_after_it
Notes: Settings changed on the tab apply from the next run; a new starting cash or broker starts a new book and keeps the old
  one. The development-window backtest of the same rule (6 variants) is service `fixed-aggressive-backtest`.
