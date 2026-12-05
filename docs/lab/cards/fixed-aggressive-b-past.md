# Card: fixed-aggressive-b-past

Service `fixed-aggressive-b-past` (`src/little_trading/lab/services/fixed_aggressive_b_past.py`, rule `fixed_aggressive.plan_day`).
Lab project FixedAgressiveBPast (REQ-000000051); its tab is Lab > FixedAgressiveBPast.

Hypothesis: The FixedAgressive daily swap, with no fixed list (every scored company may be held), would have grown 10,000 SEK
  net of fees since 2025-01-01 more than SPY. An illustration of past gains, not a test: nothing is trained for selection.
Change: Replays the book session by session from the last session before 2025-01-01: after each close every company is scored
  (rows up to that close only; trees refitted every 21 sessions on rows whose labels were known, or momentum), the weakest
  holding is sold and the best-scored company not held is bought at the next open, through the broker cost model, 4 holdings.
Family: decision layer
Baseline: SPY and the equal-weight index of every company of the panel over the same sessions.
Metric: Equity in SEK of the book against both baselines.
Pass rule: none. It is a replay and not a candidate for the live engine.
Variants: 1
Window: 2025-01-01 to the newest snapshot session (not the holdout)
Leak test: tests/unit/test_lab_fixed_aggressive_b_past.py::test_the_replay_starts_on_the_start_date_trades_any_company_and_uses_no_later_session
Notes: The snapshot's companies are today's survivors, so the replay is flattered. At 10,000 SEK a share priced above one
  holding's part (2,500 SEK with 4 holdings) cannot be bought and its order is cancelled.
