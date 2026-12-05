# Card: rotation-grid

Service `rotation-grid` (`src/little_trading/lab/services/rotation_grid.py`, engine `lab/rotation.py`, report `lab/rotation_report.py`).
Lab project RotationGrid (REQ-000000052).

Hypothesis: A forced swap of one company every P days, inside a book of N companies scored by the engine's saved models, has a
  region of (N, P, broker, starting cash) where it earns net of fees, and that region is wider than a single lucky variant.
Change: 11,250 variants: US (411 companies) and Stockholm (50) x their brokers x starting cash 10k to 30k SEK x P 7 to 400 calendar
  days x N 4 to 10 or adaptive (2,000, 3,000 or 5,000 SEK a company, at most 10). Each swap sells the weakest-scored holding and buys the
  best-scored company not held; 10 % of the equity stays in cash; a purchase is split by score; what the budget cannot buy is replaced.
Family: decision layer
Baseline: SPY in SEK and the equal-weight universe, bought on day one.
Metric: net return, CAGR, drawdown, Sharpe, Sortino, Calmar, fees and 12 more, per variant, in the report.
Pass rule: none. An exploration that trains and selects nothing; P above 100 days is a benchmark.
Variants: 11250
Window: 5 years to the newest snapshot session (not the holdout)
Leak test: tests/unit/test_lab_rotation.py::test_a_decision_uses_only_scores_of_the_previous_close
Notes: The markets are never mixed (one market per view in the report). The saved models were trained on data that includes the replay and the universes are today's survivors, so every return is
  optimistic; read rankings, not levels. Only brokers that file the tax for a Swedish resident (an ISK) are modelled: every Avanza class (Start, Mini, Small, Medium, Fast Pris) and Nordnet Mini, Small, Medium, each in both markets; Interactive Brokers was removed. Fees of Nordnet, Avanza Medium and Fast Pris are assumptions. Reported per variant: first-year, average yearly and last-year return, and the loss in fees (% of starting cash), all net of fees. Each variant starts its swap
  calendar on day one, so neighbouring P values differ by phase luck: average over starting phases before trusting a single P.

Metrics and rebalancing (REQ-000000052): profit is (sells - buys - fees) / starting cash with every holding sold at the last close; profit after tax takes 30 % of a positive profit; fee drag is fees per year over the average account value (fees over starting cash punished lucky, growing accounts); alpha is against the market's own equal-weight universe (SPY stays as a second figure). Each P the weakest-scored holding is sold, the best not-owned company is bought, and the cash is spread over every company below its score-proportional target, trimming an overweight company only when worth its fee.

News (REQ-000000052): US variants run twice, Price only and Price + news (lab/news_signal.py: word-based headline scores from the snapshot's news table, decayed, blended into the price score; a headline counts from its own session, never earlier). Stockholm has no headlines. Headlines start in 2024-11 for ~60 companies and cover all 411 only from 2026-07; the word score's rank correlation with the next 5 days was ~+0.016 then ~0.000. 16,500 variants.
