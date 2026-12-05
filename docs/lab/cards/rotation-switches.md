# Card: rotation-switches

Service `rotation-switches` (`src/little_trading/lab/services/rotation_switches.py`, analysis `lab/switches.py`, engine `lab/rotation.py`, report `lab/rotation_switches_report.py`).
Lab project RotationSwitches (REQ-000000053).

Hypothesis: The researched improvements to the force-swap rotation (start-phase averaging, rebalance band, shrink toward equal weight, skipping stocks that
  just jumped, cash scaled with market volatility, a buy/hold margin, and a news signal) help it net of fees, alone or together, against the rule as it was.
Change: Every permutation of the switches (648 per US base variant with the news signals, 216 for Stockholm) on the same 60 base variants per market (one broker, starting
  cash 10k/20k/30k SEK, P 14/30/45/60/100, N 4/6/8 or adaptive): 51,840 runs. Each switch is compared with its baseline value as a matched pair.
Family: decision layer
Baseline: every switch at its old value (one start phase, band 25 %, no shrink, no skip, no volatility scaling, no margin, price only).
Metric: profit, profit after 30 % tax, average/first/last-year return, Sharpe, drawdown, fee drag, effective number of holdings and the Deflated Sharpe, per permutation.
Pass rule: none. An exploration that trains and selects nothing.
Variants: 51840
Window: 5 years to the newest snapshot session (not the holdout)
Leak test: tests/unit/test_lab_rotation.py::test_a_headline_counts_from_its_own_session_never_before_and_fades
Notes: Same look-ahead caveat as rotation-grid (models trained through the replay), so read the differences between switches, not the levels. The news switches can only change
  the last years (headlines start 2024-11 for ~60 companies, all 411 from 2026-07); the finance word list is compact and hand-written, not Loughran-McDonald. A clean
  out-of-sample test needs models retrained before a cut date, which is a training task and was not done.
