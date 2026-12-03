# Card: FixedAgressive backtest, a daily swap of the weakest holding inside the fixed list

Service `fixed-aggressive-backtest` (`src/little_trading/lab/services/fixed_aggressive_backtest.py`, layer
`fixed_aggressive.swap_daily`). Lab project 1 of the web app's Lab > Projects page (REQ-000000050). The forward paper book
that trades the rule every day is `fixed-aggressive` (card `fixed-aggressive.md`).

Hypothesis: Selling the holding with the lowest predicted improvement every day and buying the best-predicted company not
  held, inside the fixed list only, nets more than the champion's monthly top-10 at 10,000 SEK, if the model's daily ranking
  carries enough edge to pay a daily trade's courtage minimum and currency fee. Prior: low.
Change: After each close the Stage-1 model scores the fixed companies (`universe.FIXED`, restricted issuers dropped by the
  panel); at the next open the lowest-scored holding is sold (at least one a day) and the highest-scored company not already
  held is bought in its place. A company already owned is never bought, a name sold today is not bought back today, and held
  names are never resized. Equal weight over 3, 4 or 6 holdings; the control "if-better" swaps only when the newcomer scores
  above the name it replaces.
Family: decision layer
Baseline: the champion layer (hypothesis.BASELINE_LAYER, decision.d1 every 21 sessions, 3 % band) on the same fixed-list
  panel, scores and broker cost model (avanza-mini, 0.05 % slippage).
Metric: daily net return in SEK at the 10,000 SEK design target, paired with the baseline; 50,000 SEK reported as sensitivity.
Pass rule: T1 for decision layers: the paired monthly block-bootstrap difference in net return has a 90 % interval above 0 on
  both spans (judged on the real Stage-1 tree scores; planted edges 0.03, 0.10, 0.30 and noise are calibration).
Variants: 6
Window: development 2019-2023 (spans 2019-01-02 to 2021-06-30 and 2021-07-01 to 2023-12-29)
Leak test: tests/unit/test_lab_fixed_aggressive_backtest.py::test_the_swap_targets_never_depend_on_later_data
Notes: 6 variants are 3 portfolio sizes times forced or if-better. Companies with under 300 stored sessions (for example
  recent listings) are left out of the panel, so the list is shorter than 12 until they have history. The champion on a list of
  at most 12 names holds almost all of them, so it is close to equal weight of the fixed list; the benchmark column
  (equal weight) is in the cells. Daily trading at 10,000 SEK pays the courtage minimum on every fill, so a pass is unlikely.
