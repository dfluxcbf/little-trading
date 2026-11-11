# Card: S7, strategies from insider transactions (Form 4)

Copied from `docs/lab/cards/TEMPLATE.md`. Service `s7-insider` (`src/little_trading/lab/services/s7_insider.py`, not built, not
created, not run). Plan: `docs/plans/strategies.md`, whose layer, spans, champion, noise runs and pass rule this card reuses
unchanged. Check it with `little-trading lab card check docs/lab/cards/s7-insider.md`. Committed 2026-11-10, before any code or
data for it exists, by the scheduled task `improvingtrading`.

Hypothesis: Corporate insiders trade on information the price does not yet hold, and the part of it that is not routine
  (Cohen, Malloy and Pomorski 2012) lasts for months, so a 5-name book of the names with the most net insider buying, swapped
  at most 2 names a quarter, keeps more money than equal weight of the same universe at 10,000 SEK. This is new information:
  nothing in the live system or the lab reads Form 4 today (catalog item F025 in docs/research/news.md). Prior: low, about 1 in
  10 for passing T1 and the eligibility rule. Against it: the published effect is mostly in small and value firms, large-cap
  open-market purchases are rare, the evidence after 2015 for US large caps is vendor research only, and the 2022 Rule 10b5-1
  amendments are reported to have cut the net-purchase effect by about three quarters from 2023 (ScienceDirect, 2026), which
  touches span B's last year and every forward session. What would disprove it: money over equal weight at or below 0, or below
  the 90th percentile of the noise runs, in either development span, for all three variants.
Change: Three strategies, all through the fixed layer L5 of docs/plans/strategies.md section 4, unchanged: at most 5 names,
  about 2,000 SEK a slot; held names stay inside the top 15; at most 2 swaps at a rebalance; held names never resized; a new
  name must fit its slot as one whole share at its estimated true price, else not bought; no-trade band 0.06; the 63-session
  clock phased after earnings season; avanza-mini, 0.05 % slippage, 10,000 SEK.
  Data: the SEC Insider Transactions Data Sets (quarterly zips of Forms 3, 4 and 5 as filed, tables SUBMISSION, REPORTINGOWNER,
  NONDERIV_TRANS), fetched through the lab's EDGAR client with the contact from the lab's local config, under 10 requests a
  second, cached in the service's own directory. Only Form 4 and 4/A, non-derivative table, transaction codes P (open-market
  purchase) and S (open-market sale), matched to a panel name by the issuer CIK. Restricted issuers are dropped before any
  request and before any score. A transaction is known from the close of the first session after its filing date (the data sets
  give the date, not the time), and never earlier. An amendment counts from its own filing date and changes nothing before it.
  Only quarters inside the window Ctx.window grants are fetched for scoring; the 3 calendar years before a span's first review
  are fetched only to classify insiders.
  Lookback: transactions known in the 126 sessions up to and including the review session.
  Routine and opportunistic (Cohen, Malloy and Pomorski): an insider (RPTOWNERCIK) is routine at a review if they traded P or S
  in the same calendar month in each of the 3 previous calendar years, using filings known by the review; opportunistic if they
  traded in each of those 3 years and is not routine; unclassified otherwise.
  S7-NPR: (distinct buying insiders - distinct selling insiders) / (distinct buying + selling insiders), all insiders.
  S7-OPP: the same over opportunistic insiders only.
  S7-BUY: the number of distinct opportunistic insiders who bought.
  A name with no counted transaction in the lookback scores 0, not missing. Ties, which will be common, break by lower insider
  sale value in the lookback divided by the name's dollar volume over the same 126 sessions, then by a fixed hash of (ticker,
  review date) with seed 7. Higher score is better.
Family: strategies
Baseline: The champion layer of docs/plans/strategies.md section 7: D1 top-10 monthly with keep band and the 3 % band on the
  real Stage-1 tree scores, the same fixed bar as on the s1-strategies card. Equal weight of the same universe is the second
  yardstick (plan rule 2); whole-share SPY, the standard since 2026-11-02, is reported beside them.
Metric: Daily net return in SEK at 10,000 SEK, paired with the baseline, exit cost charged at span end on both sides. Money over
  equal weight: annualised (1 + net return) / (1 + equal weight's return) - 1. Reported beside it, deciding nothing: the same
  against SPY bought once; 50,000 and 250,000 SEK; fees at 0.5x, 1x, 2x, gross and net; trades and fees; the 63-session rank IC,
  overlap-corrected; the share of tradable names with a non-zero score at each review; 200 fresh and 200 slow noise runs through
  L5 and planted IC 0.05, 0.10, 0.30, as calibration, not variants.
Pass rule: T1 as plan section 2 writes it for decision layers, and as docs/plans/strategies.md section 7 applies it: the paired
  monthly (21-session) block-bootstrap difference in daily net return against the champion has a 90 % interval above 0 on both
  development spans, 2019-02-15 to 2021-05-14 and 2021-05-17 to 2023-12-29. Eligible for the family's one selection look only
  if it also has money over equal weight above 0 on both spans and at or above the 90th percentile of the noise runs, measured
  the same way, on both spans. If more than one variant is eligible, the one with the larger smaller-span money over equal
  weight goes forward; the others are reported. T2 (one look through Ctx.window, recorded before the first score: same sign, at
  least half the T1 effect, deflated Sharpe above 0 with the full ledger, PBO below 0.5), T3 (at least 60 forward sessions and
  at least one forward review, beating whole-share SPY at 10,000 SEK after all costs, no gate failure) and T4 (holdout once,
  through HoldoutGuard, for one finalist) are unchanged. No tuning after a fail: a new try is a new card with new variants.
Variants: 3
Window: development 2019-2023 only on this card's first run. The selection window only through Ctx.window, once, after T1 and
  eligibility. No holdout read.
Leak test: Each must pass before any real run, in tests/unit/test_lab_s7_insider.py, tagged REQ-000000039:
  test_a_score_does_not_change_when_filings_after_the_review_are_changed_or_deleted (lab/leakcheck.py),
  test_a_filing_counts_only_from_the_session_after_its_filing_date,
  test_a_transaction_date_before_a_late_filing_does_not_move_it_earlier,
  test_routine_classification_reads_only_filings_known_by_the_review,
  test_an_amendment_changes_nothing_before_its_own_filing_date,
  test_restricted_issuers_are_dropped_before_any_request_and_any_score,
  test_a_planted_insider_edge_is_found_and_noise_is_not,
  test_only_quarters_inside_the_granted_window_are_fetched_for_scoring.
Notes: Requirement id: REQ-000000039. Sources read for this card (2026-11-10): SEC Insider Transactions Data Sets readme
  (https://www.sec.gov/files/insider_transactions_readme.pdf); Cohen, Malloy and Pomorski, Decoding Inside Information, Journal
  of Finance 67 (2012), NBER w16454 (summaries only, the paper itself not read in full); "The changing role of preplanned insider
  trades: evidence from the SEC Rule 10b5-1 amendments", ScienceDirect 2026 (abstract only); vendor and blog studies seen and not
  relied on. The data sets' 10b5-1 checkbox exists only from 2023 and is not used, so span A and B are scored alike.
  Survivorship flatters every row here as on the s1-strategies card; an excess under 3.5 %/yr cannot be told from it.
  Expected coverage problem, fixed now: large caps file many sales and few purchases, so S7-BUY will be 0 for most names at most
  reviews and its book is then picked mostly by the tie-break, which is a low-insider-selling rule. That is reported as the
  share of non-zero scores and is part of what the variant tests; it does not void the run.
  Checks first, as on the s1-strategies card: the run stops with no variant counted and no look taken if a quarterly file failed
  after 2 retries, or if fewer than 80 % of the panel's names with a CIK have at least one Form 4 (any code) in any year 2019-2023.
  Effort: about 400 lines plus tests, reusing L5, decision_trial, decision_verdicts, the noise and planted arms, and edgar.py.
