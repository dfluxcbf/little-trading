# Card: S8, strategies from shareholder yield (net payout from XBRL cash flows)

Copied from `docs/lab/cards/TEMPLATE.md`. Service `s8-shareholder-yield` (`src/little_trading/lab/services/s8_shareholder_yield.py`,
not built, not created, not run). Plan: `docs/plans/strategies.md`, whose layer, spans, champion, noise runs and pass rule this
card reuses unchanged. Check it with `little-trading lab card check docs/lab/cards/s8-shareholder-yield.md`. Committed 2026-11-25,
before any code or data for it exists, by the scheduled task `improvingtrading`.

Hypothesis: Cash a company hands back (dividends plus buybacks, minus new shares sold) over its market value says what management
  thinks the shares are worth and is a slow signal (Boudoukh, Michaely, Richardson and Roberts 2007; Pontiff and Woodgate 2008),
  so a 5-name book of the highest net payout yields, swapped at most 2 names a quarter, keeps more money than equal weight of
  the same universe at 10,000 SEK. This is new information for the lab: no model reads cash-flow payouts or issuance today
  (M-VQ uses roa, book and earnings yield; H-I2 uses profitability, valuation, size, growth). Prior: low, about 1 in 10 for
  passing T1 and the eligibility rule. Against it: a 2024 thesis finds the effect in every US size group except the largest;
  post-2005 anomaly returns in the top 90 % of stocks by market cap are about 1 %/yr before costs (arXiv 2607.06502); it is
  value-like, and S1-VALUE lost 24 %/yr against equal weight in span A; buybacks fell in 2023 and a 1 % excise tax began then;
  and the designer knows that big buyback payers did well in 2019-2023, so T1 is not blind. What would disprove it: money over
  equal weight at or below 0, or below the 90th percentile of the noise runs, in either development span, for all three variants.
Change: Three strategies, all through the fixed layer L5 of docs/plans/strategies.md section 4, unchanged: at most 5 names,
  about 2,000 SEK a slot; held names stay inside the top 15; at most 2 swaps at a rebalance; held names never resized; a new
  name must fit its slot as one whole share at its estimated true price, else not bought; no-trade band 0.06; the 63-session
  clock phased after earnings season; avanza-mini, 0.05 % slippage, 10,000 SEK.
  Data: SEC XBRL companyfacts, fetched through the lab's EDGAR client with the contact from the lab's local config, under 10
  requests a second, cached in the service's own directory, parsed with fundamentals_i2.parse_facts. Restricted issuers are
  dropped before any request and before any score. Annual flows only (duration 350 to 380 days, no dimensions), from the latest
  annual period whose fact is known by the review: a fact counts from the close of the first session after its filing date and
  never earlier; a restatement counts from its own filing date and changes nothing before it; a fact older than the
  fundamentals_i2 maximum age gives no score.
  Dividends: us-gaap PaymentsOfDividendsCommonStock, else PaymentsOfDividends. Repurchases: PaymentsForRepurchaseOfCommonStock,
  else PaymentsForRepurchaseOfEquity. Issuance: ProceedsFromIssuanceOfCommonStock plus ProceedsFromStockOptionsExercised. A
  missing leg is 0 only if the same annual period has NetCashProvidedByUsedInFinancingActivities known by the review; otherwise
  the name has no score. Market value: the corrected market cap of docs/plans/strategies.md section 6 fix 1 (public float as
  filed x close(t) / close(float date)), so no split factor and no later filing enter.
  S8-NPY: (dividends + repurchases - issuance) / market value.
  S8-NBY: (repurchases - issuance) / market value, dividends left out.
  S8-NPYQ: equal rank average of S8-NPY and M-Q (rank of roa, as on the s1-strategies card); both are required.
  Higher is better. A name with no score counts as outside the top 15 (L5 as built). Ties break by a fixed hash of (ticker,
  review date) with seed 8.
Family: strategies
Baseline: The champion layer of docs/plans/strategies.md section 7: D1 top-10 monthly with keep band and the 3 % band on the
  real Stage-1 tree scores, the same fixed bar as on the s1-strategies and s7-insider cards. Equal weight of the same universe
  is the second yardstick (plan rule 2); whole-share SPY, the standard since 2026-11-02, is reported beside them.
Metric: Daily net return in SEK at 10,000 SEK, paired with the baseline, exit cost charged at span end on both sides. Money over
  equal weight: annualised (1 + net return) / (1 + equal weight's return) - 1. Reported beside it, deciding nothing: the same
  against SPY bought once; 50,000 and 250,000 SEK; fees at 0.5x, 1x, 2x, gross and net; trades and fees; the 63-session rank IC,
  overlap-corrected; the share of tradable names with a score at each review; the paired difference of S8-NPYQ to each member;
  200 fresh and 200 slow noise runs through L5 and planted IC 0.05, 0.10, 0.30, as calibration, not variants.
Pass rule: T1 as plan section 2 writes it for decision layers, and as docs/plans/strategies.md section 7 applies it: the paired
  monthly (21-session) block-bootstrap difference in daily net return against the champion has a 90 % interval above 0 on both
  development spans, 2019-02-15 to 2021-05-14 and 2021-05-17 to 2023-12-29. Eligible for the family's one selection look only
  if it also has money over equal weight above 0 on both spans and at or above the 90th percentile of the noise runs, measured
  the same way, on both spans. S8-NPYQ is credited as "together" only if its paired difference to its best member has a 90 %
  interval above 0 on both spans; otherwise the simpler member stands. If more than one variant is eligible, the one with the
  larger smaller-span money over equal weight goes forward; the others are reported. T2 (one look through Ctx.window, recorded
  before the first score: same sign, at least half the T1 effect, deflated Sharpe above 0 with the full ledger, PBO below 0.5),
  T3 (at least 60 forward sessions and at least one forward review, beating whole-share SPY at 10,000 SEK after all costs, no
  gate failure) and T4 (holdout once, through HoldoutGuard, for one finalist) are unchanged. No tuning after a fail: a new try is
  a new card with new variants.
Variants: 3
Window: development 2019-2023 only on this card's first run. The selection window only through Ctx.window, once, after T1 and
  eligibility. No holdout read.
Leak test: Each must pass before any real run, in tests/unit/test_lab_s8_shareholder_yield.py, tagged REQ-000000044:
  test_a_score_does_not_change_when_facts_filed_after_the_review_are_changed_or_deleted (lab/leakcheck.py),
  test_a_fact_counts_only_from_the_session_after_its_filing_date,
  test_a_restatement_changes_nothing_before_its_own_filing_date,
  test_a_missing_leg_is_zero_only_when_the_financing_total_is_known,
  test_the_score_does_not_change_when_prices_are_split_adjusted_after_the_review,
  test_restricted_issuers_are_dropped_before_any_request_and_any_score,
  test_a_planted_payout_edge_is_found_and_noise_is_not,
  test_only_the_development_window_is_scored_without_a_granted_look.
Notes: Requirement id: REQ-000000044. Sources found for this card (2026-11-25, 4 web searches, abstracts and summaries only, no
  paper read in full): Boudoukh, Michaely, Richardson and Roberts, On the importance of measuring payout yield, NBER w10651
  (https://www.nber.org/system/files/working_papers/w10651/w10651.pdf); Hou, Xue and Zhang, Replicating Anomalies, NBER w23394;
  "The net payout yield effect: does the effect exist within all market capitalization companies?", Aalto University thesis
  (https://aaltodoc.aalto.fi/items/1356fbdc-85d4-480e-80d5-c4cdd5b713de); "What Useful Alphas?", arXiv 2607.06502; Chen and
  Zimmermann, Open Source Cross-Sectional Asset Pricing (NetPayoutYield signal, https://www.openassetpricing.com/); S&P DJI,
  Examining Share Repurchases and the S&P Buyback Indices (2020); vendor and news pages seen and not relied on. Tag choices come
  from SEC filings seen in search results; companyfacts carries no dimensional facts, so a payout reported only under an axis is
  missed. Survivorship flatters every row here as on the s1-strategies card, and payout more than most, because a company that
  pays out is one that survived; an excess under 3.5 %/yr cannot be told from it.
  Checks first, as on the s1-strategies card: the run stops with no variant counted and no look taken if a companyfacts fetch
  failed for a reason that could pass after 2 retries, or if fewer than 80 % of the tradable panel names with a CIK have a score
  at any review 2019-2023 (measured before any strategy is scored).
  Effort: about 300 lines plus tests, reusing L5, decision_trial, decision_verdicts, the noise and planted arms, edgar.py,
  fundamentals_i2.parse_facts and the fix-1 market cap.
