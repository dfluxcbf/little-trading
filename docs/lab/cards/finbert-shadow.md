# Card: finbert-shadow

Hypothesis: Companies whose recent headlines FinBERT reads as more positive do better over the next 5 sessions.
Change: Score per company: FinBERT P(positive) - P(negative) summed over 3 days of headlines, shrunk by the count.
Family: AI rankers
Baseline: Equal weight of the same names net of one round trip, and the champion trees (shadow-eval).
Metric: Paired forward daily rank IC and net top-10 return (shadow-eval).
Pass rule: T3 shadow: forward in time, at least 60 sessions, paired against the champion; no gate failure.
Variants: 1
Window: forward only (T3 shadow), no historical window
Leak test: tests/unit/test_rankers.py::test_finbert_reads_no_headline_after_the_scored_session
Notes: The user may choose it as the ranker of the paper portfolio before it has any verdict (their decision, 2026-11-27).
