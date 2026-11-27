# Card: rl-shadow

Hypothesis: A policy trained on the reward of its own picks ranks the next 5 sessions better than chance.
Change: Softmax policy over the 18 ranked features, exact policy gradient on the market-relative 5-session return.
Family: AI rankers
Baseline: Equal weight of the same names net of one round trip, and the champion trees (shadow-eval).
Metric: Paired forward daily rank IC and net top-10 return (shadow-eval).
Pass rule: T3 shadow: forward in time, at least 60 sessions, paired against the champion; no gate failure.
Variants: 1
Window: forward only (T3 shadow), no historical window
Leak test: tests/unit/test_rankers.py::test_rl_scores_do_not_change_when_the_future_does
Notes: The user may choose it as the ranker of the paper portfolio before it has any verdict (their decision, 2026-11-27).
