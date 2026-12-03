"""Service `fixed-aggressive-backtest` (lab project FixedAgressive, REQ-000000050): the rule on the development window.
The forward book that trades it every day is service `fixed-aggressive`.

Trades the daily swap rule of `little_trading.lab.fixed_aggressive` on the fixed list only: every day the weakest holding by
the model's score is sold at the next open and the best-scored company not held is bought. Every variant and the champion
layer are traded on the Stage-1 model's walk-forward scores (trained on the fixed list), planted edges and noise at each
account size, judged by the T1 rule on the real scores, and stored in the service's own service.db. It reads the window of the
decision-layer family (development unless the config spends that family's one selection look), never the holdout, and places
no order. The card is docs/lab/cards/fixed-aggressive-backtest.md.
"""
from __future__ import annotations

from little_trading.lab import fixed_aggressive as fa, layers_b

SERVICE_ID = "fixed-aggressive-backtest"
VARIANTS = layers_b.count(fa.variants)


def run(ctx, make=None) -> None:
    """`make` replaces the Stage-1 model maker (seed -> Predictor), for tests without scikit-learn."""
    cfg = {"symbols": list(fa.fixed_symbols(ctx.config)), "min_bars": 300, **ctx.config}
    ctx.config = cfg
    layers_b.run_family(ctx, SERVICE_ID, fa.variants, make)
