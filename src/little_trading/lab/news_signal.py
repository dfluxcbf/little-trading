"""A news signal for the rotation replay: what the headlines said about each company, known before each decision.

Reads the `news` table of the lab's price snapshot (headline, symbol, published day, and `lexicon`, the rule-based score of
the title that `news.score_text` computes from the words alone, so nothing here was fitted on later prices). Each company's
sentiment is the sum of its headline scores, decayed with a half-life in sessions and shrunk by how few headlines there are;
a headline counts from the first session on or after its day. The signal is blended into the price score by `blend`:
`price + weight * spread_of_the_price_scores_that_session * z(sentiment)`, with the z-score taken across the companies that had
news and 0 for the rest, so a company without headlines is judged by its price alone. Standard library and numpy only.
"""
from __future__ import annotations

import re
import sqlite3
from datetime import date, timedelta

import numpy as np

HALF_LIFE = 2.0  # sessions
SHRINK = 2.0  # headlines of prior weight at sentiment 0
WEIGHT = 0.5  # of the price scores' own spread


# A compact, hand-written list of words that mean good or bad news for a company's shares in a headline (earnings, guidance,
# ratings, legal and product events). It is not the Loughran-McDonald dictionary (a download with its own licence); it is the
# untrained finance-specific alternative to the stored generic word score.
FIN_POS = frozenset("""beat beats beating raises raised raise upgrade upgraded upgrades outperform outperforms surge surges soars
soar jumps rallies record growth profit profits profitable approval approved approves wins win won contract partnership
expands expansion buyback dividend boosts boost strong stronger strongest breakthrough accelerates tops exceeds exceeded
bullish rebound recovery""".split())
FIN_NEG = frozenset("""miss misses missed cuts cut lowers lowered downgrade downgraded downgrades underperform plunge plunges
falls fall drops slump slumps tumbles sinks lawsuit sues sued probe investigation recall recalls fraud bankruptcy layoffs
layoff warns warning weak weaker weakest loss losses delay delays halted halts fine fined penalty default bearish decline
declines slows slowdown""".split())
_WORD = re.compile(r"[a-z']+")


def finance_score(title: str) -> float:
    """(good words - bad words) / (good + bad), 0 for a title with none: in [-1, 1]."""
    w = _WORD.findall((title or "").lower())
    pos, neg = sum(x in FIN_POS for x in w), sum(x in FIN_NEG for x in w)
    return (pos - neg) / (pos + neg) if pos + neg else 0.0


def sentiment(db_path: str, dates: list[date], symbols: list[str], scorer: str = "lexicon"):
    """(T,S) sentiment known at each session's close, and (T,S) how many (decayed) headlines stand behind it. `scorer`:
    "lexicon" the stored generic word score, "finance" the finance word list above, read from the title."""
    idx = {s: i for i, s in enumerate(symbols)}
    di = {d: i for i, d in enumerate(dates)}
    T, S = len(dates), len(symbols)
    lex, cnt = np.zeros((T, S)), np.zeros((T, S))
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        has = con.execute("SELECT 1 FROM sqlite_master WHERE name='news'").fetchone()
        col = "title" if scorer == "finance" else "lexicon"
        rows = con.execute(f"SELECT symbol, published, {col} FROM news").fetchall() if has else []
    finally:
        con.close()
    for sym, pub, lexicon in rows:
        if sym not in idx or not pub:
            continue
        d = date.fromisoformat(pub[:10])
        t = next((di[x] for x in (d + timedelta(days=k) for k in range(5)) if x in di), None)
        if t is None:
            continue
        lex[t, idx[sym]] += finance_score(lexicon) if scorer == "finance" else float(lexicon or 0.0)
        cnt[t, idx[sym]] += 1
    decay = 0.5 ** (1.0 / HALF_LIFE)
    s, n = np.zeros((T, S)), np.zeros((T, S))
    for t in range(T):
        if t:
            s[t], n[t] = s[t - 1] * decay, n[t - 1] * decay
        s[t] += lex[t]
        n[t] += cnt[t]
    return s / (n + SHRINK), n


def blend(scores: np.ndarray, sent: np.ndarray, count: np.ndarray, weight: float = WEIGHT) -> np.ndarray:
    """The price scores plus the news, session by session; unchanged where a session has too few companies with news."""
    out = scores.copy()
    for t in range(len(scores)):
        has = (count[t] > 0.5) & np.isfinite(scores[t])
        if has.sum() < 5:
            continue
        x = sent[t, has]
        sd = x.std()
        if sd <= 0:
            continue
        spread = np.nanstd(scores[t])
        out[t, has] = scores[t, has] + weight * spread * (x - x.mean()) / sd
    return out
