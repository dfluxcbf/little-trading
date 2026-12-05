"""A news signal for the rotation replay: what the headlines said about each company, known before each decision.

Reads the `news` table of the lab's price snapshot (headline, symbol, published day, and `lexicon`, the rule-based score of
the title that `news.score_text` computes from the words alone, so nothing here was fitted on later prices). Each company's
sentiment is the sum of its headline scores, decayed with a half-life in sessions and shrunk by how few headlines there are;
a headline counts from the first session on or after its day. The signal is blended into the price score by `blend`:
`price + weight * spread_of_the_price_scores_that_session * z(sentiment)`, with the z-score taken across the companies that had
news and 0 for the rest, so a company without headlines is judged by its price alone. Standard library and numpy only.
"""
from __future__ import annotations

import sqlite3
from datetime import date, timedelta

import numpy as np

HALF_LIFE = 2.0  # sessions
SHRINK = 2.0  # headlines of prior weight at sentiment 0
WEIGHT = 0.5  # of the price scores' own spread


def sentiment(db_path: str, dates: list[date], symbols: list[str]):
    """(T,S) sentiment known at each session's close, and (T,S) how many (decayed) headlines stand behind it."""
    idx = {s: i for i, s in enumerate(symbols)}
    di = {d: i for i, d in enumerate(dates)}
    T, S = len(dates), len(symbols)
    lex, cnt = np.zeros((T, S)), np.zeros((T, S))
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        has = con.execute("SELECT 1 FROM sqlite_master WHERE name='news'").fetchone()
        rows = con.execute("SELECT symbol, published, lexicon FROM news").fetchall() if has else []
    finally:
        con.close()
    for sym, pub, lexicon in rows:
        if sym not in idx or not pub:
            continue
        d = date.fromisoformat(pub[:10])
        t = next((di[x] for x in (d + timedelta(days=k) for k in range(5)) if x in di), None)
        if t is None:
            continue
        lex[t, idx[sym]] += float(lexicon or 0.0)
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
