"""Builds the price file of the FixedAgressiveBPast Stockholm variant: daily bars of large Stockholm companies, in USD.

The live database holds no Stockholm company, and the lab never fetches (it has no network and may not import the fetchers),
so this tool, run by hand, writes a separate `prices.db` the service reads through its `prices_path` setting. SPY (the
calendar) and SEK=X (the rate) are copied from the lab's newest snapshot, and each Stockholm bar is converted from SEK to USD at
that day's SEK=X close, so the lab's panel (which prices in USD and converts at the day's rate) gives back the SEK price.
Companies the restricted list names are never written. Usage:
    python3 tools/fetch_stockholm_prices.py --snapshot <snapshot prices.db> --out <prices.db> [--since 2023-06-01]
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from little_trading import restricted  # noqa: E402
from little_trading.data import YahooMarketData  # noqa: E402
from little_trading.horizons import spec_for  # noqa: E402

TICKERS = ("ABB ALFA ASSA-B ATCO-A ATCO-B AXFO AZN BALD-B BILL BOL CAST CLAS-B EPI-A EQT ELUX-B ERIC-B ESSITY-B EVO FABG GETI-B "
           "HEXA-B HM-B HOLM-B HUSQ-B INDT INVE-B KINV-B LIFCO-B LOOMIS LUND-B NCC-B NDA-SE NIBE-B PEAB-B SAAB-B SAGA-B SAND "
           "SCA-B SEB-A SECU-B SHB-A SINCH SKA-B SKF-B SSAB-A SWED-A SWMA TEL2-B TELIA THULE TREL-B").split()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--since", default="2023-06-01")
    args = ap.parse_args()
    src = sqlite3.connect(f"file:{args.snapshot}?mode=ro", uri=True)
    cal = [r[0] for r in src.execute("SELECT day FROM prices WHERE symbol='SPY' ORDER BY day")]
    rate = {d: c for d, c in src.execute("SELECT day, close FROM prices WHERE symbol='SEK=X' ORDER BY day") if c}
    if os.path.exists(args.out):
        os.remove(args.out)
    out = sqlite3.connect(args.out)
    out.execute("CREATE TABLE prices (symbol TEXT, day TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, "
                "PRIMARY KEY (symbol, day))")
    for sym in ("SPY", "SEK=X"):
        out.executemany("INSERT INTO prices VALUES (?,?,?,?,?,?,?)", src.execute(
            "SELECT symbol, day, open, high, low, close, volume FROM prices WHERE symbol=? AND day >= ?", (sym, args.since)))
    restrictions = restricted.Restrictions()
    spec = spec_for("week")  # daily bars
    data = YahooMarketData(period=(datetime.fromisoformat(args.since).replace(tzinfo=timezone.utc),
                                   datetime.now(timezone.utc)))
    days, last_rate, kept = set(cal), None, 0
    for t in TICKERS:
        sym = f"{t}.ST"
        if restrictions.reason(sym):
            print(f"{sym}: restricted, skipped")
            continue
        try:
            bars = data.get_bars(sym, spec)
        except Exception as exc:  # noqa: BLE001 - a ticker Yahoo does not know is skipped, never guessed
            print(f"{sym}: {type(exc).__name__}: {exc}")
            continue
        if restrictions.reason(sym, data.names.get(sym)):
            print(f"{sym}: restricted by name, skipped")
            continue
        rows = []
        for b in bars:
            d = b.time.date().isoformat()
            fx = rate.get(d)
            if d in days and fx and b.close > 0:
                rows.append((sym, d, b.open / fx, b.high / fx, b.low / fx, b.close / fx, b.volume))
        out.executemany("INSERT OR REPLACE INTO prices VALUES (?,?,?,?,?,?,?)", rows)
        kept += bool(rows)
        print(f"{sym}: {len(rows)} bars")
    out.commit()
    print(f"{kept} Stockholm companies written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
