"""Direct unit tests of the server models' price features (`features.py`)."""
import math
from datetime import datetime, timedelta, timezone

import pytest

from little_trading import features as F
from little_trading.data import SyntheticMarketData
from little_trading.horizons import spec_for
from little_trading.models import Bar

# --- REQ-000000013: Trained, validated and skill-weighted decision models ---

DAY0 = datetime(2024, 1, 2, 14, 30, tzinfo=timezone.utc)


def make(closes, opens=None, volumes=None):
    opens = opens or [closes[0]] + list(closes[:-1])
    volumes = volumes or [1_000.0] * len(closes)
    return [Bar(DAY0 + timedelta(days=i), o, max(o, c), min(o, c), c, v)
            for i, (o, c, v) in enumerate(zip(opens, closes, volumes))]


def synthetic(n=300, seed=7):
    return SyntheticMarketData(n_bars=n, seed=seed).get_bars("AAA", spec_for("week"))


def feats(bars, market=None):
    return dict(zip(F.NAMES, F.price_features(bars, market)))


@pytest.mark.requirement("REQ-000000013")
def test_needs_warmup_bars():
    bars = synthetic(F.WARMUP)
    with pytest.raises(ValueError):
        F.price_features(bars[: F.WARMUP - 1])
    assert len(F.price_features(bars)) == len(F.NAMES) == 18


@pytest.mark.requirement("REQ-000000013")
def test_known_values_on_steady_growth():
    closes = [100.0 * 1.01 ** t for t in range(80)]
    f = feats(make(closes))
    for n in (1, 5, 10, 20, 60):
        assert f[f"ret_{n}"] == pytest.approx(1.01 ** n - 1)
    assert f["vol_20"] == pytest.approx(0.0, abs=1e-12)
    assert f["rsi_14"] == pytest.approx(1.0)  # only gains: RSI 100
    assert f["from_high_52w"] == pytest.approx(0.0)
    assert f["from_low_52w"] == pytest.approx(closes[-1] / closes[0] - 1)
    assert f["volume_5_20"] == pytest.approx(0.0)
    assert f["gap"] == pytest.approx(0.0)  # opened at the previous close
    assert f["sma_5_20"] > 0 and f["sma_20_50"] > 0 and f["macd"] > 0
    assert f["boll_b"] > 0  # the last close sits above the 20-session mean


@pytest.mark.requirement("REQ-000000013")
def test_gap_and_volume_ratio():
    closes = [50.0] * 70
    opens = list(closes)
    opens[-1] = 55.0  # opened 10 % above the previous close
    volumes = [100.0] * 65 + [400.0] * 5  # the last 5 sessions trade 4x
    f = feats(make(closes, opens, volumes))
    assert f["gap"] == pytest.approx(0.10)
    assert f["volume_5_20"] == pytest.approx(400.0 / ((15 * 100 + 5 * 400) / 20) - 1)


@pytest.mark.requirement("REQ-000000013")
def test_flat_prices_and_no_volume_stay_finite():
    f = F.price_features(make([20.0] * 70, volumes=[0.0] * 70))
    assert all(math.isfinite(x) for x in f)
    d = dict(zip(F.NAMES, f))
    assert d["boll_b"] == 0.0 and d["volume_5_20"] == 0.0 and d["rsi_14"] == 0.0


@pytest.mark.requirement("REQ-000000013")
def test_market_context_and_relative_return():
    bars = synthetic(120, seed=1)
    market = synthetic(120, seed=2)
    with_mkt, without = feats(bars, market), feats(bars)
    mc = [b.close for b in market]
    assert with_mkt["mkt_ret_5"] == pytest.approx(mc[-1] / mc[-6] - 1)
    assert with_mkt["mkt_ret_20"] == pytest.approx(mc[-1] / mc[-21] - 1)
    assert with_mkt["rel_ret_20"] == pytest.approx(with_mkt["ret_20"] - with_mkt["mkt_ret_20"])
    assert without["mkt_ret_5"] == without["mkt_ret_20"] == 0.0
    assert without["rel_ret_20"] == pytest.approx(without["ret_20"])
    # a market series under 21 sessions is ignored rather than half-used
    assert feats(bars, market[:20])["mkt_ret_20"] == 0.0
    # the stock's own features do not depend on the market series
    for k in F.NAMES[:15]:
        assert with_mkt[k] == without[k]


@pytest.mark.requirement("REQ-000000013")
def test_no_look_ahead_in_features_and_pattern():
    """The values at session i use bars up to i only: changing or deleting later bars changes nothing."""
    bars, market = synthetic(200, seed=3), synthetic(200, seed=4)
    i = 150
    base = F.price_features(bars[: i + 1], market[: i + 1])
    shape = F.pattern(bars[: i + 1])
    scrambled = bars[: i + 1] + [Bar(b.time, b.open * 3, b.high * 3, b.low * 3, b.close * 3, b.volume * 9)
                                 for b in bars[i + 1:]]
    assert F.price_features(scrambled[: i + 1], market[: i + 1]) == base
    assert F.pattern(scrambled[: i + 1]) == shape


@pytest.mark.requirement("REQ-000000013")
def test_pattern_is_the_shape_not_the_level():
    bars = synthetic(100, seed=5)
    shape = F.pattern(bars)
    assert len(shape) == F.PATTERN_LEN
    scaled = [Bar(b.time, b.open * 7, b.high * 7, b.low * 7, b.close * 7, b.volume) for b in bars]
    assert F.pattern(scaled) == pytest.approx(shape)
    # no movement: a flat shape, not a division by zero
    flat = F.pattern(make([10.0] * 30))
    assert flat == [0.0] * F.PATTERN_LEN


@pytest.mark.requirement("REQ-000000013")
def test_forward_return_is_next_open_to_later_close():
    closes = [10.0, 11.0, 12.0, 13.0, 14.0]
    opens = [9.0, 10.5, 11.5, 12.5, 13.5]
    bars = make(closes, opens)
    assert F.forward_return(bars, 0, 2) == pytest.approx(12.0 / 10.5 - 1)
    assert F.forward_return(bars, 1, 3) == pytest.approx(14.0 / 11.5 - 1)  # last bar exactly
    assert F.forward_return(bars, 2, 3) is None  # past the data
    assert F.forward_return(bars, 4, 1) is None
