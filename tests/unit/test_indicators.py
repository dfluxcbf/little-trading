"""The price indicators Jeff and the rule score use."""
from __future__ import annotations

import pytest

from little_trading.indicators import momentum, rsi, sma


# --- REQ-000000040: RSI uses every available price change on short histories ---
@pytest.mark.requirement("REQ-000000040")
@pytest.mark.parametrize("n", [2, 3, 11, 12, 14, 15, 40])
def test_rsi_of_a_rising_series_is_100_at_any_length(n):
    assert rsi([float(i) for i in range(1, n + 1)]) == 100.0


@pytest.mark.requirement("REQ-000000040")
@pytest.mark.parametrize("n", [2, 5, 11, 14, 15, 40])
def test_rsi_of_a_falling_series_is_0_at_any_length(n):
    assert rsi([float(i) for i in range(n, 0, -1)]) == 0.0


@pytest.mark.requirement("REQ-000000040")
def test_rsi_of_a_short_mixed_series_uses_every_change():
    # changes +2, -1, +3: gains 5, losses 1 -> 100 - 100 / (1 + 5)
    assert rsi([10.0, 12.0, 11.0, 14.0]) == pytest.approx(100.0 - 100.0 / 6.0)


@pytest.mark.requirement("REQ-000000040")
def test_rsi_uses_only_the_last_window_changes():
    # a big early fall is outside the 14-change window and must not count
    closes = [100.0, 50.0] + [50.0 + i for i in range(1, 15)]
    assert rsi(closes) == 100.0


@pytest.mark.requirement("REQ-000000040")
def test_rsi_is_neutral_without_movement_or_history():
    assert rsi([]) == 50.0
    assert rsi([5.0]) == 50.0
    assert rsi([5.0] * 20) == 50.0


def test_sma_and_momentum():
    assert sma([1.0, 2.0, 3.0, 4.0], 2) == 3.5
    assert momentum([10.0, 11.0, 12.0], 2) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        sma([1.0], 2)
    with pytest.raises(ValueError):
        momentum([1.0, 2.0], 2)
