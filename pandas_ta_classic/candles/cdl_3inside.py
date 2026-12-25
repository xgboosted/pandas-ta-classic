# Candle Three Inside Up/Down (CDL_3INSIDE)
from typing import Any

from pandas import Series

from pandas_ta_classic.candles._cdl_math import (
    CandleSetting,
    candle_average,
    candle_avg_period,
    run_pattern,
)
from pandas_ta_classic.utils._njit import njit


@njit(cache=True)
def _detect_nb(real_body, color, close, open_, body_hi, body_lo, body_long_2, body_short_1, out, start_idx):
    for i in range(start_idx, len(out)):
        if (
            real_body[i - 2] > body_long_2[i]
            and real_body[i - 1] <= body_short_1[i]
            and body_hi[i - 1] < body_hi[i - 2]
            and body_lo[i - 1] > body_lo[i - 2]
            and (
                (color[i - 2] == 1 and color[i] == -1 and close[i] < open_[i - 2])
                or (color[i - 2] == -1 and color[i] == 1 and close[i] > open_[i - 2])
            )
        ):
            out[i] = -color[i - 2] * 100


def _detect(ca, out, **kwargs):
    start_idx = max(candle_avg_period(CandleSetting.BodyLong), candle_avg_period(CandleSetting.BodyShort)) + 2
    if start_idx >= len(out):
        return

    _detect_nb(
        ca.real_body,
        ca.color,
        ca.close,
        ca.open,
        ca.body_high,
        ca.body_low,
        candle_average(ca, CandleSetting.BodyLong, 2, start_idx),
        candle_average(ca, CandleSetting.BodyShort, 1, start_idx),
        out,
        start_idx,
    )


def cdl_3inside(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    scalar: float | None = None,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Candle Pattern: Three Inside Up/Down

    A long candle, a short candle whose real body lies inside the first
    one's, then a candle of the opposite color to the first that closes
    beyond the first candle's open: above it after a black first candle
    (bullish), below it after a white one (bearish).

    Args:
        open_: Series of 'open' prices.
        high: Series of 'high' prices.
        low: Series of 'low' prices.
        close: Series of 'close' prices.
        scalar: Multiplier for output values. Default: 100.
        offset: Number of periods to shift the result.

    Returns:
        A Series with 100 (bullish) / -100 (bearish) / 0, or None.

    Example:
        >>> result = cdl_3inside(df.open, df.high, df.low, df.close)
    """
    return run_pattern(
        open_,
        high,
        low,
        close,
        _detect,
        "CDL_3INSIDE",
        scalar=scalar,
        offset=offset,
        **kwargs,
    )
