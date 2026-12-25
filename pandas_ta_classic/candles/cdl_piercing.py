# Candle Piercing Pattern (CDL_PIERCING)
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
def _detect_nb(color, real_body, open_, low, close, body_long_1, body_long_0, out, start_idx):
    for i in range(start_idx, len(out)):
        if (
            color[i - 1] == -1
            and real_body[i - 1] > body_long_1[i]
            and color[i] == 1
            and real_body[i] > body_long_0[i]
            and open_[i] < low[i - 1]
            and close[i] < open_[i - 1]
            and close[i] > close[i - 1] + real_body[i - 1] * 0.5
        ):
            out[i] = 100


def _detect(ca, out, **kwargs):
    start_idx = candle_avg_period(CandleSetting.BodyLong) + 1
    if start_idx >= len(out):
        return

    _detect_nb(
        ca.color,
        ca.real_body,
        ca.open,
        ca.low,
        ca.close,
        candle_average(ca, CandleSetting.BodyLong, 1, start_idx),
        candle_average(ca, CandleSetting.BodyLong, 0, start_idx),
        out,
        start_idx,
    )


def cdl_piercing(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    scalar: float | None = None,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Candle Pattern: Piercing

    A long black candle, then a long white candle that opens below the
    first one's low and closes within its real body, above the midpoint.

    Args:
        open_: Series of 'open' prices.
        high: Series of 'high' prices.
        low: Series of 'low' prices.
        close: Series of 'close' prices.
        scalar: Multiplier for output values. Default: 100.
        offset: Number of periods to shift the result.

    Returns:
        A Series with 100 (bullish) / 0, or None.

    Example:
        >>> result = cdl_piercing(df.open, df.high, df.low, df.close)
    """
    return run_pattern(
        open_,
        high,
        low,
        close,
        _detect,
        "CDL_PIERCING",
        scalar=scalar,
        offset=offset,
        **kwargs,
    )
