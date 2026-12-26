# Volume Weighted Moving Average Convergence Divergence (Volume Weighted MACD)
from typing import Annotated, Any

from pandas import DataFrame, Series

from pandas_ta_classic.overlap.ema import ema
from pandas_ta_classic.overlap.vwma import vwma
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, _windows_in_order, nan_on_short_input


@nan_on_short_input
def vwmacd(
    close: Series,
    volume: Series,
    fast: Annotated[int, Bound(gt=0)] = 12,
    slow: Annotated[int, Bound(gt=0)] = 26,
    signal: Annotated[int, Bound(gt=0)] = 9,
    offset: int | None = None,
    **kwargs: Any,
) -> DataFrame | None:
    """Indicator: Volume Weighted MACD (VWMACD)"""
    # Validate arguments
    _windows_in_order("vwmacd", fast=fast, slow=slow)
    close = verify_series(close, max(fast, slow, signal))
    volume = verify_series(volume, max(fast, slow, signal))
    offset = get_offset(offset)

    if close is None or volume is None:
        return None

    # Calculate Result
    # Volume weighted moving averages
    fast_vwma = vwma(close, volume, length=fast)
    slow_vwma = vwma(close, volume, length=slow)

    # VWMACD line
    vwmacd = fast_vwma - slow_vwma

    # Signal line
    signal_line = ema(vwmacd, length=signal)

    # Histogram
    histogram = vwmacd - signal_line

    # Offset
    vwmacd, signal_line, histogram = apply_offset([vwmacd, signal_line, histogram], offset)

    # Handle fills
    vwmacd, signal_line, histogram = apply_fill([vwmacd, signal_line, histogram], **kwargs)

    # Name and Categorize it
    _props = f"_{fast}_{slow}_{signal}"
    vwmacd.name = f"VWMACD{_props}"
    signal_line.name = f"VWMACDs{_props}"
    histogram.name = f"VWMACDh{_props}"
    vwmacd.category = signal_line.category = histogram.category = "momentum"

    # Prepare DataFrame to return
    data = {
        vwmacd.name: vwmacd,
        histogram.name: histogram,
        signal_line.name: signal_line,
    }
    df = DataFrame(data)
    df.name = f"VWMACD{_props}"
    df.category = "momentum"

    return df


vwmacd.__doc__ = """Volume Weighted MACD (VWMACD)

Volume Weighted MACD is a variation of the traditional MACD that incorporates
volume into the calculation. It uses Volume Weighted Moving Averages (VWMA)
instead of EMAs to give more weight to periods with higher volume. The signal
line is an EMA of the VWMACD line, as in the MACD.

Sources:
    Buff Dormeier, Investing with Volume Analysis
    https://www.tradingview.com/script/PHRFdHIH-VW-MACD/
    Technical Analysis Using Multiple Timeframes by Brian Shannon

Calculation:
    Default Inputs:
        fast=12, slow=26, signal=9

    FastVWMA = VWMA(close, volume, fast)
    SlowVWMA = VWMA(close, volume, slow)

    VWMACD = FastVWMA - SlowVWMA
    Signal = EMA(VWMACD, signal)
    Histogram = VWMACD - Signal

Args:
    close (pd.Series): Series of 'close's
    volume (pd.Series): Series of 'volume's
    fast (int): The fast period. At most slow. Default: 12
    slow (int): The slow period. Default: 26
    signal (int): The signal period. Default: 9
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.DataFrame: VWMACD, Signal, and Histogram columns.
"""
