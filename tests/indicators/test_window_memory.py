"""Long windows take little memory; most indicators that reduce whole windows work in blocks of rows (#471).

Copying every window at once takes bars times length values: 149 GiB for 300,000 bars at a length of 100,000.
"""

import tracemalloc

import numpy as np
import pandas as pd
import pytest

import pandas_ta_classic as ta
from pandas_ta_classic.utils import _core
from tests.contracts import inputs

WINDOWED = [
    "aroon",
    "bbands",
    "cci",
    "cti",
    "entropy",
    "kurtosis",
    "linreg",
    "linregangle",
    "linregintercept",
    "linregslope",
    "mad",
    "maxindex",
    "median",
    "minindex",
    "minmaxindex",
    "percentrank",
    "po",
    "quantile",
    "skew",
    "stdev",
    "tsf",
    "variance",
    "zscore",
]
# These do not go through whole windows, so they use no blocks
NOT_IN_BLOCKS = {"aroon", "maxindex", "median", "minindex", "minmaxindex", "quantile"}


def ohlcv(bars: int) -> pd.DataFrame:
    """A random walk in steps of 0.1, so that windows hold equal prices."""
    rng = np.random.default_rng(471)
    close = np.round(np.cumsum(rng.normal(0, 0.3, bars)), 1)
    close += 50 - close.min()
    frame = pd.DataFrame({"open": close, "high": close + 0.5, "low": close - 0.5, "close": close, "volume": 1e6})
    return frame.set_axis(pd.date_range("2020-01-01", periods=bars, freq="min"))


@pytest.mark.parametrize("name", WINDOWED)
def test_a_long_window_does_not_copy_every_window(name):
    arguments = inputs(name, ohlcv(12_000))
    getattr(ta, name)(**arguments, length=20)  # compiles and imports outside the measurement
    tracemalloc.start()
    try:
        getattr(ta, name)(**arguments, length=4_000)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # all windows at once: 8,001 * 4,000 values, 244 MiB
    assert peak < 64 * 2**20, f"{name}() peaked at {peak / 2**20:.0f} MiB"


@pytest.mark.parametrize("gap", [False, True], ids=["whole", "missing bars"])
@pytest.mark.parametrize("name", [name for name in WINDOWED if name not in NOT_IN_BLOCKS])
def test_the_block_size_does_not_change_a_value(name, gap, monkeypatch):
    frame = ohlcv(600)
    if gap:
        frame.iloc[300:303] = np.nan
    results = []
    for block in (2**40, 1, 1_000):  # every window at once, one window, a few
        monkeypatch.setattr(_core, "_BLOCK_VALUES", block)
        results.append(pd.DataFrame(getattr(ta, name)(**inputs(name, frame), length=37)))
    for blocked in results[1:]:
        pd.testing.assert_frame_equal(blocked, results[0], check_exact=True)
