
import numpy as np
import pandas as pd
import pytest
from pandas import Series

import pandas_ta_classic as pandas_ta
from tests.assertions import (
    assert_all_nan,
)
from tests.config import get_sample_data


class TestStatistics:
    @classmethod
    def setup_class(cls):
        cls.data = get_sample_data()
        cls.data.columns = cls.data.columns.str.lower()
        cls.open = cls.data["open"]
        cls.high = cls.data["high"]
        cls.low = cls.data["low"]
        cls.close = cls.data["close"]
        cls.volume = cls.data["volume"]

    @classmethod
    def teardown_class(cls):
        del cls.open, cls.high, cls.low, cls.close, cls.volume, cls.data

    def test_beta_and_correl_require_a_benchmark(self, subtests):
        """Omitting it used to return None, like an ordinary short input.

        strategy("all") leaves both out unless a benchmark= is broadcast, so
        nothing depends on the silent None any more.
        """
        for func, name in ((pandas_ta.beta, "beta"), (pandas_ta.correl, "correl")):
            with subtests.test(name=name):
                with pytest.raises(ValueError, match=rf"{name}\(\) requires a 'benchmark' Series"):
                    func(self.close)
                with pytest.raises(ValueError, match=rf"{name}\(\) requires a 'benchmark' Series"):
                    func(self.close, benchmark=None)
                # A benchmark that is merely too short is data, not a mistake,
                # so the short-input contract still applies.
                short = func(self.close, benchmark=self.high.iloc[:5])
                assert isinstance(short, Series)
                assert short.isna().all()

    def test_mad_min_periods(self):
        # The min_periods branch uses the mean (not the median): for the partial
        # window [1, 1, 1, 10] the mean is 3.25 and MAD = 3.375, while a median
        # (1.0) would give 2.25.  This pins the mean so that branch cannot be
        # silently swapped for a median.
        close = Series([1.0, 1.0, 1.0, 10.0, 10.0])
        result = pandas_ta.mad(close, length=5, min_periods=2)
        assert round(abs(result.iloc[3] - 3.375), 7) == 0

    def test_tos_stdevall(self):
        # stds unsorted → auto-reversed and still computes
        assert pandas_ta.tos_stdevall(self.close, stds=[3, 2, 1]) is not None
        # stds contains non-positive value → return None
        with pytest.raises(ValueError, match=r"stds must all be > 0"):  # invalid argument, not short input
            pandas_ta.tos_stdevall(self.close, stds=[0, 1, 2])
        # length larger than data → verify_series returns None → return None
        assert_all_nan(pandas_ta.tos_stdevall(self.close.iloc[:5], length=30))

    def test_zscore_ddof(self):
        """ddof used to be missing, so cdl_z's forwarded value was dropped.

        The window deviation divides by length - ddof, so ddof=0 scales every
        value by sqrt(length / (length - 1)) against the ddof=1 default.
        """
        length = 30
        default = pandas_ta.zscore(self.close, length=length)
        sample = pandas_ta.zscore(self.close, length=length, ddof=1)
        population = pandas_ta.zscore(self.close, length=length, ddof=0)

        assert default.equals(sample), "the default must stay ddof=1"
        ratio = (population / sample).dropna()
        np.testing.assert_allclose(ratio.to_numpy(), np.sqrt(length / (length - 1)), rtol=1e-12)

        # ddof must leave a positive divisor, so it stays below length.
        with pytest.raises(ValueError, match=r"zscore\(\) ddof must be an integer >= 0 and < 30"):
            pandas_ta.zscore(self.close, length=length, ddof=length)


# ---------------------------------------------------------------------------
# stdev / variance ddof default = 0 (population)
# ---------------------------------------------------------------------------


class TestStdevDdofDefault:
    """stdev default ddof=0 (population std, not sample std)."""

    @classmethod
    def setup_class(cls):
        cls.df = get_sample_data()
        cls.close = cls.df["close"]

    @classmethod
    def teardown_class(cls):
        del cls.df
        del cls.close

    def test_default_matches_population_stdev(self):
        """ta.stdev() without ddof kwarg must equal pandas rolling std(ddof=0)."""
        length = 30
        result = pandas_ta.stdev(self.close, length=length, talib=False)
        expected = self.close.rolling(length).std(ddof=0)

        mask = result.notna() & expected.notna()
        assert mask.any(), "No overlapping non-NaN values to compare"
        np.testing.assert_allclose(
            result[mask].values,
            expected[mask].values,
            rtol=1e-9,
            err_msg="stdev() default ddof must be 0 (population std)",
        )

    def test_default_differs_from_sample_stdev(self):
        """ta.stdev() default must NOT equal pandas rolling std(ddof=1)."""
        length = 30
        result = pandas_ta.stdev(self.close, length=length, talib=False)
        sample_std = self.close.rolling(length).std(ddof=1)

        mask = result.notna() & sample_std.notna()
        diff = np.abs(result[mask].values - sample_std[mask].values)
        assert (diff.max() > 1e-8), "stdev() default must NOT equal sample std (ddof=1); " "ddof=0 (population) is the correct post-fix default"

    def test_explicit_ddof1_matches_sample_stdev(self):
        """ta.stdev(ddof=1) must equal pandas rolling std(ddof=1)."""
        length = 30
        result = pandas_ta.stdev(self.close, length=length, ddof=1, talib=False)
        expected = self.close.rolling(length).std(ddof=1)

        mask = result.notna() & expected.notna()
        assert mask.any()
        np.testing.assert_allclose(
            result[mask].values,
            expected[mask].values,
            rtol=1e-9,
            err_msg="stdev(ddof=1) must equal sample standard deviation",
        )


# ---------------------------------------------------------------------------
# zscore column name changed from Z_{length} to ZS_{length}
# ---------------------------------------------------------------------------


class TestZscoreColumnName:
    """zscore output Series name must be ZS_{length}, not Z_{length}."""

    @classmethod
    def setup_class(cls):
        cls.df = get_sample_data()
        cls.close = cls.df["close"]

    @classmethod
    def teardown_class(cls):
        del cls.df
        del cls.close

    def test_zscore_column_name_prefix(self):
        """zscore() result name must start with 'ZS_', not 'Z_'."""
        length = 30
        result = pandas_ta.zscore(self.close, length=length)
        assert result is not None
        assert result.name.startswith("ZS_"), f"zscore column name must start with 'ZS_'; got '{result.name}'"

    def test_zscore_old_name_not_used(self):
        """zscore must not use old 'Z_{length}' naming convention."""
        result = pandas_ta.zscore(self.close, length=14)
        assert result.name != "Z_14", "zscore name 'Z_14' is the old pre-fix name; must be 'ZS_14'"


# ---------------------------------------------------------------------------
# stdev forwards min_periods to variance
# ---------------------------------------------------------------------------


def test_stdev_forwards_min_periods():
    x = pd.Series([1.0, 4.0, 2.0, 8.0, 5.0, 7.0, 3.0, 9.0, 6.0, 10.0])
    got = pandas_ta.stdev(x, 5, min_periods=3)
    np.testing.assert_allclose(got, x.rolling(5, min_periods=3).std(ddof=0), equal_nan=True)
    assert np.isfinite(got.iloc[2])


class TestPercentrank:
    def test_counts_the_earlier_values_strictly_below(self):
        x = pd.Series([1.0, 2.0, 2.0, 3.0, 0.0])
        # bar 3: 1, 2, 2 are below 3 -> 100; bar 4: none of 2, 2, 3 is below 0 -> 0
        np.testing.assert_array_equal(pandas_ta.percentrank(x, 3).to_numpy(), [np.nan, np.nan, np.nan, 100.0, 0.0])

    def test_a_tie_is_not_below(self):
        x = pd.Series([5.0, 5.0, 5.0])
        assert pandas_ta.percentrank(x, 2).iloc[-1] == 0.0

    def test_a_missing_bar_in_the_window_has_no_rank(self):
        x = pd.Series([1.0, np.nan, 2.0, 3.0, 4.0, 5.0])
        result = pandas_ta.percentrank(x, 2)
        assert result.iloc[:4].isna().all()
        assert result.iloc[4] == 100.0


def test_median_and_quantile_match_every_window():
    """Random series with ties, missing bars and infinities, against numpy on each whole window."""
    rng = np.random.default_rng(471)
    for run in range(300):
        size = int(rng.integers(2, 50))
        length = int(rng.integers(1, size + 1))
        values = rng.normal(0, 10, size) if run % 2 else rng.integers(-3, 4, size) * 0.1
        values[rng.random(size) < 0.04] = np.nan
        values[rng.random(size) < 0.02] = np.inf
        q = float(rng.choice([0.01, 0.25, 1 / 3, 0.5, 0.9, 0.99]))
        windows = np.lib.stride_tricks.sliding_window_view(values, length)
        with np.errstate(invalid="ignore"):  # inf - inf between two infinite values
            median, quantile = np.median(windows, axis=1), np.quantile(windows, q, axis=1)
            got_median, got_quantile = (f.iloc[length - 1 :] for f in (pandas_ta.median(Series(values), length), pandas_ta.quantile(Series(values), length, q)))
        np.testing.assert_array_equal(got_median, median, err_msg=f"length={length}, values={values.tolist()}")
        np.testing.assert_array_equal(got_quantile, quantile, err_msg=f"length={length}, q={q}, values={values.tolist()}")
