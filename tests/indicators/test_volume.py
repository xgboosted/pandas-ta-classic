
import numpy as np
import pandas as pd
import pytest

import pandas_ta_classic as pandas_ta
from tests.config import get_sample_data


class TestVolume:
    @classmethod
    def setup_class(cls):
        cls.data = get_sample_data()
        cls.data.columns = cls.data.columns.str.lower()
        cls.open = cls.data["open"]
        cls.high = cls.data["high"]
        cls.low = cls.data["low"]
        cls.close = cls.data["close"]
        if "volume" in cls.data.columns:
            cls.volume_ = cls.data["volume"]

    @classmethod
    def teardown_class(cls):
        del cls.open
        del cls.high
        del cls.low
        del cls.close
        if hasattr(cls, "volume"):
            del cls.volume_
        del cls.data

    def setup_method(self):
        pass

    def teardown_method(self):
        pass

    def test_marketfi(self):
        with pytest.raises(ValueError, match=r"^marketfi\(\) requires 'low', got None$"):
            pandas_ta.marketfi(self.high, None, self.volume_)
        with pytest.raises(ValueError, match=r"^marketfi\(\) requires 'volume', got None$"):
            pandas_ta.marketfi(self.high, self.low, None)

    def test_pvr(self):
        result = pandas_ta.pvr(self.close, self.volume_)
        # sample indicator values from SPY
        # Bar 0 has no difference to rank; it read 1, a rising close, before.
        assert result.isna().iloc[0]
        assert result.iloc[1] == 4
        assert result.iloc[4] == 2
        assert result.iloc[6] == 3

    def test_pvr_ranks_as_macek(self):
        """Macek's ranks (fmlabs PVrank): 3 for a falling close on falling volume, 4 on rising volume; they were swapped."""
        close = pd.Series([10.0, 11.0, 12.0, 11.5, 11.0])
        volume = pd.Series([100.0, 150.0, 120.0, 90.0, 140.0])
        np.testing.assert_array_equal(pandas_ta.pvr(close, volume).to_numpy(), [np.nan, 1.0, 2.0, 3.0, 4.0])

    def test_vp_fill(self):
        # vp's rows are price bins, so contracts/test_index_contract.py leaves it out
        base = pandas_ta.vp(self.close, self.volume_)
        pd.testing.assert_frame_equal(pandas_ta.vp(self.close, self.volume_, fillna=0), base.fillna(0))
        pd.testing.assert_frame_equal(pandas_ta.vp(self.close, self.volume_, fill_method="ffill"), base.ffill())
        pd.testing.assert_frame_equal(pandas_ta.vp(self.close, self.volume_, fill_method="bfill"), base.bfill())

    def test_vp_sort_close(self):
        chronological = pandas_ta.vp(self.close, self.volume_)
        by_price = pandas_ta.vp(self.close, self.volume_, sort_close=True)

        # sort_close bins by price, so the bins are ordered and disjoint and the
        # profile differs from the chronological split.
        assert by_price["mean_close"].is_monotonic_increasing
        assert (by_price["low_close"] <= by_price["mean_close"]).all()
        assert (by_price["mean_close"] <= by_price["high_close"]).all()
        assert (by_price["high_close"].iloc[:-1].to_numpy() <= by_price["low_close"].iloc[1:].to_numpy()).all()
        assert not by_price["total_volume"].equals(chronological["total_volume"])

        # Both splits account for the same total volume.
        assert round(abs(float(by_price["total_volume"].sum()) - float(chronological["total_volume"].sum())), 6) == 0

        # width controls the number of bins on both paths.
        assert len(pandas_ta.vp(self.close, self.volume_, width=5, sort_close=True)) <= 5

    def test_wad(self):
        with pytest.raises(ValueError, match=r"^wad\(\) requires 'low', got None$"):
            pandas_ta.wad(self.high, None, self.close)
        with pytest.raises(ValueError, match=r"^wad\(\) requires 'close', got None$"):
            pandas_ta.wad(self.high, self.low, None)


# ---------------------------------------------------------------------------
# emv divisor defaults to 10000 (tulipy convention)
# ---------------------------------------------------------------------------


class TestEmvDivisorDefault:
    """emv divisor defaults to 10000 (tulipy convention post-fix)."""

    @classmethod
    def setup_class(cls):
        cls.df = get_sample_data()
        cls.high = cls.df["high"]
        cls.low = cls.df["low"]
        cls.volume = cls.df["volume"]

    @classmethod
    def teardown_class(cls):
        del cls.df

    def test_emv_default_uses_divisor_10000(self):
        """ta.emv() must match manual calculation with divisor=10000."""
        h, low, v = self.high, self.low, self.volume
        hl_range = (h - low).replace(0, float("nan"))
        midpoint = 0.5 * (h + low)
        distance = midpoint - midpoint.shift(1)
        box_ratio = (v / 10_000) / hl_range
        expected = distance / box_ratio

        result = pandas_ta.emv(h, low, v)
        mask = result.notna() & expected.notna()
        assert mask.any()
        np.testing.assert_array_equal(
            result[mask].values,
            expected[mask].values,
            err_msg="emv() default divisor must be 10000 (tulipy convention)",
        )

    def test_emv_custom_divisor_differs_from_default(self):
        """emv(divisor=1) must produce a different result than the default."""
        h, low, v = self.high, self.low, self.volume
        default = pandas_ta.emv(h, low, v)
        custom = pandas_ta.emv(h, low, v, divisor=1)

        mask = default.notna() & custom.notna()
        diff = (default[mask] - custom[mask]).abs()
        assert (diff.max() > 1e-6), "emv divisor=1 must differ from the default divisor=10000"


# ---------------------------------------------------------------------------
# ad — None on a missing required input, TypeError on an invalid open_
# ---------------------------------------------------------------------------


class TestAdInputValidation:
    """ad() raises on a missing required input and rejects an invalid open_."""

    @classmethod
    def setup_class(cls):
        cls.df = get_sample_data()
        cls.high = cls.df["high"]
        cls.low = cls.df["low"]
        cls.close = cls.df["close"]
        cls.volume = cls.df["volume"]

    def test_required_arg_none_raises(self):
        """Passing None for required high raises, naming it (it returned None)."""
        with pytest.raises(ValueError, match=r"^ad\(\) requires 'high', got None$"):
            pandas_ta.ad(high=None, low=self.low, close=self.close, volume=self.volume)

    def test_invalid_open_list_raises(self):
        """A plain list as open_ is rejected by verify_series (issue #145)."""
        bad_open = list(self.close.values)
        with pytest.raises(TypeError, match=r"ad\(\) expected a pandas Series but got list"):
            pandas_ta.ad(
                high=self.high,
                low=self.low,
                close=self.close,
                volume=self.volume,
                open_=bad_open,
                talib=False,  # force else-branch where open_ is validated
            )


# ---------------------------------------------------------------------------
# cmf — an invalid optional open_ raises TypeError instead of crashing
# ---------------------------------------------------------------------------


class TestCmfInputValidation:
    """cmf() rejects an invalid optional open_ with TypeError."""

    @classmethod
    def setup_class(cls):
        cls.df = get_sample_data()
        cls.high = cls.df["high"]
        cls.low = cls.df["low"]
        cls.close = cls.df["close"]
        cls.volume = cls.df["volume"]

    def test_invalid_open_list_raises(self):
        """A plain list as open_ is rejected by verify_series (issue #145)."""
        bad_open = list(self.close.values)
        with pytest.raises(TypeError, match=r"cmf\(\) expected a pandas Series but got list"):
            pandas_ta.cmf(
                high=self.high,
                low=self.low,
                close=self.close,
                volume=self.volume,
                open_=bad_open,
            )

    def test_valid_call_no_open_returns_series(self):
        """Normal call without open_ returns a Series."""
        result = pandas_ta.cmf(high=self.high, low=self.low, close=self.close, volume=self.volume)
        assert isinstance(result, pd.Series)


class TestKvoTies:
    """Equal typical prices have no direction, also where (high + low + close) / 3 rounds them apart."""

    @pytest.mark.parametrize("tick", [0.01, 0.1, 1.0])
    def test_the_direction_is_that_of_the_exact_sum(self, tick):
        # Whole ticks, so the sums of high, low and close compare exactly as integers
        rng = np.random.default_rng(3)
        low = 14_000 + rng.integers(0, 4, 2_000)
        close = low + rng.integers(0, 4, 2_000)
        high = close + rng.integers(0, 4, 2_000)
        volume = pd.Series(rng.integers(1, 1_000, 2_000).astype(float))
        direction = pd.Series(np.sign(np.diff(high + low + close, prepend=np.nan)))
        typical = pd.Series(high * tick + low * tick + close * tick) / 3
        assert ((direction == 0) & (typical.diff() != 0)).any() or tick == 1.0
        # A signed volume of one window each: fast=1 is the bar itself, slow=2 the mean of two bars
        signed = volume * direction
        expected = signed - signed.rolling(2).mean()
        result = pandas_ta.kvo(*(pd.Series(x * tick) for x in (high, low, close)), volume, fast=1, slow=2, signal=1, mamode="sma")
        np.testing.assert_allclose(result["KVO_1_2_1"], expected, atol=1e-9)

    @pytest.mark.parametrize("scale", [1.0, 1e-6])
    @pytest.mark.parametrize("step, moves", [(1e-7, True), (1e-8, False)])
    def test_a_move_counts_from_a_share_of_the_price(self, step, moves, scale):
        # 2e-14 of the price, 2e-8 at a price of 1e6
        price = pd.Series([1e6, 1e6 + step] * 10) * scale
        result = pandas_ta.kvo(price, price, price, pd.Series(1.0, index=price.index), fast=1, slow=2, signal=1, mamode="sma")
        np.testing.assert_array_equal(result["KVO_1_2_1"].iloc[2:].abs(), 1.0 if moves else 0.0)

    def test_an_infinite_price_has_a_direction(self):
        # inf is within any share of itself, which must not read as no move
        price = pd.Series([10.0, 11, 12, np.inf, 12, 13])
        result = pandas_ta.kvo(price, price, price, pd.Series([1.0, 2, 4, 8, 16, 32]), fast=1, slow=2, signal=1, mamode="sma")
        np.testing.assert_array_equal(result["KVO_1_2_1"], [np.nan, np.nan, 1.0, 2.0, -12.0, 24.0])

    def test_object_prices_read_as_floats(self):
        price = pd.Series([10.0, 11, 12, 11, 11, 13])
        volume = pd.Series([1.0, 2, 4, 8, 16, 32])
        expected = pandas_ta.kvo(price, price, price, volume, fast=1, slow=2, signal=1)
        result = pandas_ta.kvo(*[price.astype(object)] * 3, volume, fast=1, slow=2, signal=1)
        pd.testing.assert_frame_equal(result, expected)


# ---------------------------------------------------------------------------
# mfi warmup counted an undefined flow
# ---------------------------------------------------------------------------


class TestMfiWarmup:
    """The first bar has no previous typical price, so its money flow is undefined.

    mfi counted it as zero, so MFI_14 reported a value at bar 13 from 13 real
    flows; TA-Lib and tulipy start at bar 14.
    """

    @classmethod
    def setup_class(cls):
        cls.df = get_sample_data().iloc[:200]

    def test_first_value_at_length_plus_drift_minus_one(self, subtests):
        for length, drift in ((14, 1), (5, 1), (5, 3)):
            with subtests.test(length=length, drift=drift):
                result = pandas_ta.mfi(self.df.high, self.df.low, self.df.close, self.df.volume, length=length, drift=drift)
                assert self.df.index.get_loc(result.first_valid_index()) == length + drift - 1

    def test_values_after_warmup_unchanged(self):
        d = self.df
        tp = (d.high + d.low + d.close) / 3
        flow = tp * d.volume
        up = flow.where(tp.diff() > 0, 0.0).rolling(14).sum()
        down = flow.where(tp.diff() < 0, 0.0).rolling(14).sum()
        expected = 100 * up / (up + down)
        result = pandas_ta.mfi(d.high, d.low, d.close, d.volume)
        np.testing.assert_allclose(result.iloc[14:], expected.iloc[14:], rtol=1e-12)


class TestMfiTies:
    """Equal typical prices are no move, also where (high + low + close) / 3 rounds them apart."""

    @pytest.mark.parametrize("drift", [1, 3])
    @pytest.mark.parametrize("tick", [0.01, 0.1, 1.0])
    def test_the_direction_is_that_of_the_exact_sum(self, tick, drift):
        # Whole ticks, so the sums of high, low and close compare exactly as integers
        rng = np.random.default_rng(3)
        low = 14_000 + rng.integers(0, 4, 2_000)
        close = low + rng.integers(0, 4, 2_000)
        high = close + rng.integers(0, 4, 2_000)
        volume = rng.integers(1, 1_000, 2_000).astype(float)
        total = pd.Series(high + low + close)
        change = total.diff(drift)
        typical = pd.Series(high * tick + low * tick + close * tick) / 3
        assert ((change == 0) & (typical.diff(drift) != 0)).any() or tick == 1.0
        flow = total * volume
        up = flow.where(change > 0, 0.0).rolling(14).sum()
        down = flow.where(change < 0, 0.0).rolling(14).sum()
        result = pandas_ta.mfi(*(pd.Series(x * tick) for x in (high, low, close)), pd.Series(volume), drift=drift)
        start = 13 + drift
        np.testing.assert_allclose(result.iloc[start:], (100 * up / (up + down)).iloc[start:], rtol=1e-9)

    @pytest.mark.parametrize("step, expected", [(1e-7, 50.0), (1e-8, 0.0)])
    def test_a_move_counts_from_the_threshold_talib_uses(self, step, expected):
        # 2e-14 of the price, 2e-8 here
        price = pd.Series([1e6, 1e6 + step] * 10)
        result = pandas_ta.mfi(price, price, price, pd.Series(1.0, index=price.index), length=2)
        np.testing.assert_allclose(result.iloc[2:], expected, rtol=1e-6)

    def test_an_infinite_price_has_no_value(self):
        # inf is within any share of itself, so the bar read as no move and its flow vanished
        price = pd.Series([10.0, 11, 10, 11, 12, np.inf, 12, 13, 12, 13, 14])
        result = pandas_ta.mfi(price, price, price, pd.Series(1.0, index=price.index), length=3)
        assert result.iloc[5:8].isna().all()
        assert result.iloc[8:].notna().all()

    def test_object_prices_read_as_floats(self):
        price = pd.Series([10.0, 11, 12, 11, 11, 13])
        volume = pd.Series([1.0, 2, 4, 8, 16, 32])
        expected = pandas_ta.mfi(price, price, price, volume, length=2)
        result = pandas_ta.mfi(*[price.astype(object)] * 3, volume, length=2)
        pd.testing.assert_series_equal(result, expected)


class TestRvol:
    def test_the_bar_is_not_part_of_its_own_average(self):
        volume = pd.Series([10.0, 10.0, 10.0, 40.0])
        np.testing.assert_array_equal(pandas_ta.rvol(volume, 3).to_numpy(), [np.nan, np.nan, np.nan, 4.0])

    def test_constant_volume_reads_one(self):
        volume = pd.Series(500.0, index=range(30))
        assert (pandas_ta.rvol(volume, 20).dropna() == 1.0).all()

    def test_volume_after_a_window_without_any_is_inf_and_none_over_none_is_nan(self):
        volume = pd.Series([0.0, 0.0, 0.0, 0.0, 7.0])
        result = pandas_ta.rvol(volume, 3)
        assert np.isnan(result.iloc[3])
        assert np.isinf(result.iloc[4])
