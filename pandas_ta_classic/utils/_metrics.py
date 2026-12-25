from typing import Any, cast

import numpy as np
from pandas import Series, Timedelta, concat

from pandas_ta_classic import RATE
from pandas_ta_classic.performance.drawdown import drawdown
from pandas_ta_classic.performance.log_return import log_return
from pandas_ta_classic.performance.percent_return import percent_return

from ._core import _bool_param, _number, _pos_float, _pos_int, _require_input, _str_param, verify_series
from ._math import linear_regression
from ._time import TIME_RANGE_UNITS, total_time


def _span(series: Series, tf: str, caller: str) -> float:
    """total_time() for a metric that divides by it: a span of 0 raises naming *caller*.

    One row, or rows sharing one timestamp, raised a bare ZeroDivisionError.
    An unknown *tf* is checked here, so the error names *caller*, not total_time().
    """
    if tf not in TIME_RANGE_UNITS:
        raise ValueError(f"{caller}() tf must be one of {list(TIME_RANGE_UNITS)}, got {tf!r}")
    span = total_time(series, tf)
    if span == 0:
        raise ValueError(f"{caller}() needs at least two distinct timestamps; the index spans 0 {tf}")
    return span


def cagr(close: Series) -> float:
    """Compounded Annual Growth Rate

    Args:
        close (pd.Series): Series of 'close's

    Raises:
        ValueError: ``close`` is None or contains NaN.

    >>> result = ta.cagr(df.close)
    """
    _require_input(close, "cagr", "close")
    close = verify_series(close)
    gaps = int(close.isna().sum())
    if gaps:
        raise ValueError(f"cagr() close has {gaps} missing value(s); fill or drop them first")
    start, end = close.iloc[0], close.iloc[-1]
    return ((end / start) ** (1 / _span(close, "years", "cagr"))) - 1


def calmar_ratio(close: Series, method: str = "percent", years: int = 3) -> float:
    """The Calmar Ratio is the percent Max Drawdown Ratio 'typically' over
    the past three years.

    Args:
        close (pd.Series): Series of 'close's
        method (str): Max DD calculation options: 'dollar', 'percent', 'log'.
            Default: 'percent'
        years (int): The positive number of years to use. Default: 3

    Raises:
        ValueError: ``close`` is None or contains NaN.

    >>> result = ta.calmar_ratio(close, method="percent", years=3)
    """
    method = _str_param(method, "percent", "method", choices={"dollar", "percent", "log"})
    years = _pos_int(years, 3, "years")
    _require_input(close, "calmar_ratio", "close")
    close = verify_series(close)
    gaps = int(close.isna().sum())
    if gaps:
        raise ValueError(f"calmar_ratio() close has {gaps} missing value(s); fill or drop them first")

    n_years_ago = close.index[-1] - Timedelta(days=365.25 * years)
    close = close[close.index > n_years_ago]

    return cagr(close) / cast(float, max_drawdown(close, method=method))


def downside_deviation(returns: Series, benchmark_rate: float = 0.0, tf: str = "years") -> float:
    """Downside Deviation for the Sortino ratio.
    Benchmark rate is assumed to be annualized. Adjusted for the
    number of periods per year seen in the data.

    Args:
        returns (pd.Series): Series of returns
        benchmark_rate (float): Benchmark Rate to use. Default: 0.0
        tf (str): Time Frame options: 'years', 'months', 'weeks', 'days',
            'hours', 'minutes' and 'seconds'. Default: 'years'

    Returns:
        float: sqrt(sum(min(0, r - T)^2) / n) over the n returns, annualized.
        A leading or trailing NaN run (the first bar of a percent return) is
        not counted.

    Raises:
        ValueError: ``returns`` is None, has a NaN inside it or fewer than 2
            values; ``benchmark_rate`` is not a finite number above -1.

    >>> result = ta.downside_deviation(returns, benchmark_rate=0.0, tf="years")
    """
    benchmark_rate = _number(benchmark_rate, 0.0, "benchmark_rate", gt=-1)
    _require_input(returns, "downside_deviation", "returns")
    returns = verify_series(returns)
    # The sum of squares skipped NaN while the divisor counted it, so the
    # leading NaN of pct_change gave the population formula, a clean series the
    # sample one, and a gap inside a smaller value without a word.
    valid = np.flatnonzero(returns.notna().to_numpy())
    if valid.size < 2:
        raise ValueError(f"downside_deviation() needs at least 2 returns, got {valid.size}")
    returns = returns.iloc[valid[0] : valid[-1] + 1]
    gaps = int(returns.isna().sum())
    if gaps:
        raise ValueError(f"downside_deviation() returns has {gaps} missing value(s) inside the series; fill or drop them first")
    n = returns.shape[0]

    # For both de-annualizing the benchmark rate and annualizing result.
    # n returns span n - 1 intervals; counting n annualised two daily returns
    # by 730.5 instead of 365.25.
    days_per_year = (n - 1) / _span(returns, tf, "downside_deviation")

    adjusted_benchmark_rate = ((1 + benchmark_rate) ** (1 / days_per_year)) - 1

    downside = adjusted_benchmark_rate - returns
    downside_sum_of_squares = (downside[downside > 0] ** 2).sum()
    downside_deviation = np.sqrt(downside_sum_of_squares / n)
    return downside_deviation * np.sqrt(days_per_year)


def jensens_alpha(returns: Series, benchmark_returns: Series) -> float:
    """Jensen's 'Alpha' of a series and a benchmark.

    Args:
        returns (pd.Series): Series of 'returns's
        benchmark_returns (pd.Series): Series of 'benchmark_returns's

    Raises:
        ValueError: ``returns`` or ``benchmark_returns`` is None, has a NaN
            inside it, or the two have fewer than 3 bars in common.

    >>> result = ta.jensens_alpha(returns, benchmark_returns)
    """
    _require_input(returns, "jensens_alpha", "returns")
    _require_input(benchmark_returns, "jensens_alpha", "benchmark_returns")
    returns = verify_series(returns)
    benchmark_returns = verify_series(benchmark_returns)

    # A leading NaN run (the first bar of pct_change) is not data; a NaN inside
    # either series is missing data, which used to be filled by interpolation.
    pair = concat([benchmark_returns, returns], axis=1, sort=True).dropna(how="any")
    if len(pair) < 3:
        raise ValueError(f"jensens_alpha() needs at least 3 bars where both series have a value, got {len(pair)}")
    start, end = pair.index[0], pair.index[-1]
    for label, series in (("benchmark_returns", benchmark_returns), ("returns", returns)):
        gaps = int(series.loc[start:end].isna().sum())
        if gaps:
            raise ValueError(f"jensens_alpha() {label} has {gaps} missing value(s) inside the series; fill or drop them first")
    return linear_regression(pair.iloc[:, 0], pair.iloc[:, 1])["a"]


def log_max_drawdown(close: Series) -> float:
    """Log Max Drawdown of a series.

    Args:
        close (pd.Series): Series of 'close's

    Raises:
        ValueError: ``close`` is None or contains NaN.

    >>> result = ta.log_max_drawdown(close)
    """
    _require_input(close, "log_max_drawdown", "close")
    close = verify_series(close)
    gaps = int(close.isna().sum())
    if gaps:
        raise ValueError(f"log_max_drawdown() close has {gaps} missing value(s); fill or drop them first")
    log_return = np.log(close.iloc[-1]) - np.log(close.iloc[0])
    return log_return - max_drawdown(close, method="log")


def max_drawdown(
    close: Series,
    method: str | None = None,
    all_methods: bool = False,
) -> float | dict[str, float]:
    """Maximum Drawdown from close. Default: 'dollar'.

    Args:
        close (pd.Series): Series of 'close's
        method (str): Max DD calculation options: 'dollar', 'percent', 'log'.
            Default: 'dollar'
        all_methods (bool): If True, it returns all three methods as a dict.
            Default: False

    Raises:
        ValueError: ``close`` is None or contains NaN.

    Note: the ``all`` alias of ``all_methods`` was removed in 0.9.0; passing it
    raises TypeError.

    >>> result = ta.max_drawdown(close, method="dollar", all_methods=False)
    """
    method = _str_param(method, "dollar", "method", choices={"dollar", "percent", "log"})
    all_methods = _bool_param(all_methods, False, "all_methods")
    _require_input(close, "max_drawdown", "close")
    close = verify_series(close)
    gaps = int(close.isna().sum())
    if gaps:
        raise ValueError(f"max_drawdown() close has {gaps} missing value(s); fill or drop them first")
    max_dd = drawdown(close).max()

    max_dd_ = {
        "dollar": max_dd.iloc[0],
        "percent": max_dd.iloc[1],
        "log": max_dd.iloc[2],
    }
    if all_methods:
        return max_dd_

    return max_dd_[method]


def optimal_leverage(
    close: Series,
    benchmark_rate: float = 0.0,
    period: float = RATE["TRADING_DAYS_PER_YEAR"],
    log: bool = False,
    capital: float = 1.0,
) -> float:
    """Optimal Leverage (Kelly-like) of a series.

    Args:
        close (pd.Series): Series of 'close's
        benchmark_rate (float): Benchmark Rate to use. Default: 0.0
        period (int, float): Period to use to calculate Mean Annual Return and
            Annual Standard Deviation.
            Default: RATE["TRADING_DAYS_PER_YEAR"] (252)
        log (bool): If True, calculates log_return. Otherwise it returns
            percent_return. Default: False
        capital (float): Capital to scale the optimal leverage by. Default: 1.0

    Raises:
        ValueError: ``close`` is None or contains NaN; ``period`` or
            ``capital`` is not a finite number above 0; ``benchmark_rate`` is
            not a finite number; the returns have a standard deviation of 0.

    >>> result = ta.optimal_leverage(close, benchmark_rate=0.0, log=False)
    """
    log = _bool_param(log, False, "log")
    period = _pos_float(period, RATE["TRADING_DAYS_PER_YEAR"], "period")
    benchmark_rate = _number(benchmark_rate, 0.0, "benchmark_rate")
    capital = _pos_float(capital, 1.0, "capital")
    _require_input(close, "optimal_leverage", "close")
    close = verify_series(close)
    # A missing close dropped two returns from the mean and the deviation
    # without a word (1.6553 -> 1.6613 on the sample data for one gap).
    gaps = int(close.isna().sum())
    if gaps:
        raise ValueError(f"optimal_leverage() close has {gaps} missing value(s); fill or drop them first")

    returns = percent_return(close=close) if not log else log_return(close=close)

    period_mu = period * returns.mean()
    period_std = np.sqrt(period) * returns.std()
    if period_std == 0:
        raise ValueError("optimal_leverage: standard deviation of returns is zero")

    mean_excess_return = period_mu - benchmark_rate
    opt_leverage = (period_std**-2) * mean_excess_return

    return capital * opt_leverage


def pure_profit_score(close: Series) -> float:
    """Pure Profit Score of a series.

    Args:
        close (pd.Series): Series of 'close's

    Returns:
        float: correlation of ``close`` with time times its CAGR; 0 for a flat series.

    Raises:
        ValueError: ``close`` is None, has fewer than 3 bars or contains NaN.

    >>> result = ta.pure_profit_score(df.close)
    """
    _require_input(close, "pure_profit_score", "close")
    close = verify_series(close)
    # Checked here as well so the error names the function the caller used.
    if close.size < 3:
        raise ValueError(f"pure_profit_score() needs at least 3 bars, got {close.size}")
    gaps = int(close.isna().sum())
    if gaps:
        raise ValueError(f"pure_profit_score() close has {gaps} missing value(s); fill or drop them first")
    # A linear time index 0, 1, 2, ... — the x-axis of the trend line.  The
    # previous ``Series(0, ...)`` was a constant series of zeros, so the
    # correlation was always NaN and the function always returned 0.
    close_index = Series(np.arange(close.size), index=close.index)

    r = linear_regression(close_index, close)["r"]
    if not np.isnan(r):
        return r * cagr(close)
    return 0


def sharpe_ratio(
    close: Series,
    benchmark_rate: float = 0.0,
    log: bool = False,
    use_cagr: bool = False,
    period: float = RATE["TRADING_DAYS_PER_YEAR"],
) -> float:
    """Sharpe Ratio of a series.

    Args:
        close (pd.Series): Series of 'close's
        benchmark_rate (float): Benchmark Rate to use. Default: 0.0
        log (bool): If True, calculates log_return. Otherwise it returns
            percent_return. Default: False
        use_cagr (bool): Use cagr - benchmark_rate instead. Default: False
        period (int, float): Period to use to calculate Mean Annual Return and
            Annual Standard Deviation.
            Default: RATE["TRADING_DAYS_PER_YEAR"] (currently 252)

    Raises:
        ValueError: ``close`` is None or contains NaN; ``period`` is not a
            finite number above 0; ``benchmark_rate`` is not a finite number.

    >>> result = ta.sharpe_ratio(close, benchmark_rate=0.0, log=False)
    """
    log = _bool_param(log, False, "log")
    use_cagr = _bool_param(use_cagr, False, "use_cagr")
    period = _pos_float(period, RATE["TRADING_DAYS_PER_YEAR"], "period")
    benchmark_rate = _number(benchmark_rate, 0.0, "benchmark_rate")
    _require_input(close, "sharpe_ratio", "close")
    close = verify_series(close)
    # A missing close dropped two returns from the mean and the deviation
    # without a word (0.3293 -> 0.3305 on the sample data for one gap).
    gaps = int(close.isna().sum())
    if gaps:
        raise ValueError(f"sharpe_ratio() close has {gaps} missing value(s); fill or drop them first")
    returns = percent_return(close=close) if not log else log_return(close=close)

    if use_cagr:
        return (cagr(close) - benchmark_rate) / volatility(close, log=log)
    period_mu = period * returns.mean()
    period_std = np.sqrt(period) * returns.std()
    return (period_mu - benchmark_rate) / period_std


def sortino_ratio(close: Series, benchmark_rate: float = 0.0, log: bool = False) -> float:
    """Sortino Ratio of a series.

    Args:
        close (pd.Series): Series of 'close's
        benchmark_rate (float): Benchmark Rate to use. Default: 0.0
        log (bool): If True, calculates log_return. Otherwise it returns
            percent_return. Default: False

    Raises:
        ValueError: ``close`` is None or contains NaN; ``benchmark_rate`` is
            not a finite number above -1.

    >>> result = ta.sortino_ratio(close, benchmark_rate=0.0, log=False)
    """
    log = _bool_param(log, False, "log")
    benchmark_rate = _number(benchmark_rate, 0.0, "benchmark_rate", gt=-1)
    _require_input(close, "sortino_ratio", "close")
    close = verify_series(close)
    # Checked here so the error names the function the caller used.
    gaps = int(close.isna().sum())
    if gaps:
        raise ValueError(f"sortino_ratio() close has {gaps} missing value(s); fill or drop them first")
    returns = percent_return(close=close) if not log else log_return(close=close)

    result = cagr(close) - benchmark_rate
    result /= downside_deviation(returns, benchmark_rate=benchmark_rate)
    return result


def volatility(
    close: Series,
    tf: str = "years",
    returns: bool = False,
    log: bool = False,
    **kwargs: Any,
) -> float:
    """Volatility of a series. Default: 'years'

    Args:
        close (pd.Series): Series of 'close's
        tf (str): Time Frame options: 'years', 'months', 'weeks', 'days',
            'hours', 'minutes' and 'seconds'. Default: 'years'
        returns (bool): If True, then ``close`` already holds returns (percent, log or
            user generated) and is used as given. Default: False
        log (bool): If True, calculates log_return. Otherwise it calculates
            percent_return. Default: False
        nearest_day (bool, optional): With tf='years', round the periods per
            year up to a whole number. Default: False

    Raises:
        ValueError: ``close`` is None or contains NaN; with ``returns=True``, the returns
            have a NaN inside them or fewer than 2 values. A leading or
            trailing NaN run of returns (the first bar of a percent return) is
            not counted.

    >>> result = ta.utils.volatility(close, tf="years", returns=False, log=False, **kwargs)
    """
    returns = _bool_param(returns, False, "returns")
    log = _bool_param(log, False, "log")
    _require_input(close, "volatility", "close")
    close = verify_series(close)

    # The deviation skipped NaN while the periods per year counted it: the
    # first bar of a computed return is always NaN, and a gap inside dropped
    # two returns from the deviation without a word.
    _returns: Series
    if not returns:
        gaps = int(close.isna().sum())
        if gaps:
            raise ValueError(f"volatility() close has {gaps} missing value(s); fill or drop them first")
        _returns = percent_return(close=close) if not log else log_return(close=close)
        _returns = _returns.iloc[1:]  # bar 0 has no return
    else:
        _returns = close
    valid = np.flatnonzero(_returns.notna().to_numpy())
    if valid.size < 2:
        raise ValueError(f"volatility() needs at least 2 returns, got {valid.size}")
    _returns = _returns.iloc[valid[0] : valid[-1] + 1]
    gaps = int(_returns.isna().sum())
    if gaps:
        raise ValueError(f"volatility() returns has {gaps} missing value(s) inside the series; fill or drop them first")

    # n returns span n - 1 intervals; counting n gave sqrt(n / (n - 1)) too much.
    factor = (_returns.shape[0] - 1) / _span(_returns, tf, "volatility")
    if _bool_param(kwargs.pop("nearest_day", None), False, "nearest_day") and tf.lower() == "years":
        factor = int(factor + 1)
    return float(np.sqrt(factor) * _returns.std())
