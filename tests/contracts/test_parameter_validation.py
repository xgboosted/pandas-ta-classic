"""Numeric parameters reject invalid values instead of substituting a default.

Before 0.9.0 roughly 290 guards of the form
``length = int(length) if length and length > 0 else 10`` silently replaced 0,
negative, NaN, bool and fractional values with the default, so ``sma(length=0)``
returned ``SMA_10``. Every such guard now goes through ``_pos_int`` /
``_pos_float``: ``None`` still selects the default, anything invalid raises
``ValueError`` naming the indicator, the parameter and the value.
"""

import inspect
import re
import typing

import numpy as np
import pytest
from pandas import Series, Timedelta

import pandas_ta_classic as ta
from pandas_ta_classic._indicator_loader import _find_indicator_func
from pandas_ta_classic.utils import _metrics
from pandas_ta_classic.utils._core import declared_options, declared_params
from pandas_ta_classic.utils._keywords import _KWARGS_OPTIONS, _MA_OPTIONS, accepted_keywords
from pandas_ta_classic.utils._signals import attach_signals
from tests.config import get_sample_data
from tests.contracts import INDICATORS, code_defaults, declared_bounds, declared_kwargs_flags, inputs, kwargs_options, plain_annotation, spy
from tests.contracts.test_degenerate_input import _call
from tests.meta.test_docstring_defaults import _MODULES

_GUARD = re.compile(r"_pos_(?:int|float)\((\w+),")
_SERIES = ("open_", "high", "low", "close", "volume")


def _required_extras(name, frame):
    """Inputs that are not price columns but have no default."""
    if name in ("long_run", "short_run"):
        return {"fast": frame.close.rolling(5).mean(), "slow": frame.close.rolling(20).mean()}
    if name == "mavp":
        return {"periods": frame.close * 0 + 10}
    if name == "tsignals":
        return {"trend": (frame.close > frame.close.shift()).astype(int)}
    return {}


def _guarded_params():
    cases = []
    for name in INDICATORS:
        func = _find_indicator_func(name)
        if func is None:
            continue
        params = inspect.signature(func).parameters
        guarded = set(_GUARD.findall(inspect.getsource(inspect.getmodule(inspect.unwrap(func)))))
        guarded |= declared_bounds(name)
        cases += [(name, p) for p in sorted(guarded & set(params))]
    return cases


CASES = _guarded_params()


def test_sweep_found_the_guards():
    assert len(CASES) > 250


@pytest.fixture(scope="module")
def frame():
    return get_sample_data().iloc[:300]


@pytest.mark.parametrize(("name", "param"), CASES)
def test_negative_value_raises_value_error(name, param, frame):
    func = _find_indicator_func(name)
    kwargs = {p: frame[p.rstrip("_")] for p in inspect.signature(func).parameters if p in _SERIES}
    with pytest.raises(ValueError, match=rf"\b{param} must be an? (integer|number)"):
        func(**kwargs, **_required_extras(name, frame), **{param: -1})


def _explicit_default_cases():
    cases = []
    for module in _MODULES:
        if module.stem not in _REGISTERED:
            continue
        for param, default in code_defaults(module.read_text(encoding="utf-8")).items():
            if isinstance(default, (int, float)) and not isinstance(default, bool):
                spellings = [int(default), float(default)] if float(default).is_integer() else [default]
                cases += [(module.stem, param, value) for value in spellings]
    return cases


_REGISTERED = {n for names in ta.Category.values() for n in names}
_EXPLICIT_DEFAULTS = _explicit_default_cases()


def _output_names(result):
    return [result.name] if isinstance(result, Series) else list(result.columns)


@pytest.mark.parametrize(("name", "param", "value"), _EXPLICIT_DEFAULTS)
def test_passing_the_default_explicitly_keeps_the_output_names(name, param, value, frame):
    """``kc(scalar=2)`` named its columns ``KCLe_20_2.0`` where ``kc()`` gives ``KCLe_20_2``.

    ``_pos_float`` returned ``float(2)`` for an int default of 2; chop, eom, kc,
    squeeze_pro and thermo renamed their output when given their own default.
    """
    columns = {"open": frame.open, "high": frame.high, "low": frame.low, "close": frame.close, "volume": frame.volume}
    columns |= {"open_": frame.open, "benchmark": frame.close, "series_a": frame.close, "series_b": frame.open, "source": frame.close}
    default = _call(name, columns)
    assert _output_names(_call(name, columns, **{param: value})) == _output_names(default)


def test_explicit_default_sweep_covers_the_int_defaults_read_as_floats():
    swept = {(name, param) for name, param, _ in _EXPLICIT_DEFAULTS}
    assert {("chop", "scalar"), ("eom", "divisor"), ("kc", "scalar"), ("thermo", "long"), ("squeeze_pro", "kc_scalar_wide")} <= swept
    assert len(swept) > 300


def test_direct_call_message_names_indicator_and_value():
    close = get_sample_data().close
    with pytest.raises(ValueError, match=r"^sma\(\) length must be an integer > 0, got 0$"):
        ta.sma(close, length=0)
    with pytest.raises(ValueError, match=r"^ebsw\(\) length must be an integer > 38, got 10$"):
        ta.ebsw(close, length=10)


def test_scalar_zero_is_honoured_and_drift_offset_are_validated():
    close = get_sample_data().close.iloc[:200]
    assert (ta.rsi(close, scalar=0).dropna() == 0).all()  # used to be ta.rsi(close) * 1
    with pytest.raises(ValueError, match=r"^rsi\(\) drift must be an integer > 0, got 0$"):
        ta.rsi(close, drift=0)
    with pytest.raises(ValueError, match=r"^rsi\(\) offset must be an integer, got 2.5$"):
        ta.rsi(close, offset=2.5)
    assert ta.rsi(close, offset=-1).equals(ta.rsi(close).shift(-1))  # negative offsets stay allowed


def test_behaviour_fixes_from_the_same_sweep():
    close = get_sample_data().close.iloc[:200]
    # slope: as_angle=bool(isinstance(as_angle, bool)) made as_angle=False return angles
    assert ta.slope(close, as_angle=False).equals(ta.slope(close))
    assert not ta.slope(close, as_angle=True).equals(ta.slope(close))
    # ma: an unknown name used to return an EMA
    with pytest.raises(ValueError, match=r"ma\(\) name must be one of"):
        ta.ma("emaa", close)
    assert ta.ma(None, close).equals(ta.ema(close))
    # mamode is validated through ma()
    with pytest.raises(ValueError, match=r"mamode must be a non-empty string"):
        ta.apo(close, mamode=123)
    # and named after the indicator the user called, on both paths
    with pytest.raises(ValueError, match=r"apo\(\) mamode must be one of"):
        ta.apo(close, mamode="foo")
    # tos_stdevall: a bad stds used to become [1, 2, 3]
    with pytest.raises(ValueError, match=r"stds must be a non-empty list"):
        ta.tos_stdevall(close, stds=2)


def test_slope_has_no_vertical_parameter():
    """vertical was accepted and never used; it is gone from the signature."""
    assert "vertical" not in inspect.signature(ta.slope).parameters


def test_squeeze_pro_rejects_unordered_scalars():
    """An unordered set of Keltner scalars used to return None silently."""
    frame = get_sample_data().iloc[:300]
    with pytest.raises(ValueError, match=r"kc_scalar_wide > kc_scalar_normal > kc_scalar_narrow"):
        ta.squeeze_pro(frame.high, frame.low, frame.close, kc_scalar_wide=1, kc_scalar_normal=1.5, kc_scalar_narrow=2)


# Guards the numeric sweep's grep missed: is_percent(), membership tests,
# "0 < x < 1" ranges, bool(x) coercion, int(kwargs[...]) and abs(n).
_F = get_sample_data().iloc[:300]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: ta.cdl_doji(_F.open, _F.high, _F.low, _F.close, factor=-1), r"cdl_doji\(\) factor must be a number >= 0, got -1"),
        (lambda: ta.increasing(_F.close, percent=-5), r"increasing\(\) percent must be a number >= 0"),
        (lambda: ta.decreasing(_F.close, percent="5"), r"decreasing\(\) percent must be a number"),
        (lambda: ta.ssf(_F.close, poles=4), r"ssf\(\) poles must be an integer >= 2 and < 4, got 4"),
        (lambda: ta.mcgd(_F.close, c=1.5), r"mcgd\(\) c must be a number > 0 and <= 1, got 1.5"),
        (lambda: ta.mcgd(_F.close, c=0), r"mcgd\(\) c must be a number > 0"),
        (lambda: ta.lrsi(_F.close, gamma=1), r"lrsi\(\) gamma must be a number > 0 and < 1, got 1"),
        (lambda: ta.tsignals(_F.close > _F.open, trade_offset=1.5), r"tsignals\(\) trade_offset must be an integer >= 0"),
        (lambda: ta.jma(_F.close, phase=np.nan), r"jma\(\) phase must be a number"),
        (lambda: ta.rainbow(_F.close, num_ribbons=2.5), r"rainbow\(\) num_ribbons must be an integer > 0"),
        (lambda: ta.cdl_z(_F.open, _F.high, _F.low, _F.close, full="no"), r"cdl_z\(\) full must be True or False"),
        (lambda: ta.hwc(_F.close, channel_eval=1), r"hwc\(\) channel_eval must be True or False"),
        (lambda: ta.log_return(_F.close, cumulative="False"), r"log_return\(\) cumulative must be True or False"),
        (lambda: ta.percent_return(_F.close, cumulative=0), r"percent_return\(\) cumulative must be True or False"),
        (lambda: ta.wma(_F.close, asc="False"), r"wma\(\) asc must be True or False"),
        (lambda: ta.fwma(_F.close, asc=0), r"fwma\(\) asc must be True or False"),
        (lambda: ta.sma(_F.close, min_periods=2.7), r"sma\(\) min_periods must be an integer >= 0 and < 11, got 2.7"),
        (lambda: ta.donchian(_F.high, _F.low, upper_min_periods=1.5), r"donchian\(\) upper_min_periods must be an integer >= 0 and < 21"),
        (lambda: ta.utils.fibonacci(n=-1), r"fibonacci\(\) n must be an integer >= 0, got -1"),
        (lambda: ta.utils.symmetric_triangle(n=-4), r"symmetric_triangle\(\) n must be an integer > 0, got -4"),
        (lambda: ta.utils.symmetric_triangle(n=0), r"symmetric_triangle\(\) n must be an integer > 0, got 0"),
        (lambda: ta.utils.combination(n=-5, r=2), r"combination\(\) n must be an integer >= 0, got -5"),
    ],
)
def test_remaining_silent_defaults_raise(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_values_the_old_guards_replaced_are_now_honoured():
    doji = ta.cdl_doji(_F.open, _F.high, _F.low, _F.close, factor=50)
    assert doji.name == "CDL_DOJI_10_0.5"  # 50 was accepted before too; 150 became 10
    assert ta.cdl_doji(_F.open, _F.high, _F.low, _F.close, factor=150).name == "CDL_DOJI_10_1.5"
    assert ta.increasing(_F.close, percent=150).name == "INCp_1_1.5"  # 150 used to switch percent mode off
    assert ta.sma(_F.close, min_periods=0).notna().all()
    assert ta.jma(_F.close, phase=0.0).name == "JMA_7_0"


# Every option that sets a window's minimum observations, with the length it belongs to.
_MIN_PERIODS = sorted(
    (name, key, key.replace("min_periods", "length") if key != "min_periods" else "length")
    for name, keys in _KWARGS_OPTIONS.items()
    for key in keys
    if key.endswith("min_periods")
)
# These compute their windows in NumPy, where a window of 0 observations has no value:
# min_periods=0 made mad, median, stdev and variance publish NaN on the last bar and quantile raise IndexError.
_MIN_PERIODS_FROM_ONE = {"kurtosis", "mad", "median", "quantile", "skew", "stdev", "variance"}


def test_min_periods_sweep_found_the_options():
    assert {name for name, _, _ in _MIN_PERIODS} >= {"sma", "willr", "donchian", "beta", "mad"} | _MIN_PERIODS_FROM_ONE
    assert len(_MIN_PERIODS) == 17


@pytest.mark.parametrize(("name", "key", "length"), _MIN_PERIODS, ids=[f"{n}-{k}" for n, k, _ in _MIN_PERIODS])
def test_min_periods_above_length_names_the_indicator(name, key, length, frame):
    # sma, willr, beta, ... raised pandas' "min_periods 6 must be <= window 5";
    # mad, median, quantile, stdev and variance used length instead without a word.
    with pytest.raises(ValueError, match=rf"^{name}\(\) {key} must be an integer >= [01] and < 6, got 6$"):
        getattr(ta, name)(**inputs(name, frame), **{length: 5, key: 6})


@pytest.mark.parametrize("name", sorted(_MIN_PERIODS_FROM_ONE))
def test_min_periods_zero_raises_where_a_window_needs_a_value(name, frame):
    with pytest.raises(ValueError, match=rf"^{name}\(\) min_periods must be an integer >= 1 and < 6, got 0$"):
        getattr(ta, name)(**inputs(name, frame), length=5, min_periods=0)


def test_strategy_params_must_be_a_tuple():
    """A list or scalar params was replaced by () and the indicator ran with its defaults."""
    frame = _F.copy()
    frame.ta.cores = 0
    with pytest.raises(TypeError, match=r"Strategy entry 'ema': params must be a tuple, got list \[5\]"):
        frame.ta.strategy(ta.Strategy(name="p", ta=[{"kind": "ema", "params": [5]}]))
    frame.ta.strategy(ta.Strategy(name="p", ta=[{"kind": "ema", "params": (5,)}]))
    assert "EMA_5" in frame.columns


# Numeric options read from **kwargs, and candle penetration, were used unvalidated:
# emv(divisor=0) returned all -0.0, mmar(num_ribbons=-1) an empty frame, rsi(xa="x")
# silently dropped its RSI_14_A column, and a negative penetration produced signals
# where TA-Lib reports TA_BAD_PARAM.
@pytest.mark.parametrize(
    ("call", "message"),
    [
        *[
            (
                lambda n=n: ta.cdl_pattern(_F.open, _F.high, _F.low, _F.close, name=n, penetration=-1),
                r"cdl_pattern\(\) penetration must be a number >= 0, got -1",
            )
            for n in ("eveningstar", "morningstar", "darkcloudcover", "mathold", "abandonedbaby", "eveningdojistar", "morningdojistar")
        ],
        (lambda: ta.emv(_F.high, _F.low, _F.volume, divisor=0), r"emv\(\) divisor must be a number > 0, got 0"),
        (lambda: ta.mmar(_F.close, step=0), r"mmar\(\) step must be an integer > 0, got 0"),
        (lambda: ta.mmar(_F.close, num_ribbons=-1), r"mmar\(\) num_ribbons must be an integer > 0, got -1"),
        (lambda: ta.cpr(_F.open, _F.high, _F.low, _F.close, width_narrow=-1), r"cpr\(\) width_narrow must be a number >= 0, got -1"),
        (
            lambda: ta.cpr(_F.open, _F.high, _F.low, _F.close, virgin_cpr=True, virgin_lookforward=0),
            r"cpr\(\) virgin_lookforward must be an integer > 0, got 0",
        ),
        (lambda: ta.aobv(_F.close, _F.volume, run_length=0), r"aobv\(\) run_length must be an integer > 0, got 0"),
        (lambda: ta.rsi(_F.close, signal_indicators=True, xa="x"), r"rsi\(\) xa must be a number, got 'x'"),
        (lambda: ta.rsx(_F.close, signal_indicators=True, xb=True), r"rsx\(\) xb must be a number, got True"),
        (lambda: ta.er(_F.close, signal_indicators=True, xa=np.nan), r"er\(\) xa must be a number, got nan"),
        (lambda: ta.macd(_F.close, signal_indicators=True, xa="0"), r"macd\(\) xa must be a number, got '0'"),
        # A bad signal option is a caller error even when the signals are off.
        (lambda: ta.macd(_F.close, xa="0"), r"macd\(\) xa must be a number, got '0'"),
        (lambda: ta.macd(_F.close, xb=np.inf), r"macd\(\) xb must be a number, got inf"),
        (lambda: ta.macd(_F.close, cross_values="yes"), r"macd\(\) cross_values"),
        (lambda: ta.macd(_F.close, cross_series=1), r"macd\(\) cross_series"),
        # Likewise a bad cpr option when its feature is off (#393).
        (
            lambda: ta.cpr(_F.open, _F.high, _F.low, _F.close, virgin_lookforward="yes"),
            r"cpr\(\) virgin_lookforward must be an integer > 0, got 'yes'",
        ),
        (
            lambda: ta.cpr(_F.open, _F.high, _F.low, _F.close, virgin_cpr=True, lookahead=False, virgin_lookforward=0),
            r"cpr\(\) virgin_lookforward must be an integer > 0, got 0",
        ),
        (
            lambda: ta.cpr(_F.open, _F.high, _F.low, _F.close, width_analysis=False, width_narrow=-1),
            r"cpr\(\) width_narrow must be a number >= 0, got -1",
        ),
        (
            lambda: ta.cpr(_F.open, _F.high, _F.low, _F.close, width_analysis=False, width_wide="x"),
            r"cpr\(\) width_wide must be a number >= 0, got 'x'",
        ),
        (
            lambda: ta.cpr(_F.open, _F.high, _F.low, _F.close, width_narrow=2.0, width_wide=1.0),
            r"cpr\(\) needs width_narrow <= width_wide, got width_narrow=2.0, width_wide=1.0",
        ),
    ],
)
def test_unvalidated_kwargs_raise(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_signal_thresholds_keep_their_column_names():
    """Validation must not turn the caller's 70 into 70.0 (RSI_14_A_70_0); numpy integers are accepted."""
    assert list(ta.rsi(_F.close, signal_indicators=True, xa=70).columns) == ["RSI_14", "RSI_14_A_70", "RSI_14_B_20"]
    assert list(ta.rsi(_F.close, signal_indicators=True, xa=np.int64(70)).columns) == ["RSI_14", "RSI_14_A_70", "RSI_14_B_20"]


# True/False options read from **kwargs were used by truthiness, so detailed="no"
# meant True and lookahead=0 meant False. Each must be True or False now.
# Match converted flags and raw True/False defaults alike, so a site that loses its
# _bool_param wrapper stays in the sweep and fails instead of dropping out of it.
_BOOL_KWARG = re.compile(r'_bool_param\(kwargs\.(?:pop|get)\("(\w+)"|kwargs\.(?:pop|get|setdefault)\("(\w+)", (?:True|False)\)')
_NOT_FLAGS = {"ma1", "ma2", "osc", "tulipy"}  # stc's optional Series; msw's backend switch
_SIGNAL_GATED = {"cross_values", "cross_series"}


def _flags(source: str) -> set[str]:
    return {a or b for a, b in _BOOL_KWARG.findall(source)}


# er, rsi and rsx hand their flags to attach_signals, so a per-module scrape no
# longer sees them. Read them off the helper, so a flag it gains joins the sweep.
_HELPER_FLAGS = _flags(inspect.getsource(attach_signals))


def _bool_kwarg_cases():
    cases = []
    for name in INDICATORS:
        func = _find_indicator_func(name)
        if func is None:
            continue
        source = inspect.getsource(inspect.getmodule(inspect.unwrap(func)))
        keys = _flags(source) | (_HELPER_FLAGS if "attach_signals(" in source else set()) | declared_kwargs_flags(name)
        cases += [(name, key) for key in sorted(keys - _NOT_FLAGS)]
    # squeeze and squeeze_pro read `tr` through _squeeze_use_tr(), which the scrape
    # cannot see: kwargs.pop("tr", None) is handed to _bool_param on a later line.
    cases += [("squeeze", "tr"), ("squeeze_pro", "tr")]
    return sorted(cases)


BOOL_KWARG_CASES = _bool_kwarg_cases()


def test_bool_kwarg_sweep_found_the_flags():
    assert len(BOOL_KWARG_CASES) >= 30


@pytest.mark.parametrize(("name", "key"), BOOL_KWARG_CASES)
def test_bool_kwarg_rejects_non_bool(name, key, frame):
    func = _find_indicator_func(name)
    kwargs = {p: frame[p.rstrip("_")] for p in inspect.signature(func).parameters if p in _SERIES}
    extra = {"signal_indicators": True} if key in _SIGNAL_GATED else {}
    with pytest.raises(ValueError, match=rf"{name}\(\) {key} must be True or False, got 'no'"):
        func(**kwargs, **_required_extras(name, frame), **extra, **{key: "no"})


@pytest.mark.parametrize(("name", "key"), BOOL_KWARG_CASES)
def test_bool_kwarg_none_selects_the_default(name, key, frame):
    """td_seq(show_all=None) returned the 6-9 columns: kwargs.setdefault kept the explicit None."""
    func = _find_indicator_func(name)
    kwargs = {p: frame[p.rstrip("_")] for p in inspect.signature(func).parameters if p in _SERIES}
    extra = {"signal_indicators": True} if key in _SIGNAL_GATED else {}
    call = {**kwargs, **_required_extras(name, frame), **extra}
    expected, result = func(**call), func(**call, **{key: None})
    assert result.name == expected.name
    assert result.equals(expected)


METRIC_BOOL_CASES = [
    (name, param.name)
    for name, func in sorted(inspect.getmembers(_metrics, inspect.isfunction))
    if not name.startswith("_") and func.__module__ == _metrics.__name__
    for param in inspect.signature(func).parameters.values()
    if isinstance(param.default, bool)
]


def test_metric_bool_sweep_found_the_flags():
    assert len(METRIC_BOOL_CASES) >= 7


@pytest.mark.parametrize(("name", "param"), METRIC_BOOL_CASES)
def test_metric_bool_rejects_non_bool(name, param, frame):
    """sharpe_ratio(log="no") computed log returns: the flags were read by truthiness."""
    with pytest.raises(ValueError, match=rf"{name}\(\) {param} must be True or False, got 'no'"):
        getattr(_metrics, name)(frame.close, **{param: "no"})


def test_strategy_and_metric_flags_reject_non_bool(frame):
    df = frame.copy()
    df.ta.cores = 0
    for key in ("verbose", "timed", "returns"):
        with pytest.raises(ValueError, match=rf"strategy\(\) {key} must be True or False"):
            df.ta.strategy("candles", **{key: 1})
    with pytest.raises(ValueError, match=r"volatility\(\) nearest_day must be True or False"):
        ta.utils.volatility(frame.close, nearest_day="yes")


def _fill_inputs(name, func, frame):
    """Every input *name* needs, including the math operators' two operands and xsignals' thresholds."""
    params = inspect.signature(func).parameters
    kwargs = {p: frame[p.rstrip("_")] for p in params if p in _SERIES}
    if "series_a" in params:
        kwargs |= {"series_a": frame.close, "series_b": frame.open}
    if "benchmark" in params:
        kwargs["benchmark"] = frame.open
    if name == "xsignals":
        kwargs |= {"signal": ta.rsi(frame.close), "xa": 70, "xb": 30}
    return kwargs | _required_extras(name, frame)


FILL_NAMES = [i for i in INDICATORS if _find_indicator_func(i) is not None]


@pytest.mark.parametrize("name", FILL_NAMES)
def test_bad_fill_method_names_the_indicator_called(name, frame):
    """apply_fill validates fill_method, but the error named apply_fill(), or the
    inner indicator that applied it (ema for tema, linreg for linregslope)."""
    func = _find_indicator_func(name)
    source = {"name": "sma", "source": frame.close} if name == "ma" else _fill_inputs(name, func, frame)
    with pytest.raises(ValueError, match=rf"^{name}\(\) fill_method must be one of \['bfill', 'ffill'\], got 'bogus'$"):
        func(**source, fill_method="bogus")


def test_bad_fill_method_names_the_indicator_through_the_accessor(frame):
    df = frame.copy()
    df.ta.cores = 0
    with pytest.raises(ValueError, match=r"^tema\(\) fill_method"):
        df.ta.tema(fill_method="bogus")
    with pytest.raises(ValueError, match=r"^bbands\(\) fill_method"):
        df.ta.strategy(ta.Strategy("fill", [{"kind": "bbands", "fill_method": "bogus"}]))


def test_vwap_without_datetime_index_raises_type_error(frame):
    """vwap anchors by calendar period; a RangeIndex used to fail with an unrelated AttributeError."""
    flat = frame.reset_index(drop=True)
    with pytest.raises(TypeError, match=r"vwap\(\) needs a DatetimeIndex to anchor by 'D', got RangeIndex"):
        ta.vwap(flat.high, flat.low, flat.close, flat.volume)


def test_strategy_skips_vwap_without_datetime_index(frame):
    """strategy("all") on a RangeIndex frame crashed on vwap; all/category modes now leave it out."""
    flat = frame.reset_index(drop=True).copy()
    flat.ta.cores = 0
    flat.ta.strategy("overlap")
    assert "SMA_10" in flat.columns
    assert not any(c.startswith("VWAP") for c in flat.columns)


def test_trend_reset_is_removed(frame):
    """trend_reset was documented as ending a trend but never read; removed and rejected by name (AGENTS rules 4 and 11)."""
    trend = (frame.close > frame.open).astype(int)
    for call, name in (
        (lambda: ta.tsignals(trend, trend_reset=1), "tsignals"),
        (lambda: ta.xsignals(frame.close, 50, 40, trend_reset=0), "xsignals"),
    ):
        with pytest.raises(TypeError, match=rf"{name}\(\) no longer accepts 'trend_reset'"):
            call()
    # trade_offset is keyword-only, so an old positional trend_reset cannot slide into it
    with pytest.raises(TypeError):
        ta.tsignals(trend, False, 1)


# Boolean parameters were read by truthiness too (xsignals(above=0) meant below,
# ichimoku(include_chikou=0) dropped the Chikou column). Cases are the signature
# parameters with a True/False default, in the signature or resolved from None by a
# _bool_param call, so a parameter that loses its _bool_param call still fails here.
def _signature_bool_cases():
    cases = []
    for name in INDICATORS:
        func = _find_indicator_func(name)
        if func is None:
            continue
        resolved = code_defaults(inspect.getsource(inspect.getmodule(inspect.unwrap(func))))
        for param in inspect.signature(func).parameters.values():
            if isinstance(param.default, bool) or (param.default is None and isinstance(resolved.get(param.name), bool)):
                cases.append((name, param.name))
    return cases


SIGNATURE_BOOL_CASES = _signature_bool_cases()


def test_signature_bool_sweep_found_the_parameters():
    assert len(SIGNATURE_BOOL_CASES) >= 90  # 98 once None defaults resolved by _bool_param count too


@pytest.mark.parametrize(("name", "param"), SIGNATURE_BOOL_CASES)
def test_signature_bool_rejects_non_bool(name, param, frame):
    func = _find_indicator_func(name)
    kwargs = {p: frame[p.rstrip("_")] for p in inspect.signature(func).parameters if p in _SERIES}
    extra = {"xa": 50, "xb": 40} if name == "xsignals" else {}
    if name == "xsignals":
        kwargs = {"signal": frame.close}
    with pytest.raises(ValueError, match=rf"{name}\(\) {param} must be True or False, got 0"):
        func(**kwargs, **_required_extras(name, frame), **extra, **{param: 0})


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: ta.utils.combination(n=5, r=2, repetition=1), r"combination\(\) repetition must be True or False"),
        (lambda: ta.utils.fibonacci(n=5, zero=1), r"fibonacci\(\) zero must be True or False"),
        (lambda: ta.utils.fibonacci(n=5, weighted="no"), r"fibonacci\(\) weighted must be True or False"),
        (lambda: ta.utils.pascals_triangle(n=4, inverse=1), r"pascals_triangle\(\) inverse must be True or False"),
        (lambda: ta.utils.symmetric_triangle(n=4, weighted=0), r"symmetric_triangle\(\) weighted must be True or False"),
        (lambda: ta.utils.unsigned_differences(_F.close, asint="x"), r"unsigned_differences\(\) asint must be True or False"),
    ],
)
def test_helper_bool_options_reject_non_bool(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_signature_defaults_are_none():
    # None selects the default, resolved by the validation call, so a caller can pass
    # None to mean "the default" everywhere. bbands, cdl_doji, cdl_inside, cdl_pattern,
    # cpr, dpo, ichimoku and xsignals wrote their defaults into the signature instead.
    # A declared parameter (Annotated[int, Bound(gt=1)] = 10) keeps its default in the
    # signature: the wrapper validates it and resolves an explicit None to it.
    offenders = []
    for name in sorted(i for v in ta.Category.values() for i in v):
        func = _find_indicator_func(name)
        if func is None:
            continue
        declared = declared_params(func)
        for param in inspect.signature(func).parameters.values():
            if param.name in declared:
                continue
            if param.default is not inspect.Parameter.empty and param.default is not None:
                offenders.append(f"{name}({param.name}={param.default!r})")
    assert not offenders, offenders


# Series options read from **kwargs (the signal helpers' xserie, stc's ma1/ma2/osc)
# with another index than close failed inside pandas ("Can only compare
# identically-labeled Series objects", "Length of values (100) does not match length
# of index (300)"), a message that names neither the indicator nor the option. The
# options are read off each docstring's Kwargs section; macdfix only names the xserie
# options it forwards to macd() in prose.
_SERIES_KWARG = re.compile(r"^\s+(\w+) \((?:pd\.)?Series", re.MULTILINE)


def _series_kwarg_cases():
    cases = [("macdfix", "xserie")]
    for name in sorted(i for v in ta.Category.values() for i in v):
        func = _find_indicator_func(name)
        doc = func.__doc__ or ""
        if "Kwargs:" in doc:
            params = inspect.signature(func).parameters
            cases += [(name, key) for key in _SERIES_KWARG.findall(doc.split("Kwargs:", 1)[1]) if key not in params]
    return cases


SERIES_KWARG_CASES = _series_kwarg_cases()


def test_series_kwarg_sweep_found_the_options():
    signals = {(name, key) for name in ("er", "macd", "rsi", "rsx") for key in ("xserie", "xserie_a", "xserie_b")}
    assert set(SERIES_KWARG_CASES) == signals | {("macdfix", "xserie"), ("stc", "ma1"), ("stc", "ma2"), ("stc", "osc")}


def _other_index(frame, rows: str) -> Series:
    if rows == "shorter":
        return frame.close.iloc[200:]
    if rows == "disjoint":
        return frame.close.reset_index(drop=True)  # a RangeIndex next to close's DatetimeIndex: no label in common
    return frame.close.set_axis(frame.close.index + Timedelta(days=1))  # shares most labels with close, not all


@pytest.mark.parametrize(
    ("name", "key", "rows"),
    [(*case, rows) for rows in ("shorter", "shifted", "disjoint") for case in SERIES_KWARG_CASES],
)
def test_series_kwarg_with_another_index_raises(name, key, rows, frame):
    func = _find_indicator_func(name)
    kwargs = {p: frame[p.rstrip("_")] for p in inspect.signature(func).parameters if p in _SERIES}
    partner = {"ma1": "ma2", "ma2": "ma1"}.get(key)
    extra = {partner: frame.close} if partner else {} if key == "osc" else {"signal_indicators": True}
    other = _other_index(frame, rows)
    # No label in common is caught before the indicator runs, by the guard every
    # indicator has (utils._core._require_shared_index); it named an option read
    # from **kwargs "?".
    if rows == "disjoint":
        message = rf"^{name}\(\) inputs share no index labels: close has .*, {key} has RangeIndex"
    else:
        message = rf"^{name}\(\) {key} must have the same index as close: {key} has {len(other)} rows"
    with pytest.raises(ValueError, match=message):
        func(**kwargs, **extra, **{key: other})


@pytest.mark.parametrize(("name", "key"), [case for case in SERIES_KWARG_CASES if case[0] != "stc"])
def test_series_signal_option_is_not_checked_while_the_signals_are_off(name, key, frame):
    """Without signal_indicators the option is not read, as before: nothing to raise for."""
    func = _find_indicator_func(name)
    assert func(frame.close).equals(func(frame.close, **{key: _other_index(frame, "shorter")}))


# fast/slow are windows everywhere but here, where they are the two series to compare.
_FAST_SLOW_SERIES = {"long_run", "short_run"}
FAST_SLOW = [n for n in INDICATORS if {"fast", "slow"} <= set(inspect.signature(getattr(ta, n)).parameters) and n not in _FAST_SLOW_SERIES]


def test_the_fast_slow_set_is_the_nineteen_of_374_and_the_new_ones():
    # the 19 of #374, then ac and stoch_mi
    assert len(FAST_SLOW) == 21, FAST_SLOW


@pytest.mark.parametrize("name", FAST_SLOW)
def test_fast_above_slow_raises(name):
    """Twelve indicators swapped fast > slow without a word and seven computed it
    as given (#374); all 19 now raise, naming the indicator and both values."""
    df = spy(300)
    func = getattr(ta, name)
    order = "fast <= medium <= slow" if name == "uo" else "fast <= slow"
    with pytest.raises(ValueError, match=rf"^{name}\(\) needs {order}, got fast=30, "):
        func(**inputs(name, df), fast=30, slow=10)


@pytest.mark.parametrize("name", FAST_SLOW)
def test_equal_fast_and_slow_are_allowed(name):
    df = spy(300)
    extra = {"medium": 10} if name == "uo" else {}
    assert getattr(ta, name)(**inputs(name, df), fast=10, slow=10, **extra) is not None


def test_a_slow_below_the_default_fast_raises_on_both_paths():
    """macd(slow=10) was swapped into MACD_10_12_9; TA-Lib's MACD swaps internally too."""
    close = spy(300).close
    with pytest.raises(ValueError, match=r"^macd\(\) needs fast <= slow, got fast=12, slow=10$"):
        ta.macd(close, slow=10)
    with pytest.raises(ValueError, match=r"^macd\(\) needs fast <= slow, got fast=30, slow=10$"):
        ta.macd(close, fast=30, slow=10, talib=True)


def test_uo_needs_its_three_windows_in_order():
    df = spy(300)
    with pytest.raises(ValueError, match=r"^uo\(\) needs fast <= medium <= slow, got fast=7, medium=30, slow=28$"):
        ta.uo(df.high, df.low, df.close, medium=30)


def _option_cases():
    """(indicator, extra kwargs, option) for every parameter, every option read from **kwargs, and every
    option of every moving average an indicator can choose: the cases where an inner call may validate it."""
    cases = []
    for name in INDICATORS:
        params = inspect.signature(getattr(ta, name)).parameters
        series = set(inputs(name, spy(50)))
        options = {p for p in params if p not in series and params[p].kind is not inspect.Parameter.VAR_KEYWORD}
        options |= set(kwargs_options(name)) - {"fillna", "fill_method"}
        cases += [(name, {}, option) for option in sorted(options)]
        # the xserie options are read only when the signals are on
        cases += [(name, {"signal_indicators": True}, option) for option in sorted(options) if option.startswith("xserie")]
        if "mamode" in params:
            for mamode in ta.ma():
                # only the options this indicator accepts with this mamode: any other raises TypeError up front
                accepted = accepted_keywords(getattr(ta, name), {"mamode": mamode}, declared_options(getattr(ta, name)))
                forwarded = (_MA_OPTIONS.get(mamode, frozenset()) & accepted) - {"mamode"}
                cases += [(name, {"mamode": mamode}, option) for option in sorted(forwarded)]
    return cases


_OPTION_CASES = _option_cases()


def test_option_name_sweep_found_the_forwarded_options():
    assert ("apo", {"mamode": "ema"}, "adjust") in _OPTION_CASES and ("trix", {}, "sma") in _OPTION_CASES
    assert len(_OPTION_CASES) > 950


@pytest.mark.parametrize(
    ("name", "extra", "option"),
    _OPTION_CASES,
    ids=[f"{n}-{'-'.join(map(str, e.values()))}-{o}".replace("--", "-") for n, e, o in _OPTION_CASES],
)
def test_an_invalid_option_names_the_function_called(name, extra, option, frame):
    """apo(adjust="yes") raised "ema() adjust must be True or False", trix(sma="yes") named ema(),
    aobv(talib="yes") named obv(), rsi(xserie="yes", signal_indicators=True) named _add_series_signals():
    the option was validated by the function it was handed to."""
    try:
        getattr(ta, name)(**inputs(name, frame), **extra, **{option: "yes"})
    except TypeError as error:  # an option it does not take with this mamode, or a removed one
        assert str(error).startswith(f"{name}() "), str(error)
    except ValueError as error:
        if f" {option} " in str(error):
            assert str(error).startswith(f"{name}() "), str(error)


def _int_parameter_cases():
    return [
        (name, param)
        for name in INDICATORS
        for param, spec in inspect.signature(getattr(ta, name)).parameters.items()
        if param != "offset" and (plain_annotation(spec.annotation) is int or int in typing.get_args(plain_annotation(spec.annotation)))
    ]


@pytest.mark.parametrize(("name", "param"), _int_parameter_cases(), ids=lambda v: v if isinstance(v, str) else None)
@pytest.mark.parametrize("value", [0, 1])
def test_a_small_int_parameter_error_names_that_parameter(name, param, value, frame):
    """inertia(rvi_length=1) raised "inertia() length must be an integer > 1": rvi() needs length > 1,
    inertia checked rvi_length only for > 0, and the error named inertia's own length."""
    try:
        getattr(ta, name)(**inputs(name, frame), **{param: value})
    except ValueError as error:
        assert re.search(rf"\b{param}\b", str(error)), str(error)


@pytest.mark.parametrize("name", ["aroon", "cci", "cmo", "dx", "mfi", "qqe", "rsi", "stochrsi"])
def test_a_period_of_one_raises_where_it_says_nothing(name):
    """Over one bar these read only the direction of the last move (rsi 0 or 100) or a constant (cci 0.0),
    and TA-Lib rejects the period; qqe hands its length to rsi, stochrsi its rsi_length (#471)."""
    param = "rsi_length" if name == "stochrsi" else "length"
    for options in [{}] if name == "qqe" else [{"talib": False}, {"talib": True}]:
        with pytest.raises(ValueError, match=rf"^{name}\(\) {param} must be an integer > 1, got 1$"):
            getattr(ta, name)(**inputs(name, get_sample_data().iloc[:300]), **{param: 1}, **options)


LINE_FITS = ("cfo", "cti", "fosc", "inertia", "linreg", "linregangle", "linregintercept", "linregslope", "po", "tsf")


@pytest.mark.parametrize("name", LINE_FITS)
def test_a_line_through_one_point_raises(name):
    """linreg(length=1) fit a line through one point: 0/0 on every bar, a RuntimeWarning and an
    empty column. linreg and the nine indicators that call it with their own length reject it,
    naming themselves."""
    df = spy(300)
    with pytest.raises(ValueError, match=rf"^{name}\(\) length must be an integer > 1, got 1$"):
        getattr(ta, name)(**inputs(name, df), length=1)


@pytest.mark.parametrize("name", LINE_FITS)
def test_a_line_through_two_points_is_computed(name):
    df = spy(300)
    with np.errstate(divide="raise", invalid="raise"):  # a 0/0 raises instead of warning
        result = getattr(ta, name)(**inputs(name, df), length=2)
    assert result.notna().to_numpy().any()


def test_squeeze_lazybear_rejects_a_one_bar_keltner_length():
    """squeeze(lazybear=True) smooths its momentum with linreg over kc_length."""
    df = spy(300)
    with pytest.raises(ValueError, match=r"^squeeze\(\) kc_length must be an integer > 1, got 1$"):
        ta.squeeze(df.high, df.low, df.close, kc_length=1, lazybear=True)
    assert ta.squeeze(df.high, df.low, df.close, kc_length=1).notna().to_numpy().any()


def test_a_one_bar_window_handed_to_linreg_raises_naming_the_indicator_called():
    """kc(mamode="linreg", length=1) and qstick(ma="linreg", length=1) handed a one-bar window to linreg:
    0/0 on every bar. linreg's bound now rejects it, and the error names the indicator called."""
    df = spy(300)
    with pytest.raises(ValueError, match=r"^kc\(\) length must be an integer > 1, got 1$"):
        ta.kc(df.high, df.low, df.close, mamode="linreg", length=1)
    with pytest.raises(ValueError, match=r"^qstick\(\) length must be an integer > 1, got 1$"):
        ta.qstick(df.open, df.close, ma="linreg", length=1)


# The windows an indicator hands to ma(mamode, ...): hma and linreg need them > 1, the other MAs > 0.
_MA_WINDOWS = [
    ("adx", "length"), ("adx", "lensig"), ("adxr", "lensig"), ("amat", "fast"), ("aobv", "fast"), ("apo", "fast"),
    ("hilo", "high_length"), ("hilo", "low_length"), ("kvo", "fast"), ("kvo", "signal"), ("ppo", "fast"), ("qqe", "smooth"),
    ("squeeze", "kc_length"), ("squeeze", "mom_smooth"), ("squeeze_pro", "kc_length"), ("squeeze_pro", "mom_smooth"),
    ("stoch", "d"), ("stoch", "smooth_k"), ("stochf", "fastd"), ("stochrsi", "d"), ("stochrsi", "k"), ("tsi", "signal"),
]  # fmt: skip


@pytest.mark.parametrize("mamode", ["hma", "linreg"])
@pytest.mark.parametrize(("name", "param"), _MA_WINDOWS, ids=[f"{name}-{param}" for name, param in _MA_WINDOWS])
def test_a_window_below_the_chosen_ma_bound_names_the_parameter_passed(name, param, mamode):
    """stoch(d=1, mamode="hma") raised `stoch() length must be ...`, naming hma's parameter, which stoch does not have (#397).

    The bound holds only for the MA that needs it: with the default mamode a window of 1 stays valid.
    """
    df = spy(300)
    with pytest.raises(ValueError, match=rf"^{name}\(\) {param} must be an integer > 1 with mamode='{mamode}', got 1$"):
        getattr(ta, name)(**inputs(name, df), mamode=mamode, **{param: 1})
    getattr(ta, name)(**inputs(name, df), **{param: 1})


class TestDriftParameterRemoved:
    """Issue #138: drift is removed, not just ignored.

    tsignals used trends.diff(drift), so drift != 1 compared each bar with the
    trend state drift bars back and produced wrong entries and exits. #129 made
    it a deprecated no-op on tsignals and on cfo, inertia, kst, rsx, chop,
    accbands and kvo, which accepted it but never used it. Removing it must not
    reintroduce any effect: a drift= keyword now raises TypeError.
    """

    NAMES = ("tsignals", "cfo", "inertia", "kst", "rsx", "chop", "accbands", "kvo")

    @classmethod
    def setup_class(cls):
        df = get_sample_data().iloc[:300]
        cls.columns = {c: df[c] for c in ("open", "high", "low", "close", "volume")}
        cls.columns["trend"] = (df.close > df.close.rolling(20).mean()).astype(int)

    def _call(self, name, **kwargs):
        func = getattr(ta, name)
        series = {p: self.columns[p] for p in inspect.signature(func).parameters if p in self.columns}
        return func(**series, **kwargs)

    def test_signatures_have_no_drift(self, subtests):
        for name in self.NAMES:
            with subtests.test(name=name):
                assert "drift" not in inspect.signature(getattr(ta, name)).parameters

    def test_accessor_stubs_have_no_drift(self, subtests):
        import ast
        from pathlib import Path

        stub = ast.parse(Path(ta.__file__).with_name("core.pyi").read_text(encoding="utf-8"))
        methods = {n.name: n for n in ast.walk(stub) if isinstance(n, ast.FunctionDef)}
        for name in self.NAMES:
            with subtests.test(name=name):
                assert "drift" not in [a.arg for a in methods[name].args.args]

    def test_drift_keyword_raises(self, subtests):
        """Absorbed until #340: strategy(drift=N) now hands drift only to the
        indicators that accept it, so a direct drift= raises like any unknown keyword."""
        for name in self.NAMES:
            with subtests.test(name=name), pytest.raises(TypeError, match=rf"^{name}\(\) got an unexpected keyword argument 'drift'$"):
                self._call(name, drift=3)

    def test_a_strategy_wide_drift_skips_them(self):
        df = get_sample_data().iloc[:300].copy()
        df.ta.strategy(ta.Strategy("drift", ta=[{"kind": "cfo"}, {"kind": "rsi"}]), drift=2)
        assert "CFO_9" in df.columns
