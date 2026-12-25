"""Every indicator returns a result aligned to the index it was handed.

The contract is one line: given a Series of ``n`` rows, an indicator returns
``n`` rows carrying the *same* index. Warmup bars are reported as leading
``NaN``; they are never dropped, and the index is never replaced by a fresh
``RangeIndex``.

Why it matters: callers align indicator output against the source frame.
``backtesting.py`` rejects an indicator whose length differs from the data
(`kernc/backtesting.py#752 <https://github.com/kernc/backtesting.py/issues/752>`_
reported exactly that for ``stoch``), and a plain ``df["K"] = ta.stoch(...)``
silently fills the missing bars with ``NaN`` at the *wrong* end of the frame
when the index was reset.

Three indicators used to break it:

``stoch``
    Sliced the warmup off %K with ``.loc[first_valid_index():]`` and never
    reindexed, returning ``n - (k - 1)`` rows.
``t3``
    ``_ema_chain`` fed each EMA stage the trimmed output of the previous one
    and returned the trimmed stages, so ``t3`` lost ``~length`` rows per stage.
``td_seq``
    Built its Series from a bare numpy array, dropping the DatetimeIndex for a
    ``RangeIndex`` of the same length.

The sweep below is generic on purpose: a new indicator is covered the moment it
is registered in ``ta.Category``, and any new offender fails here rather than in
a user's backtest.

``offset`` is the same contract read the other way: the caller asks for the
finished result to sit ``N`` bars later, so ``f(..., offset=N)`` must be exactly
``f(...).shift(N)`` -- in every column. ``macdfix`` shifted twice and ``qqe``
shifted five of its seven columns; the sweep covers the whole registry.

``fillna`` is swept the same way, and for the same reason: a column that the
fill never reaches hands the caller warmup ``NaN`` from a call that asked for
none. Four thin wrappers dropped ``**kwargs`` when delegating, and three
indicators built a column the fill had already passed.
"""

from __future__ import annotations

import inspect
import re

import numpy as np
import pandas as pd
import pytest

import pandas_ta_classic as ta
from pandas_ta_classic.overlap.ma import _MA_DISPATCH
from tests.assertions import output_columns
from tests.config import get_sample_data
from tests.contracts import INDICATORS, candidate_calls, declared_kwargs_flags, string_choices

_N_ROWS = 250

# Series-valued parameters the harness knows how to synthesise by name. Kept to
# price-like names only: `fast`, `slow` and `signal` are window *lengths* on most
# indicators (macd, ppo, ao), so they are supplied per indicator below instead.
_SERIES_PARAMS = frozenset(
    {
        "open_",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "benchmark",
        "series_a",
        "series_b",
        "source",
    }
)

# Indicators whose output is deliberately not indexed like the input.
_EXEMPT = {
    # Volume Profile bins the data into `width` price buckets; one row per
    # bucket, not per bar.
    "vp",
}


def _build_frame(rows: int = _N_ROWS) -> dict[str, pd.Series]:
    """A deterministic OHLCV frame long enough for every default window."""
    rng = np.random.default_rng(0)
    base = 100 + np.cumsum(rng.normal(0, 1, rows))
    index = pd.date_range("2020-01-01", periods=rows, freq="D")
    close = pd.Series(base, index=index)
    return {
        "open_": close - 0.5,
        "open": close - 0.5,
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
        "volume": pd.Series(rng.integers(1_000, 5_000, rows).astype(float), index=index),
        "benchmark": close * 0.99,
        "series_a": close,
        "series_b": close.shift(1).bfill(),
        "fast": close.rolling(4).mean(),
        "slow": close.rolling(8).mean(),
        "trend": (close > close.rolling(8).mean()).astype(int),
        "signal": close,
        "source": close,
    }


@pytest.fixture(scope="module")
def frame() -> dict[str, pd.Series]:
    """The shared frame for the read-only sweeps."""
    return _build_frame()


_LONG_ROWS = 1000


@pytest.fixture(scope="module")
def long_frame() -> dict[str, pd.Series]:
    """Long enough for the warm-up of every option path (vfi's 130-bar window
    smoothed by t3, kvo's slow line through t3)."""
    return _build_frame(_LONG_ROWS)


def _extra_kwargs(name: str, frame: dict[str, pd.Series]) -> dict:
    """Arguments with no sensible default for a blind sweep."""
    if name == "ma":
        return {"name": "sma"}
    if name in ("long_run", "short_run"):
        # These take two indicator outputs, not price series.
        return {"fast": frame["fast"], "slow": frame["slow"]}
    if name == "mavp":
        # `periods` is mavp's second input -- one window length per bar -- not a
        # tuning knob with a sensible default. Supply a constant schedule so the
        # sweep does not depend on mavp keeping an optional `periods`.
        return {"periods": pd.Series(10.0, index=frame["close"].index)}
    if name == "tsignals":
        return {"trend": frame["trend"]}
    if name == "xsignals":
        return {"signal": frame["close"], "xa": 105, "xb": 95}
    return {}


def _results(name: str, frame: dict[str, pd.Series], **kwargs):
    """Call *name* with every series argument it accepts; return each result frame."""
    func = getattr(ta, name)
    series_kwargs = {param: frame[param] for param in inspect.signature(func).parameters if param in _SERIES_PARAMS}
    result = func(**series_kwargs, **_extra_kwargs(name, frame), **kwargs)
    parts = result if isinstance(result, tuple) else (result,)
    return [part for part in parts if part is not None]


@pytest.mark.parametrize("name", [n for n in INDICATORS if n not in _EXEMPT])
def test_result_keeps_the_input_index(name: str, frame: dict[str, pd.Series]) -> None:
    """Output is as long as the input and carries the input's index."""
    expected = frame["close"].index
    results = _results(name, frame)
    assert results, f"{name} returned nothing on {_N_ROWS} rows"

    for part in results:
        assert isinstance(part, (pd.Series, pd.DataFrame)), f"{name} returned {type(part).__name__}"
        assert len(part) == _N_ROWS, f"{name} returned {len(part)} rows for {_N_ROWS} of input -- warmup bars must be NaN, not dropped"
        assert part.index.equals(expected), f"{name} replaced the input index (got {type(part.index).__name__})"


# A duplicated timestamp moves its bar into the previous bar's calendar day.
_DUPLICATE_LABEL_EXEMPT = _EXEMPT | {"vwap"}


@pytest.mark.parametrize("lead", [0, 20], ids=["plain", "leading-nan"])
@pytest.mark.parametrize("name", [n for n in INDICATORS if n not in _DUPLICATE_LABEL_EXEMPT])
def test_a_duplicated_index_label_computes_like_a_unique_one(name: str, lead: int, frame: dict[str, pd.Series]) -> None:
    """One repeated label changes no value: indicators work by position.

    dema, kvo, mfi, stoch, stochf, t3 and tema raised pandas' "cannot reindex
    on an axis with duplicate labels" from a label-based reindex or ``.loc``
    assignment, where every other indicator computed. ``lead`` adds a leading
    NaN run, which takes the trimming paths (``skip_leading_nan``,
    ``_on_valid_rows``, ``_ema_chain``).
    """
    unique = {k: v.copy() for k, v in frame.items()}
    for series in unique.values():
        series.iloc[:lead] = np.nan
    labels = frame["close"].index.tolist()
    labels[100] = labels[99]
    duplicated = {k: v.set_axis(pd.DatetimeIndex(labels)) for k, v in unique.items()}
    expected, got = _results(name, unique), _results(name, duplicated)
    assert len(got) == len(expected), f"{name} returned {len(got)} results, expected {len(expected)}"
    for want, have in zip(expected, got):
        pd.testing.assert_frame_equal(
            have.to_frame() if isinstance(have, pd.Series) else have,
            (want.to_frame() if isinstance(want, pd.Series) else want).set_axis(have.index),
            check_names=False,
        )


def _accepts(name: str, parameter: str) -> bool:
    """Whether indicator *name* declares *parameter*."""
    return parameter in inspect.signature(getattr(ta, name)).parameters


def _takes_fill_kwargs(name: str) -> bool:
    """Whether *name* absorbs ``fillna`` through ``**kwargs``."""
    return any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in inspect.signature(getattr(ta, name)).parameters.values())


_OFFSET = 2


@pytest.mark.parametrize("name", [n for n in INDICATORS if n not in _EXEMPT and _accepts(n, "offset")])
def test_offset_shifts_every_output_column(name: str, frame: dict[str, pd.Series]) -> None:
    """``f(..., offset=N)`` equals ``f(...).shift(N)`` -- for *every* column.

    ``offset`` is documented as "how many periods to offset the result", so the
    only correct implementation is one ``.shift()`` of the finished output. Two
    ways to get it wrong, both found by this sweep:

    ``macdfix``
        Forwarded ``offset=offset`` to ``macd()`` *and* called ``apply_offset``
        on what came back, shifting the result by ``2 * offset``.
    ``qqe``
        Passed five of its seven columns through ``apply_offset`` and left
        ``QQEl``/``QQEs`` at their original positions, so a single frame mixed
        shifted and unshifted rows.

    A wrapper that delegates must therefore either forward ``offset`` or apply
    it itself -- never both.
    """
    _assert_offset_is_a_shift(name, frame, {})


def _assert_offset_is_a_shift(name: str, frame: dict[str, pd.Series], kwargs: dict) -> dict[str, pd.Series]:
    """Every column of ``name(**kwargs, offset=N)`` is that column shifted by N."""
    plain = output_columns(_results(name, frame, **kwargs))
    shifted = output_columns(_results(name, frame, offset=_OFFSET, **kwargs))

    assert plain, f"{name} returned nothing on {_N_ROWS} rows"
    assert sorted(shifted) == sorted(plain), f"{name}(offset={_OFFSET}) changed the output columns: {sorted(shifted)} != {sorted(plain)}"

    wrong = []
    for column, values in plain.items():
        expected = values.shift(_OFFSET).to_numpy(dtype=float)
        actual = shifted[column].to_numpy(dtype=float)
        if not np.array_equal(actual, expected, equal_nan=True):
            lag = _measured_lag(values, shifted[column])
            wrong.append(f"{column} (shifted by {lag})" if lag is not None else column)

    assert not wrong, f"{name}(offset={_OFFSET}) is not {name}().shift({_OFFSET}) for: {wrong}"
    return plain


@pytest.mark.parametrize("lead", [0, 20], ids=["plain", "leading-nan"])
@pytest.mark.parametrize("name", [n for n in INDICATORS if n not in _EXEMPT and _accepts(n, "offset")])
def test_offset_keeps_the_name_and_category(name: str, lead: int, frame: dict[str, pd.Series]) -> None:
    """``shift`` builds a new object, and a DataFrame's ``name`` and ``category`` stay behind.

    supertrend set them before the shift, so an ``offset`` lost them. ``lead`` takes
    the path that rebuilds the result around a leading NaN run.
    """
    data = {key: series.copy() for key, series in frame.items()}
    for series in data.values():
        series.iloc[:lead] = np.nan
    for plain, changed in zip(_results(name, data), _results(name, data, offset=_OFFSET), strict=True):
        assert (getattr(changed, "name", None), getattr(changed, "category", None)) == (plain.name, plain.category)


# The four indicators that append threshold and crossing columns on request. Those
# columns are built by `utils/_signals.py`, which takes an `offset` of its own, so
# they reach the shift through a second code path the sweep above never runs. The
# thresholds are moved inside the range this frame actually covers: a signal column
# that never changes value survives a double shift unnoticed, which is why `rsi` at
# its default 80/20 looked correct while the other three did not.
_SIGNAL_INDICATOR_CASES = {
    "er": {"signal_indicators": True, "xa": 0.6, "xb": 0.2},
    "macd": {"signal_indicators": True},  # crossings of zero, macd's own default
    "rsi": {"signal_indicators": True, "xa": 55, "xb": 45},
    "rsx": {"signal_indicators": True, "xa": 55, "xb": 45},
}


@pytest.mark.parametrize("name", sorted(_SIGNAL_INDICATOR_CASES))
def test_offset_shifts_the_signal_columns_too(name: str, frame: dict[str, pd.Series]) -> None:
    """``signal_indicators=True`` columns obey the same contract.

    All four handed `signals()` the *already shifted* indicator together with
    `offset=offset`, so every threshold and crossing column came back shifted
    twice while the indicator column beside it was shifted once -- one frame,
    two different time bases.
    """
    plain = _assert_offset_is_a_shift(name, frame, _SIGNAL_INDICATOR_CASES[name])

    # A guard for the guard: the keyword must add columns, and at least one of them
    # must actually change value -- a column of constant zeros looks identical
    # whether it was shifted once or twice.
    bare = output_columns(_results(name, frame))
    added = {column: values for column, values in plain.items() if column not in bare}
    assert added, f"{name}(signal_indicators=True) added no column"
    assert any(
        values.nunique() > 1 for values in added.values()
    ), f"{name}: every signal column is constant, so a double shift would pass: {sorted(added)}"


@pytest.mark.parametrize("name", [*sorted(_SIGNAL_INDICATOR_CASES), "macdfix"])
def test_fill_reaches_the_signal_columns(name: str, frame: dict[str, pd.Series]) -> None:
    """``fillna`` covers every column returned, not only the indicator's own.

    ``er``, ``macd``, ``rsi`` and ``rsx`` filled the indicator and *then*
    concatenated the signal frame, so an ``offset`` call left the NaN the shift
    had introduced sitting in the signal columns beside filled ones. Without an
    offset the signal columns are integer flags with no NaN, which is why the
    sweep above, and the blanket ``fillna=0`` check, both passed.
    """
    kwargs = _SIGNAL_INDICATOR_CASES.get(name, {"signal_indicators": True})
    (result,) = _results(name, frame, **kwargs, offset=_OFFSET, fillna=0)
    leftover = {column: int(count) for column, count in result.isna().sum().items() if count}
    assert not leftover, f"{name}(offset={_OFFSET}, fillna=0) left NaN in {leftover}"


@pytest.mark.parametrize("name", [*sorted(_SIGNAL_INDICATOR_CASES), "macdfix"])
def test_fillna_does_not_reach_the_signal_columns(name: str, frame: dict[str, pd.Series]) -> None:
    """``fillna`` fills the indicator, not the 0/1 signal columns.

    A flag column filled with 50 is neither "no signal" (0) nor "signal" (1).
    The signal columns must stay within {0, 1} even with ``fillna=50``; only the
    indicator column takes the caller's value.
    """
    kwargs = _SIGNAL_INDICATOR_CASES.get(name, {"signal_indicators": True})
    (result,) = _results(name, frame, **kwargs, offset=_OFFSET, fillna=50)
    for column, values in output_columns(result).items():
        if "_A_" in column or "_B_" in column:
            assert set(values.dropna().unique()) <= {
                0.0,
                1.0,
            }, f"{name}: signal column {column} left {{0, 1}} with fillna=50: {sorted(set(values.dropna().unique()))}"


@pytest.mark.parametrize("name", [*sorted(_SIGNAL_INDICATOR_CASES), "macdfix"])
def test_signal_columns_keep_the_frame_name(name: str, frame: dict[str, pd.Series]) -> None:
    """``concat`` builds a new frame, which used to drop ``name``/``category``."""
    (plain,) = _results(name, frame)
    (with_signals,) = _results(name, frame, **_SIGNAL_INDICATOR_CASES.get(name, {"signal_indicators": True}))
    assert with_signals.name == plain.name
    assert with_signals.category == plain.category


def _measured_lag(plain: pd.Series, shifted: pd.Series) -> int | None:
    """The shift that *would* map *plain* onto *shifted*, for the failure message."""
    for candidate in range(3 * _OFFSET + 1):
        if np.array_equal(shifted.to_numpy(dtype=float), plain.shift(candidate).to_numpy(dtype=float), equal_nan=True):
            return candidate
    return None


@pytest.mark.parametrize("name", [n for n in INDICATORS if n not in _EXEMPT and _takes_fill_kwargs(n)])
def test_fillna_reaches_every_output_column(name: str, frame: dict[str, pd.Series]) -> None:
    """``fillna=0`` leaves no ``NaN`` behind, in any column of any part.

    Every indicator documents ``fillna`` in its ``Kwargs``, and the accessor
    forwards it to all of them, so a column that ignores it hands the caller
    warmup ``NaN`` from a call that asked for none. Two ways to miss a column:

    a wrapper that drops ``**kwargs``
        ``md``, ``linregangle``, ``linregintercept`` and ``linregslope``
        forwarded ``length``/``talib``/``offset`` to the indicator they delegate
        to and dropped the rest, so ``fillna`` never reached any output.
    a column the fill has already passed
        ``stochf``'s ``STOCHFd`` and ``kvo``'s two lines are computed over their
        input's valid rows only and came back short, so the DataFrame join put
        the missing rows back as ``NaN`` after the fill; ``aobv``'s ``OBV_min``
        and ``OBV_max`` were rolled off OBV after ``apply_fill``.

    The fill must also touch nothing but the ``NaN``: ``amat``, ``aobv``, ``bias``,
    ``massi``, ``t3``, ``tema``, ``trix`` and ``tsi`` forwarded ``fillna`` to their
    inner moving averages, which filled the inner warm-up with 0 and changed real
    values (``tema(fillna=0)`` moved 190 SPY bars, 141.60 to 136.93 on the first),
    or, for ``bias``, wrote ``inf`` into the warm-up.
    """
    plain = output_columns(_results(name, frame))
    filled = output_columns(_results(name, frame, fillna=0))

    assert filled, f"{name} returned nothing on {_N_ROWS} rows"

    wrong = {column: int(values.isna().sum()) for column, values in filled.items() if values.isna().any()}
    assert not wrong, f"{name}(fillna=0) left NaN in {wrong}"
    changed = [
        column for column, values in plain.items() if not np.array_equal(filled[column].to_numpy(dtype=float), values.fillna(0).to_numpy(dtype=float))
    ]
    assert not changed, f"{name}(fillna=0) is not {name}().fillna(0) for: {changed}"


@pytest.mark.parametrize("method", ["ffill", "bfill"])
@pytest.mark.parametrize("name", [n for n in INDICATORS if n not in _EXEMPT and _takes_fill_kwargs(n)])
def test_fill_method_reaches_every_output_column(name: str, method: str, frame: dict[str, pd.Series]) -> None:
    """``fill_method`` reaches every column, as ``fillna`` does above.

    A fill can only use values the column has, so the check is bounded by the
    unfilled column: ``ffill`` leaves no ``NaN`` from its first value on, and
    ``bfill`` none up to its last value. The bugs the ``fillna`` sweep describes
    hid from ``bfill`` the same way -- on the old code ``bfill`` left the warmup
    of ``md``, the three linreg wrappers, ``STOCHFd``, ``KVOs`` and the AOBV
    bounds unfilled -- but a column could also forward one key and drop the
    other, so both are swept.
    """
    plain = output_columns(_results(name, frame))
    filled = output_columns(_results(name, frame, fill_method=method))

    wrong = {}
    for column, values in plain.items():
        valid = values.notna().to_numpy()
        if not valid.any():
            continue
        if method == "ffill":
            reachable = filled[column].iloc[int(valid.argmax()) :]
        else:
            reachable = filled[column].iloc[: len(valid) - int(valid[::-1].argmax())]
        if reachable.isna().any():
            wrong[column] = int(reachable.isna().sum())
    assert not wrong, f"{name}(fill_method={method!r}) left NaN in {wrong}"
    changed = [
        column
        for column, values in plain.items()
        if not np.array_equal(filled[column].to_numpy(dtype=float), getattr(values, method)().to_numpy(dtype=float), equal_nan=True)
    ]
    assert not changed, f"{name}(fill_method={method!r}) is not {name}().{method}() for: {changed}"


@pytest.mark.parametrize(("name", "option"), [("macd", {"asmode": True}), ("macdfix", {"asmode": True})])
def test_fillna_reaches_every_output_column_of_an_option_path(name: str, option: dict, frame: dict[str, pd.Series]) -> None:
    """The sweep above calls each indicator with its defaults only.

    ``macd(asmode=True)`` smooths its signal over the valid rows only, so the
    signal came back short and the DataFrame join put 33 ``NaN`` back into
    ``MACDASs`` after the fill.
    """
    filled = output_columns(_results(name, frame, fillna=0, **option))

    wrong = {column: int(values.isna().sum()) for column, values in filled.items() if values.isna().any()}
    assert not wrong, f"{name}({option}, fillna=0) left NaN in {wrong}"


# Boolean options an indicator reads from **kwargs, e.g.
# `detailed = _bool_param(kwargs.pop("detailed", None), False, "detailed")` or
# `kwargs.setdefault("asmode", False)`: invisible to the signature scan.
_KWARGS_BOOL = re.compile(r'_bool_param\(kwargs\.(?:pop|get)\("(\w+)"|kwargs\.setdefault\("(\w+)", (?:True|False)\)')

# Known exceptions, keyed (indicator, option, value, check); check is the fill
# ("fillna", "ffill", "bfill") or "offset". Strict: a fixed entry fails until removed.
_APPEND_SPAN = "OPEN: append_span=True appends the future-dated span rows after the fill and the offset; whether those reach them is undecided"
_OPTION_PATH_FINDINGS = {
    **{("ichimoku", "append_span", True, check): _APPEND_SPAN for check in ("fillna", "ffill", "offset")},
}


def _pin_option_path(request: pytest.FixtureRequest, name: str, option: dict, check: str) -> None:
    for key, value in option.items():
        reason = _OPTION_PATH_FINDINGS.get((name, key, value, check))
        if reason:
            request.applymarker(pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason))


def _kwargs_bool_options(name: str) -> list[str]:
    """Boolean options *name* reads from ``**kwargs``; signal_indicators and
    lookahead have sweeps of their own (above, and test_lookahead.py)."""
    source = inspect.getsource(inspect.getmodule(inspect.unwrap(getattr(ta, name))))
    found = {a or b for a, b in _KWARGS_BOOL.findall(source)} | declared_kwargs_flags(name)
    return sorted(found - {"signal_indicators", "lookahead", "talib", "tulipy"})


# Options that take effect only together with another one.
_COMBINED_OPTIONS = {"slope": [{"as_angle": True, "to_degrees": True}]}


def _option_paths() -> list:
    """Every non-default path the fill can take: an offset, each choice of a
    string option (each moving average a ``mamode`` accepts), the TA-Lib branch,
    each boolean option flipped, and the options in ``_COMBINED_OPTIONS``."""
    paths = []
    for name in INDICATORS:
        if name in _EXEMPT or not _takes_fill_kwargs(name):
            continue
        if _accepts(name, "offset"):
            paths.append(pytest.param(name, {"offset": _OFFSET}, id=f"{name}-offset"))
        for option, choices in string_choices(name).items():  # computed choices are ma()'s moving averages
            paths += [pytest.param(name, {option: choice}, id=f"{name}-{option}-{choice}") for choice in choices or sorted(_MA_DISPATCH)]
        if _accepts(name, "talib") and ta.Imports["talib"]:
            paths.append(pytest.param(name, {"talib": True}, id=f"{name}-talib"))
        calls = candidate_calls(name)[1:] + _COMBINED_OPTIONS.get(name, [])
        paths += [pytest.param(name, call, id="-".join([name, *(f"{k}-{v}" for k, v in call.items())])) for call in calls]
        paths += [pytest.param(name, {key: value}, id=f"{name}-{key}-{value}") for key in _kwargs_bool_options(name) for value in (True, False)]
    return paths


def _skip_unoffered_mamode(name: str, option: dict, error: ValueError) -> None:
    """Skip a mamode the indicator's own choices leave out (zlma offers 12 of ma()'s 17); re-raise anything else."""
    mode = option.get("mamode")
    if mode is not None and str(error).startswith(f"{name}() mamode must be one of") and str(error).endswith(f"got {mode!r}"):
        pytest.skip(f"{name} does not offer {option}")
    raise error


@pytest.mark.parametrize("fill", [{"fillna": 0}, {"fill_method": "ffill"}, {"fill_method": "bfill"}], ids=["fillna", "ffill", "bfill"])
@pytest.mark.parametrize(("name", "option"), _option_paths())
def test_fill_equals_filling_the_result_on_every_option_path(name: str, option: dict, fill: dict, long_frame: dict[str, pd.Series], request: pytest.FixtureRequest) -> None:
    """``f(option, fill)`` equals ``f(option)`` filled afterwards, on every option path.

    The sweeps above call each indicator with its defaults. The fill went wrong
    only on other paths: ``aroon`` and ``donchian`` filled before the offset, so
    ``fillna`` left the ``offset`` rows ``NaN``; ``psar(talib=True)`` returned
    from its TA-Lib branch without filling; ``bbands`` passed ``fillna`` to its
    inner ``dema``/``hma``/``zlma``/..., which filled the warm-up of the middle
    band and turned it into band values.
    """
    _pin_option_path(request, name, option, fill.get("fill_method", "fillna"))
    try:
        plain = output_columns(_results(name, long_frame, **option))
    except ValueError as error:
        _skip_unoffered_mamode(name, option, error)
    assert plain, f"{name}({option}) returned nothing"
    if name in {"acos", "asin"} and all(values.isna().all() for values in plain.values()):
        pytest.skip(f"{name}({option}) reads NaN on every row of this frame (acos/asin: close outside [-1, 1])")
    filled = output_columns(_results(name, long_frame, **option, **fill))

    assert sorted(filled) == sorted(plain), f"{name}({option}, {fill}) changed the columns"
    method = fill.get("fill_method")
    changed = []
    for column, values in plain.items():
        expected = values.fillna(0) if method is None else getattr(values, method)()
        if not np.array_equal(filled[column].to_numpy(dtype=float), expected.to_numpy(dtype=float), equal_nan=True):
            changed.append(column)
    assert not changed, f"{name}({option}, {fill}) is not {name}({option}) filled afterwards for: {changed}"


@pytest.mark.parametrize(("name", "option"), [p for p in _option_paths() if "offset" not in p.values[1] and _accepts(p.values[0], "offset")])
def test_offset_shifts_every_output_column_on_every_option_path(name: str, option: dict, long_frame: dict[str, pd.Series], request: pytest.FixtureRequest) -> None:
    """``f(option, offset=N)`` equals ``f(option).shift(N)`` on the other option paths too.

    ``psar(talib=True)`` shifted the SAR before it split it into long and short
    against the unshifted close, so the offset moved bars between the two columns.
    """
    _pin_option_path(request, name, option, "offset")
    try:
        _assert_offset_is_a_shift(name, long_frame, option)
    except ValueError as error:
        _skip_unoffered_mamode(name, option, error)


@pytest.mark.parametrize(
    ("name", "foreign"),
    [
        ("linregintercept", {"slope": True}),
        ("linregslope", {"slope": False}),
        ("linregangle", {"intercept": True}),
        ("md", {"min_periods": 5}),
    ],
)
def test_delegating_wrappers_reject_the_delegates_options(name: str, foreign: dict, frame: dict[str, pd.Series]) -> None:
    """A wrapper passes ``fillna``/``fill_method`` on, and rejects its delegate's options.

    Forwarding all of ``**kwargs`` let the delegate's own options through:
    ``linregintercept(slope=True)`` returned the slope, ``linregslope(slope=False)``
    raised ``TypeError`` from inside ``linreg()``, and ``md(min_periods=5)``
    changed MD's warmup although ``md`` has no such option. Then they were
    ignored; now the wrapper names the option it does not accept (#340).
    """
    (option,) = foreign
    with pytest.raises(TypeError, match=rf"^{name}\(\) got an unexpected keyword argument '{option}'$"):
        _results(name, frame, **foreign)
    filled = output_columns(_results(name, frame, fillna=0.0))
    assert all(not values.isna().any() for values in filled.values()), f"{name}(fillna=0.0) left NaN"


def _input_state(series: pd.Series) -> dict:
    """Everything about a caller's Series an indicator must leave alone."""
    index = series.index
    return {
        "index_id": id(index),
        "freq": getattr(index, "freq", None),
        "index_values": index.to_numpy(copy=True),
        "index_name": index.name,
        "name": series.name,
        "dtype": series.dtype,
        "values": series.to_numpy(copy=True),
    }


@pytest.mark.parametrize("name", INDICATORS)
def test_call_leaves_its_inputs_untouched(name: str) -> None:
    """An indicator reads its inputs; it never writes to them.

    ``nvi``, ``pvi`` and ``vp`` used to select a subset with a boolean mask
    (``signed_volume[signed_volume < 0]``) and multiply it back against a
    full-length Series. Realigning the subset rebuilds the index, and pandas
    clears the frequency on the *shared* index object, so ``df.ta.nvi()``
    unset ``df.index.freq`` on the caller's own frame -- with ``append=False``,
    from a call that returns its result.

    ``index.equals()`` ignores ``freq``, so the output sweep above cannot see
    this. Each case gets a frame of its own: one offender must not decide
    whether the next indicator in the sweep looks clean.
    """
    frame = _build_frame()
    func = getattr(ta, name)
    passed = {param: frame[param] for param in inspect.signature(func).parameters if param in _SERIES_PARAMS}
    passed.update({key: value for key, value in _extra_kwargs(name, frame).items() if isinstance(value, pd.Series)})
    before = {param: _input_state(series) for param, series in passed.items()}

    _results(name, frame)

    for param, series in passed.items():
        after = _input_state(series)
        expected = before[param]
        assert after["freq"] == expected["freq"], f"{name}() cleared {param}.index.freq on the caller's index ({expected['freq']} -> {after['freq']})"
        assert after["index_id"] == expected["index_id"], f"{name}() replaced the index object of its {param} input"
        np.testing.assert_array_equal(after["index_values"], expected["index_values"], err_msg=f"{name}() rewrote {param}'s index labels")
        assert after["index_name"] == expected["index_name"], f"{name}() renamed {param}'s index"
        assert after["name"] == expected["name"], f"{name}() renamed its {param} input"
        assert after["dtype"] == expected["dtype"], f"{name}() changed the dtype of its {param} input"
        np.testing.assert_array_equal(after["values"], expected["values"], err_msg=f"{name}() rewrote the values of its {param} input")


def test_exempt_indicators_still_exist() -> None:
    """An exemption for a renamed indicator would silently stop covering it."""
    missing = _EXEMPT - set(INDICATORS)
    assert not missing, f"exempt indicator(s) no longer registered: {sorted(missing)}"


def test_stoch_reports_warmup_as_nan() -> None:
    """Regression for kernc/backtesting.py#752 -- %K used to start 13 bars in."""
    rng = np.random.default_rng(1)
    index = pd.date_range("2020-01-01", periods=_N_ROWS, freq="D")
    close = pd.Series(100 + np.cumsum(rng.normal(0, 1, _N_ROWS)), index=index)

    result = ta.stoch(close + 1.0, close - 1.0, close, k=14, d=3, smooth_k=3)

    assert result.index.equals(index)
    assert result.iloc[:13].isna().all().all()
    assert result.iloc[-1].notna().all()


def test_t3_reports_warmup_as_nan() -> None:
    """``_ema_chain`` trimmed each stage, so ``t3`` came back ~18 rows short."""
    rng = np.random.default_rng(2)
    index = pd.date_range("2020-01-01", periods=_N_ROWS, freq="D")
    close = pd.Series(100 + np.cumsum(rng.normal(0, 1, _N_ROWS)), index=index)

    result = ta.t3(close, length=10)

    assert result.index.equals(index)
    assert result.iloc[0] != result.iloc[0]  # NaN warmup
    assert result.iloc[-1] == result.iloc[-1]


def test_ema_chain_stages_share_the_close_index() -> None:
    """Each stage is fed a trimmed series but must be handed back full-length."""
    from pandas_ta_classic.overlap.ema import _ema_chain

    rng = np.random.default_rng(3)
    index = pd.date_range("2020-01-01", periods=_N_ROWS, freq="D")
    close = pd.Series(100 + np.cumsum(rng.normal(0, 1, _N_ROWS)), index=index)

    stages = _ema_chain(close, length=10, depth=6)

    assert stages is not None
    assert len(stages) == 6
    for depth, stage in enumerate(stages, start=1):
        assert stage.index.equals(index), f"EMA stage {depth} lost the close index"


# Columns the accessor reads off the frame itself; every other Series argument
# has to be handed in.
_ACCESSOR_COLUMNS = frozenset({"open_", "open", "high", "low", "close", "volume"})


def _build_df() -> pd.DataFrame:
    """The same data as `_build_frame`, shaped the way a user holds it."""
    frame = _build_frame()
    return pd.DataFrame({column: frame[column] for column in ("open", "high", "low", "close", "volume")})


def _accessor_kwargs(name: str, method, frame: dict[str, pd.Series]) -> dict:
    """Series arguments the accessor cannot find among the frame's columns.

    Without them the accessor fills the missing argument with ``None`` and hands
    the caller's own frame back (`beta`, `correl`, `tsignals`, ...), which would
    make this sweep pass without running the indicator at all.
    """
    kwargs = {param: frame[param] for param in inspect.signature(method).parameters if param in _SERIES_PARAMS and param not in _ACCESSOR_COLUMNS}
    kwargs.update(_extra_kwargs(name, frame))
    return kwargs


def _frame_state(df: pd.DataFrame) -> dict:
    """Everything about a caller's DataFrame that a read must leave alone."""
    return {
        "index_id": id(df.index),
        "freq": getattr(df.index, "freq", None),
        "index_values": df.index.to_numpy(copy=True),
        "index_name": df.index.name,
        "columns": df.columns.tolist(),
        "dtypes": [str(dtype) for dtype in df.dtypes],
        "values": df.to_numpy(copy=True),
        "attrs": dict(df.attrs),
    }


@pytest.mark.parametrize("name", INDICATORS)
def test_accessor_call_leaves_the_frame_untouched(name: str) -> None:
    """``df.ta.<name>()`` reads the frame; with ``append=False`` it writes nothing.

    The sweeps above hand Series to the function directly. Users reach the same
    code through the accessor, and that is where the damage shows: ``df.ta.nvi()``
    unset ``df.index.freq`` on the caller's own frame, from a call that returns
    its result and was explicitly told not to append.
    """
    df = _build_df()
    frame = {**_build_frame(), "close": df["close"]}
    method = getattr(df.ta, name)
    before = _frame_state(df)

    method(**_accessor_kwargs(name, method, frame))

    after = _frame_state(df)
    assert after["freq"] == before["freq"], f"df.ta.{name}() cleared df.index.freq ({before['freq']} -> {after['freq']})"
    assert after["index_id"] == before["index_id"], f"df.ta.{name}() replaced the caller's index object"
    np.testing.assert_array_equal(after["index_values"], before["index_values"], err_msg=f"df.ta.{name}() rewrote the frame's index labels")
    assert after["index_name"] == before["index_name"], f"df.ta.{name}() renamed the frame's index"
    assert after["columns"] == before["columns"], f"df.ta.{name}() changed the frame's columns with append=False"
    assert after["dtypes"] == before["dtypes"], f"df.ta.{name}() changed a column dtype"
    assert after["attrs"] == before["attrs"], f"df.ta.{name}() wrote to df.attrs"
    np.testing.assert_array_equal(after["values"], before["values"], err_msg=f"df.ta.{name}() rewrote the frame's data")


@pytest.mark.parametrize("name", INDICATORS)
def test_accessor_append_only_adds_columns(name: str) -> None:
    """``append=True`` may add columns -- it may not disturb the index or the data.

    This is the path where a cleared ``freq`` survives the call and reaches the
    user's next operation, so the index is checked here too, even though the
    frame is expected to grow.
    """
    df = _build_df()
    frame = {**_build_frame(), "close": df["close"]}
    method = getattr(df.ta, name)
    before = _frame_state(df)

    method(**_accessor_kwargs(name, method, frame), append=True)

    assert getattr(df.index, "freq", None) == before["freq"], f"df.ta.{name}(append=True) cleared df.index.freq"
    np.testing.assert_array_equal(df.index.to_numpy(), before["index_values"], err_msg=f"df.ta.{name}(append=True) rewrote the frame's index labels")
    assert df.columns.tolist()[: len(before["columns"])] == before["columns"], f"df.ta.{name}(append=True) reordered or dropped the input columns"
    np.testing.assert_array_equal(
        df[before["columns"]].to_numpy(), before["values"], err_msg=f"df.ta.{name}(append=True) rewrote the data of the input columns"
    )


def test_the_accessor_sweeps_actually_compute() -> None:
    """A guard for the guard: an accessor call that quietly does nothing proves nothing.

    `core.py` turns a non-Series/DataFrame result into ``return self._df``
    without raising, so a sweep that forgets a required argument still passes
    every assertion above while testing nothing. Pin the three names whose
    result is legitimately all-NaN on this data (``acos``/``asin`` take values
    outside [-1, 1]; ``vfi``'s warmup exceeds 250 rows) and require every other
    indicator to return real numbers.
    """
    expected_empty = {"acos", "asin", "vfi"}
    identity, empty = [], []

    for name in INDICATORS:
        df = _build_df()
        frame = {**_build_frame(), "close": df["close"]}
        method = getattr(df.ta, name)
        result = method(**_accessor_kwargs(name, method, frame))
        if result is df:
            identity.append(name)
        elif not np.asarray(result.notna()).any():
            empty.append(name)

    assert not identity, f"the accessor handed the input frame back for {identity} -- the sweeps above did not run them"
    assert set(empty) == expected_empty, f"indicators with no numeric output changed: {sorted(empty)} != {sorted(expected_empty)}"


# `strategy()` appends by design, so only the index and the input columns are
# fixed points. It also stamps `_ta_last_run` into `df.attrs`, and `cores` is
# stored there too -- hence `_ta_*` keys are allowed to appear.
_STRATEGY_CASES = ("all", "category", "custom", "custom-multiprocessing")


def _run_strategy(df: pd.DataFrame, case: str) -> None:
    """Run one flavour of `df.ta.strategy()` on *df*."""
    custom = ta.Strategy(name="index-contract", ta=[{"kind": "nvi"}, {"kind": "pvi"}, {"kind": "sma", "length": 10}])
    if case == "custom-multiprocessing":
        # A worker is handed `self._df[cols].copy()`, so it cannot reach the
        # caller's frame at all: this case cannot fail on input mutation, and
        # reverting the nvi/pvi fixes leaves it green while the serial cases
        # fail. What it does pin is that the parent still assembles the results
        # onto the original index -- freq, labels and attrs surviving the trip
        # across the process boundary is checked nowhere else.
        df.ta.cores = 2
        df.ta.strategy(custom)
        return

    df.ta.cores = 0
    if case == "all":
        df.ta.strategy()
    elif case == "category":
        df.ta.strategy("volume")
    else:
        df.ta.strategy(custom)


@pytest.mark.parametrize("case", _STRATEGY_CASES)
def test_strategy_appends_without_touching_the_index_or_the_inputs(case: str) -> None:
    """``df.ta.strategy()`` adds columns to the caller's frame -- and nothing else.

    It is the accessor sweep's contract minus the one thing strategy is for:
    new columns are expected, the index and the input columns are not. This is
    also the path that made the ``nvi`` bug matter in practice, because the
    frame handed to the next call is the one strategy just wrote to.

    Serial and worker execution reach the indicators through different code and
    fail differently: serially an indicator writes to the caller's frame, while
    a worker only ever sees a copy. The two cases therefore prove different
    things -- see the note in `_run_strategy`.
    """
    df = _build_df()
    df.ta.cores = 0  # set before the snapshot: `cores` lives in df.attrs
    before = _frame_state(df)

    _run_strategy(df, case)

    assert getattr(df.index, "freq", None) == before["freq"], f"strategy({case}) cleared df.index.freq ({before['freq']} -> {df.index.freq})"
    assert id(df.index) == before["index_id"], f"strategy({case}) replaced the caller's index object"
    np.testing.assert_array_equal(df.index.to_numpy(), before["index_values"], err_msg=f"strategy({case}) rewrote the frame's index labels")
    assert len(df.columns) > len(before["columns"]), f"strategy({case}) appended nothing -- the sweep would pass without running anything"
    assert df.columns.tolist()[: len(before["columns"])] == before["columns"], f"strategy({case}) reordered or dropped the input columns"
    np.testing.assert_array_equal(df[before["columns"]].to_numpy(), before["values"], err_msg=f"strategy({case}) rewrote the input columns")
    foreign = {key: value for key, value in df.attrs.items() if not key.startswith("_ta_")}
    assert foreign == {
        key: value for key, value in before["attrs"].items() if not key.startswith("_ta_")
    }, f"strategy({case}) wrote a non-`_ta_` key to df.attrs: {sorted(foreign)}"


_REGISTERED_CATEGORY = {name: category for category, names in ta.Category.items() for name in names}


@pytest.mark.parametrize("name", INDICATORS)
def test_result_category_matches_the_registry(name: str, frame: dict[str, pd.Series]) -> None:
    """``result.category`` names the category the indicator is registered under.

    ``dm`` (registered under momentum) reported "trend" and ``ttm_trend``
    (registered under trend) reported "momentum".
    """
    parts = _results(name, frame)
    assert parts, f"{name} returned nothing"
    for part in parts:
        category = getattr(part, "category", None)
        assert category == _REGISTERED_CATEGORY[name], f"{name}.category is {category!r}, registered under {_REGISTERED_CATEGORY[name]!r}"


# ---------------------------------------------------------------------------
# apply_fill honoured by indicators that previously ignored fillna kwarg
# ---------------------------------------------------------------------------


class TestApplyFillHonoured:
    """fillna kwarg must be respected by indicators that previously silently ignored it."""

    @classmethod
    def setup_class(cls):
        cls.df = get_sample_data()

    @classmethod
    def teardown_class(cls):
        del cls.df

    def _assert_fillna_removes_nans(self, result, indicator_name):
        assert isinstance(result, (pd.Series, pd.DataFrame)), f"{indicator_name} returned {type(result).__name__}"
        if isinstance(result, pd.DataFrame):
            nan_count = int(result.isna().sum().sum())
        else:
            nan_count = int(result.isna().sum())
        assert nan_count == 0, f"{indicator_name}(fillna=0) must have 0 NaN values; got {nan_count}"

    def test_hl2_fillna_removes_nans(self):
        result = ta.hl2(self.df["high"], self.df["low"], offset=5, fillna=0)
        self._assert_fillna_removes_nans(result, "hl2")

    def test_hlc3_fillna_removes_nans(self):
        result = ta.hlc3(
            self.df["high"],
            self.df["low"],
            self.df["close"],
            talib=False,
            offset=5,
            fillna=0,
        )
        self._assert_fillna_removes_nans(result, "hlc3")

    def test_avgprice_fillna_removes_nans(self):
        result = ta.avgprice(
            self.df["open"],
            self.df["high"],
            self.df["low"],
            self.df["close"],
            offset=5,
            fillna=0,
        )
        self._assert_fillna_removes_nans(result, "avgprice")

    def test_emv_fillna_removes_nans(self):
        result = ta.emv(
            self.df["high"],
            self.df["low"],
            self.df["volume"],
            offset=5,
            fillna=0,
        )
        self._assert_fillna_removes_nans(result, "emv")

    def test_edecay_fillna_removes_nans(self):
        result = ta.edecay(self.df["close"], offset=5, fillna=0)
        self._assert_fillna_removes_nans(result, "edecay")
