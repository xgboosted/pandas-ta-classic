import contextvars
import functools
import inspect
import itertools
import logging
import math
import sys
import warnings
from bisect import bisect_left, insort
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from numbers import Real
from typing import Annotated, Any, get_args, get_origin

import numpy as np
from pandas import DataFrame, DatetimeIndex, Index, RangeIndex, Series, date_range
from pandas.api.extensions import ExtensionDtype
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype

from pandas_ta_classic.utils._keywords import _is_package_indicator, check_keywords, static_keywords

logger = logging.getLogger(__name__)


_UNSET: Any = object()


@dataclass(frozen=True)
class Bound:
    """Marker of a number: ``length: Annotated[int, Bound(gt=1)] = 10``.

    The wrapper of :func:`nan_on_short_input` validates the value against the
    bounds and resolves ``None`` to the default. ``Bound()`` is any finite
    number; an ``int`` annotation also requires a whole number. *default_from*
    names the parameter whose value a ``None`` takes (adx: ``lensig`` is ``length``).
    In :class:`Options`, *default* and *integer* are given here, since there is no signature.
    """

    gt: float | None = None
    ge: float | None = None
    lt: float | None = None
    default_from: str | None = None
    default: Any = _UNSET
    integer: bool = False


@dataclass(frozen=True)
class OneOf:
    """Marker of a string option: ``mamode: Annotated[str, OneOf(...)] = "sma"``."""

    choices: tuple[str, ...]
    default: Any = _UNSET


@dataclass(frozen=True)
class Flag:
    """Marker of a True/False option: ``talib: Annotated[bool, Flag()] = False``."""

    default: Any = _UNSET


Marker = Bound | OneOf | Flag


class Options:
    """Marker of the options an indicator reads from ``**kwargs``:
    ``**kwargs: Annotated[Any, Options(lazybear=Flag(False), asint=Flag(True))]``.

    The wrapper validates each one and puts its resolved value into ``kwargs``,
    so the body reads ``kwargs.pop("lazybear")``.
    """

    def __init__(self, **markers: Marker) -> None:
        missing = [name for name, marker in markers.items() if marker.default is _UNSET]
        if missing:
            raise TypeError(f"Options() needs a default for {missing}")
        self.markers = markers

    def __repr__(self) -> str:
        return f"Options({', '.join(f'{k}={v!r}' for k, v in self.markers.items())})"


@dataclass(frozen=True)
class Declared:
    """One declared parameter: its marker, default, whether it must be whole, and
    whether it is read from ``**kwargs`` rather than the signature."""

    marker: Marker
    default: Any
    integer: bool
    in_kwargs: bool = False


def declared_params(fn: Callable) -> dict[str, Declared]:
    """{parameter: Declared} of *fn*'s marked parameters and ``**kwargs`` options, in signature order."""
    found = {}
    for name, param in inspect.signature(fn).parameters.items():
        if isinstance(param.annotation, str) and "Annotated[" in param.annotation:
            # `from __future__ import annotations` leaves the marker a string: without this the
            # declaration would be skipped, and the body would get unvalidated, unresolved values
            raise TypeError(f"{getattr(fn, '__name__', fn)}() declares {name} as a string annotation; remove `from __future__ import annotations`")
        if get_origin(param.annotation) is not Annotated:
            continue
        base, *meta = get_args(param.annotation)
        for marker in meta:
            if isinstance(marker, Options):
                for option, inner in marker.markers.items():
                    found[option] = Declared(inner, inner.default, isinstance(inner, Bound) and inner.integer, in_kwargs=True)
            elif isinstance(marker, Marker):
                found[name] = Declared(marker, param.default, base is int or int in get_args(base))
    return found


def declared_options(fn: Callable) -> frozenset[str]:
    """The ``**kwargs`` options *fn* declares with ``Options(...)``."""
    return frozenset(name for name, spec in declared_params(fn).items() if spec.in_kwargs)


def _resolve_param(name: str, declared: Declared, val: Any, default: Any) -> Any:
    marker = declared.marker
    if isinstance(marker, Bound):
        return _validate_number(val, default, name, integer=declared.integer, gt=marker.gt, ge=marker.ge, lt=marker.lt)
    if isinstance(marker, OneOf):
        return _str_param(val, default, name, choices=marker.choices)
    return _bool_param(val, default, name)


def _validate_number(
    val: Any, default: Any, name: str, *, integer: bool, gt: float | None, ge: float | None, lt: float | None, note: str = ""
) -> Any:
    """Shared body of :func:`_pos_int` and :func:`_pos_float`.

    ``None`` means "not given" and returns *default*. Anything else must be a
    finite real number (not a bool) inside the bounds, and a whole number when
    *integer* is set; otherwise ``ValueError`` names the indicator, the
    parameter and the value instead of silently substituting the default.
    *note* says why the bound applies (``" with mamode='hma'"``).
    """
    if val is None:
        return default
    valid = isinstance(val, Real) and not isinstance(val, bool) and math.isfinite(val)
    valid = valid and (not integer or float(val).is_integer())
    valid = valid and (gt is None or val > gt) and (ge is None or val >= ge) and (lt is None or val < lt)
    if not valid:
        # the indicator the user called, not an inner one the value was handed to (apo -> ema);
        # outside any indicator call, the function that called _pos_int/_pos_float
        indicator = _OUTER_INDICATOR.get() or sys._getframe(2).f_code.co_name
        bounds = " and ".join(f"{op} {bound}" for op, bound in ((">", gt), (">=", ge), ("<", lt)) if bound is not None)
        kind = "an integer" if integer else "a number"
        requirement = f"{kind} {bounds}" if bounds else kind
        raise ValueError(f"{indicator}() {name} must be {requirement}{note}, got {val!r}")
    # A whole number keeps the type of an int default, so kc(scalar=2) and
    # kc(scalar=2.0) name their columns KCLe_20_2 like kc() instead of KCLe_20_2.0.
    if integer or (isinstance(default, int) and not isinstance(default, bool) and float(val).is_integer()):
        return int(val)
    return float(val)


def _pos_int(val: Any, default: Any, name: str = "value", *, gt: float | None = 0, ge: float | None = None, lt: float | None = None) -> Any:
    """Return ``int(val)``, *default* when *val* is None, or raise ValueError.

    The bound defaults to ``> 0``; pass ``ge`` (with ``gt=None``) or ``lt`` for others.
    """
    return _validate_number(val, default, name, integer=True, gt=gt, ge=ge, lt=lt)


def _pos_float(val: Any, default: Any, name: str = "value", *, gt: float | None = 0, ge: float | None = None, lt: float | None = None) -> Any:
    """Return ``float(val)``, *default* when *val* is None, or raise ValueError.

    A whole number is returned as ``int`` when *default* is an int, so passing the
    default explicitly (``2`` or ``2.0`` for a default of ``2``) names the output
    as the default does.
    """
    return _validate_number(val, default, name, integer=False, gt=gt, ge=ge, lt=lt)


def _number(val: Any, default: Any, name: str = "value", *, gt: float | None = None, ge: float | None = None, lt: float | None = None) -> Any:
    """Like :func:`_pos_float` but unbounded by default: any finite number, including 0 and negatives."""
    return _validate_number(val, default, name, integer=False, gt=gt, ge=ge, lt=lt)


def apply_offset(
    series: Series | DataFrame | list[Series | DataFrame],
    offset: int = 0,
) -> Series | DataFrame | list[Series | DataFrame]:
    """Shift one or more Series/DataFrames by *offset* periods.

    Args:
        series: A single Series/DataFrame, or a list of them.
        offset: Number of periods to shift. ``0`` means no shift.

    Returns:
        The shifted object(s), same type structure as *series*.
    """
    if isinstance(series, (list, tuple)):
        return [apply_offset(s, offset) for s in series]
    return series.shift(offset) if offset != 0 else series


def apply_fill(
    series: Series | DataFrame | list[Series | DataFrame],
    **kwargs: Any,
) -> Series | DataFrame | list[Series | DataFrame]:
    """Apply fillna and fill_method from kwargs to one or more Series/DataFrames.

    Args:
        series: A single Series/DataFrame, or a list of them.
        **kwargs: Recognised keys:
            ``fillna`` -- value passed to ``Series.fillna()``.
            ``fill_method`` -- ``"ffill"`` or ``"bfill"``.

    Returns:
        The processed object(s), same type structure as *series*.
    """
    fill_method = kwargs.get("fill_method")
    if fill_method is not None:
        # any other value used to be ignored silently; the error names the
        # indicator the user called, not apply_fill or an inner indicator
        caller = _OUTER_INDICATOR.get() or sys._getframe(1).f_code.co_name
        fill_method = _str_param(fill_method, "ffill", "fill_method", choices={"ffill", "bfill"}, caller=caller)
    if isinstance(series, (list, tuple)):
        return [apply_fill(s, **{**kwargs, "fill_method": fill_method}) for s in series]
    if "fillna" in kwargs:
        series.fillna(kwargs["fillna"], inplace=True)
    if fill_method == "ffill":
        series.ffill(inplace=True)
    elif fill_method == "bfill":
        series.bfill(inplace=True)
    return series


def _on_valid_rows(series: Series, smooth: Callable[[Series], Series]) -> Series:
    """Run *smooth* over *series* from its first valid row on, on *series*'s index.

    Smoothing only the valid rows keeps a leading NaN run from seeding the
    moving average. The result is shorter than *series*, though, and a short
    Series put into a DataFrame comes back with the missing rows as NaN after
    ``apply_fill`` has run, so those rows never see ``fillna``. The result is
    therefore reindexed onto *series*'s index before it is returned.

    Valid rows too few for *smooth*'s window raise :class:`_ShortInput`, as any
    short input inside an indicator does.
    """
    valid = series.notna().to_numpy()
    start = int(valid.argmax()) if valid.any() else 0
    result = smooth(series.iloc[start:])
    return pad_positions(result, series.index, np.arange(start, series.size))


def pad_positions(result: Any, index: Index, positions: np.ndarray) -> Any:
    """*result*, one row per entry of *positions*, placed on *index* with NaN elsewhere.

    By position rather than label: ``result.reindex(index)`` raises on a
    duplicated index label, which an indicator otherwise computes through.
    """
    return result.set_axis(positions).reindex(np.arange(len(index))).set_axis(index)


def _bool_param(val: Any, default: bool, name: str, *, caller: str | None = None) -> bool:
    """Return *val* for a bool (numpy bools included), *default* for None; raise ValueError otherwise.

    ``bool(x) if isinstance(x, bool) else default`` turned ``talib=1`` into
    False and ``asint=0`` into True without a word.

    The message names the indicator the user called (``apo() adjust ...``, not
    ``ema()``, which apo handed it to). Outside any indicator call, *caller* names
    the function when a shared helper validates on its behalf, since the frame
    above is then the helper.
    """
    if val is None:
        return default
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    indicator = _OUTER_INDICATOR.get() or caller or sys._getframe(1).f_code.co_name
    raise ValueError(f"{indicator}() {name} must be True or False, got {val!r}")


def _str_param(val: Any, default: str, name: str, *, choices: Any = None, lower: bool = True, caller: str | None = None) -> str:
    """Return a (lower-cased) string, *default* for None; raise ValueError for other types or unknown choices.

    *caller* names the indicator in the message when a shared helper validates
    on its behalf, as for :func:`_bool_param`.
    """
    indicator = _OUTER_INDICATOR.get() or caller or sys._getframe(1).f_code.co_name
    if val is None:
        return default
    if not isinstance(val, str) or not val:
        raise ValueError(f"{indicator}() {name} must be a non-empty string, got {val!r}")
    out = val.lower() if lower else val
    if choices is not None and out not in choices:
        raise ValueError(f"{indicator}() {name} must be one of {sorted(choices)}, got {val!r}")
    return out


def get_drift(x: int | None) -> int:
    """Return *x* as a positive int, 1 when None; raise ValueError otherwise.

    A zero or negative drift used to become 1 silently; a negative drift would
    difference against future bars.
    """
    return _validate_number(x, 1, "drift", integer=True, gt=0, ge=None, lt=None)


def get_offset(x: int | None) -> int:
    """Return *x* as an int (negative allowed), 0 when None; raise ValueError otherwise."""
    return _validate_number(x, 0, "offset", integer=True, gt=None, ge=None, lt=None)


def _require_input(value: Any, function: str, parameter: str) -> None:
    """Raise ValueError when a required input (a Series, a frame or a scalar) is None.

    ``verify_series(None)`` is None by design (an optional input not given).
    A helper whose input is required failed on it inside pandas instead --
    ``'NoneType' object has no attribute 'diff'`` -- naming neither the
    function nor the argument. ValueError, as for any other argument the
    function cannot use (AGENTS.md rule 1). Only None is checked here; a
    value of the wrong type fails as before (``verify_series`` raises
    TypeError for it in the helpers that call it).
    """
    if value is None:
        raise ValueError(f"{function}() requires {parameter!r}, got None")


def is_datetime_ordered(df: DataFrame | Series) -> bool:
    """Returns True if the index is a datetime index in ascending order.

    It used to compare only the first and last labels, so an index sorted
    everywhere but the middle counted as ordered.
    """
    _require_input(df, "is_datetime_ordered", "df")
    index_is_datetime = is_datetime64_any_dtype(df.index)
    if not index_is_datetime or len(df.index) < 2:
        return False
    return bool(df.index.is_monotonic_increasing and df.index[0] < df.index[-1])


def leading_nan_rows(*series: Series) -> int:
    """Number of leading rows before every series has a finite value."""
    finite = np.isfinite(np.vstack([s.to_numpy(dtype=float) for s in series])).all(axis=0)
    hits = np.flatnonzero(finite)
    return int(hits[0]) if hits.size else finite.size


def _call(fn: Callable, *args: Any, **kwargs: Any) -> Any:
    """``fn(*args, **kwargs)``, raising TypeError naming *fn* if it returns None: a short input raises
    _ShortInput, so a None is a bug in the indicator, and df.ta would drop it without a word."""
    result = fn(*args, **kwargs)
    if result is None:
        raise TypeError(f"{fn.__name__}() returned None; an indicator returns a Series or DataFrame")
    return result


def _all_nan_like(result: Any) -> Any:
    """*result* with every value NaN, keeping its index, columns, name and category.

    An input with no finite row has nothing to report; a recursion seeded from
    the first bar had published its seed (rsx 50.0, mfi 0.0, nvi 1000) instead.
    """
    if isinstance(result, Series):
        empty: Series | DataFrame = Series(np.nan, index=result.index, name=result.name)
    else:
        empty = DataFrame(np.nan, index=result.index, columns=result.columns)
    empty.name, empty.category = result.name, result.category
    return empty


def skip_leading_nan(*names: str, interior: bool = False) -> Callable:
    """Compute an indicator on the rows after a leading NaN run, then pad back.

    Chained input (another indicator's output) always starts with NaN. A
    recursion seeded from the first bar carries that NaN forward forever, so
    the whole result came back NaN. The decorated function instead receives
    every Series argument trimmed to start at the first row where all of
    *names* are finite; its result is reindexed to the original index, with
    ``name`` and ``category`` preserved. Input without a leading NaN run is
    passed through unchanged; input that is entirely NaN reads NaN throughout.

    With ``interior=True`` every row where one of *names* is not finite is
    skipped, not only the leading run, and reads NaN in the result. For a
    recursion that would otherwise carry one missing bar forward forever
    (``rsx`` published a fabricated 50.0 on every later bar).
    """

    def decorator(fn: Callable) -> Callable:
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            bound = sig.bind_partial(*args, **kwargs)
            primary = [bound.arguments.get(n) for n in names]
            if not all(isinstance(s, Series) for s in primary) or len({s.size for s in primary}) != 1:
                return _call(fn, *args, **kwargs)
            size = primary[0].size
            rows: Any
            if interior:
                finite = np.isfinite(np.vstack([s.to_numpy(dtype=float) for s in primary])).all(axis=0)
                if finite.all():
                    return _call(fn, *args, **kwargs)
                if not finite.any():
                    return _all_nan_like(_call(fn, *args, **kwargs))
                rows = np.flatnonzero(finite)
            else:
                start = leading_nan_rows(*primary)
                if start == 0:
                    return _call(fn, *args, **kwargs)
                if start == size:
                    return _all_nan_like(_call(fn, *args, **kwargs))
                rows = slice(start, None)
            for key, value in bound.arguments.items():
                if isinstance(value, Series) and value.size == size:
                    bound.arguments[key] = value.iloc[rows]
            result = _call(fn, *bound.args, **bound.kwargs)
            padded = pad_positions(result, primary[0].index, np.arange(size)[rows])
            padded.name, padded.category = result.name, result.category
            return padded

        return wrapper

    return decorator


# Name of the outermost nan_on_short_input call, None outside any indicator:
# inside it, verify_series raises _ShortInput for a short input, and only the
# outermost call turns that into an all-NaN result, so an inner indicator's short
# input ends the whole computation. apply_fill and the parameter checks (_pos_int,
# _bool_param, _str_param, ...) name it in their errors, because the user passed the
# option to that indicator, not to the inner one that applies it.
_OUTER_INDICATOR: contextvars.ContextVar[str | None] = contextvars.ContextVar("pandas_ta_classic_outer_indicator", default=None)
_PROBE_ROWS = 1000
_PROBE_MAX_ROWS = 50_000
_PROBE_HARD_MAX_ROWS = 2_000_000


class _ShortInput(Exception):
    """An input shorter than the window, inside an indicator call.

    ``verify_series`` raises it there instead of returning None, so no indicator
    body has to test for None. The outermost :func:`nan_on_short_input` catches it
    and returns the all-NaN result; it never reaches the caller.
    """


def _bound_series(arguments: dict) -> list[Series]:
    """Every Series passed as a named argument, in signature order.

    Series inside the **kwargs bag (stc's ma1/ma2/osc, the signal helpers'
    xserie) are left out on purpose: every indicator that takes one also needs a
    named Series, which a call cannot leave out (None for it raises ValueError),
    and ``_probe_inputs`` replaces the **kwargs Series itself.
    """
    return [value for value in arguments.values() if isinstance(value, Series)]


def _probe_inputs(arguments: dict, rows: int) -> dict:
    """Replace every Series argument with a long, well-formed synthetic series.

    Values are deterministic OHLCV-shaped data on the same index type as the
    caller's first Series, so every indicator can run on them.  Series passed
    through **kwargs are replaced too; a name the OHLCV map does not know gets
    the close series, which is what an oscillator-shaped input expects.
    """
    first = _bound_series(arguments)[0]
    if isinstance(first.index, DatetimeIndex):
        end = first.index[-1] if len(first.index) else "2024-01-01"
        # minute steps: 2M rows span under 4 years, well inside the datetime64[ns] range
        index = date_range(end=end, periods=rows, freq="min", tz=first.index.tz)
    else:
        index = RangeIndex(rows)
    rng = np.random.default_rng(0)
    close = 100 + np.cumsum(rng.normal(0, 1, rows))
    open_ = np.concatenate(([close[0]], close[:-1]))
    columns = {
        "open_": open_,
        "high": np.maximum(open_, close) + rng.random(rows),
        "low": np.minimum(open_, close) - rng.random(rows),
        "volume": rng.integers(1_000, 100_000, rows).astype(float),
        "periods": np.full(rows, 10.0),
        "trend": (np.arange(rows) // 20 % 2).astype(int),
    }

    # keep each name: some outputs are named after their inputs (vp: low_close, pos_volume)
    def synthetic(key: str, value: Any) -> Any:
        if isinstance(value, Series):
            return Series(columns.get(key, close), index=index, name=value.name)
        if isinstance(value, dict):  # the **kwargs bag
            return {k: synthetic(k, v) for k, v in value.items()}
        return value

    return {key: synthetic(key, value) for key, value in arguments.items()}


def _nan_like(template: Any, index: Any, rows: int) -> Any:
    """All-NaN copy of *template*'s structure (name, columns, category) on *index*."""
    target = index if len(template) == rows else template.index  # non-time-series output (vp bins) keeps its own rows
    if isinstance(template, DataFrame):
        out: Any = DataFrame(np.nan, index=target, columns=template.columns, dtype=float)
    else:
        out = Series(np.nan, index=target, name=template.name, dtype=float)
    out.name, out.category = template.name, template.category
    return out


def _require_shared_index(indicator: str, sig: inspect.Signature, args: tuple, kwargs: dict) -> None:
    """Raise ValueError when two non-empty Series inputs have no index label in common.

    Inputs of different lengths are fine: pandas aligns them on the labels they
    share (a benchmark with a longer history, a volume series that starts later).
    Inputs with no label in common -- a RangeIndex next to a DatetimeIndex, a
    tz-aware next to a naive index, two date ranges that never overlap -- can
    only produce an all-NaN result on the union of both indexes, twice as long
    as either input, so they are a caller error.
    """
    series = [v for v in (*args, *kwargs.values()) if isinstance(v, Series) and not v.empty]
    for other in series[1:]:
        first = series[0]
        if other.index is first.index or other.index.equals(first.index):
            continue
        if first.index.intersection(other.index).empty:
            names: dict[int, str] = {}
            for key, value in sig.bind(*args, **kwargs).arguments.items():
                if sig.parameters[key].kind is inspect.Parameter.VAR_KEYWORD:
                    # an option read from **kwargs (xserie) sits in the bag under its own key
                    names |= {id(v): k for k, v in value.items()}
                else:
                    names[id(value)] = key
            raise ValueError(
                f"{indicator}() inputs share no index labels: {names.get(id(first), '?')} has {_describe_index(first.index)}, "
                f"{names.get(id(other), '?')} has {_describe_index(other.index)}. Align them first, e.g. by taking both from one DataFrame."
            )


def _describe_index(index: Any) -> str:
    tz = getattr(index, "tz", None)
    return f"{type(index).__name__}{f' ({tz})' if tz is not None else ''} {index[0]!r} .. {index[-1]!r}"


def nan_on_short_input(fn: Callable) -> Callable:
    """Return an all-NaN result instead of None when the input is shorter than the window (issue #145, case B).

    ``close.rolling(50).mean()`` on 10 rows returns 10 NaNs; an indicator did
    the same job by returning None, which silently dropped the column in
    ``df.ta.<indicator>(append=True)`` and turned into someone else's error
    downstream. When a short input raises :class:`_ShortInput` inside the
    outermost call, the call is repeated on long synthetic data of the same
    shape to learn the output's name, columns and category, and an all-NaN
    result with the caller's index is returned. An empty Series skips the
    first call and gets the same all-NaN (zero-row) result.

    No call returns None: a required parameter passed as None raises
    ValueError naming it, on every call, inner ones too, and the return
    annotations, which mypy checks, leave the indicator body no None to return
    (_call() raises TypeError for one that does).
    """
    sig = inspect.signature(fn)
    # The keyword check runs here because this is the one place that knows a call is
    # the caller's own and not an inner call; a custom indicator is not checked.
    declared = declared_params(fn)
    static = static_keywords(fn, declared_options(fn)) if _is_package_indicator(fn) else None
    # resolve() takes a default_from value from the parameter resolved before it, so that
    # parameter must be declared and come earlier; checked here, once, not at the first call
    steps = []  # (name, Declared, default_from) in signature order
    for name, spec in declared.items():
        source = spec.marker.default_from if isinstance(spec.marker, Bound) else None
        if source is not None and (source not in declared or list(declared).index(source) > list(declared).index(name)):
            raise TypeError(f"{fn.__name__}() {name}: default_from={source!r} must name a declared parameter before it")
        steps.append((name, spec, source))

    var_keyword = next((p.name for p in sig.parameters.values() if p.kind is inspect.Parameter.VAR_KEYWORD), None)
    # Indicators take no positional-only parameters and no *args, so a call maps onto the
    # signature by name: positional arguments to the leading parameters, keywords to their
    # own names, the rest to **kwargs. sig.bind() did the same at about 10 us a call, paid
    # again by every inner indicator; it stays the fallback that raises for a malformed call.
    plain = all(
        p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.VAR_KEYWORD)
        for p in sig.parameters.values()
    )
    positional = [p.name for p in sig.parameters.values() if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]
    named = {p.name for p in sig.parameters.values() if p.kind is not inspect.Parameter.VAR_KEYWORD}

    def resolve(args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        # every call, inner ones too: the body reads the resolved values, never None
        if not declared:
            return args, kwargs
        if plain and len(args) <= len(positional) and not any(name in kwargs for name in positional[: len(args)]):
            arguments = dict(zip(positional, args))
            bag: dict[str, Any] = {}
            for key, value in kwargs.items():
                (arguments if key in named else bag)[key] = value
        else:  # a call sig.bind() rejects: let it raise as before
            bound = sig.bind(*args, **kwargs)
            arguments = dict(bound.arguments)
            bag = dict(arguments.pop(var_keyword, {})) if var_keyword else {}
        for name, spec, source in steps:
            where = bag if spec.in_kwargs else arguments
            val = where.get(name)
            if val is None:  # every checker returns the default for None; skip the call
                where[name] = spec.default if source is None else arguments[source]
            else:
                where[name] = _resolve_param(name, spec, val, spec.default)
        return (), {**arguments, **bag}

    # Parameters without a default: None for one of them is no input at all, and raises
    required = [
        (index, p.name)
        for index, p in enumerate(sig.parameters.values())
        if p.default is inspect.Parameter.empty and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    ]

    def require(args: tuple, kwargs: dict) -> None:
        for index, name in required:
            if (args[index] if index < len(args) else kwargs.get(name, _UNSET)) is None:
                raise ValueError(f"{fn.__name__}() requires {name!r}, got None")

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if _OUTER_INDICATOR.get() is not None:
            args, kwargs = resolve(args, kwargs)
            require(args, kwargs)
            return _call(fn, *args, **kwargs)
        if static is not None:
            check_keywords(fn, static, sig, args, kwargs)
        token = _OUTER_INDICATOR.set(fn.__name__)
        try:
            args, kwargs = resolve(args, kwargs)
            require(args, kwargs)
            # An empty Series is shorter than any window, but indicators that read
            # bar 0 (obv, psar, hwma, ...) raised IndexError on it instead of
            # returning None, so go straight to the all-NaN result.
            empty = any(isinstance(v, Series) and v.empty for v in (*args, *kwargs.values()))
            if empty:
                logger.warning(f"[X] Series has 0 rows; {fn.__name__}() result is all NaN.")
            else:
                _require_shared_index(fn.__name__, sig, args, kwargs)
                try:
                    return _call(fn, *args, **kwargs)
                except _ShortInput:
                    pass
            bound = sig.bind(*args, **kwargs)
            series = {k: v for k, v in bound.arguments.items() if isinstance(v, Series)}
            all_series = _bound_series(bound.arguments)
            if not all_series:  # verify_series raised for a Series it was given, so one is bound
                raise TypeError(f"{fn.__name__}() got no Series argument")
            # results align to close, like a normal result; otherwise to the first Series
            first = series.get("close", all_series[0])
            numbers = [
                v
                for v in list(bound.arguments.values()) + list(bound.arguments.get("kwargs", {}).values())
                if isinstance(v, Real) and not isinstance(v, bool)
            ]
            # Long enough for any window the caller asked for. The first try is capped so a large
            # non-window number (eom's divisor) cannot request millions of rows; only when that is
            # still too short for the window (sma(length=60000)) is it retried at the full length, and then
            # on four times as many rows each time: a chain of windows (t3's six EMAs) needs more than one.
            needed = max([_PROBE_ROWS] + [int(3 * abs(v)) + 10 for v in numbers if math.isfinite(v)])
            original = dict(bound.arguments)
            rows = min(_PROBE_MAX_ROWS, needed)
            while True:
                bound.arguments.update(_probe_inputs(original, rows))
                with warnings.catch_warnings():  # the caller's call already warned; the probe must not repeat it
                    warnings.simplefilter("ignore")
                    try:
                        template = _call(fn, *bound.args, **bound.kwargs)
                    except _ShortInput:
                        if rows >= _PROBE_HARD_MAX_ROWS:
                            break
                        rows = min(_PROBE_HARD_MAX_ROWS, max(needed, 4 * rows))
                        continue
                return _nan_like(template, first.index, rows)
            raise ValueError(
                f"{fn.__name__}() input is shorter than its window, and it does not run on "
                f"{_PROBE_HARD_MAX_ROWS:,} rows either, so the shape of its all-NaN result cannot be learnt"
            )
        finally:
            _OUTER_INDICATOR.reset(token)

    return wrapper


def _windows_in_order(indicator: str, **windows: int) -> None:
    """Raise ValueError unless the *windows* (``fast=12, slow=26``) are in order, each at most the next.

    Twelve indicators swapped a fast window above its slow one without a word,
    and seven computed the inverted pair as given (#374); every one now names
    the indicator and the values instead. Equal windows are allowed.
    """
    values = list(windows.values())
    if any(a > b for a, b in itertools.pairwise(values)):
        order = " <= ".join(windows)
        got = ", ".join(f"{name}={value}" for name, value in windows.items())
        raise ValueError(f"{indicator}() needs {order}, got {got}")


def degenerate_div(numerator: Series, denominator: Series) -> Series:
    """Divide ``numerator`` by ``denominator``, reading a true 0/0 window as 0.0.

    Only a window where *both* are zero is masked to 0.0, the marker TA-Lib
    applies throughout for a degenerate window.  A zero denominator with a
    nonzero numerator is a real division by zero and reads ``inf``; masking on
    the denominator alone would turn that into 0.0 and report the opposite of
    what the data says (``vhf`` makes the same distinction in its own mask).

    Indicators that follow a TA-Lib formula mask on the divisor alone instead,
    as TA-Lib does (``if diff != 0 ... else 0``), among them the former
    ``non_zero_range`` users ``stoch``, ``stochf``, ``stochrsi``, ``dx``,
    ``bop``, ``ad``/``adosc``, and ``kdj`` and ``cmf``, which inherit STOCH's and
    AD's formula, next to ``willr``, ``rsi``, ``cci``, ``mfi`` and others. They read 0.0 where TA-Lib
    does, also on malformed bars with a close outside a zero range; ``kama``'s
    efficiency ratio reads 1.0 there, TA-Lib's KAMA value.
    """
    _require_input(numerator, "degenerate_div", "numerator")
    _require_input(denominator, "degenerate_div", "denominator")
    return (numerator / denominator).mask((denominator == 0) & (numerator == 0), 0.0)


def degenerate_zero(x: Any, *, atol: float = 1e-12) -> Any:
    """True where *x* is a flat-window float residue, not a real value.

    A computed variance or standard deviation over a flat window leaves a
    residue of roughly machine epsilon times the window's scale — 5.9e-17 for
    a flat 0.3's standard deviation, 3.4e-33 for its variance — so an exact
    ``== 0`` misses it and the value divides into a nonsense z-score, skew or
    kurtosis.  *atol* is far above that residue and far below any real
    variance (a 0.01% move is already 1e-4).
    """
    _require_input(x, "degenerate_zero", "x")
    return np.isclose(x, 0, atol=atol)


def _name_tokens(*params: tuple[str, Any, Any]) -> str:
    """``_<name><value>`` for each ``(name, value, default)`` whose value is not the default.

    A parameter that changes the values goes into the column name when it is
    not at its default, so two calls that differ only in it no longer produce
    the same column and overwrite each other on append (#343). Default calls
    keep their names. The parameter name drops its underscores, since ``_``
    separates the parts of a column name; a bool reads 0 or 1 and a float its
    shortest form (``0.75``, ``2``).
    """
    tokens = []
    for name, value, default in params:
        if value == default:
            continue
        text = str(int(value)) if isinstance(value, bool) else f"{value:g}" if isinstance(value, float) else str(value)
        tokens.append(f"_{name.replace('_', '')}{text}")
    return "".join(tokens)


def _warn_not_positive(indicator: str, bars: int) -> None:
    """Warn once that *indicator* read NaN on *bars* bars whose level is at or below zero."""
    if bars:
        warnings.warn(
            f"{indicator}() reads NaN on {bars} bar(s) whose price is at or below zero: it is defined for positive prices only",
            UserWarning,
            stacklevel=2,
        )


def _positive_inputs(*names: str) -> Callable:
    """Set the bars at or below zero of the *names* inputs to NaN, with one warning.

    For an indicator that is relative to the price level (a percent change, a
    ratio, a logarithm): at a price at or below zero it has no meaning, and
    used to return a flipped sign or a value that explodes near zero, without
    a word (#345). Such a bar is treated like a missing one. Applied outside
    ``skip_leading_nan``, so a recursion skips it and restarts after it, as
    after any missing bar. The warning counts the bars of the input with the
    most non-positive values, and names the indicator.
    """

    def decorator(fn: Callable) -> Callable:
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            bound = sig.bind_partial(*args, **kwargs)
            bars = 0
            for name in names:
                value = bound.arguments.get(name)
                if isinstance(value, Series) and is_numeric_dtype(value.dtype):
                    bad = (value <= 0).to_numpy(dtype=bool, na_value=False)
                    if bad.any():
                        bars = max(bars, int(bad.sum()))
                        bound.arguments[name] = value.mask(bad)
            if not bars:
                return _call(fn, *args, **kwargs)
            _warn_not_positive(fn.__name__, bars)
            return _call(fn, *bound.args, **bound.kwargs)

        return wrapper

    return decorator


def _nan_where_not_positive(indicator: str, level: Series, *columns: Series) -> list[Series]:
    """*columns* set to NaN where *level* is at or below zero, and one warning.

    For a percent column inside an otherwise additive indicator (a band width
    over its middle line, a drawdown over its running high): the other columns
    keep their values.
    """
    bad = (level <= 0).to_numpy()
    _warn_not_positive(indicator, int(bad.sum()))
    return [c.mask(bad) for c in columns]


def recent_maximum_index(x: Series) -> int:
    _require_input(x, "recent_maximum_index", "x")
    return int(np.argmax(x[::-1]))


def recent_minimum_index(x: Series) -> int:
    _require_input(x, "recent_minimum_index", "x")
    return int(np.argmin(x[::-1]))


def signed_series(series: Series, initial: int | None = None) -> Series:
    """Returns a Signed Series with or without an initial value

    Default Example:
    series = Series([3, 2, 2, 1, 1, 5, 6, 6, 7, 5])
    and returns:
    sign = Series([NaN, -1.0, 0.0, -1.0, 0.0, 1.0, 1.0, 0.0, 1.0, -1.0])
    """
    _require_input(series, "signed_series", "series")
    series = verify_series(series)
    # An unvalidated initial reached the float64 block and failed as
    # "Invalid value 'zz' for dtype 'float64'", naming neither this function
    # nor the parameter.
    initial = _number(initial, None, "initial")
    sign = series.diff(1)
    sign[sign > 0] = 1
    sign[sign < 0] = -1
    sign.iloc[0] = initial
    return sign


# TA-Lib's longest period: it rejects a longer one, so the talib=True path computes natively there.
# PERCENTRANK, MAVP, CRSI's rank and the SWAK filters have a lower one, written in their own guards.
_TAL_MAX_PERIOD = 100_000
# The same for a period smoothed with a moving average of a chosen type: 10,000 since TA-Lib 0.8.4, 100,000 before.
_TAL_MAX_MA_PERIOD = 10_000

# TA-Lib MA_Type enum values are frozen ABI constants, so they are mapped
# directly here rather than importing talib just to read them. This keeps
# tal_ma usable (and testable) without the optional talib dependency.
_TAL_MA_TYPES = {
    "sma": 0,
    "ema": 1,
    "wma": 2,
    "dema": 3,
    "tema": 4,
    "trima": 5,
    "kama": 6,
    "mama": 7,
    "t3": 8,
}


def tal_ma(name: str) -> int:
    """Return the TA-Lib MA_Type enum value for an MA name (``sma``..``t3``).

    Raises:
        TypeError: if *name* is not a string.
        ValueError: if *name* is not a recognised TA-Lib MA type.
    """
    if not isinstance(name, str):
        raise TypeError(f"tal_ma expects a str MA name, got {type(name).__name__}")
    key = name.lower()
    if key not in _TAL_MA_TYPES:
        raise ValueError(f"Unknown TA-Lib MA type {name!r}; valid: {sorted(_TAL_MA_TYPES)}")
    return _TAL_MA_TYPES[key]


def unsigned_differences(series: Series, amount: int | None = None, *, asint: bool = False) -> tuple[Series, Series]:
    """Unsigned Differences
    Returns two Series, an unsigned positive and unsigned negative series based
    on the differences of the original series. The positive series are only the
    increases and the negative series are only the decreases.

    Default Example:
    series   = Series([3, 2, 2, 1, 1, 5, 6, 6, 7, 5, 3]) and returns
    positive = Series([0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0])
    negative = Series([0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1])
    """
    _require_input(series, "unsigned_differences", "series")
    series = verify_series(series)
    asint = _bool_param(asint, False, "asint")
    amount = _pos_int(amount, 1, "amount")
    negative = series.diff(amount)
    negative.fillna(0, inplace=True)
    positive = negative.copy()

    positive[positive <= 0] = 0
    positive[positive > 0] = 1

    negative[negative >= 0] = 0
    negative[negative < 0] = 1

    if asint:
        positive = positive.astype(int)
        negative = negative.astype(int)

    return positive, negative


def verify_series(series: Series, min_length: float | None = None) -> Series | None:
    """If a Pandas Series and it meets the min_length of the indicator return it.

    Returns None for a Series shorter than *min_length* (an ordinary data
    condition) and for ``None`` (an optional argument that was not given).
    *min_length* is compared with the number of rows, NaN rows included; any
    finite number >= 0 is applied, a float or a numpy number as well as an int.
    Anything else (NaN, inf, a negative number, a bool, a string) raises
    ValueError.
    Inside an indicator wrapped in :func:`nan_on_short_input`, a short Series
    raises :class:`_ShortInput` instead, which the outermost call turns into
    an all-NaN result.

    Anything else -- a list, a numpy array, a DataFrame -- is a caller error
    and raises TypeError, so the mistake surfaces where it was made rather than
    as a missing column or an unrelated error several frames later.

    A nullable or pyarrow numeric or boolean Series (``Float64``, ``Int64``,
    ``boolean``, ``int64[pyarrow]``, ``bool[pyarrow]``, ...) is returned as a
    new float64 Series with ``pd.NA`` as NaN, and so is a numpy ``float32`` or
    ``float16`` Series and every numpy integer one but native ``int64``. Indicators
    compute on float64:
    with the nullable dtype a comparison against a NaN warm-up value gives
    ``pd.NA`` instead of False, and ``astype(int)`` or a truth test on it
    raises.
    """
    # A float or numpy min_length used to be ignored without a word, although
    # the signature accepts it, and NaN or a negative one still passed silently.
    has_length = min_length is not None
    if has_length:
        _number(min_length, None, "min_length", ge=0)
    if series is not None and isinstance(series, Series):
        if has_length and series.size < min_length:
            logger.warning(f"[X] Series has {series.size} rows but indicator requires" f" at least {min_length}; the result is all NaN.")
            if _OUTER_INDICATOR.get() is not None:
                raise _ShortInput
            return None
        # kind "b": bool[pyarrow] is not numeric to pandas, while the nullable boolean is
        if isinstance(series.dtype, ExtensionDtype) and (is_numeric_dtype(series.dtype) or series.dtype.kind == "b"):
            return Series(series.to_numpy(dtype=float, na_value=np.nan), index=series.index, name=series.name)
        # float32/float16 input computes in float64 too: the result stayed float32 in
        # 54 indicators, mixed with float64 in 4 more, and lost digits on the way.
        # So do unsigned integers, where a falling price wraps around in a difference,
        # and narrow ones, where a price times a volume overflows.
        # Native int64 is left alone (tests/contracts/test_nullable_input_contract.py).
        if series.dtype.kind in "fiu" and series.dtype not in (np.float64, np.int64):
            return series.astype(np.float64)
        return series
    if series is not None:
        # the indicator the user called; outside any indicator call, the function that called verify_series
        indicator = _OUTER_INDICATOR.get() or sys._getframe(1).f_code.co_name
        raise TypeError(
            f"{indicator}() expected a pandas Series but got {type(series).__name__}. "
            "Pass a Series, e.g. df['close'] rather than df['close'].values."
        )
    return None


# Values of a rolling-window matrix held at once by _window_blocks(): 8 MiB of float64
_BLOCK_VALUES = 2**20


def _window_blocks(values: np.ndarray, length: int) -> Iterator[tuple[slice, np.ndarray]]:
    """Yield ``(rows, windows)``: the rolling windows of *values*, a block of rows at a time.

    A reduction over every window at once copies all of them, bars times *length* values: 300,000 bars
    at a length of 100,000 asked for 149 GiB. A block holds about ``_BLOCK_VALUES`` values, or one window
    if that is longer. Row ``i`` is the window that ends on bar ``i + length - 1``.
    """
    windows = np.lib.stride_tricks.sliding_window_view(values, length)
    step = max(1, _BLOCK_VALUES // length)
    for start in range(0, len(windows), step):
        yield slice(start, start + step), windows[start : start + step]


def _sorted_window_pairs(values: np.ndarray, length: int, rank: int) -> np.ndarray:
    """The values of rank *rank* and *rank* + 1 (0 is the smallest) of each rolling window, one row per window.

    One sorted window is kept and updated bar by bar, so the time hardly depends on *length*.
    A window holding a missing bar reads NaN. Row ``i`` is the window that ends on bar ``i + length - 1``.
    """
    pairs = np.full((len(values) - length + 1, 2), np.nan)
    lower, upper = pairs[:, 0], pairs[:, 1]
    above = min(rank + 1, length - 1)
    bars = values.tolist()
    window: list[float] = []
    for i, new in enumerate(bars, start=1 - length):
        if i > 0 and not math.isnan(bars[i - 1]):  # NaN never entered the window
            del window[bisect_left(window, bars[i - 1])]
        if not math.isnan(new):
            insort(window, new)
        if len(window) == length:
            lower[i] = window[rank]
            upper[i] = window[above]
    return pairs


def _sliding_weighted_ma(close: Series, length: int, weights: Any) -> Series:
    """Vectorised weighted MA via sliding_window_view.

    The products are summed by ``einsum``, not ``windows @ weights``: BLAS picks its kernel, and with it the
    summation order, by the number of windows, so a bar's value changed in the last bits with the length of
    the input after it.

    Args:
        close: The input series.
        length: Window length (must equal ``len(weights)``).
        weights: 1-D weight array whose orientation matches the window layout.

    Returns:
        A Series aligned with *close*, with ``NaN`` for the first
        ``length - 1`` positions.
    """
    arr = close.to_numpy(dtype=float)
    result = np.full(len(arr), np.nan)
    if length <= arr.shape[0]:
        windows = np.lib.stride_tricks.sliding_window_view(arr, length)
        result[length - 1 :] = np.einsum("ij,j->i", windows, weights)
    return Series(result, index=close.index)


def _sliding_argextreme(series: Series, length: int, argfunc: Any, reverse: bool = False) -> Series:
    """Rolling ``argfunc`` (arg-position of a window extreme), in a time that does not depend on *length*.

    Bit-identical to ``series.rolling(length).apply(argfunc, raw=True)`` — an
    integer arg-position over each window, with ``NaN`` for the first
    ``length - 1`` warm-up bars. With ``reverse=True`` the window is flipped
    first, matching ``argfunc(x[::-1])`` (periods since the most-recent extreme).

    Args:
        series: The input series.
        length: Rolling window length.
        argfunc: ``np.argmax`` or ``np.argmin``.
        reverse: Flip each window before applying *argfunc*.
    """
    values = series.to_numpy(dtype=float)
    if argfunc is np.argmin:
        values = -values
    if reverse:
        values = values[::-1]
    size = len(values)
    missing = np.isnan(values)

    # van Herk's method, O(n) at any length: cut the series into blocks of *length* bars, so that a
    # window is the tail of one block and the head of the next. Keep the running maximum and its
    # position from both ends of each block; the window's maximum is the larger of the two.
    padding = -size % length
    blocks = np.concatenate([np.where(missing, -np.inf, values), np.full(padding, -np.inf)]).reshape(-1, length)
    bars = np.arange(blocks.size).reshape(-1, length)
    is_new = np.ones(blocks.shape, dtype=bool)
    head = np.maximum.accumulate(blocks, axis=1)
    is_new[:, 1:] = blocks[:, 1:] > head[:, :-1]  # a tie keeps the earlier bar, as argmax does
    head_bar = np.maximum.accumulate(np.where(is_new, bars, 0), axis=1)
    tail = np.maximum.accumulate(blocks[:, ::-1], axis=1)[:, ::-1]
    is_new[:, :-1] = blocks[:, :-1] >= tail[:, 1:]
    is_new[:, -1] = True
    tail_bar = np.minimum.accumulate(np.where(is_new, bars, blocks.size)[:, ::-1], axis=1)[:, ::-1]

    first = np.arange(size - length + 1)
    last = first + length - 1
    position = np.where(tail.ravel()[first] >= head.ravel()[last], tail_bar.ravel()[first], head_bar.ravel()[last]) - first
    # A window holding a missing bar has no extreme, as rolling.apply gives NaN for it.
    seen = np.concatenate([[0], np.cumsum(missing)])
    position = np.where(seen[last + 1] > seen[first], np.nan, position)
    result = np.full(size, np.nan)
    result[length - 1 :] = position[::-1] if reverse else position
    return Series(result, index=series.index)
