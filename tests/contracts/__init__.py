"""Shared harness of the registry-wide contract tests.

Each registry-wide contract runs every registered indicator against one class
of input: every ``test_*_contract.py`` module, ``test_degenerate_input.py``
and ``test_oracle_registry.py``, and the registry sweeps of the other test
modules. They share these pieces, kept here so they cannot drift apart:

* the data: :func:`spy` returns the last *bars* rows of ``SPY_D``;
* the registry: :data:`INDICATORS`, :data:`OHLCV_INDICATORS`, :func:`inputs`
  and :func:`call`, which feed an indicator the OHLCV columns its signature
  names, and :func:`candidate_calls` and :func:`string_choices`, its keyword variants;
* the groups several contracts exempt for the same reason (:data:`ELEMENTWISE`,
  :data:`CUMULATIVE`, :data:`WHOLE_SERIES`, :data:`LOOKAHEAD`);
* known exceptions: :func:`params` and :func:`pin` turn a table of
  ``{key: reason}`` into strict xfails, so an entry that starts passing fails
  and the table cannot go stale. They expect an ``AssertionError``: a known
  entry that crashes with anything else fails instead of counting as expected.

Every reason starts with one of :data:`REASON_PREFIXES`:

* ``OPEN:`` a defect, to be fixed;
* ``KEPT:`` a decided behaviour that breaks the contract on purpose;
* ``TALIB:`` a difference that is TA-Lib's, not ours.
"""

from __future__ import annotations

import ast
import inspect
import typing
import warnings
from collections.abc import Callable, Hashable, Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd
import pytest

import pandas_ta_classic as ta
from pandas_ta_classic._indicator_loader import _find_indicator_func
from pandas_ta_classic.utils._core import Bound, Declared, Flag, OneOf, declared_params
from pandas_ta_classic.utils._keywords import kwargs_options as _kwargs_options
from tests.config import get_sample_data

COLUMNS = {"open_": "open", "high": "high", "low": "low", "close": "close", "volume": "volume"}
INDICATORS = sorted({name for names in ta.Category.values() for name in names})
# Not a function of one OHLCV frame: two-series math, signal helpers, a
# required benchmark or periods series, the ma() dispatcher.
NOT_OHLCV = {"add", "sub", "mult", "div", "long_run", "short_run", "tsignals", "xsignals", "beta", "correl", "mavp", "ma"}
# vp returns price bins, not one row per bar.
NOT_TIME_SERIES = {"vp"}
OHLCV_INDICATORS = sorted(set(INDICATORS) - NOT_OHLCV - NOT_TIME_SERIES)

# Elementwise math: an indicator only in the sense of being registered.
ELEMENTWISE = {"acos", "asin", "atan", "ceil", "cos", "cosh", "exp", "floor", "ln", "log10", "npabs", "npround"}
ELEMENTWISE |= {"sin", "sinh", "sqrt", "tan", "tanh", "todeg", "torad", "trunc"}
# Running totals: a bar's contribution stays in every later value.
CUMULATIVE = {"ad", "aobv", "asi", "nvi", "obv", "pvi", "pvt", "wad"}
# A fit over the entire series: one changed bar moves every value.
WHOLE_SERIES = {"tos_stdevall"}
# Recursions that still ring when the gap and interior-NaN contracts compare the tail:
# the factor on their rtol, at least 10x over the largest difference measured
# (Windows and Linux, Python 3.11 to 3.15, numba on and off).
SLOW_RECOVERY: dict[str, tuple[float, str]] = {
    # The factor covers the default delta; a narrower band rings longer (test_cycles.py states the decay for any delta).
    "swak_bp": (5, "a band-pass rings for hundreds of bars after a gap, the longer the narrower its band"),
}
# Non-causal by design at their defaults (see test_lookahead.py): a bar depends on later bars.
LOOKAHEAD = {"dpo", "ichimoku", "tos_stdevall"}
# Columns no price-transform contract (scale, shift) compares, with the reason;
# the rest of their indicator still is. Not a dependence on scale or level:
# moving the prices rounds a comparison that sits exactly on its threshold to
# the other side.
BOUNDARY_COLUMNS = {"CDL_HIGHWAVE": "flips 1-2 bars that sit exactly on its threshold; TA-Lib's CDLHIGHWAVE flips the same bars"}
# Boolean parameters candidate_calls() leaves alone: talib selects a different
# implementation altogether, and whether TA-Lib is installed varies by environment.
SKIP_BOOL_KWARGS = {"talib"}

REASON_PREFIXES = ("OPEN:", "KEPT:", "TALIB:")


def spy(bars: int | None = None) -> pd.DataFrame:
    """The last *bars* rows of SPY_D (all of it for None), as a copy the caller may change."""
    df = get_sample_data()
    return df if bars is None else df.iloc[-bars:].copy()


def inputs(name: str, df: pd.DataFrame) -> dict[str, Any]:
    """The keyword arguments that feed indicator *name* from *df*: the OHLCV columns its signature names,
    or, for an indicator in :data:`NOT_OHLCV`, inputs derived from them."""
    params = inspect.signature(getattr(ta, name)).parameters
    if name == "ma":
        return {"name": "ema", "source": df["close"]}
    if name == "mavp":
        return {"close": df["close"], "periods": pd.Series(10.0, index=df.index)}
    if name in ("beta", "correl"):
        return {"close": df["close"], "benchmark": df["open"]}
    if name in ("add", "sub", "mult", "div"):
        a, b = list(params)[:2]
        return {a: df["close"], b: df["open"]}
    if name in ("long_run", "short_run"):
        return {"fast": ta.ema(df["close"], 5), "slow": ta.ema(df["close"], 20)}
    if name == "tsignals":
        return {"trend": (df["close"] > ta.sma(df["close"], 20)).astype(int)}
    if name == "xsignals":
        return {"signal": ta.rsi(df["close"]), "xa": 70, "xb": 30}
    return {p: df[c] for p, c in COLUMNS.items() if p in params}


def call(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Run indicator *name* on :func:`inputs` from *df*; a Series comes back as a frame."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = getattr(ta, name)(**inputs(name, df))
    return result.to_frame() if isinstance(result, pd.Series) else result


def values(name: str, df: pd.DataFrame) -> np.ndarray:
    """:func:`call` as a float array, missing values as NaN."""
    return call(name, df).to_numpy(float, na_value=np.nan)


def boolean_kwargs(name: str) -> list[str]:
    """Names of the boolean parameters of indicator *name*."""
    func = getattr(ta, name, None)
    if func is None:
        return []
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return []

    found = []
    for parameter_name, parameter in signature.parameters.items():
        if parameter_name in SKIP_BOOL_KWARGS:
            continue
        annotation = plain_annotation(parameter.annotation)
        if annotation is inspect.Parameter.empty:
            continue
        optional_of = typing.get_args(annotation)
        if annotation is bool or (bool in optional_of and type(None) in optional_of):
            found.append(parameter_name)
    return found


def candidate_calls(name: str) -> list[dict]:
    """The default call plus each boolean keyword of *name* flipped on its own."""
    return [{}] + [{keyword: value} for keyword in boolean_kwargs(name) for value in (True, False)]


def declared(name: str) -> dict[str, Declared]:
    """The parameters and ``**kwargs`` options indicator *name* declares with a marker.
    Every sweep that scrapes the body for validation calls also reads these, so a
    parameter moved from the body into the signature stays in the sweep."""
    return declared_params(getattr(ta, name))


def kwargs_options(indicator: str | typing.Callable) -> frozenset[str]:
    """The options *indicator* (a name or the function) reads from ``**kwargs`` or hands on:
    the ones it declares with ``Options(...)`` and the ones ``_KWARGS_OPTIONS`` lists."""
    func = _find_indicator_func(indicator) if isinstance(indicator, str) else indicator
    if not callable(func):
        return frozenset()
    func = inspect.unwrap(func)
    return _kwargs_options(func, frozenset(p for p, d in declared_params(func).items() if d.in_kwargs))


def declared_bounds(name: str) -> set[str]:
    """Declared signature parameters with a lower bound (``Bound(gt=0)``, ``Bound(ge=0)``), the
    ones ``_pos_int``/``_pos_float`` checked in the body: a negative value is rejected."""
    return {p for p, d in declared(name).items() if not d.in_kwargs and isinstance(d.marker, Bound) and (d.marker.gt is not None or d.marker.ge is not None)}


def declared_kwargs_flags(name: str) -> set[str]:
    """True/False options *name* declares for ``**kwargs`` (``Options(lazybear=Flag(False))``)."""
    return {p for p, d in declared(name).items() if d.in_kwargs and isinstance(d.marker, Flag)}


def plain_annotation(annotation: Any) -> Any:
    """*annotation* without an ``Annotated`` marker: ``Annotated[int, Bound(gt=1)]`` gives ``int``."""
    return typing.get_args(annotation)[0] if typing.get_origin(annotation) is typing.Annotated else annotation


_DEFAULT_HELPERS = {"_pos_int", "_pos_float", "_number", "_bool_param", "_str_param"}


def _kwargs_read(node: ast.expr) -> str | None:
    """The key of ``kwargs.pop("key", ...)`` / ``kwargs.get("key", ...)``, else None."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("pop", "get")
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "kwargs"
        and node.args
        and isinstance(node.args[0], ast.Constant)
    ):
        return node.args[0].value
    return None


def code_defaults(source: str) -> dict:
    """{parameter: default} read from the validation calls in an indicator's *source*
    (``length = _pos_int(length, 10, "length")`` gives ``{"length": 10}``)."""
    found = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef):
            # a declared parameter: length: Annotated[int, Bound(gt=1)] = 10
            arguments = node.args.args + node.args.kwonlyargs
            defaults = [None] * (len(node.args.args) - len(node.args.defaults)) + node.args.defaults + node.args.kw_defaults
            for arg, default in zip(arguments, defaults):
                annotation = arg.annotation
                if default is not None and isinstance(annotation, ast.Subscript) and getattr(annotation.value, "id", None) == "Annotated":
                    value = ast.literal_eval(default)
                    if value is not None:  # None: computed (adx lensig = length)
                        found.setdefault(arg.arg, value)
            # declared **kwargs options: **kwargs: Annotated[Any, Options(lazybear=Flag(False))]
            kwarg = node.args.kwarg
            if kwarg is not None and isinstance(kwarg.annotation, ast.Subscript):
                for item in ast.walk(kwarg.annotation):
                    if isinstance(item, ast.Call) and getattr(item.func, "id", None) == "Options":
                        for keyword in item.keywords:
                            marker = keyword.value
                            given = [k.value for k in getattr(marker, "keywords", []) if k.arg == "default"]
                            if isinstance(marker, ast.Call) and (marker.args or given):
                                found.setdefault(keyword.arg, ast.literal_eval(given[0] if given else marker.args[0]))
            continue
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)):
            continue
        call = node.value
        name = call.func.id if isinstance(call.func, ast.Name) else getattr(call.func, "attr", None)
        if name in _DEFAULT_HELPERS and len(call.args) >= 2 and isinstance(call.args[0], ast.Name):
            try:
                found.setdefault(call.args[0].id, ast.literal_eval(call.args[1]))
            except ValueError:  # computed defaults (e.g. lensig defaults to length)
                pass
        elif name in _DEFAULT_HELPERS and len(call.args) >= 2 and _kwargs_read(call.args[0]):
            # an option read from **kwargs: _bool_param(kwargs.pop("adjust", None), False, "adjust")
            try:
                found.setdefault(_kwargs_read(call.args[0]), ast.literal_eval(call.args[1]))
            except ValueError:
                pass
        elif name == "get_drift" and call.args and isinstance(call.args[0], ast.Name):
            found.setdefault(call.args[0].id, 1)
    return found


def string_choices(name: str) -> dict[str, list[str] | None]:
    """{option: sorted choices} of every ``_str_param(..., choices=...)`` in indicator *name*'s module;
    ``None`` where the choices are computed (``choices=ma()``) rather than written out."""
    source = inspect.getsource(inspect.getmodule(inspect.unwrap(getattr(ta, name))))
    found: dict[str, list[str] | None] = {p: sorted(d.marker.choices) for p, d in declared(name).items() if isinstance(d.marker, OneOf)}
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_str_param" and node.args):
            continue
        choices = [keyword.value for keyword in node.keywords if keyword.arg == "choices"]
        option = node.args[0].id if isinstance(node.args[0], ast.Name) else _kwargs_read(node.args[0])
        if not choices or option is None:
            continue
        try:
            found[option] = sorted(ast.literal_eval(choices[0]))
        except ValueError:
            found[option] = None
    return found


def _xfail(reason: str) -> pytest.MarkDecorator:
    if not reason.startswith(REASON_PREFIXES):
        raise ValueError(f"a known-exception reason must start with one of {REASON_PREFIXES}, got {reason!r}")
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)


def params(
    rows: Iterable[tuple],
    known: Mapping[Hashable, str],
    *,
    key: Callable[[tuple], Hashable] = lambda row: row,
    id: Callable[[tuple], str] = lambda row: "-".join(map(str, row)),
) -> list[Any]:
    """One ``pytest.param`` per row; a row whose key is in *known* is a strict xfail with its reason."""
    out = []
    for row in rows:
        reason = known.get(key(row))
        out.append(pytest.param(*row, marks=[_xfail(reason)] if reason else [], id=id(row)))
    return out


def pin(request: pytest.FixtureRequest, known: Mapping[Hashable, str], key: Hashable) -> None:
    """:func:`params` for a test whose parameters are built elsewhere: mark this run when *key* is known.

    A reason without a valid prefix raises here, when the test runs, not at collection as with :func:`params`.
    """
    reason = known.get(key)
    if reason:
        request.applymarker(_xfail(reason))
