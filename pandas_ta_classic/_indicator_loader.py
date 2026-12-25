"""Lazy indicator function loader and AnalysisIndicators wrapper factory."""

import functools
import importlib
import inspect
from collections.abc import Callable
from typing import Any

from pandas_ta_classic._meta import _MATH_ALIASES, Category
from pandas_ta_classic.utils._core import declared_options
from pandas_ta_classic.utils._keywords import accepted_keywords

# Maps function param name → DataFrame column key
_COLUMN_PARAM_TO_COL_KEY: dict[str, str] = {
    "close": "close",
    "high": "high",
    "low": "low",
    "open_": "open",  # param 'open_' reads column 'open'
    "volume": "volume",
}

# Extended column params with multi-alias pop logic: {param_name: (aliases_to_pop, default_col)}
_SERIES_COLUMN_PARAMS: dict[str, tuple] = {
    "series_a": (("a", "series_a"), "close"),
    "series_b": (("b", "series_b"), "close"),
    "source": (("source",), "close"),
}

_ALWAYS_FETCH: frozenset[str] = frozenset({"close", "high", "low", "volume"})

# The keywords of df.ta itself, read by AnalysisIndicators._post_process; the
# indicator never sees them.
_ACCESSOR_KEYWORDS: frozenset[str] = frozenset({"append", "col_names", "col_numbers", "delimiter", "prefix", "suffix", "verbose"})

# Every kwarg key a caller can use to point an indicator at a column, and the
# column names used when no such kwarg is given.  Derived from the maps above
# so that adding a column param keeps AnalysisIndicators._worker_columns()
# (which decides what reaches a Multiprocessing worker) correct.
_COLUMN_KWARG_KEYS: frozenset[str] = frozenset(_COLUMN_PARAM_TO_COL_KEY.values()).union(*(aliases for aliases, _ in _SERIES_COLUMN_PARAMS.values()))
_DEFAULT_COLUMN_NAMES: frozenset[str] = frozenset(_COLUMN_PARAM_TO_COL_KEY.values()) | frozenset(
    default for _, default in _SERIES_COLUMN_PARAMS.values()
)

# Reverse lookup: indicator name → category name (built once at import)
_INDICATOR_TO_CATEGORY: dict[str, str] = {ind: cat for cat, indicators in Category.items() for ind in indicators}
_INDICATOR_TO_CATEGORY.update({alias: "math" for alias in _MATH_ALIASES})


def _find_indicator_func(name: str) -> Callable | None:
    """Lazy-import and return the indicator function, or None if unknown."""
    cat = _INDICATOR_TO_CATEGORY.get(name)
    if cat is None:
        return None
    canonical = _MATH_ALIASES.get(name, name)
    mod = importlib.import_module(f"pandas_ta_classic.{cat}.{canonical}")
    func = getattr(mod, canonical, None)
    if func is None:
        raise AttributeError(f"module 'pandas_ta_classic.{cat}.{canonical}' has no attribute '{canonical}'")
    return func


def _accessor_keywords(func: Callable, kwargs: dict[str, Any]) -> frozenset[str] | None:
    """Every keyword df.ta.<func> accepts when called with *kwargs*.

    The indicator's own keywords, with each Series parameter replaced by the
    keys that name its column, plus df.ta's own. None for a custom indicator
    that takes ``**kwargs``: its own code decides.
    """
    accepted = accepted_keywords(func, kwargs, declared_options(func))
    if accepted is None:
        return None
    columns = {_COLUMN_PARAM_TO_COL_KEY[name] for name in accepted & _COLUMN_PARAM_TO_COL_KEY.keys()}
    columns.update(alias for name in accepted & _SERIES_COLUMN_PARAMS.keys() for alias in _SERIES_COLUMN_PARAMS[name][0])
    return (accepted - _COLUMN_PARAM_TO_COL_KEY.keys() - _SERIES_COLUMN_PARAMS.keys()) | columns | _ACCESSOR_KEYWORDS


def _make_ta_wrapper(func: Callable) -> Callable:
    """
    Build a bound-method wrapper for *func* suitable for AnalysisIndicators.

    Column params (close, high, low, open_, volume) are extracted from the
    host DataFrame via self._get_column; all other params flow through as
    positional *args (mapped to their non-column parameter names) or **kwargs.
    """
    sig = inspect.signature(func)
    # A column param is "required" (always fetched from the DataFrame) when:
    #   - it has no default value in the function signature, OR
    #   - it is one of the primary OHLCV columns (close, high, low, volume).
    # open_ is optional: only fetched when (a) it has no default (required by
    # the function) or (b) the caller explicitly passes open=<col> in kwargs.
    col_params_required = [
        p for p in sig.parameters if p in _COLUMN_PARAM_TO_COL_KEY and (p in _ALWAYS_FETCH or sig.parameters[p].default is inspect.Parameter.empty)
    ]
    col_params_optional = [
        p
        for p in sig.parameters
        if p in _COLUMN_PARAM_TO_COL_KEY and p not in _ALWAYS_FETCH and sig.parameters[p].default is not inspect.Parameter.empty
    ]
    # Ordered list of non-column positional/keyword parameters (for *args binding)
    non_col_positional = [
        pname
        for pname, param in sig.parameters.items()
        if pname not in _COLUMN_PARAM_TO_COL_KEY
        and pname not in _SERIES_COLUMN_PARAMS
        and param.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.POSITIONAL_ONLY,
        )
    ]

    # Series column params present in this function's signature
    series_col_params = [p for p in sig.parameters if p in _SERIES_COLUMN_PARAMS]

    @functools.wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        call_kwargs: dict[str, Any] = {}
        # Map positional args to their non-column parameter names. TypeError, as
        # for the direct call: a surplus positional used to be dropped without a
        # word (df.ta.macd(12, 26, 9, False, 0, 7) ignored the 7), and a value
        # given twice was reported by the inner function under its module path.
        if len(args) > len(non_col_positional):
            accepted = f"at most {len(non_col_positional)} ({', '.join(non_col_positional)})" if non_col_positional else "no"
            raise TypeError(f"df.ta.{func.__name__}() takes {accepted} positional arguments but {len(args)} were given")
        for pname, arg in zip(non_col_positional, args):
            if pname in kwargs:
                raise TypeError(f"df.ta.{func.__name__}() got multiple values for argument {pname!r}")
            call_kwargs[pname] = arg
        # Always extract required column values from DataFrame
        for param_name in col_params_required:
            col_key = _COLUMN_PARAM_TO_COL_KEY[param_name]
            explicit = col_key in kwargs
            col_val = kwargs.pop(col_key) if explicit else self._default_column(col_key)
            if col_val is None:
                raise ValueError(f"'{col_key}' cannot be None; pass a Series or column name string")
            optional = sig.parameters[param_name].default is not inspect.Parameter.empty
            if optional and not explicit and isinstance(col_val, str) and self._matching_column(col_val) is None:
                continue  # an optional input (cpr's volume) the frame does not have
            call_kwargs[param_name] = self._get_column(col_val)
        # Extract optional column values only when explicitly requested by user
        for param_name in col_params_optional:
            col_key = _COLUMN_PARAM_TO_COL_KEY[param_name]
            if col_key in kwargs:
                col_val = kwargs.pop(col_key)
                call_kwargs[param_name] = self._get_column(col_val)
        # Handle series_a / series_b: pop aliases in order, fallback to default column
        for param_name in series_col_params:
            aliases, default_col = _SERIES_COLUMN_PARAMS[param_name]
            given = next((alias for alias in aliases if alias in kwargs), None)
            col_val = kwargs.pop(given) if given is not None else self._default_column(default_col)
            # Clean up any remaining aliases that weren't used
            for alias in aliases:
                kwargs.pop(alias, None)
            call_kwargs[param_name] = self._get_column(col_val)
        # A required non-column argument the caller did not give used to be
        # filled with None, so df.ta.long_run() / short_run() / tsignals() /
        # xsignals() returned None with nothing to say which argument was
        # missing -- the frame cannot supply fast/slow, trend or signal/xa/xb.
        # mavp already raised for its 'periods'; now they all do.
        missing = [
            pname
            for pname, param in sig.parameters.items()
            if pname not in _COLUMN_PARAM_TO_COL_KEY
            and pname not in _SERIES_COLUMN_PARAMS
            and pname not in call_kwargs
            and pname not in kwargs
            and param.default is inspect.Parameter.empty
            and param.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.POSITIONAL_ONLY,
            )
        ]
        if missing:
            named = ", ".join(repr(name) for name in missing)
            # ValueError, not TypeError: every other argument error in the
            # package is a ValueError, and mavp already raised one for its
            # missing 'periods'.
            raise ValueError(
                f"df.ta.{func.__name__}() requires {named}; {'it has' if len(missing) == 1 else 'they have'} no default and the DataFrame cannot supply "
                f"{'it' if len(missing) == 1 else 'them'}"
            )
        result = func(**call_kwargs, **{key: value for key, value in kwargs.items() if key not in _ACCESSOR_KEYWORDS})
        return self._post_process(result, **kwargs)

    # Rewrite __signature__: drop col params (they come from the DataFrame),
    # prepend 'self', keep everything else (length, offset, **kwargs, etc.)
    new_params = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    for pname, param in sig.parameters.items():
        if pname not in _COLUMN_PARAM_TO_COL_KEY and pname not in _SERIES_COLUMN_PARAMS:
            new_params.append(param)
    wrapper.__signature__ = sig.replace(parameters=new_params)
    return wrapper
