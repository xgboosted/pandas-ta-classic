Testing
=======

**Pandas TA Classic** uses a multi-layered testing strategy to ensure
indicator correctness, robustness, and reliability.

The test modules are grouped in ``tests/`` by the question they answer:
``indicators/`` (what each indicator computes), ``contracts/`` (registry-wide
contracts; the package's ``__init__.py`` is their shared harness),
``oracle/`` (comparisons with an independent implementation),
``snapshots/`` (frozen outputs of the package itself), ``api/`` (the ``df.ta``
accessor, strategies, custom indicators), ``utils/`` and ``meta/`` (docs,
changelog, docstrings, packaging, the test helpers).

.. contents::
   :local:
   :depth: 1


Unit Tests
----------

**Why:** Verify individual indicators produce correct values for known inputs.

**Files:** ``test_candle.py``, ``test_cycles.py``,
``test_momentum.py``, ``test_overlap.py``, ``test_statistics.py``,
``test_trend.py``, ``test_volatility.py``,
``test_volume.py``, ``test_math.py``.

What an indicator computes, mostly on ``SPY_D.csv``: its definition, its edge
cases and the bugs it had. The column names are in ``test_column_names.py``
(below); ``offset``, ``fillna``, a missing input and the name of a changed
parameter are checked registry-wide by the contracts below.

**Run:** ``python -m pytest tests/indicators/test_momentum.py -v``


Column Names and Extension API Tests
------------------------------------

**Why:** A column name is public API, and every indicator must work through
the ``df.ta`` DataFrame accessor with ``append=True``.

**Files:** ``test_column_names.py`` holds one hardcoded table,
``EXPECTED_COLUMNS``: the name and columns of each indicator's default call
and of the options that change them or that another test calls with. Each row is checked for the function and
for ``df.ta``, which must append exactly those columns; a new indicator fails
``test_every_indicator_has_a_row`` until it has one. ``test_accessor_cycles.py``,
``test_accessor_momentum.py``, ``test_accessor_overlap.py``,
``test_accessor_performance.py``, ``test_accessor_statistics.py``,
``test_accessor_trend.py``, ``test_accessor_volatility.py`` and
``test_accessor_volume.py`` keep each category's ``TestExt<Category>Deeper``
class, which checks that the appended column has valid rows and a finite last
value (base class ``AccessorValueCase`` in ``tests/assertions.py``).

**Run:** ``python -m pytest tests/api/test_column_names.py -v``


Accessor API Tests
------------------

**Why:** Validate DataFrame accessor metadata and utilities: ``prefix``/``suffix``
naming, ``indicators()`` discovery, and time range filtering.
``test_accessor_conformance.py`` calls every registered indicator through
``df.ta``: each returns a Series or DataFrame, and one whose required input the
frame cannot supply (a benchmark, a ``fast``/``slow`` pair, a trend) raises.

**Files:** ``test_accessor_api.py``, ``test_accessor_conformance.py``,
``test_lazy_loading.py`` (lazy loading of the
category subpackages and of top-level indicator names).

**Run:** ``python -m pytest tests/api/test_accessor_api.py -v``


Oracle / Comparison Tests
-------------------------

**Why:** Compare native (``talib=False``) implementations against
TA-Lib (C library) and tulipy outputs to catch numerical divergence.
``test_oracle_registry.py`` and ``test_talib_parameters.py`` need ``ta-lib``
installed and skip without it;
``test_oracle_tulipy.py`` compares against tulipy values frozen in
``tests/fixtures/tulipy_oracle.json``, so tulipy itself is not needed.
No oracle test lets ``talib=True`` reach TA-Lib: that would compare TA-Lib
with itself. (``test_oracle_registry.py`` passes it once, for ``cmo``, together
with a ``scalar`` TA-Lib cannot express, which keeps the call native.)

``test_oracle_registry.py`` compares every indicator and candle pattern with a
TA-Lib counterpart from one table, on the last 400 bars of ``SPY_D``, on all
5241 of them (where a recursion would drift), and on frames that plant the
data problems met so far: a fully flat series, a flat block, ``high == low``
with a moving close, scattered flat and bodiless bars, malformed OHLC,
zero-volume sessions, prices scaled by ``1e-6`` and ``1e6``, a flash spike and
crash, very large volume, and 37 missing bars at the start. It compares the
NaN mask as well as the values, from the first bar both sides hold a value, so
native giving up where TA-Lib answers is a failure rather than a bar dropped by
``dropna()``, and ``test_warmup_matches_talib`` requires the first value on
TA-Lib's bar, with TA-Lib's own conventions listed in ``WARMUP_DIFFERENCES``.
An indicator listed with TA-Lib in ``indicator_support_matrix.rst`` must have
a case in the table or a reason in ``NO_ORACLE``; known differences are strict
xfails in ``KNOWN_DIFFERENCES``. ``VARIANTS`` adds the other paths TA-Lib
expresses too (``apo``/``ppo`` with ``mamode="ema"``, ``stochrsi``'s default
``k=3``, ``sarext``'s options).

``test_talib_candle_tapes.py`` compares every candle pattern with the bars
TA-Lib's own ``test_candlestick.c`` builds for it: bars on which the pattern
fires and, for each of its conditions, bars on which only that condition is
false, so a threshold or bar offset that market data never puts to the test
is checked. The bars and TA-Lib's output are frozen in
``tests/fixtures/talib_candle_tapes.json`` (``generate_talib_candle_tapes.py``
says how to rebuild them from a TA-Lib release), so TA-Lib is not needed.

For indicators neither library covers, ``test_reference_ports.py`` compares
against independent ports of the cited definitions (see *Reference ports*
below). ``test_talib_parameters.py`` checks that ``talib=True`` honours every
parameter: a call with a value TA-Lib cannot express (``scalar``, ``drift``,
``mamode``, ``ddof``, ``min_periods``, ``uo``'s weights, an optional price
input, an option read from ``**kwargs`` or handed on to another function)
runs natively and equals ``talib=False`` value for value. It also checks that
both paths publish each column's first value on the same bar, with TA-Lib's
by-design exceptions listed with their reason.

**Files:** ``test_oracle_registry.py``, ``test_oracle_tulipy.py``,
``test_talib_candle_tapes.py``, ``test_reference_ports.py``,
``test_talib_parameters.py``.

**Run:** ``python -m pytest tests/oracle/test_oracle_registry.py -v``


Value Invariants
----------------

**Why:** Properties an indicator's values have on SPY_D whatever their exact
numbers (the snapshot tests below compare those): every registered
indicator's default call, each boolean option flipped and each optional price
input left out has a value on the last bar (gaps by design are listed in
``LAST_BAR_GAPS`` with their reason), an oscillator stays in its range, a
deviation is never negative, a flag is 0 or 1, ``hl2`` lies between the low
and the high, and ``ma()`` returns what each moving average it dispatches to
returns.

**Files:** ``test_value_invariants.py``.

**Run:** ``python -m pytest tests/indicators/test_value_invariants.py -v``


Regression Tests
----------------

**Why:** Prevent reintroduction of known bugs and catch silent value drift.

- ``test_snapshots.py`` — Spot-checks all 223 tracked indicators at 25 fixed
  indices spanning 50 to 5240 (the final bar) against stored snapshot data.
  Test methods are generated from ``regression_snapshots.json`` itself, so the
  asserted set cannot drift from the stored set.
- A fixed defect is pinned by a test in the module of the indicator, contract
  or helper it concerns (for example ``TestWilderSeeding`` in
  ``indicators/test_overlap.py``), not in a module of its own.
- ``test_golden_values.py`` — Golden fixture tests: checks last non-NaN
  values and per-column NaN counts against snapshots in ``tests/fixtures/``.

**Run:** ``python -m pytest tests/snapshots/test_snapshots.py -v``


Edge-Case Tests
---------------

**Why:** Verify indicators don't crash on degenerate inputs.

- ``test_edge_cases.py`` — a constant price (every moving average equals it,
  a difference or deviation reads 0, a constant range gives that ATR), the bar
  of the first value written out per indicator in a table, inputs of mismatched
  lengths, and the exact minimum length of a window giving one value. All-NaN
  input, short input and an infinite value are the contracts' (below).
- ``test_lookahead.py`` — for every registered indicator, at its defaults
  and with each boolean option flipped, the first ``K`` bars read the same
  over ``K`` bars as over the whole series, on data that plants flat and
  other pathological bars after the last cut point. The calls that look
  forward on purpose (centred ``dpo``, the Ichimoku spans,
  ``cpr(virgin_cpr=True)``, ``tos_stdevall``, ``vp``) are strict xfails;
  ``lookahead=False`` turns the first three causal, and ``tos_stdevall`` and
  ``vp``, which have no causal mode, raise ``ValueError`` for it.
- ``test_short_input_contract.py`` — for every registered indicator, input
  shorter than its window returns an all-NaN result indexed like the input
  and shaped like a normal one (it returned ``None`` before 0.9.0), and logs a
  warning; an indicator with no window, or a window the input fits, returns
  values. A required Series passed as ``None`` raises ``ValueError`` naming
  it; no indicator returns ``None``.
- ``test_leading_nan_contract.py`` — for every registered indicator, a
  leading NaN run (chained input) leaves the result on the real bars
  unchanged, the padded bars themselves read NaN, and an all-NaN input reads
  NaN throughout. Candle patterns, which read 0 there as TA-Lib's do, are
  pinned as decided, and on the padded bars so is ``ichimoku``'s
  forward-looking Chikou span (``ICS_*``, dropped by ``lookahead=False``).
- ``test_interior_nan_contract.py`` — for every registered indicator, one
  missing bar inside the series recovers, or differs persistently only for
  cumulative indicators and whole-series fits (see "Missing Values" in the
  indicator reference).
- ``test_warmup_contract.py`` — for every registered indicator, no column
  holds a value before its own warm-up, bar-describing flag columns are
  NaN wherever the continuous columns of the same result are, and the first
  values differ between five unrelated random price paths, so a recursion's
  seed or a placeholder (a fixed 0.0 or 50.0) is never published as a result.
- ``test_nullable_input_contract.py`` — for every registered indicator,
  nullable ``Float64`` / ``Int64`` input gives the same result, dtype
  included, as the same data in float64, with ``pd.NA`` read as NaN; so do the
  indicators that take derived series and, where pyarrow is installed,
  ``double[pyarrow]`` / ``int64[pyarrow]`` input. ``float32``, unsigned and
  32-bit integer input gives the float64 result too.
- ``test_degenerate_input.py`` — for every registered indicator, a flat
  series, a flat block, bars with no range, malformed OHLC and zero-volume
  sessions give no all-NaN column, no infinity, no output inflated beyond the
  control frame, no NaN bleeding past the degenerate part and no
  epsilon-scale value; an infinite close or volume raises nowhere.
- ``test_data_gaps_contract.py`` — for every registered indicator, a missing
  whole bar, a five-bar outage, a bar missing only its volume or only its
  range, and a missing newest bar leave earlier bars untouched and are
  forgotten once they leave every window; the same bars under a gappy
  calendar give the same numbers unless the indicator anchors to the calendar.
- ``test_scale_contract.py`` — for every registered indicator, prices scaled
  by ``1e-6`` and ``1e6`` leave each column unchanged or scale it by ``k`` or
  ``k**2``; an absolute constant hidden in a formula breaks this.
- ``test_shift_contract.py`` — for every registered indicator, prices moved
  by a constant (staying positive, crossing zero, all negative) leave each
  column unchanged or move it by the same constant, so the indicator works
  on negative prices; indicators relative to the price level by definition
  (percent changes, log returns, ratios to the close) are listed with the
  reason.
- ``test_index_contract.py`` — for every registered indicator, the result
  keeps the input's length and index, ``offset`` is a plain shift of every
  column, ``fillna`` reaches every column, a repeated index label gives the
  same values as a unique index (with and without a leading NaN run), and
  ``result.category`` names the category the indicator is registered under.
  The ``offset`` and ``fillna`` checks run on every option path: each
  choice of a string option (each ``mamode``), ``talib=True`` and each
  boolean option.
- ``test_int_parameter_contract.py`` — for every registered indicator, each
  whole-number parameter and option (``min_periods`` from ``**kwargs`` too)
  set to 0, 1, 2, 3 and 5 is either rejected by a ``ValueError``, or, compared
  with the call without it, leaves values in every column, opens no gap in a
  gap-free column, adds no infinity, raises nothing else and warns no
  ``RuntimeWarning``. Each value is tried on the default call and on every
  option path: each flag flipped and each choice of a string option
  (``mamode="linreg"``, ...), from the signature or ``**kwargs``.
- ``test_option_effect_contract.py`` — for every registered indicator, each
  MA choice changes every column it smooths, and each boolean parameter
  changes the values or the column names when flipped, so an option that is
  accepted but never read fails.
- ``test_parameter_validation.py`` — besides rejecting invalid values, every
  numeric default of every registered indicator is passed explicitly, as an
  int and as a float, and must name the output as the default call does.
  Every parameter and every option an indicator reads or hands on (its MA
  options for each ``mamode`` included), set to an invalid value, raises an
  error that names the indicator the user called, not the inner function
  the value was handed to; an error for an int parameter of 0 or 1 names
  that parameter, also where the window reaches ``ma(mamode, ...)`` and the
  chosen MA (``hma``, ``linreg``) needs it above 1; and every
  ``*min_periods`` option above its ``length`` raises naming the indicator.
- ``test_parameter_name_contract.py`` — for every registered indicator, each
  parameter that changes the values, set off its default, changes the column
  names too, so two such calls never share a column; the parameters left out
  of names on purpose (``scalar``, ``drift``, ``asint``, ...) are skips with
  the reason.
- ``test_keyword_table.py`` — every registered indicator raises
  ``TypeError`` for a keyword it does not accept, and the table of accepted
  keywords in ``pandas_ta_classic/utils/_keywords.py`` matches what each
  indicator reads from ``**kwargs`` or hands on; ``df.ta``, ``Strategy``
  entries and ``strategy()`` are covered too.
- ``test_string_options.py`` — every ``str`` parameter of every registered
  indicator, set to an unknown value, raises ``ValueError`` naming the
  indicator and the parameter, not an inner function such as ``ma()``;
  ``downside_deviation()`` and ``volatility()`` name themselves for an
  unknown ``tf``.
- ``test_declared_params.py`` — the parameters declared in a signature
  (``Annotated[int, Bound(gt=1)] = 10``) are seen by every sweep that reads
  defaults and choices; each int parameter of each ``mamode`` indicator, set
  to the smallest value ``hma`` or ``linreg`` rejects, raises naming that
  parameter; ``ta.defaults()`` reports the declaration; each declared
  ``Bound`` accepts the value just inside it and rejects the value just
  outside it, so a body check stricter than the declaration fails. An option
  declared with ``Options(...)`` is validated and resolved before the body reads it,
  an explicit ``None`` for every declared parameter gives the default call's
  result, a ``default_from`` that cannot resolve or a declaration left as a
  string annotation fails when the indicator is defined, and ``OneOf``
  choices keep their order across processes.

The data-problem modules keep their known exceptions in a table of strict xfails with the
reason, so an entry that starts passing fails until it is removed.
``tests/contracts/__init__.py`` holds what they share: the last ``bars`` rows of
``SPY_D`` (``spy(bars)``, read through ``tests/config.py``'s
``get_sample_data()``, the one loader every test and fixture generator uses),
the registry (every indicator, the OHLCV ones), the call that
feeds them and its keyword variants (``candidate_calls()``), the groups several
contracts exempt for the same reason (elementwise math, running totals,
whole-series fits, non-causal indicators), and ``params()`` / ``pin()``, which
turn an exception table into strict xfails. A
reason starts with ``OPEN:`` (a defect to fix), ``KEPT:`` (decided behaviour)
or ``TALIB:`` (TA-Lib's difference, not ours); any other reason fails:
``params()`` at collection, ``pin()`` when the test runs.

**Run:** ``python -m pytest tests/indicators/test_edge_cases.py -v``


API Consistency Map
-------------------

**Why:** Keep an up-to-date list of where the public API is not uniform.

``test_api_consistency.py`` asks registry-wide questions of the API: one table
per question (output dtype, flag encoding, float32 input, all-NaN input,
duplicate or unsorted index, column-name style, explicit defaults, signature
defaults, docstrings, accessor vs function, parameter names, percent vs
fraction, shared column names, names shadowing builtins, pandas or the stdlib),
each listing the indicators that answer differently from the majority. A new
deviation fails until it is added to its table, and a fixed one fails until
its row is removed, so the tables are an up-to-date map of where the API is
not uniform.

Each table carries a status: ``OPEN:`` for a defect or an undecided question,
``KEPT:`` for a decided exception; single rows can override their table's
status, and a failure names the status of every row it reports.

**Run:** ``python -m pytest tests/contracts/test_api_consistency.py -v``


Fluent API Tests
----------------

**Why:** Validate the ``df.ta.chain()`` fluent programming API.

**Files:** ``test_fluent_chaining.py`` — Chained indicator calls,
auto-append behaviour, ``unchain()``.

**Run:** ``python -m pytest tests/api/test_fluent_chaining.py -v``


Strategy Tests
--------------

**Why:** Confirm the ``Strategy`` class executes correctly, including
serial and parallel execution, and chained Custom Strategies, which run in
ordered stages so the result does not depend on the core count.

``test_strategy_execution.py`` runs the same strategies serially and on an
executor and requires identical frames, and checks the ordered stages and the
argument checks of ``strategy()``.

**Files:** ``test_strategy.py`` (part of the main suite),
``test_strategy_execution.py``.

**Run:** ``python -m pytest tests/api/test_strategy.py tests/api/test_strategy_execution.py -v``


Custom / Plugin Tests
---------------------

**Why:** Verify the custom indicator registration system.

**Files:** ``test_custom.py`` — ``custom.bind()``, ``import_dir()``,
module loading, and custom indicator discovery. Both refuse a name the
package already has, so a custom indicator never replaces a built-in one.
``import_dir()`` is all or
nothing: a Hypothesis property checks that one refused file leaves
``pandas_ta_classic``, ``Category``, ``sys.path`` and ``sys.modules`` as they
were.

**Run:** ``python -m pytest tests/api/test_custom.py -v``


Property-Based Tests
--------------------

**Why:** Randomized input testing using `Hypothesis
<https://hypothesis.readthedocs.io/>`_ to discover edge cases that
deterministic tests miss — overflow conditions, NaN propagation bugs,
boundary violations.

**Files:** ``test_property_based.py`` for the indicators; the properties of
a utility live with its other tests in ``utils/test_utils_<module>.py``
(classes ending in ``Properties``). The shared strategies are in
``tests/strategies.py``.

**What's tested:**

* **Output invariants** — Type correctness, length preservation, naming.
* **Mathematical invariants** — Bollinger Band ordering, ATR/STDEV
  non-negativity, MOM/ROC relationship.
* **Core utilities** — ``verify_series``, ``apply_offset``, ``apply_fill``
  (in ``utils/test_utils_core.py``).
* **NaN propagation** — All-NaN input → all-NaN output, no crash.
* **Idempotence** — Same args twice → identical result.
* **Category discovery** — Dynamic discovery stays consistent.
* **Boundedness** — RSI, stochastic oscillator within expected ranges
  (where input assumptions hold).

**Strategies used:**

* Random walks — Cumulative sum of normal increments.
* OHLCV DataFrames — Derived OHLC with high ≥ low, close ∈ [low, high].
* Constant series — Degenerate arithmetic testing.
* Controlled NaN injection — Finite floats with proportionally sampled NaN.

**Run:**

.. code-block:: bash

   python -m pytest tests/indicators/test_property_based.py -v
   python -m pytest tests/indicators/test_property_based.py -v --hypothesis-show-statistics
   python -m pytest tests/indicators/test_property_based.py -v --hypothesis-profile=ci
   python -m pytest tests/utils -v -k Properties   # the utilities' properties

**Adding property tests for a new indicator:**

.. code-block:: python

   import hypothesis.strategies as st
   from hypothesis import assume, given, settings

   from tests.strategies import price_series

   @given(price_series(min_size=30, max_size=200), st.integers(min_value=2, max_value=20))
   @settings(max_examples=100)
   def test_my_indicator_output_invariant(s, length):
       assume(len(s) >= length + 2)
       result = ta.my_indicator(s, length=length)
       assert isinstance(result, pd.Series)
       assert len(result) == len(s)
       assert str(length) in result.name


JIT Parity Tests
----------------

**Why:** ``@njit`` kernels run compiled when numba is installed and as plain
Python otherwise, so users with the ``performance`` extra run different code.
``test_numba_parity.py`` compares every indicator and candle pattern between
the two paths (1e-12 relative). It skips without numba; the CI job
``testing-numba`` installs it.

**Run:** ``python -m pytest tests/indicators/test_numba_parity.py -v``


Utility Tests
-------------

**Files:** one module per ``pandas_ta_classic/utils`` module:
``test_utils_core.py`` (``verify_series``, ``apply_offset``, ``apply_fill``,
parameter validation), ``test_utils_math.py`` (combinatorics, weights, linear
regression, rolling moments), ``test_utils_signals.py`` (above/below, cross),
``test_utils_time.py`` (time ranges, time zones), ``test_utils_metrics.py``
(Sharpe ratio, drawdown, CAGR, Jensen's alpha), ``test_utils_njit.py`` (``fma``).

**Run:** ``python -m pytest tests/utils -v``


Repository Guards
-----------------

**Why:** Keep the rules in ``AGENTS.md`` true across the whole repository, not
only in the code a PR touches.

- ``test_no_fallbacks.py`` — each place that used to substitute a value, return
  ``None`` or hide an error now raises (rule 1).
- ``test_docstring_defaults.py`` — every ``Default:`` in an indicator docstring
  equals the default the code applies (rule 8).
- ``test_docstring_params.py`` — every parameter a docstring documents is one
  the indicator reads.
- ``test_no_invisible_characters.py`` — no tracked file holds an invisible or
  confusable character that a diff or a grep would not show.
- ``test_python_support_docs.py`` — the supported Python range in the docs and
  ``requires-python`` match ``LATEST_PYTHON_VERSION`` in CI (rule 9).
- ``test_docs_facts.py`` — every indicator, pattern, category and TA-Lib count,
  every dependency floor and the list of contract tests that the tracked docs
  state match the registry and ``pyproject.toml`` (rule 9).
- ``test_changelog.py`` — each fragment in ``changelog.d/`` has a valid name, at
  most 1,000 characters and the **BREAKING** form, and ``CHANGELOG.md`` keeps the
  marker towncrier inserts after.
- ``test_packaging.py`` — the package ships the PEP 561 ``py.typed`` marker next
  to ``core.pyi``, so a consumer's mypy reads the stub.
- ``test_mutate_tool.py`` — ``tools/mutate.py`` mutates code, not annotations,
  messages or asserts, and resumes and records its runs correctly.

**Run:** ``python -m pytest tests/contracts/test_no_fallbacks.py tests/meta/test_changelog.py -v``


Mutation Testing
----------------

**Why:** Coverage says a line ran, not that a test would notice if it were
wrong. ``tools/mutate.py`` changes one operator or constant at a time (``<`` to
``<=``, ``+`` to ``-``, ``and`` to ``or``, ``14`` to ``15``, ``True`` to
``False``) and runs the tests that cover that line. A mutant no test fails on
(a *survivor*) is a gap in the tests, or an equivalent mutant that cannot change
any result (``x[x < 0] = 0`` to ``x[x <= 0] = 0``); read each one before writing
a test for it.

The first run builds a coverage map with one context per test (the whole suite
once, with ``NUMBA_DISABLE_JIT=1``); later runs reuse it until a file under
``pandas_ta_classic/`` or ``tests/`` changes. The whole package is about 9,000
mutants and takes hours, so run it on the files a change touches. It is not
part of CI.

**Run:**

.. code-block:: bash

   pip install -e ".[test,mutation]"
   python tools/mutate.py pandas_ta_classic/momentum/rsi.py   # one module
   python tools/mutate.py pandas_ta_classic/candles            # a category
   python tools/mutate.py --report                             # survivors of the last run

Results are appended to ``results.jsonl`` in the work directory (``--workdir``,
default ``pandas-ta-mutation`` in the system temp directory), so an interrupted
run resumes. A file edited since its mutants ran is run again, and so is every
mutant no test killed once the package or the tests change. One run at a time
uses a work directory.


Running All Tests
-----------------

.. code-block:: bash

   # Full test suite (primary — matches CI)
   python -m pytest tests/ -v

   # Same, via make
   make test-all

   # Regenerate fixture JSONs (requires TA-Lib; only after an intentional
   # algorithm change — review the diff before committing)
   make fixtures

   # With coverage
   python -m pytest --cov=pandas_ta_classic --cov-report=html tests/

**Warnings are errors.** ``[tool.pytest.ini_options] filterwarnings`` in
``pyproject.toml`` turns any ``UserWarning``, ``DeprecationWarning``, ``FutureWarning`` or
``RuntimeWarning`` raised from ``pandas_ta_classic`` into a test failure. The
package ships no deprecation warnings (a removal raises at once), and a
deprecated pandas or numpy call made from the
package (such as pandas 3's ``Pandas4Warning``) fails CI instead of reaching
users. A ``RuntimeWarning`` (a 0/0 or an overflow) means a case the formula
cannot compute: a parameter that causes it is rejected at the boundary, and a
data case (a flat window) is handled under a local ``np.errstate``. A test
that expects a warning asserts it with ``pytest.warns``.


Fixture Files
-------------

``tests/fixtures/expected_values.json`` and
``tests/fixtures/regression_snapshots.json`` are **frozen** golden files.
They are the source of truth and are never rewritten by a test run.
Regeneration is a deliberate, reviewed step, performed only when an
indicator algorithm changed on purpose:

.. code-block:: bash

   python -m tests.fixtures.generate_fixtures
   python -m tests.fixtures.generate_regression_snapshots

Both scripts can also be invoked directly (``python tests/fixtures/generate_*.py``)
and require the project root to be on ``sys.path``.  Always review
``git diff tests/fixtures/`` before committing the result.

Why they must stay frozen
~~~~~~~~~~~~~~~~~~~~~~~~~

The golden files exist to provide two properties, and regenerating them
during a test run destroys both:

*Detecting development errors.*  If the test run rewrites the expectation
from the code under test, a bug simply becomes the new expectation and the
test passes.  This is not hypothetical — with regeneration enabled, changing
the kurtosis excess-adjustment constant from ``3.0`` to ``2.9`` (a ~5 %
error) still passed ``test_snapshots.py``, and a 7 % error injected into
``psl`` passed every fixture test, because both JSON files were silently
rewritten first.

*Independence from dependency versions.*  ``expected_values.json`` derives
166 of its 223 entries from an external reference.  Recomputing at test time
imports that reference's floating-point behaviour, and one of those
references used to be ``pandas`` rolling: ``pandas`` 3.x and 2.x disagree on
``rolling().kurt()`` in the 8th decimal, because ``roll_kurt`` accumulates
running power sums whose error grows with series length (≈1.5e-8 over 5222
rows on pandas 3.0, ≈6.9e-10 on pandas 2.3, versus ≈1e-14 for this
package's own scratch-recomputed ``np_rolling_moments``).  A frozen literal
has neither problem.

Exact reference values
~~~~~~~~~~~~~~~~~~~~~~

``tests/fixtures/exact_reference.py`` replaces the ``pandas`` rolling oracles
for the statistics group (zscore, kurtosis, skew, median, quantile, mad,
entropy, beta, ui).  It reads the exact decimal written in the CSV
(``Fraction(str(x))``, not the float64 approximation), evaluates the textbook
formula in exact rational arithmetic, and converts to float only at the end.
The result is the mathematically correct value for the input data, identical
on every platform and dependency version, and still derived independently of
the code under test.

``tests/oracle/test_exact_reference.py`` guards that module — CI would otherwise
never execute it, since it only runs during ``make fixtures``.  Its
comparison against ``pandas`` rolling is a deliberately loose smoke test
(``atol=1e-4``, ``rtol=1e-3``), sized to clear pandas' own divergence from
exact arithmetic, which reaches 1.7e-5 absolute on ``kurt`` across the SPY
series.  It must never be tightened into an equality check.

Comparison tolerance
~~~~~~~~~~~~~~~~~~~~

``test_golden_values.py`` and ``test_snapshots.py`` share one criterion,
defined in ``tests/assertions.py``::

    |actual - golden| <= GOLDEN_ATOL + GOLDEN_RTOL * |golden|
    GOLDEN_ATOL = 1e-8
    GOLDEN_RTOL = 1e-6

Both terms are load-bearing.  The JSON files store ``round(v, 8)``, so no
comparison can be tighter than the last stored decimal — that is the absolute
floor.  The relative term covers large-magnitude indicators where float64
cannot represent 8 decimals at all: ``ad`` peaks near 3.8e10, where one ULP is
already ~7.6e-6.  With only the absolute term the large columns overrun by
~2.7e4x; with only the relative term the small ones overrun on storage
rounding.

Measured across all 423 tracked columns the worst native-vs-golden
disagreement needs a relative term of 3.6e-15, so ``GOLDEN_RTOL`` keeps nine
orders of margin for platform and BLAS differences across the Python versions
of the CI matrix.  Snapshot checkpoints use at most 41 % of the budget
(``log_return`` and ``drawdown``, whose small values sit near the storage
rounding).

This replaced a flat ``REL_TOL = 1e-4``, which was ~10 orders looser than the
data required.  Concretely: perturbing the kurtosis excess-adjustment constant
from ``3.0`` to ``3.000001`` moves the golden value by 1.2e-6 — inside the old
1e-5 budget and therefore invisible, but 11x over the new one.

Snapshot coverage
~~~~~~~~~~~~~~~~~

``regression_snapshots.json`` stores all 223 tracked indicators, but
``test_snapshots.py`` used to assert a hand-written list of 43 — the other
180 were generated and never checked.  That gap covered 55 of the 57
indicators which have no independent oracle and are therefore protected by
their snapshot alone.  Test methods are now generated from the snapshot keys,
so the two cannot diverge again.

Indicators whose output is shorter than the input (``vp`` aggregates into 10
volume bins, ``tos_stdevall`` into 30) have every checkpoint past the end of
their result.  Those store ``null`` and are asserted to stay out of range,
which makes the checkpoint a length-regression check; their values are
covered by ``test_golden_values.py`` instead.

Note what a snapshot can and cannot do.  It is taken from this package's own
output, so it detects *change*, never *correctness*.  The fix is a
deliberately naive reference implementation per indicator, written from the
definition the indicator cites, added incrementally.

Reference ports
~~~~~~~~~~~~~~~

``tests/fixtures/reference_ports.py`` holds plain-loop ports of cited
definitions (TradingView built-ins and scripts, ProRealCode, the original
papers), written without any package code.  ``tests/oracle/test_reference_ports.py``
compares the package with them over the full SPY series, after the warm-up.
They cover ``kst``, ``smi``, ``stc``, ``qqe``, ``squeeze_pro``,
``ttm_trend``, ``cksp``, ``vidya``, ``ichimoku``, ``squeeze``, ``supertrend``
(direction), ``hilo``, ``pmax``, ``decay``, ``pvr``, daily ``cpr``, ``vwap``,
``maxindex``, ``minindex``, ``minmaxindex``, ``vfi``, ``ebsw``, ``po`` and
``vwmacd``.  Twelve of these were wrong against their sources when first ported
(``kst``, ``stc``, ``cksp``, ``ttm_trend``, ``vfi``, ``ebsw``, ``hilo``,
``pmax``, ``decay``, ``pvr``, ``po``, ``vwmacd``).

``cti`` is checked against its definition in exact arithmetic instead: the
Pearson correlation of each window with its bar numbers, computed in
fractions, on 300 SPY closes and on the same closes shifted up by 1e4, to
1e-12 (``test_cti_is_the_exact_correlation_to_rounding`` in
``tests/indicators/test_momentum.py``).

Still regression-only, with no independent check of their values:
``aberration``, ``amat``, ``aobv``, ``brar``, ``cdl_inside``, ``cdl_z``,
``ce``, ``dsp``, ``hwc``, ``hwma``,
``inertia``, ``jma``, ``long_run``, ``lrsi``, ``mmar``,
``psl``, ``rainbow``, ``rsx``, ``rvgi``, ``rvi_vol``,
``short_run``, ``ssf``, ``td_seq``, ``thermo``, ``tos_stdevall``, ``trixh``,
``tsignals``, ``vp``, ``xsignals``.
Add a port to ``reference_ports.py`` to move one off this list.
