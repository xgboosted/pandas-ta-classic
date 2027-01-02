Indicators Reference
====================

**Pandas TA Classic** includes 245 indicators in the Category system plus 62 CDL patterns accessible via ``cdl_pattern()`` (305 unique total — ``cdl_doji`` and ``cdl_inside`` are counted in both) organized into the following categories:

* **Candles** (5 wrappers + 62 native CDL patterns) - Category count includes wrapper/accessor indicators (``cdl_pattern``, ``cdl_doji``, ``cdl_inside``, ``cdl_z``, ``ha``). The 62 pattern names are exposed through ``cdl_pattern()``.
* **Cycles** (11) - Cycle-based and Hilbert Transform indicators  
* **Momentum** (63) - Momentum and oscillator indicators
* **Overlap** (49) - Moving averages and trend-following indicators
* **Performance** (3) - Performance and return metrics
* **Statistics** (15) - Statistical analysis functions
* **Trend** (27) - Trend identification and direction indicators
* **Volatility** (20) - Volatility and range-based indicators
* **Volume** (21) - Volume analysis indicators
* **Math** (31) - Element-wise math operators and transforms

.. note::
   The category system now uses **dynamic discovery** - indicators are automatically detected from the package structure, ensuring the list is always up-to-date with available indicators.

Input Shorter Than the Window
-----------------------------

An indicator handed fewer rows than its window returns an all-NaN result, the
same way ``close.rolling(50).mean()`` does on 10 rows. The result keeps the
input's index and the usual name and columns, so
``df.ta.sma(length=50, append=True)`` on a short frame adds an all-NaN
``SMA_50`` column instead of nothing. Before 0.9.0 these calls returned
``None``; test for short data with ``result.isna().all()``. Empty input
is the zero-row case of the same rule.

No indicator returns ``None``. A required input passed as ``None`` is no
input at all, so ``ta.rsi(None)`` raises ``ValueError`` naming the parameter;
it used to return ``None``.

Inputs of different lengths are aligned on the index labels they share, so a
benchmark with a longer history or a volume series that starts later works as
expected. Inputs with no label in common (a ``RangeIndex`` next to a
``DatetimeIndex``, a tz-aware next to a naive index, two date ranges that never
overlap) raise ``ValueError``: they could only produce an all-NaN result on the
union of both indexes.

Parameter Defaults
------------------

``None`` selects a parameter's default everywhere. Every indicator also declares
its defaults and constant bounds in the signature, so they can be read without
calling the indicator:

.. code-block:: python

    import inspect
    import pandas_ta_classic as ta

    inspect.signature(ta.hma).parameters["length"].default   # 10
    ta.defaults("hma")
    # {'length': {'kind': 'int', 'default': 10, 'gt': 1, 'ge': None, 'lt': None, 'in_kwargs': False}}

``ta.defaults(name)`` lists each declared parameter: its kind (``int``,
``float``, ``bool``, ``str``), its default, its bounds or choices, whether it is
read from ``**kwargs`` (``in_kwargs``), and ``default_from`` where the default is
another parameter's value (``adx``'s ``lensig`` takes ``length``). It raises
``ValueError`` for an indicator with nothing to declare: one that takes no
parameter besides ``offset`` and ``drift`` (``ha``, the math transforms), or only
parameters of the kinds below. These are checked when the indicator runs and are
not listed: a bound that depends on another parameter (``min_periods`` at most
``length``, ``ddof`` below ``length``), a ``None`` default that means something
(``tos_stdevall``'s ``length`` takes the whole series), a list (its ``stds``), a
free-form string (``vwap``'s ``anchor``), and ``ma()``'s own ``name`` and
``source``.

A window handed to the chosen moving average is checked against that average's
own bound, so the error names the parameter you passed:
``stoch(d=1, mamode="hma")`` raises ``stoch() d must be an integer > 1 with
mamode='hma', got 1``.

Missing Values
--------------

**A leading NaN run is not data.** Chained input (one indicator's output fed
into another) starts with a NaN warm-up run. Every indicator returns the same
values on the real bars as it would on the series without that run, and NaN on
the run itself. Candle patterns read 0 there, as TA-Lib's do, and the Chikou
span of ``ichimoku`` (``ICS_*``, the close shifted back) holds the closes that
follow the run unless ``lookahead=False``. ``tests/contracts/test_leading_nan_contract.py`` checks every registered
indicator.

**A missing bar inside the series** (a NaN in any input) is handled in one of
three ways, pinned per indicator by ``tests/contracts/test_interior_nan_contract.py``:

* **Recovers** (every indicator not listed below): the result is NaN near the
  gap and, once the gap has left every window and recursion, equals the result
  on the complete series. Window indicators such as ``sma(length=20)`` are NaN
  for 20 bars. Recursive indicators (``macd``, ``kama``, ``jma``, ``mama``,
  ``rsx``, the ``ht_*`` family, ``ha``, ...) skip the missing bar: it reads NaN
  and the recursion continues as if the bar did not exist. TA-Lib instead
  reports NaN from the gap to the end of the series. A bar whose every input
  is missing reads NaN; ``ema``, ``rma``, Wilder's smoothing and the state
  machines (``psar``, ``supertrend``, ...) keep their state across it. Candle
  patterns are the exception: they read 0 there, as TA-Lib's do.
* **Cumulative** (``ad``, ``aobv``, ``nvi``, ``obv``, ``pvi``, ``pvt``,
  ``wad``): a running total cannot know the missing bar's contribution, so
  later values differ from the complete series by a persistent amount. Their
  bar-to-bar changes are unaffected.
* **Whole series** (``tos_stdevall``): one fit over the entire series changes
  everywhere, slightly, when a bar is missing.

No indicator publishes a value it could not compute: a result is either
computed from the available bars or NaN. This also holds on the warm-up bars at
the start of the series, and for the direction and flag columns that describe
them — ``tests/contracts/test_warmup_contract.py`` checks both for every registered
indicator and every column it returns, ``CPR_POSITION`` and ``CPR_WIDTH_CLASS``
included (float64, NaN before the first completed period).

``tests/contracts/test_data_gaps_contract.py`` extends the missing-bar contract to a
whole missing bar, a five-bar outage, a bar missing only its volume or only its
high and low, a missing newest bar, and a calendar with missing days: an
indicator that counts bars gives the same numbers whatever the timestamps.

**Nullable input** (``Float64``, ``Int64`` and the other pandas extension
numeric dtypes, as ``read_csv(dtype_backend="numpy_nullable")`` returns, and
pyarrow numeric dtypes such as ``double[pyarrow]`` and ``int64[pyarrow]``) is
computed as float64, with ``pd.NA`` read as a missing bar (NaN). Results are
the same as for the data in float64, dtype included: float64, not ``Float64``.
As with any float64 data, ``Int64`` values beyond 2**53 lose precision.
**float32 input** (and float16) is computed as float64 too, so the result is
the float64 one, dtype included; it used to stay float32 and lose digits.
**Unsigned and narrow integer input** (``uint64``, ``uint32``, ``int32``, ...) is
computed as float64 as well, because a falling price would wrap around in a
difference and a price times a volume would overflow. ``uint64`` values beyond
2**53 lose precision.
numpy ``int64`` input is computed as numpy computes it, so integer-valued
results (``ceil``, ``npround``, ...) keep ``int64``.
``tests/contracts/test_nullable_input_contract.py`` checks every registered indicator.

Zero Volume
-----------

A session with no volume -- a halt, an illiquid instrument, a feed that writes
0 for "unknown" -- leaves the volume dividers without a value to divide by.
What each one does, pinned in ``tests/contracts/test_degenerate_input.py`` so that any
change is noticed:

* ``emv`` and ``eom`` divide the bar's movement by its volume. A bar that moved
  on no volume reads ``+-inf`` in ``emv``, and ``eom`` (a 14-bar average of the
  same ratio) reads NaN for every window that contains it. A bar with no range
  reads 0.0; a bar with a range whose midpoint did not change reads NaN (0/0).
* ``marketfi`` divides the bar's range by its volume and reads ``inf`` for a
  bar with a range and no volume.
* ``cmf`` and ``vosc`` read NaN over a window with no volume at all (0/0):
  ``cmf`` is a volume-weighted money flow and ``vosc`` a percent change from
  the volume average, and neither has a value where nothing traded. Reading
  0.0 would report a balanced flow or an unchanged volume instead.
* ``vwma``, ``vwap`` and ``vwmacd`` read NaN over a window with no volume: a
  volume-weighted price is undefined where nothing traded.

Drop or fill zero-volume bars before computing these if a value is needed.

Prices at or Below Zero
-----------------------

Negative and zero prices are real data: crude oil futures in April 2020,
power prices, back-adjusted continuous futures and spreads. Indicators built
from differences, ranges and averages work on them unchanged.

An indicator that is relative to the price level -- a percent change, a ratio
or a logarithm, such as ``roc``, ``ppo``, ``natr``, ``log_return`` or ``mcgd``
-- has no meaning at a price at or below zero. It reads ``NaN`` on those bars
and raises one ``UserWarning`` that names the indicator and the number of
bars. The bars are treated like missing ones, so the values come back after
them. A percent column inside an otherwise additive indicator reads ``NaN``
where its own level is at or below zero, and the other columns keep their
values: ``bbands``' ``BBB`` (its middle line), ``accbands``' bands
(``high + low``), ``cpr``'s width percentage (the pivot) and ``drawdown``'s
``DD_PCT`` and ``DD_LOG`` (the close).

.. code-block:: python

    spread = pd.Series([1.5, 0.8, -0.4, 0.6, 1.1])
    ta.roc(spread, length=1)   # UserWarning: roc() reads NaN on 1 bar(s) ...
    # [nan, -46.7, nan, nan, 83.3]: bar 3 needs bar 2, as after a missing bar

Lookahead Bias and Causality
-----------------------------

An indicator is **causal** when the value it reports at bar ``t`` is computed from
bars ``t`` and earlier only. Causal indicators give the same value for a bar
whether you compute them over a 200-bar history or over the full series, so a
backtest reproduces what you could actually have seen in real time.

Almost every indicator in this library is causal. The exceptions below look
forward on purpose — they are plotting and analysis tools, not signal
generators. Using one to drive entries or exits will inflate backtest results.

.. list-table::
   :header-rows: 1
   :widths: 22 48 30

   * - Call
     - Why it looks forward
     - Causal alternative
   * - ``dpo()``
     - ``centered=True`` (the default) shifts the result back by
       ``int(0.5 * length) + 1`` bars.
     - ``dpo(lookahead=False)`` or ``dpo(centered=False)``
   * - ``ichimoku()``
     - The Chikou Span is ``close.shift(-kijun)``; the Senkou Spans are
       projected forward.
     - ``ichimoku(lookahead=False)`` or ``ichimoku(include_chikou=False)``
   * - ``cpr(virgin_cpr=True)``
     - A CPR counts as *virgin* only if price has not tested it within the next
       ``virgin_lookforward`` bars.
     - ``cpr(lookahead=False)`` or ``cpr()`` — ``virgin_cpr`` defaults to
       ``False``
   * - ``tos_stdevall()``
     - Fits a single linear regression over the entire series, so every point
       depends on all the others.
     - none; use a rolling ``stdev()`` or ``linreg()``
   * - ``vp()``
     - Aggregates the whole series into price bins. The result is a profile,
       not a time series.
     - none

.. note::
   ``lookahead=False`` is the library-wide opt-out keyword: pass it and the
   indicator drops whatever part of its output depends on later bars. It is
   honoured by ``dpo()``, ``ichimoku()`` and ``cpr()`` — for ``cpr()`` it forces
   ``virgin_cpr`` off, so the ``CPR_VIRGIN`` column is not produced.
   ``tos_stdevall()`` and ``vp()`` have no causal mode to switch to, so they
   refuse: they raise ``ValueError`` rather than hand back forward-looking
   values under a keyword that promises the opposite.
   ``df.ta.strategy("all", lookahead=False)`` leaves ``tos_stdevall()`` out,
   with a ``UserWarning``, and never runs ``vp()``, so it produces a set of
   columns you can actually backtest. A custom ``Strategy`` run with
   ``lookahead=False`` leaves out either one with a warning; an entry's own
   ``"lookahead": False`` for one of them raises.

This list is enforced, not just documented. ``tests/contracts/test_lookahead.py`` evaluates
every registered indicator over the full series and over two shorter prefixes and
requires the shared bars to match exactly. The calls above are marked
``xfail(strict=True)``, so the list cannot drift: an unlisted indicator that
starts looking forward fails the suite, and a listed one that becomes causal
fails as an unexpected pass.

Two indicators used to belong on this list and no longer do. ``mavp()`` derived
its default ``periods`` from ``len(close)``, which made every bar's window length
depend on how much data you passed in; ``periods`` is now required. And
``cdl_z(full=True)`` standardised against the whole series and back-filled, which
copied the final bar's Z Score onto every earlier row; it now uses an anchored
(expanding) window.

Candles (5 Wrappers + 62 Native Patterns)
------------------------------------------

Candlestick patterns for identifying market sentiment and potential reversals.

The **category count is 5** because dynamic discovery tracks callable indicator entries,
while the **62 native CDL patterns** are selectable names handled by ``cdl_pattern()``.

All 62 CDL patterns have native Python implementations, and ``cdl_pattern()`` never uses TA-Lib. An unknown name raises ``ValueError``. Patterns are accessible via ``df.ta.cdl_pattern(name=...)``, or for ``doji`` and ``inside`` specifically via their dedicated accessor methods.

.. code-block:: python

    # All 62 patterns at once (native only, no TA-Lib needed)
    patterns = df.ta.cdl_pattern(name="all")

    # Single pattern
    engulfing = df.ta.cdl_pattern(name="engulfing")

    # Multiple patterns
    three = df.ta.cdl_pattern(name=["hammer", "morningstar", "engulfing"])

    # Dedicated accessor methods (only these two have them)
    result = df.ta.cdl_doji()
    result = df.ta.cdl_inside()

Available patterns:

* 2crows, 3blackcrows, 3inside, 3linestrike, 3outside, 3starsinsouth, 3whitesoldiers
* abandonedbaby, advanceblock, belthold, breakaway, closingmarubozu, concealbabyswall, counterattack
* darkcloudcover, **doji**, dojistar, dragonflydoji, engulfing, eveningdojistar, eveningstar
* gapsidesidewhite, gravestonedoji, hammer, hangingman, harami, haramicross, highwave
* hikkake, hikkakemod, homingpigeon, identical3crows, **inside**, inneck, invertedhammer
* kicking, kickingbylength, ladderbottom, longleggeddoji, longline, marubozu, matchinglow
* mathold, morningdojistar, morningstar, onneck, piercing, rickshawman, risefall3methods
* separatinglines, shootingstar, shortline, spinningtop, stalledpattern, sticksandwich
* takuri, tasukigap, thrusting, tristar, unique3river, upsidegap2crows, xsidegap3methods

.. note::
   ``cdl_doji()`` and ``cdl_inside()`` have dedicated implementations accessible as ``df.ta.cdl_doji()`` and ``df.ta.cdl_inside()``.

Other candle indicators:

* *CDL Pattern Dispatcher*: **cdl_pattern** — unified candlestick pattern accessor (supports 62 pattern names)
* *CDL Doji (Dedicated Accessor)*: **cdl_doji** — convenience wrapper for ``doji`` pattern
* *CDL Inside (Dedicated Accessor)*: **cdl_inside** — convenience wrapper for ``inside`` pattern
* *Heikin-Ashi*: **ha** — ``df.ta.ha()`` — not a CDL pattern, not valid as ``cdl_pattern(name=...)``
* *Z Score*: **cdl_z** — ``df.ta.cdl_z()`` — Z-score normalisation of candle bodies, not a CDL pattern. ``full=True`` switches the rolling window for an anchored (expanding) one

.. note::
   **TA-Lib and core indicators**: For 92 non-candle indicators (``ema``, ``sma``, ``rsi``, ``macd``, ``obv``, ``atr``, and others), the native implementation is used **by default**. TA-Lib is opt-in. Pass ``talib=True`` to use TA-Lib's implementation:

   .. code-block:: python

       # Uses native EMA (default behaviour)
       ema = df.ta.ema(length=20)

       # Use TA-Lib implementation if installed
       ema = df.ta.ema(length=20, talib=True)

       # Indicators with TA-Lib passthrough (92):
       # ac, ad, adosc, adr, adx, adxr, apo, aroon, asi, atr, avgprice,
       # bbands, bop, cci, choptr, cmo, crsi, dema, dm, dosc, dx, ema,
       # frama, hl2, hlc3, ht_dcperiod, ht_dcphase, ht_phasor, ht_sine,
       # ht_trendline, ht_trendmode, ibs, imi, kama, linreg, linregangle,
       # linregintercept, linregslope, macd, macdext, macdfix, mama,
       # mavp, medprice, mfi, midpoint, midprice, minus_dm, mom, natr,
       # obv, ohlc4, percentrank, plus_dm, ppo, pso, roc, rocp, rocr,
       # rocr100, rogerssatchell, rolling_max, rolling_min, rolling_sum,
       # rsi, rvol, sarext, si, sma, stdev, stoch, stoch_mi, stochf,
       # stochrsi, swak_2php, swak_bp, swak_butter, swak_gauss, swak_hp,
       # t3, tema, trima, trix, true_range, tsf, typprice, uo, variance,
       # wavetrend, wcp, willr, wma

   ``talib=True`` calls TA-Lib only while every parameter TA-Lib cannot
   express is at its default (``scalar``, ``drift``, ``mamode``, ``ddof``,
   ``min_periods``, ``kama``'s ``fast``/``slow``, ``ema``'s ``adjust``/``sma``,
   ``cci``'s ``c``, an ``open_`` for ``ad``/``adosc``, ...). Any other value
   runs the native implementation, so the result never silently ignores a
   parameter.

Signal columns
--------------

``er``, ``macd``, ``macdfix``, ``rsi`` and ``rsx`` accept ``signal_indicators=True``.
It appends threshold and comparison columns to the indicator and returns a
``DataFrame`` instead of a ``Series``:

* ``xa`` / ``xb`` — upper and lower thresholds (80 / 20; ``er``, a ratio in [0, 1], uses
  0.8 / 0.2; ``macd`` uses 0 / ``None``).
  ``None`` drops that side's column.
* ``cross_values`` — ``True`` marks the bars that cross a threshold, ``False``
  flags every bar on one side of it. Default ``False``; ``macd`` defaults to
  crossings for the histogram and levels for the MACD line.
* ``xserie`` — comparison series, used for both directions unless ``xserie_a``
  (above) or ``xserie_b`` (below) is given. Default ``None``. A comparison
  series must have the same index as ``close``; another index raises
  ``ValueError`` naming the option.
* ``cross_series`` — ``True`` (the default) marks crossings of those series,
  ``False`` flags every bar on one side of them.

.. code-block:: python

    df.ta.rsi(length=14, signal_indicators=True, xa=70, xb=30)
    # RSI_14, RSI_14_A_70, RSI_14_B_30

``macdfix`` forwards all of these to ``macd``. Because TA-Lib's ``MACDFIX``
returns the three lines only, ``talib=True`` is ignored while
``signal_indicators`` or ``asmode`` is set.

Degenerate windows
------------------

A window with no range, no movement and no variance -- every bar at the same
price -- makes every range-normalised indicator divide ``0 / 0``. It happens on
illiquid instruments, halted sessions, forward-filled gaps and synthetic test
data.

Such a window reads ``0.0``, the convention TA-Lib applies. It is a marker for
"this window was degenerate", not a reading on the indicator's scale: on a flat
series ``willr`` reads ``0.0``, the top of its ``-100..0`` range, while
``stoch`` reads ``0.0``, the bottom of its ``0..100`` one.

.. code-block:: python

    flat = pd.Series([100.0] * 120)
    ta.willr(flat, flat, flat)   # 13 NaN of warmup, then 0.0

``rsi`` is the exception: with no gain and no loss since the first bar it
reads its neutral midpoint, 50 (``scalar / 2``), as TA-Lib does from 0.8.3 on
(`TA-Lib/ta-lib#480 <https://github.com/TA-Lib/ta-lib/issues/480>`_). Before,
it read ``0.0``, an extreme oversold reading on a series that never moved.
``qqe``, which smooths ``rsi``, reads 50 there too. Once the price has moved,
the averages stay positive, so a later flat run keeps the last value.

.. code-block:: python

    ta.rsi(flat)                 # 14 NaN of warmup, then 50.0

Two indicators are deliberately left out, because their ``NaN`` means nothing
happened rather than that a division failed:

* ``hilo`` -- the Gann activator has no state until the first breakout.
* ``td_seq`` -- a TD setup needs four bars of movement before it counts.

The same applies to the sparse signal columns of ``psar``, ``qqe`` and
``supertrend``, which mark the bars where a signal fired and are ``NaN``
everywhere else by design.

A band with no width is degenerate in the same way, and reads ``0.0`` too. A
flat close run of ``length`` bars gives ``bbands`` a standard deviation of
exactly zero, so ``BBU == BBM == BBL``; both derived columns mark it:

.. code-block:: python

    close = pd.Series([90.0] * 30 + [100.0] * 30)
    bb = ta.bbands(close, length=5, mamode="ema")
    bb["BBB_5_2.0"]   # 0.0 while the band has no width
    bb["BBP_5_2.0"]   # 0.0 as well, not 1.0 and not 1e14

Inconsistent OHLC
-----------------

Nothing validates that a bar satisfies ``low <= open, close <= high``. A bar
that does not -- ``high == low`` with ``open != close``, for instance -- is
impossible in real OHLC but is accepted, and it reaches the degenerate branch
with a numerator that is *not* zero. Such a bar reads ``0.0`` rather than
dividing by an epsilon: ``ad(open_=...)`` answered ``4.5e15`` per malformed bar
and, because it accumulates, carried that to the end of the series.

The library does not raise here. If your feed can emit such bars, check them
before passing them in.


Cycles (11)
-----------

* *Detrended Synthetic Price*: **dsp**
* *Even Better Sinewave*: **ebsw**
* *Hilbert Transform — Dominant Cycle Period*: **ht_dcperiod**
* *Hilbert Transform — Dominant Cycle Phase*: **ht_dcphase**
* *Hilbert Transform — Phasor Components*: **ht_phasor** (returns InPhase + Quadrature)
* *Hilbert Transform — SineWave*: **ht_sine** (returns Sine + LeadSine)
* *Hilbert Transform — Trend vs Cycle Mode*: **ht_trendmode**
* *Mesa Sine Wave*: **msw** (returns MSW_SINE + MSW_LEAD; period-based DFT cycle detector)
* *Swiss Army Knife Two-Pole High-Pass*: **swak_2php** (Ehlers, as TA-Lib ``SWAK_2PHP``)
* *Swiss Army Knife Band-Pass*: **swak_bp** (Ehlers; ``delta`` sets the band width, as TA-Lib ``SWAK_BP``)
* *Swiss Army Knife High-Pass*: **swak_hp** (Ehlers' one-pole high-pass, as TA-Lib ``SWAK_HP``)

Momentum (63)
-------------

Momentum and oscillator indicators for measuring the speed of price changes:

* *Accelerator Oscillator*: **ac** (AO less its 5-bar SMA, as TA-Lib ``AC``)
* *Awesome Oscillator*: **ao**
* *Accumulative Swing Index*: **asi** (Wilder's running sum of ``si``, as TA-Lib ``ASI``)
* *Absolute Price Oscillator*: **apo** 
* *Bias*: **bias**
* *Balance of Power*: **bop**
* *BRAR*: **brar**
* *Commodity Channel Index*: **cci**
* *Chande Forecast Oscillator*: **cfo**
* *Center of Gravity*: **cg**
* *Chande Momentum Oscillator*: **cmo** (Chande's sums of up and down moves; TA-Lib's ``CMO``, used with ``talib=True``, smooths them with Wilder's method instead)
* *Coppock Curve*: **coppock**
* *Connors RSI*: **crsi** (mean of RSI(3), the RSI(2) of the up/down streak and the percent rank of the one-bar change, as TA-Lib ``CRSI``)
* *Correlation Trend Indicator*: **cti** (wrapper for ``ta.linreg(series, r=True)``)
* *Derivative Oscillator*: **dosc** (Constance Brown's double-smoothed RSI less its SMA, as TA-Lib ``DOSC``)
* *Directional Movement*: **dm** (Wilder-smoothed +DM/−DM as ``PLUS_DM_<length>``/``MINUS_DM_<length>``; equals TA-Lib ``PLUS_DM``/``MINUS_DM``)
* *Efficiency Ratio*: **er**
* *Elder Ray Index*: **eri**
* *Fisher Transform*: **fisher**
* *Internal Bar Strength*: **ibs** (where the close sits in the bar's range; 0.5 on a bar with no range, as TA-Lib ``IBS``)
* *Intraday Momentum Index*: **imi** (the RSI of the bodies; 50 on a window of bodiless bars, as TA-Lib ``IMI``)
* *Forecast Oscillator*: **fosc** (the close against the previous bar's TSF, as TA-Lib ``FOSC``; ``cfo`` uses the same bar's TSF)
* *Inertia*: **inertia**
* *KDJ*: **kdj**
* *KST Oscillator*: **kst**
* *Linear Regression RSI*: **lrsi**
* *Moving Average Convergence Divergence*: **macd**
* *MACD Extended*: **macdext** (MACD with controllable MA type per line; MA types: 0=SMA, 1=EMA, 2=WMA, 3=DEMA, 4=TEMA, 5=TRIMA, 6=KAMA, 7=MAMA, 8=T3; 6 and 7 need TA-Lib, ``talib=True``)
* *MACD Fixed*: **macdfix** (MACD with fixed 12/26 periods; only signal period is configurable; ``talib=True`` uses TA-Lib's ``MACDFIX``)
* *Momentum*: **mom**
* *Pretty Good Oscillator*: **pgo**
* *Projection Oscillator*: **po** (Widner's: where the close sits between the projection bands, 0 to 100)
* *Percentage Price Oscillator*: **ppo**
* *Psychological Line*: **psl**
* *Premier Stochastic Oscillator*: **pso** (as TA-Lib ``PSO``)
* *Percentage Volume Oscillator*: **pvo**
* *Quantitative Qualitative Estimation*: **qqe** (returns QQE, QQEs, QQEl, QQEb_l, QQEb_s, QQEd)
* *Rate of Change*: **roc**
* *Rate of Change Percentage*: **rocp**
* *Rate of Change Ratio*: **rocr**
* *Rate of Change Ratio * 100*: **rocr100**
* *Relative Strength Index*: **rsi**
* *Relative Strength Xtra*: **rsx**
* *Relative Vigor Index*: **rvgi**
* *Schaff Trend Cycle*: **stc**
* *Swing Index*: **si** (Wilder's swing index with a limit move, as TA-Lib ``SI``)
* *Slope*: **slope**
* *Smart Money Concept Liquidity Sweep*: **smc_sweep** (returns +1 bullish sweep, -1 bearish sweep, 0 none; length=15, wick_mult=1.5)
* *SMI Ergodic*: **smi**
* *Squeeze*: **squeeze** (Default is John Carter's. Enable Lazybear's with ``lazybear=True``. ``mamode`` selects the moving average of the bands and of the momentum smoothing, any MA of ``help(ta.ma)``; ``use_tr=False`` uses the high-low range instead of the True Range, ``tr`` is its older name)
* *Squeeze Pro*: **squeeze_pro** (``mamode`` and ``use_tr`` as for ``squeeze``)
* *Stochastic Oscillator*: **stoch**
* *Stochastic Fast*: **stochf**
* *Stochastic Momentum Index*: **stoch_mi** (Blau's, TA-Lib's ``SMI``; ``smi`` is the SMI Ergodic)
* *Stochastic RSI*: **stochrsi**
* *TD Sequential*: **td_seq** (Excluded from ``df.ta.strategy()``)
* *Trix*: **trix**
* *TRIX Histogram*: **trixh**
* *True strength index*: **tsi**
* *Ultimate Oscillator*: **uo**
* *Volume Weighted MACD*: **vwmacd**
* *WaveTrend*: **wavetrend** (LazyBear's WT with an SMA signal, as TA-Lib ``WAVETREND``)
* *Williams %R*: **willr**

Overlap (49)
------------

Moving averages and trend-following indicators:

* *Arnaud Legoux Moving Average*: **alma**
* *Average Price (OHLC/4)*: **avgprice** (arithmetic mean of open, high, low, close; equivalent to TA-Lib ``AVGPRICE`` and tulipy ``avgprice``)
* *Double Exponential Moving Average*: **dema**
* *Exponential Moving Average*: **ema**
* *Fractal Adaptive Moving Average*: **frama** (Ehlers'; an even ``length``, from high and low, as TA-Lib ``FRAMA``)
* *Fibonacci's Weighted Moving Average*: **fwma**
* *Gann High-Low Activator*: **hilo**
* *High-Low Average*: **hl2**
* *High-Low-Close Average*: **hlc3** (Commonly known as 'Typical Price')
* *Hull Exponential Moving Average*: **hma**
* *Hilbert Transform Instantaneous Trendline*: **ht_trendline**
* *Holt-Winter Moving Average*: **hwma**
* *Ichimoku Kinkō Hyō*: **ichimoku** (``ta.ichimoku()`` returns a single DataFrame of the known-period columns; ``append_span=True`` appends the forward-looking Span rows. The legacy ``(visible, span)`` tuple and the ``as_dataframe`` parameter were removed in 0.9.0; passing ``as_dataframe`` raises ``TypeError``. The DataFrame Extension Method ``df.ta.ichimoku()`` returns the same single DataFrame. ``lookahead=False`` drops the Chikou Span Column)
* *Jurik Moving Average*: **jma**
* *Kaufman's Adaptive Moving Average*: **kama** (first value on bar ``length``, as TA-Lib's ``KAMA``; with ``drift`` > 1 it starts at the first bar that has an efficiency ratio)
* *Linear Regression*: **linreg**
* *Linear Regression Angle*: **linregangle** (angle in degrees of the linear regression slope)
* *Linear Regression Intercept*: **linregintercept** (y-intercept of the linear regression line)
* *Linear Regression Slope*: **linregslope** (slope of the linear regression line)
* *Moving Average*: **ma** (Generic moving average selector)
* *MESA Adaptive Moving Average*: **mama** (returns MAMA + FAMA)
* *Moving Average with Variable Period*: **mavp** (``periods``, a per-bar window schedule, is a required input; ``mamode`` other than 0 (SMA) needs TA-Lib, ``talib=True``)
* *Madrid Moving Average Ribbon*: **mmar**
* *Median Price (H+L)/2*: **medprice** (arithmetic mean of high and low; equivalent to TA-Lib ``MEDPRICE`` and tulipy ``medprice``)
* *McGinley Dynamic*: **mcgd**
* *Midpoint*: **midpoint**
* *Midprice*: **midprice**
* *Open-High-Low-Close Average*: **ohlc4**
* *Pascal's Weighted Moving Average*: **pwma**
* *Rainbow Moving Average*: **rainbow**
* *WildeR's Moving Average*: **rma**
* *Sine Weighted Moving Average*: **sinwma**
* *Simple Moving Average*: **sma**
* *Ehlers' Super Smoother Filter*: **ssf**
* *Supertrend*: **supertrend**
* *Swiss Army Knife Butterworth*: **swak_butter** (Ehlers' two-pole low-pass, as TA-Lib ``SWAK_BUTTER``)
* *Swiss Army Knife Gaussian*: **swak_gauss** (Ehlers' two-pole Gaussian low-pass, as TA-Lib ``SWAK_GAUSS``)
* *Symmetric Weighted Moving Average*: **swma**
* *T3 Moving Average*: **t3**
* *Triple Exponential Moving Average*: **tema**
* *Time Series Forecast*: **tsf**
* *Triangular Moving Average*: **trima**
* *Typical Price (H+L+C)/3*: **typprice** (arithmetic mean of high, low, close; equivalent to TA-Lib ``TYPPRICE`` and tulipy ``typprice``)
* *Variable Index Dynamic Average*: **vidya**
* *Volume Weighted Average Price*: **vwap** (**Requires** a DatetimeIndex in ascending order; an unsorted index raises ``ValueError``). The anchor follows the calendar of the index's time zone: convert a UTC index to the exchange's time zone for a session that crosses midnight in UTC, and shift a session that opens before local midnight (CME's 18:00 New York open) so it starts at 00:00; ``help(ta.vwap)`` shows both.
* *Volume Weighted Moving Average*: **vwma**
* *Weighted Closing Price*: **wcp**
* *Weighted Moving Average*: **wma**
* *Zero Lag Moving Average*: **zlma**

Performance (3)
---------------

Performance and return metrics. Use parameter ``cumulative=True`` for cumulative results:

* *Draw Down*: **drawdown**
* *Log Return*: **log_return**
* *Percent Return*: **percent_return**

Statistics (15)
---------------

Statistical analysis functions:

* *Beta*: **beta** (asset volatility relative to a benchmark series)
* *Pearson Correlation Coefficient*: **correl**
* *Entropy*: **entropy**
* *Kurtosis*: **kurtosis**  
* *Mean Absolute Deviation*: **mad**
* *Mean Deviation*: **md** (equivalent to tulipy ``md``; rolling mean absolute deviation from mean)
* *Median*: **median**
* *Percent Rank*: **percentrank** (share of the previous ``length`` values below the current one, as TA-Lib ``PERCENTRANK``)
* *Quantile*: **quantile**
* *Skew*: **skew**
* *Standard Deviation*: **stdev**
* *Standard Error*: **stderr**
* *Think or Swim Standard Deviation All*: **tos_stdevall**
* *Variance*: **variance**
* *Z Score*: **zscore**

Trend (27)
----------

Trend identification and direction indicators:

* *Average Directional Movement Index*: **adx** (also returns +DI and −DI as ``DMP_<length>`` and ``DMN_<length>``)
* *Average Directional Movement Index Rating*: **adxr**
* *Archer Moving Averages Trends*: **amat** (the signals follow the direction of the fast average over ``lookback`` bars; ``slow`` sets only the warm-up, except that a slow average exactly flat over those bars reads 0)
* *Aroon & Aroon Oscillator*: **aroon**
* *Choppiness Index*: **chop**
* *Choppiness Index, true range box*: **choptr** (the box spans the true ranges, as TA-Lib ``CHOPTR``)
* *Chande Kroll Stop*: **cksp** (default is TradingView's ``p=10, x=1, q=9`` with a Wilder ATR; ``tvmode=False`` gives the book's ``10, 3, 20`` with an SMA ATR)
* *Central Pivot Range*: **cpr** (pivot methods ``classic``, ``camarilla``, ``fibonacci``, ``woodie``; ``timeframe`` ``daily`` uses the previous bar, ``intraday``/``weekly``/``monthly`` the last completed calendar day, week or month)
* *Decay*: **decay** (linear; formerly **linear_decay**. The ``mode`` and ``kind`` parameters were removed in 0.10.0; passing either raises ``TypeError``. For an exponential decay use **edecay**)
* *Decreasing*: **decreasing**
* *Detrended Price Oscillator*: **dpo** (Set ``lookahead=False`` to disable centering; the uncentered line equals TA-Lib ``DPO``, the price ``length // 2 + 1`` bars ago less the SMA)
* *Directional Index*: **dx**
* *Exponential Decay*: **edecay** (multiplicative exponential decay; equivalent to tulipy ``edecay``)
* *Increasing*: **increasing**
* *Long Run*: **long_run** (1 where the fast average rises over ``length`` bars, whether the slow one rises or falls; add ``fast > slow`` yourself to require an uptrend)
* *Minus Directional Movement*: **minus_dm** (raw Wilder-smoothed −DM before ATR normalisation; equals TA-Lib ``MINUS_DM``, which ``talib=True`` calls directly)
* *Parabolic Stop and Reverse*: **psar** (the long and short stops combined equal TA-Lib ``SAR`` bar for bar, so psar has no ``talib`` parameter: ``SAR`` returns neither the acceleration factor nor the reversal column. The ``talib`` parameter was removed in 0.10.0; passing it raises ``TypeError``; a price that touches the stop reverses the trend, so on a flat run the trend reverses on every bar)
* *Plus Directional Movement*: **plus_dm** (raw Wilder-smoothed +DM before ATR normalisation; equals TA-Lib ``PLUS_DM``, which ``talib=True`` calls directly)
* *Price Max*: **pmax**
* *Q Stick*: **qstick** (``ma`` selects any MA of ``help(ta.ma)``, default ``"sma"``; other keywords go to that MA)
* *Parabolic SAR Extended*: **sarext** (positive while long, negative while short, as TA-Lib ``SAREXT``, which it equals for every parameter)
* *Short Run*: **short_run** (1 where the fast average falls over ``length`` bars, whether the slow one rises or falls; add ``fast < slow`` yourself to require a downtrend)
* *Trend Signals*: **tsignals**
* *TTM Trend*: **ttm_trend** (+1 when the close is above the average HL2 of the previous ``length`` bars, −1 at or below it; NaN until that average exists and on bars whose close is missing)
* *Vertical Horizontal Filter*: **vhf**
* *Vortex*: **vortex**
* *Cross Signals*: **xsignals**

Volatility (20)
---------------

Volatility and range-based indicators:

* *Aberration*: **aberration**
* *Acceleration Bands*: **accbands**
* *Annualised Volatility*: **avolume** (rolling annualised log-return standard deviation; ``length * sqrt(252)``-scaled)
* *Average Day Range*: **adr** (SMA of high - low, as TA-Lib ``ADR``)
* *Average True Range*: **atr**
* *Bollinger Bands*: **bbands**
* *Chandelier Exit*: **ce**
* *Chaikins Volatility*: **cvi**
* *Donchian Channel*: **donchian**
* *Historical Volatility*: **hvol** (Annualized; ``annualization=252`` by default)
* *Holt-Winter Channel*: **hwc**
* *Keltner Channel*: **kc**
* *Mass Index*: **massi**
* *Normalized Average True Range*: **natr**
* *Price Distance*: **pdist**
* *Relative Volatility Index*: **rvi**
* *Rogers-Satchell Volatility*: **rogerssatchell** (annualized, as a fraction, as TA-Lib ``ROGERSSATCHELL``)
* *Elder's Thermometer*: **thermo**
* *True Range*: **true_range**
* *Ulcer Index*: **ui**

Volume (21)
-----------

Volume analysis indicators:

* *Accumulation/Distribution Index*: **ad**
* *Accumulation/Distribution Oscillator*: **adosc**
* *Archer On-Balance Volume*: **aobv** (the run signals follow the direction of the fast average of OBV, as in ``amat``)
* *Chaikin Money Flow*: **cmf**
* *Elder's Force Index*: **efi**
* *Ease of Movement*: **eom**
* *Ease of Movement (EMV)*: **emv** (equivalent to tulipy ``emv``; uses ``divisor=10000`` for scale; rolling-averaged variant with ``length`` parameter)
* *Klinger Volume Oscillator*: **kvo**
* *Market Facilitation Index*: **marketfi**
* *Money Flow Index*: **mfi**
* *Negative Volume Index*: **nvi** (multiplicative, from ``initial``, as TA-Lib ``NVI``)
* *On-Balance Volume*: **obv**
* *Positive Volume Index*: **pvi** (multiplicative, from ``initial``, as TA-Lib ``PVI``)
* *Price-Volume*: **pvol**
* *Price Volume Rank*: **pvr**
* *Price Volume Trend*: **pvt** (the fractional change times volume, accumulated, as TA-Lib ``PVT``)
* *Relative Volume*: **rvol** (volume over the SMA of the volume of the bars before it, as TA-Lib ``RVOL``)
* *Volume Flow Indicator*: **vfi** (``vfi(high, low, close, volume)``, Katsanos' definition; it takes ``high`` and ``low`` since 0.9.0)
* *Volume Oscillator*: **vosc**
* *Volume Profile*: **vp**
* *Williams Accumulation/Distribution*: **wad**

Math (31)
---------

Element-wise math operators, rolling aggregations, and mathematical transforms.

.. note::
   Each operator lives in its own submodule (e.g., ``from pandas_ta_classic.math.add import add``).
   Aliases ``max``, ``min``, ``sum`` resolve to ``rolling_max``, ``rolling_min``, ``rolling_sum``
   (matching TA-Lib ``MAX``, ``MIN``, ``SUM`` names).

Element-wise binary operators:

* *Add*: **add** — element-wise addition of two series
* *Subtract*: **sub** — element-wise subtraction of two series
* *Multiply*: **mult** — element-wise multiplication of two series
* *Divide*: **div** — element-wise division of two series

Rolling aggregation operators:

* *Rolling Maximum*: **rolling_max** — rolling maximum over a window
* *Rolling Minimum*: **rolling_min** — rolling minimum over a window
* *Rolling Sum*: **rolling_sum** — rolling sum over a window

Mathematical transforms (wrapping NumPy math, TA-Lib ``MATH TRANSFORM`` and ``MATH OPERATORS`` group, and tulipy equivalents):

* *Inverse Sine*: **asin**
* *Inverse Cosine*: **acos**
* *Inverse Tangent*: **atan**
* *Ceiling*: **ceil**
* *Cosine*: **cos**
* *Hyperbolic Cosine*: **cosh**
* *Exponential*: **exp**
* *Floor*: **floor**
* *Natural Logarithm*: **ln**
* *Logarithm Base 10*: **log10**
* *Sine*: **sin**
* *Hyperbolic Sine*: **sinh**
* *Square Root*: **sqrt**
* *Tangent*: **tan**
* *Hyperbolic Tangent*: **tanh**

Index / position operators (TA-Lib ``MATH OPERATORS`` group):

* *Maximum Index*: **maxindex** — position of the rolling maximum within its window, counted from the oldest bar (0 = oldest, ``length - 1`` = current bar; a tie picks the oldest; a window holding a NaN gives NaN)
* *Minimum Index*: **minindex** — position of the rolling minimum within its window, counted the same way
* *Min-Max*: **minmax** — rolling minimum and maximum over a window
* *Min-Max Index*: **minmaxindex** — ``minindex`` and ``maxindex`` in one frame

Unlike TA-Lib's ``MAXINDEX``/``MININDEX``/``MINMAXINDEX``, which return the absolute array index, the three index operators are relative to the window: at bar ``i`` (its position in the series), TA-Lib's value is ``result + i - length + 1``, except on a tie, where TA-Lib may pick a later bar.

Tulipy extras (NumPy wrappers):

* *Absolute Value*: **npabs** — element-wise absolute value (tulipy: ``abs``)
* *Round*: **npround** — element-wise rounding (tulipy: ``round``)
* *Truncate*: **trunc** — element-wise truncation toward zero
* *To Degrees*: **todeg** — convert radians to degrees
* *To Radians*: **torad** — convert degrees to radians

Utility / signal functions (called as ``ta.crossover(a, b)`` and ``ta.lag(close)``, not via ``df.ta``):

* *Crossover*: **crossover** (returns 1 on the bar where ``a`` crosses above ``b``, 0 otherwise; ``asint=False`` returns booleans)
* *Lag*: **lag** (returns a Series shifted back by ``period`` bars, default 1; equivalent to tulipy ``lag``)

.. seealso::

   :doc:`indicator_support_matrix` — per-indicator table of which
   implementations (Native / TA-Lib / tulipy) back the indicators listed above.
