"""Candle patterns against the predicate tapes of TA-Lib's own regression test.

``test_oracle_registry.py`` compares every pattern with TA-Lib on market data,
where a pattern fires on a few bars and a bar on which one condition sits
exactly on its threshold hardly ever occurs: a ``<`` written as ``<=``, or
``i - 1`` written as ``i - 2``, passed it. TA-Lib's ``test_candlestick.c``
builds bars for that. For each pattern, a tape holds bars on which it fires
and, for each of its conditions, bars on which only that condition is false.
The tapes and TA-Lib's output for them are frozen in
``tests/fixtures/talib_candle_tapes.json`` (see
``generate_talib_candle_tapes.py``), so the comparison runs without TA-Lib.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pandas_ta_classic as ta

_FIXTURE = json.loads((Path(__file__).parents[1] / "fixtures" / "talib_candle_tapes.json").read_text(encoding="utf-8"))
TAPES = _FIXTURE["tapes"]

# Native patterns TA-Lib has no tape for, with the reason.
NO_TAPE = {"inside": "TA-Lib has no CDLINSIDE"}


def _ids() -> list[str]:
    seen: defaultdict[str, int] = defaultdict(int)
    ids = []
    for tape in TAPES:
        ids.append(f"{tape['pattern']}-{seen[tape['pattern']]}")
        seen[tape["pattern"]] += 1
    return ids


def test_every_pattern_has_a_tape():
    assert sorted(set(ta.ALL_PATTERNS) - {t["pattern"] for t in TAPES}) == sorted(NO_TAPE)
    assert {t["pattern"] for t in TAPES} <= set(ta.ALL_PATTERNS)


@pytest.mark.parametrize("tape", TAPES, ids=_ids())
def test_a_pattern_matches_talib_on_its_tape(tape):
    index = pd.RangeIndex(len(tape["expected"]))
    open_, high, low, close = (pd.Series(tape[key], index=index, dtype=float) for key in ("open", "high", "low", "close"))
    options = {"penetration": tape["penetration"]} if "penetration" in tape else {}
    result = ta.cdl_pattern(open_, high, low, close, name=tape["pattern"], **options).iloc[:, 0].to_numpy()
    expected = np.asarray(tape["expected"], dtype=float)
    wrong = np.flatnonzero(result != expected)
    if wrong.size:
        cases = defaultdict(list)
        for bar, _, what in tape["cases"]:
            cases[bar].append(what)
        shown = [f"bar {i}: {result[i]:g}, TA-Lib {expected[i]:g} ({'; '.join(cases[i]) or 'no case on this bar'})" for i in wrong[:10]]
        pytest.fail(f"cdl_{tape['pattern']} differs from {tape['talib']} on {wrong.size} of {len(expected)} bars:\n" + "\n".join(shown))
