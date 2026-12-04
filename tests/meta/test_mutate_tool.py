"""tools/mutate.py changes code, not the text around it (annotations, messages, asserts)."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "tools" / "mutate.py"
_SPEC = importlib.util.spec_from_file_location("mutate", _PATH)
mutate = importlib.util.module_from_spec(_SPEC)
sys.modules.setdefault("mutate", mutate)  # dataclasses look the module up
_SPEC.loader.exec_module(mutate)

SOURCE = '''\
from typing import Annotated


def f(x: int | None, n: Annotated[int, Bound(gt=0)] = 3, flag: bool = False) -> int | float:
    """Docstring 1 < 2."""
    logger.warning(f"x={x + 1}")
    assert n > 0
    if x is None or not flag:
        raise ValueError("needs 2 > 1")
    y: float = x * 2.5
    y += 1
    return y if y <= 10 and n != 1 else -y
'''


@pytest.fixture(scope="module")
def mutants():
    return mutate.generate(SOURCE)


def test_every_mutant_changes_one_spot_and_parses(mutants):
    for m in mutants:
        mutated = m.apply(SOURCE)
        assert mutated != SOURCE
        assert SOURCE[: m.offset] == mutated[: m.offset]
        compile(mutated, "<mutant>", "exec")


def test_the_expected_mutants(mutants):
    found = {(m.line, m.old, m.new) for m in mutants}
    assert found == {
        (4, "0", "1"),  # the declared bound
        (4, "3", "4"),  # the default
        (4, "False", "True"),
        (8, "or", "and"),
        (8, "not ", ""),
        (10, "*", "/"),
        (10, "2.5", "5.0"),
        (11, "+=", "-="),
        (11, "1", "2"),
        (12, "<=", "<"),
        (12, "10", "11"),
        (12, "and", "or"),
        (12, "!=", "=="),
        (12, "1", "2"),
    }


def test_annotations_messages_and_asserts_are_left_alone(mutants):
    # int | None (line 4), the f-string and logging (6), the assert (7), the
    # exception text (9) and the variable annotation (10) carry no mutant.
    assert {m.line for m in mutants} == {4, 8, 10, 11, 12}
    assert not [m for m in mutants if m.line == 4 and m.old == "|"]


def test_apply_refuses_a_changed_file(mutants):
    with pytest.raises(ValueError, match="the file changed"):
        mutants[0].apply("#" + SOURCE)


@pytest.mark.parametrize("text", ["\u00e9", "\U0001f600", "\x0c", "\u2028"], ids=["accent", "emoji", "form-feed", "line-separator"])
def test_a_mutant_hits_its_number_after_any_character(text):
    # ast counts columns in UTF-8 bytes, and only a newline ends a line of source
    source = f'x = "{text}" if 10 < 20 else 30\ny = 40\n'
    found = {(m.line, m.old, m.new) for m in mutate.generate(source)}
    assert found == {(1, "10", "11"), (1, "<", "<="), (1, "20", "21"), (1, "30", "31"), (2, "40", "41")}


def test_a_failed_coverage_run_leaves_no_map(tmp_path, monkeypatch):
    """The next run takes an existing map as valid and would call every mutant killed by the failing test."""

    def failing_suite(cmd, env, **_):
        Path(env["COVERAGE_FILE"]).write_text("half a map", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(mutate.subprocess, "run", failing_suite)
    db = tmp_path / "coverage.sqlite"
    with pytest.raises(SystemExit, match="fails without any mutant"):
        mutate.build_coverage(db, 1)
    assert not db.exists()


def test_a_setup_context_stands_for_every_test_it_serves():
    # setup_class runs in the setup phase of the class's first test; the class's other tests
    # read its results without executing a package line, so they have no context of their own.
    contexts = {
        1: "tests/a.py::TestSnap::test_x|setup",
        2: "tests/a.py::TestSnap::test_x|run",
        3: "tests/a.py::test_f[1]|setup",
        4: "tests/b.py::test_g|run",
    }
    collected = [
        "tests/a.py::TestSnap::test_x",
        "tests/a.py::TestSnap::test_y",
        "tests/a.py::test_f[1]",
        "tests/a.py::test_f[2]",
        "tests/b.py::test_g",
    ]
    assert mutate.context_tests(contexts, collected) == {
        1: {"tests/a.py::TestSnap::test_x", "tests/a.py::TestSnap::test_y"},
        2: {"tests/a.py::TestSnap::test_x"},
        3: {"tests/a.py::test_f[1]", "tests/a.py::test_f[2]"},
        4: {"tests/b.py::test_g"},
    }
