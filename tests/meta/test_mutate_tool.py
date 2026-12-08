"""tools/mutate.py changes code, not the text around it (annotations, messages, asserts)."""

import importlib.util
import io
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


class _Project:
    """A repository of one module and one test, with everything slow replaced."""

    def __init__(self, root: Path, workdir: Path, monkeypatch):
        self.root, self.workdir, self.results = root, workdir, workdir / "results.jsonl"
        self.maps, self.ran, self.answer = 0, [], (0, "")
        (root / "pandas_ta_classic").mkdir(parents=True)
        (root / "tests").mkdir()
        self.module = root / "pandas_ta_classic" / "m.py"
        self.module.write_text("x = 1 < 2\n", encoding="utf-8")
        (root / "tests" / "test_m.py").write_text("", encoding="utf-8")
        monkeypatch.setattr(mutate, "ROOT", root)
        monkeypatch.setattr(mutate, "_git_dir", lambda: "")
        monkeypatch.setattr(mutate, "collect_tests", lambda path: path.write_text("", encoding="utf-8"))
        monkeypatch.setattr(mutate, "build_coverage", self._build)
        monkeypatch.setattr(mutate, "covering_tests", lambda db, collected: {"pandas_ta_classic/m.py": {1: {"tests/test_m.py::test"}}})
        monkeypatch.setattr(mutate, "make_copy", lambda dst, workdir: self._copy(dst))
        monkeypatch.setattr(mutate, "_pytest", self._pytest)

    def _build(self, db, workers):
        self.maps += 1
        db.write_text("", encoding="utf-8")

    def _copy(self, dst):
        (dst / "pandas_ta_classic").mkdir(parents=True, exist_ok=True)
        (dst / "pandas_ta_classic" / "m.py").write_bytes(self.module.read_bytes())

    def _pytest(self, copy, tests, deadline):
        self.ran.append((copy / "pandas_ta_classic" / "m.py").read_text(encoding="utf-8").strip())
        return self.answer

    def run(self) -> int:
        """Run the mutants and return how many ran."""
        before = len(self.ran)
        mutate.run([self.module], self.workdir, 1, 60, self.results)
        return len(self.ran) - before


@pytest.fixture
def project(tmp_path, monkeypatch):
    return _Project(tmp_path / "repo", tmp_path / "work", monkeypatch)


def test_the_map_holds_for_one_state_of_one_repository(project, tmp_path, monkeypatch):
    project.run()
    project.run()
    assert project.maps == 1
    (project.root / "tests" / "test_m.py").unlink()  # a deleted test leaves no newer file behind
    project.run()
    assert project.maps == 2
    other = _Project(tmp_path / "other", project.workdir, monkeypatch)  # a second worktree
    other.run()
    assert other.maps == 1


def test_a_survivor_runs_again_after_the_tests_change_and_a_killed_mutant_does_not(project):
    assert project.run() == 3
    assert project.run() == 0
    (project.root / "tests" / "test_m.py").write_text("# a new test", encoding="utf-8")
    project.answer = (1, "FAILED tests/test_m.py::test")
    assert project.run() == 3
    (project.root / "tests" / "test_m.py").write_text("# another one", encoding="utf-8")
    assert project.run() == 0


def test_ctrl_c_records_nothing_and_stops(project):
    """pytest exits with 2 for Ctrl-C, as it does for a mutant that breaks collection."""
    project.answer = (2, "!!!!!!!! KeyboardInterrupt !!!!!!!!")
    assert project.run() == 1
    assert not project.results.exists()
    project.answer = (2, "ERROR tests/test_m.py - NameError\n!!!!!!!! Interrupted: 1 error during collection !!!!!!!!")
    assert project.run() == 3
    assert '"status": "killed"' in project.results.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "answer",
    [(1, "Traceback (most recent call last):\nKeyboardInterrupt"), (3221225786, ""), (-2, "")],
    ids=["traceback", "windows", "posix"],
)
def test_ctrl_c_while_pytest_starts_records_nothing(project, answer):
    """Python then exits with 1, as pytest does for a failing test, or the system ends it without a word."""
    project.answer = answer
    assert project.run() == 1
    assert not project.results.exists()


@pytest.mark.parametrize("code", [1, 2])
def test_only_a_named_test_kills_a_mutant(project, code):
    """pytest can exit with 1 or 2 without running a test, as when its directory is gone. Such a mutant runs again."""
    project.answer = (code, "FileNotFoundError: [Errno 2] No such file or directory")
    assert project.run() == 3
    assert '"status": "killed"' not in project.results.read_text(encoding="utf-8")
    project.answer = (1, "FAILED tests/test_m.py::test")
    assert project.run() == 3


def test_a_second_run_in_the_same_workdir_is_refused(project, monkeypatch):
    """It would replace the copies, the map and the results under the first run."""
    copy, refused = mutate.make_copy, []

    def start_a_second_run(dst, workdir):
        monkeypatch.setattr(mutate, "make_copy", copy)
        with pytest.raises(SystemExit, match="--workdir") as error:
            project.run()
        refused.append(error)
        copy(dst, workdir)

    monkeypatch.setattr(mutate, "make_copy", start_a_second_run)
    assert project.run() == 3
    assert refused


def test_a_run_resumes_after_an_unfinished_line(project, capsys):
    project.run()
    whole = project.results.read_bytes()
    project.results.write_bytes(whole[:-20])
    assert project.run() == 1
    assert len(project.results.read_text(encoding="utf-8").splitlines()) == 3


def test_the_report_counts_each_mutant_once_and_only_for_the_source_as_it_is(project, capsys):
    project.run()
    (project.root / "tests" / "test_m.py").write_text("# a new test", encoding="utf-8")
    project.answer = (1, "FAILED tests/test_m.py::test")
    project.run()
    capsys.readouterr()
    mutate.report(project.results)
    assert capsys.readouterr().out.splitlines()[0] == "killed 3"
    project.module.write_text("x = 3 > 2\n", encoding="utf-8")
    mutate.report(project.results)
    assert "killed" not in capsys.readouterr().out


def test_the_report_prints_any_source_on_any_console(project, monkeypatch):
    project.module.write_text("x = 1 < 2  # a → b\n", encoding="utf-8")
    project.run()
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    monkeypatch.setattr(sys, "argv", ["mutate.py", "--report", "--results", str(project.results)])
    mutate.main()
    console.flush()
    assert rb"a \u2192 b" in console.buffer.getvalue()
