"""Mutation testing: change one operator or constant at a time and see whether a test fails.

A surviving mutant is a change to the package that no test notices. Each run
does three things:

1. **Coverage map.** The whole suite runs once under coverage with one context
   per test (``--cov-context=test``, ``NUMBA_DISABLE_JIT=1`` so the ``@njit``
   kernels are measured), which records the tests that execute each line. A
   line run in a setup phase (``setup_class``, a class- or module-scoped
   fixture) counts for every test of that class, or every parametrisation of
   that function, since the tests after the first read its results without a
   context of their own. The map is reused until a file under
   ``pandas_ta_classic/`` or ``tests/`` changes.
2. **Mutants.** Every target file gets first-order mutants from its AST: a
   comparison flipped (``<`` to ``<=``, ``==`` to ``!=``), an arithmetic
   operator swapped, ``and``/``or`` swapped, ``not`` dropped, ``True``/``False``
   flipped, a number raised (``n`` to ``n + 1``, ``x`` to ``2 * x``). Type
   annotations, messages (logging, warnings, exception text, f-strings) and
   ``assert`` statements are left alone. A declared bound or default
   (``Bound(gt=0)``, ``= 14``) is mutated.
3. **Runs.** Each worker owns a copy of the repository. A mutant is written into
   the copy, the tests that cover its line run with ``-x``, and the file is
   restored. A line that runs at import time (a signature default, a module
   constant) has no test context; it gets the tests that cover the body of its
   function, or the file's tests.

Statuses: ``killed`` (pytest names a test that failed or could not be
collected), ``survived`` (every covering test passed), ``timeout``,
``not_covered`` (no test executes the line), ``error`` (pytest itself failed;
the output is kept). Results are appended to a JSON-lines file, so an
interrupted run resumes where it stopped. A killed mutant is done until its file
changes, an ``error`` runs again every time, any other after a change to the
package or the tests. One run at a time uses a work directory.
A survivor is either a gap in the tests or an equivalent mutant (one that
cannot change any result, such as ``x[x < 0] = 0`` to ``x[x <= 0] = 0``):
read each one before writing a test for it.

The full package is about 8,500 mutants and takes hours; run it on the files a
change touches. Needs ``pip install -e ".[test,mutation]"``.

Usage::

    python tools/mutate.py pandas_ta_classic/momentum/rsi.py     # one module
    python tools/mutate.py pandas_ta_classic/candles --workers 16
    python tools/mutate.py --report                               # survivors of the last run
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import io
import json
import os
import queue
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import tokenize
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "pandas_ta_classic"

# --- mutants ------------------------------------------------------------------

_CMP = {ast.Lt: ("<", "<="), ast.LtE: ("<=", "<"), ast.Gt: (">", ">="), ast.GtE: (">=", ">"), ast.Eq: ("==", "!="), ast.NotEq: ("!=", "==")}
_BIN = {ast.Add: ("+", "-"), ast.Sub: ("-", "+"), ast.Mult: ("*", "/"), ast.Div: ("/", "*"), ast.FloorDiv: ("//", "/"), ast.Mod: ("%", "*"),
        ast.Pow: ("**", "*"), ast.BitAnd: ("&", "|"), ast.BitOr: ("|", "&")}  # fmt: skip
_BOOL = {ast.And: ("and", "or"), ast.Or: ("or", "and")}
_CTRL_C = (-2, 0xC000013A)  # exit codes of a process that Ctrl-C ended: SIGINT, and Windows' STATUS_CONTROL_C_EXIT
_MESSAGE_CALLS = {"debug", "info", "warning", "error", "exception", "warn", "print"}


@dataclass(frozen=True)
class Mutant:
    line: int
    offset: int  # character offset of the replaced text in the source
    old: str
    new: str
    kind: str

    def apply(self, source: str) -> str:
        if source[self.offset : self.offset + len(self.old)] != self.old:
            raise ValueError(f"line {self.line}: expected {self.old!r} at offset {self.offset}, the file changed")
        return source[: self.offset] + self.new + source[self.offset + len(self.old) :]


def _lines(text: str) -> list[str]:
    """The lines as Python counts them: str.splitlines() also splits at a form feed or U+2028."""
    return list(io.StringIO(text, newline=""))


def _line_starts(text: str) -> list[int]:
    starts = [0]
    for line in _lines(text):
        starts.append(starts[-1] + len(line))
    return starts


def _untouched(tree: ast.AST) -> set[int]:
    """ids of the nodes no mutant may touch: annotations, messages, asserts."""
    skip: set[int] = set()

    def mark(node: ast.AST) -> None:
        skip.update(id(sub) for sub in ast.walk(node))

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
                if arg is None or arg.annotation is None:
                    continue
                ann = arg.annotation
                # Annotated[int, Bound(gt=0)]: the type is not code, the bound is
                if (
                    isinstance(ann, ast.Subscript)
                    and isinstance(ann.value, ast.Name)
                    and ann.value.id == "Annotated"
                    and isinstance(ann.slice, ast.Tuple)
                ):
                    mark(ann.slice.elts[0])
                else:
                    mark(ann)
            if node.returns is not None:
                mark(node.returns)
        elif isinstance(node, ast.AnnAssign):
            mark(node.annotation)
        elif _is_type_checking_block(node) or (isinstance(node, ast.Call) and _call_name(node) in _MESSAGE_CALLS):
            mark(node)
        elif isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            for part in [*node.exc.args, *node.exc.keywords]:
                mark(part)
        elif isinstance(node, (ast.JoinedStr, ast.Assert)):
            mark(node)
    return skip


def _is_type_checking_block(node: ast.AST) -> bool:
    return isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"


def _call_name(node: ast.Call) -> str:
    func = node.func
    return func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""


def _find_token(source: str, start: int, end: int, text: str) -> int | None:
    """Offset of the operator or keyword *text* between two operands."""
    segment = source[start:end]
    starts = _line_starts(segment)
    try:
        for tok in tokenize.generate_tokens(io.StringIO(segment).readline):
            if tok.type in (tokenize.OP, tokenize.NAME) and tok.string == text:
                return start + starts[tok.start[0] - 1] + tok.start[1]
    except (tokenize.TokenError, IndentationError):
        return None
    return None


def generate(source: str) -> list[Mutant]:
    """Every first-order mutant of *source* that still parses."""
    tree = ast.parse(source)
    lines, starts = _lines(source), _line_starts(source)
    skip = _untouched(tree)
    found: list[Mutant] = []

    def position(line: int, column: int) -> int:  # ast counts a column in UTF-8 bytes
        return starts[line - 1] + len(lines[line - 1].encode()[:column].decode())

    def begin(node: ast.AST) -> int:
        return position(node.lineno, node.col_offset)

    def finish(node: ast.AST) -> int:
        return position(node.end_lineno, node.end_col_offset)

    def add(offset: int | None, old: str, new: str, kind: str) -> None:
        if offset is not None:
            found.append(Mutant(source.count("\n", 0, offset) + 1, offset, old, new, kind))

    for node in ast.walk(tree):
        if id(node) in skip:
            continue
        if isinstance(node, ast.Compare):
            left = node.left
            for op, right in zip(node.ops, node.comparators):
                if pair := _CMP.get(type(op)):
                    add(_find_token(source, finish(left), begin(right), pair[0]), *pair, "compare")
                left = right
        elif isinstance(node, ast.BinOp) and (pair := _BIN.get(type(node.op))):
            add(_find_token(source, finish(node.left), begin(node.right), pair[0]), *pair, "arithmetic")
        elif isinstance(node, ast.AugAssign) and (pair := _BIN.get(type(node.op))):
            add(_find_token(source, finish(node.target), begin(node.value), pair[0] + "="), pair[0] + "=", pair[1] + "=", "arithmetic")
        elif isinstance(node, ast.BoolOp):
            pair = _BOOL[type(node.op)]
            for a, b in zip(node.values, node.values[1:]):
                add(_find_token(source, finish(a), begin(b), pair[0]), *pair, "boolean")
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            add(begin(node), source[begin(node) : begin(node.operand)], "", "not")
        elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
            add(begin(node), str(node.value), str(not node.value), "constant")
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            text = source[begin(node) : finish(node)]
            if isinstance(node.value, int):
                new = str(node.value + 1)
            else:
                new = repr(node.value * 2) if node.value else "1.0"
            add(begin(node), text, new, "constant")

    mutants = []
    for mutant in sorted(found, key=lambda m: m.offset):
        try:
            ast.parse(mutant.apply(source))
        except SyntaxError:
            continue
        mutants.append(mutant)
    return mutants


# --- coverage map ---------------------------------------------------------------


def _state() -> str:
    """Hash of this repository's path and of every file of the package and the tests."""
    digest = hashlib.sha256(str(ROOT).encode())
    for path in sorted(p for d in (PACKAGE, "tests") for p in (ROOT / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def build_coverage(db: Path, workers: int) -> None:
    print(f"coverage map: running the suite once ({db})", flush=True)
    partial = db.with_name(f"partial-{db.name}")  # db exists only once a whole run has passed
    env = {**os.environ, "COVERAGE_FILE": str(partial), "NUMBA_DISABLE_JIT": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": str(ROOT)}
    cmd = [sys.executable, "-m", "pytest", "tests/", "-q", "-p", "no:cacheprovider", f"--cov={PACKAGE}", "--cov-context=test", "--cov-report="]
    if workers > 1:
        cmd += ["-n", str(workers)]
    proc = subprocess.run(cmd, check=False, cwd=ROOT, env=env)
    if proc.returncode != 0:
        raise SystemExit(f"the suite fails without any mutant (exit {proc.returncode}); fix that first")
    partial.replace(db)


def collect_tests(path: Path) -> None:
    """Write every test node id to ``path`` (``pytest --collect-only -q``)."""
    env = {**os.environ, "NUMBA_DISABLE_JIT": "1", "PYTHONPATH": str(ROOT)}
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "--collect-only", "-q", "-p", "no:cacheprovider"],
        check=False, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )  # fmt: skip
    if proc.returncode != 0:
        raise SystemExit(f"collecting the tests failed (exit {proc.returncode}):\n{proc.stdout[-2000:]}{proc.stderr[-2000:]}")
    path.write_text("\n".join(line for line in proc.stdout.splitlines() if "::" in line) + "\n", encoding="utf-8")


def _test_group(node: str) -> str:
    """The tests one setup serves: the class of a method, every parametrisation of a function."""
    parts = node.split("::")
    return "::".join(parts[:2]) if len(parts) > 2 else node.split("[", 1)[0]


def context_tests(contexts: dict[int, str], collected: list[str]) -> dict[int, set[str]]:
    """{context id: the tests a line recorded in that context can fail}.

    A ``run`` context is its own test. A ``setup`` or ``teardown`` context stands for every test
    of its group: ``setup_class`` and wider fixtures run in the setup phase of the first test that
    needs them, and the tests after it read the results without executing a package line, so they
    have no context of their own.
    """
    groups: dict[str, set[str]] = {}
    for node in collected:
        groups.setdefault(_test_group(node), set()).add(node)
    out = {}
    for i, context in contexts.items():
        node, _, phase = context.rpartition("|")
        out[i] = {node} if phase == "run" else groups.get(_test_group(node), set()) | {node}
    return out


def covering_tests(db: Path, collected: list[str]) -> dict[str, dict[int, set[str]]]:
    """{file relative to the repository: {line: test node ids}}."""
    from coverage.numbits import numbits_to_nums

    con = sqlite3.connect(db)
    contexts = context_tests({i: c for i, c in con.execute("select id, context from context") if c}, collected)
    files = {}
    for i, path in con.execute("select id, path from file"):
        try:
            files[i] = Path(path).resolve().relative_to(ROOT).as_posix()
        except ValueError:
            continue
    lines: dict[str, dict[int, set[str]]] = {}
    for file_id, context_id, bits in con.execute("select file_id, context_id, numbits from line_bits"):
        if context_id in contexts and file_id in files:
            per_file = lines.setdefault(files[file_id], {})
            for n in numbits_to_nums(bits):
                per_file.setdefault(n, set()).update(contexts[context_id])
    con.close()
    return lines


def tests_for(mutant: Mutant, lines: dict[int, set[str]], functions: list[tuple[int, int, int]]) -> set[str]:
    if tests := lines.get(mutant.line):
        return tests
    # Import-time line: a signature default or decorator is exercised by the tests that call the
    # function, a module constant by the file's tests. A line inside a function body that no test
    # reaches stays uncovered.
    signature = [f for f in functions if f[0] <= mutant.line < f[1]]
    if signature:
        _, body, end = min(signature, key=lambda f: f[2] - f[0])
        return set().union(*(lines.get(n, set()) for n in range(body, end + 1)))
    if any(start <= mutant.line <= end for start, _, end in functions):
        return set()
    return set().union(*lines.values()) if lines else set()


def _functions(source: str) -> list[tuple[int, int, int]]:
    """(first decorator line, first body line, last line) of every function."""
    return [
        (n.lineno - len(n.decorator_list), n.body[0].lineno, n.end_lineno or n.lineno)  # parse() always sets end_lineno
        for n in ast.walk(ast.parse(source))
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def _ordered(tests: set[str]) -> list[str]:
    """Direct indicator tests first (they kill most mutants soonest), registry-wide sweeps last."""
    rank = {"tests/indicators": 0, "tests/oracle": 1, "tests/api": 2, "tests/utils": 2, "tests/snapshots": 3, "tests/contracts": 4, "tests/meta": 5}
    return sorted(tests, key=lambda t: (next((r for prefix, r in rank.items() if t.startswith(prefix)), 3), t))


# --- runs -------------------------------------------------------------------------


def make_copy(dst: Path, workdir: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    ignore = shutil.ignore_patterns(
        ".git", "__pycache__", "*.pyc", ".venv", ".hypothesis", ".mypy_cache", ".ruff_cache", "build", "dist", workdir.name
    )
    shutil.copytree(ROOT, dst, ignore=ignore)
    probe = subprocess.run(
        [sys.executable, "-c", f"import {PACKAGE}; print({PACKAGE}.__file__)"], check=False, cwd=dst, env=_env(dst), capture_output=True, text=True
    )
    if not Path(probe.stdout.strip()).is_relative_to(dst):
        raise SystemExit(f"the copy {dst} imports {PACKAGE} from {probe.stdout.strip() or probe.stderr.strip()}, not from itself")


def _git_dir() -> str:
    return subprocess.run(["git", "rev-parse", "--absolute-git-dir"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


_GIT_DIR = ""


def _env(copy: Path) -> dict[str, str]:
    # The tests that list tracked files run git in the copy; point it at this repository.
    return {**os.environ, "NUMBA_DISABLE_JIT": "1", "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": str(copy),
            "GIT_DIR": _GIT_DIR, "GIT_WORK_TREE": str(copy)}  # fmt: skip


def _pytest(copy: Path, tests: list[str], deadline: float) -> tuple[int | str, str]:
    argfile = copy / ".mutation-tests"
    argfile.write_text("\n".join(tests), encoding="utf-8")
    cmd = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "--no-header", f"@{argfile}"]
    try:
        proc = subprocess.run(cmd, check=False, cwd=copy, env=_env(copy), capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=max(1.0, deadline - time.monotonic()))  # fmt: skip
    except subprocess.TimeoutExpired:
        return "timeout", ""
    return proc.returncode, proc.stdout + proc.stderr


def run_mutant(copy: Path, rel: str, mutant: Mutant, tests: list[str], timeout: float) -> dict:
    target = copy / rel
    with open(target, encoding="utf-8", newline="") as f:
        original = f.read()
    started = time.monotonic()
    try:
        with open(target, "w", encoding="utf-8", newline="") as f:
            f.write(mutant.apply(original))
        code, output = _pytest(copy, tests, started + timeout)
        if code == 4 and "found no collectors" not in output:
            # A test id built from the mutated value (a default in a parametrize id) no longer
            # exists: run those test functions with all their parameters instead.
            code, output = _pytest(copy, list(dict.fromkeys(t.split("[", 1)[0] for t in tests)), started + timeout)
    finally:
        with open(target, "w", encoding="utf-8", newline="") as f:
            f.write(original)
    # The exit code alone kills nothing: Python exits with 1 when it cannot start, and pytest with 2 for Ctrl-C.
    killer = next((line for line in output.splitlines() if line.startswith(("FAILED ", "ERROR "))), "") if code in (1, 2) else ""
    if code == 4 and "found no collectors" in output:
        killer = "found no collectors"  # the mutant breaks the import of a test module
    if killer:
        status = "killed"
    elif code in _CTRL_C or (code != 0 and "KeyboardInterrupt" in output):
        status = "interrupted"  # Ctrl-C reaches the tests too
    else:
        status = {0: "survived", "timeout": "timeout", 5: "not_covered"}.get(code, "error")
    return {"status": status, "seconds": round(time.monotonic() - started, 1), "killer": killer[:300], "output": output[-3000:] if status == "error" else ""}


def _source(path: Path) -> tuple[str, str]:
    """(text, hash) of a source file; a result counts only for the source it was measured on."""
    with open(path, encoding="utf-8", newline="") as f:
        source = f.read()
    return source, hashlib.sha256(source.encode()).hexdigest()[:16]


def _read_results(results: Path) -> list[dict]:
    """The results so far, without the line a killed run left unfinished."""
    text = results.read_text(encoding="utf-8")
    return [json.loads(line) for line in text[: text.rfind("\n") + 1].splitlines()]


def run(targets: list[Path], workdir: Path, workers: int, timeout: float, results: Path) -> None:
    workdir.mkdir(parents=True, exist_ok=True)
    # A second run would replace the copies and the map under the first one. The system drops
    # the database lock with the process, so a killed run leaves none behind.
    with contextlib.closing(sqlite3.connect(workdir / "lock.sqlite", timeout=0, isolation_level=None)) as lock:
        try:
            lock.execute("begin exclusive")
        except sqlite3.OperationalError as error:
            raise SystemExit(f"another run uses {workdir} ({error}); pass another --workdir") from error
        _run(targets, workdir, workers, timeout, results)


def _run(targets: list[Path], workdir: Path, workers: int, timeout: float, results: Path) -> None:
    global _GIT_DIR
    _GIT_DIR = _git_dir()
    db = workdir / "coverage.sqlite"
    collected = workdir / "tests.txt"
    state, built = _state(), workdir / "state.txt"
    if not built.exists() or built.read_text(encoding="utf-8") != state:
        built.unlink(missing_ok=True)
        collect_tests(collected)
        build_coverage(db, workers)
        built.write_text(state, encoding="utf-8")  # last: the map and the test list are whole
    coverage = covering_tests(db, collected.read_text(encoding="utf-8").splitlines())

    done = set()
    if results.exists():
        with open(results, "r+b") as f:
            f.truncate(f.read().rfind(b"\n") + 1)  # the next result starts on its own line
        done = {(r["file"], r["sha"], r["offset"], r["new"]) for r in _read_results(results)
                if r["status"] == "killed" or (r["status"] != "error" and r["state"] == state)}  # fmt: skip

    jobs: queue.Queue = queue.Queue()
    for path in targets:
        rel = path.relative_to(ROOT).as_posix()
        source, sha = _source(path)
        lines, functions = coverage.get(rel, {}), _functions(source)
        for mutant in generate(source):
            if (rel, sha, mutant.offset, mutant.new) not in done:
                jobs.put((rel, sha, mutant, _ordered(tests_for(mutant, lines, functions))))
    total = jobs.qsize()
    print(f"{total} mutants in {len(targets)} files ({len(done)} done before), {workers} workers", flush=True)
    if not total:
        return

    copies = [workdir / "copies" / f"w{i}" for i in range(min(workers, total))]
    for copy in copies:
        make_copy(copy, workdir)

    lock, count, stop = threading.Lock(), [0], threading.Event()

    def work(copy: Path) -> None:
        while not stop.is_set():
            try:
                rel, sha, mutant, tests = jobs.get_nowait()
            except queue.Empty:
                return
            outcome = run_mutant(copy, rel, mutant, tests, timeout) if tests else {"status": "not_covered", "seconds": 0, "killer": "", "output": ""}
            if outcome["status"] == "interrupted":
                stop.set()
            if stop.is_set():  # Ctrl-C may have cut this run short as well
                return
            record = {"file": rel, "sha": sha, "state": state, **asdict(mutant), "tests": len(tests), **outcome}
            with lock:
                with open(results, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
                count[0] += 1
                if record["status"] != "killed" or count[0] % 50 == 0:
                    print(
                        f"[{count[0]}/{total}] {record['status']:<11} {rel}:{mutant.line} {mutant.old!r} -> {mutant.new!r} ({record['seconds']} s)",
                        flush=True,
                    )

    threads = [threading.Thread(target=work, args=(copy,)) for copy in copies]
    for t in threads:
        t.start()
    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        stop.set()
        raise


# --- report -----------------------------------------------------------------------


def report(results: Path) -> None:
    if not results.exists():
        raise SystemExit(f"no results at {results}")
    # A mutant's last result counts, and only for the source as it is now.
    sources = {file: _source(ROOT / file) for file in {r["file"] for r in _read_results(results)} if (ROOT / file).exists()}
    latest = {(r["file"], r["offset"], r["new"]): r for r in _read_results(results) if r["sha"] == sources.get(r["file"], ("", ""))[1]}
    records = list(latest.values())
    counts: dict[str, int] = {}
    for r in records:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    tested = counts.get("killed", 0) + counts.get("survived", 0)
    print(", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if tested:
        print(f"score: {counts.get('killed', 0) / tested:.1%} of the {tested} covered mutants killed")
    for status in ("survived", "not_covered", "timeout", "error"):
        rows = sorted((r for r in records if r["status"] == status), key=lambda r: (r["file"], r["offset"]))
        if not rows:
            continue
        print(f"\n== {status} ({len(rows)})")
        for r in rows:
            text = _lines(sources[r["file"]][0])[r["line"] - 1].strip()
            print(f"{r['file']}:{r['line']}  {r['old']!r} -> {r['new']!r}  | {text[:110]}")


# --- main -------------------------------------------------------------------------


def _targets(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for name in paths or [PACKAGE]:
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT / PACKAGE):
            raise SystemExit(f"{name}: only files under {PACKAGE}/ can be mutated")
        if path.is_dir():
            files += sorted(p for p in path.rglob("*.py") if p.name != "_version.py")
        elif path.suffix == ".py" and path.exists():
            files.append(path)
        else:
            raise SystemExit(f"{name}: no such Python file or directory")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("targets", nargs="*", help=f"files or directories under {PACKAGE}/ (default: all of it)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="parallel copies (default: half the CPUs)")
    parser.add_argument("--timeout", type=float, default=900, help="seconds per mutant (default: 900)")
    parser.add_argument("--workdir", type=Path, default=Path(tempfile.gettempdir()) / "pandas-ta-mutation", help="coverage map and copies")
    parser.add_argument("--results", type=Path, help="JSON-lines results (default: <workdir>/results.jsonl); an existing file is resumed")
    parser.add_argument("--report", action="store_true", help="print the survivors of the results file and exit")
    args = parser.parse_args()
    if args.workers < 1 or args.timeout <= 0:
        parser.error("--workers must be >= 1 and --timeout > 0")
    sys.stdout.reconfigure(errors="backslashreplace")  # a survivor's source line may hold what the console cannot print
    results = args.results or args.workdir / "results.jsonl"
    if not args.report:
        run(_targets(args.targets), args.workdir.resolve(), args.workers, args.timeout, results)
    report(results)


if __name__ == "__main__":
    main()
