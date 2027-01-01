"""What the built package ships besides the code."""

import tomllib
from pathlib import Path

import pandas_ta_classic as ta


class TestPep561Marker:
    """The wheel shipped core.pyi but no py.typed, so a consumer's mypy ignored both.

    Proven from outside the repo against the installed wheel: before the marker,
    ``import pandas_ta_classic`` reported ``Skipping analyzing
    "pandas_ta_classic": module is installed, but missing library stubs or
    py.typed marker`` and every call through the stub went unchecked.
    """

    def test_py_typed_marker_ships_with_the_package(self):
        package_dir = Path(ta.__file__).parent
        marker = package_dir / "py.typed"
        assert marker.is_file(), "PEP 561 marker missing; consumers' mypy ignores core.pyi"
        # PEP 561 wants it empty; a "partial" line would mark a partial stub package.
        assert marker.read_bytes() == b""
        assert (package_dir / "core.pyi").is_file()


def test_every_package_is_listed_in_pyproject():
    """``pandas_ta_classic.math`` was missing from the list; the wheel held it only as package data."""
    root = Path(__file__).parents[2]
    listed = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["packages"]
    on_disk = [".".join(init.parent.relative_to(root).parts) for init in (root / "pandas_ta_classic").rglob("__init__.py")]
    assert sorted(listed) == sorted(on_disk)
