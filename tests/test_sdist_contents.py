"""What the source distribution is allowed to carry.

Hatchling's default sdist is every file git tracks. A file added at the
repository root for development therefore ships to PyPI without anyone
deciding that it should, and nothing notices: the wheel is unaffected, the
suite imports from the source tree, and ``twine check`` looks at metadata, not
at contents.

So ``pyproject.toml`` names what goes in (``[tool.hatch.build.targets.sdist]``)
and this file builds the archive with the project's own build backend and
fails on anything else. Adding a file to a release is two deliberate edits, the
include list and the rules below, and not a side effect of ``git add``.
"""

from __future__ import annotations

import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# Files at the top of the archive. The first four are named in pyproject.toml.
# ``PKG-INFO`` is written by the build backend, and ``.gitignore`` is one
# hatchling always adds and cannot be told to leave out.
_TOP_LEVEL_FILES = frozenset(
    {"README.md", "LICENSE", "CHANGELOG.md", "pyproject.toml", "PKG-INFO", ".gitignore"}
)


def _is_meant_to_ship(member: str) -> bool:
    """Whether one path inside the sdist is on the allow-list."""
    path = PurePosixPath(member)
    if len(path.parts) == 1:
        return member in _TOP_LEVEL_FILES
    if path.parts[0] == "mnemoverse":
        return path.suffix == ".py" or path.name == "py.typed"
    if path.parts[0] == "tests":
        return path.suffix == ".py"
    return False


@pytest.fixture(scope="module")
def sdist_members(tmp_path_factory: pytest.TempPathFactory) -> frozenset[str]:
    """Build the sdist and return its file paths, without the ``name-version/`` prefix.

    Built with ``python -m hatchling``, the backend ``[build-system]`` names
    and the one ``python -m build`` calls at release time. It is in the ``dev``
    extra so the build needs no network and no isolated environment.
    """
    out_dir = tmp_path_factory.mktemp("sdist")
    built = subprocess.run(
        [sys.executable, "-m", "hatchling", "build", "-t", "sdist", "-d", str(out_dir)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert built.returncode == 0, (
        "building the sdist failed (is the dev extra installed? it brings hatchling):\n"
        f"{built.stdout}\n{built.stderr}"
    )
    archives = list(out_dir.glob("*.tar.gz"))
    assert len(archives) == 1, f"expected one sdist, found {[a.name for a in archives]}"

    with tarfile.open(archives[0]) as archive:
        names = [member.name for member in archive.getmembers() if member.isfile()]
    # Every path sits under one "mnemoverse-<version>/" directory.
    return frozenset(str(PurePosixPath(*PurePosixPath(name).parts[1:])) for name in names)


def test_sdist_carries_nothing_outside_the_allow_list(sdist_members: frozenset[str]) -> None:
    unexpected = sorted(member for member in sdist_members if not _is_meant_to_ship(member))

    assert unexpected == [], (
        f"the sdist would publish files nobody listed: {unexpected}. If one is meant to ship, "
        "add it to [tool.hatch.build.targets.sdist] in pyproject.toml and to the rules in "
        "this file; otherwise it stays out by not being listed."
    )


def test_sdist_does_not_carry_a_copy_of_the_api_schema(sdist_members: frozenset[str]) -> None:
    """The file this guard was written for, named so the failure says what came back."""
    assert [m for m in sdist_members if PurePosixPath(m).name == "_openapi.json"] == []


def test_sdist_still_carries_everything_a_build_needs(sdist_members: frozenset[str]) -> None:
    """The other side of an allow-list: it must not drop what was meant to ship.

    The wheel a release uploads is built from this archive, so a package file
    missing here is missing from ``pip install`` too.
    """
    package_files = {
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "mnemoverse").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    assert "mnemoverse/py.typed" in package_files  # the walk found the real package

    missing = sorted((package_files | (_TOP_LEVEL_FILES - {".gitignore"})) - sdist_members)

    assert missing == []
    assert any(member.startswith("tests/") for member in sdist_members)
