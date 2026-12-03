"""The standard-library lint fallback.

``make lint`` prefers ruff and falls back to ``scripts/check_style.py`` when ruff is
not installed - the case on an air-gapped machine, and the case this repository is
built in. A fallback nobody tests is a fallback that fails on the day it is needed,
so these tests feed it files with known problems and assert it finds them.

The last test is the useful one: run the checker over this repository and expect it
to be clean, which makes "the lint target passes" a property of the build rather
than a claim in the README.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CHECKER = os.path.join(ROOT, "scripts", "check_style.py")


def _load():
    spec = importlib.util.spec_from_file_location("jevkit_check_style", CHECKER)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def _problems(source: str) -> list[str]:
    import tempfile

    checker = _load()
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as handle:
        handle.write(source)
        path = handle.name
    try:
        return [problem.message for problem in checker.check_file(path)]
    finally:
        os.unlink(path)


def test_an_unused_import_is_found() -> None:
    messages = _problems("import json\n\n\nVALUE = 1\n")
    assert any("unused import 'json'" in message for message in messages)


def test_a_used_import_is_not_reported() -> None:
    assert _problems("import json\n\nVALUE = json.dumps({})\n") == []


def test_a_name_used_only_in_all_is_not_reported() -> None:
    assert _problems('import json\n\n__all__ = ["json"]\n') == []


def test_a_bare_except_is_found() -> None:
    messages = _problems("try:\n    VALUE = 1\nexcept:\n    VALUE = 2\n")
    assert any("bare 'except:'" in message for message in messages)


def test_a_print_in_a_library_module_is_found() -> None:
    messages = _problems("print('hello')\n")
    assert any("print() in a library module" in message for message in messages)


def test_a_syntax_error_is_reported_rather_than_raised() -> None:
    messages = _problems("def broken(:\n")
    assert messages and messages[0].startswith("syntax error")


def test_the_checker_runs_as_a_command_and_reports_a_count(tmp_path) -> None:
    clean = tmp_path / "clean.py"
    clean.write_text("VALUE = 1\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, CHECKER, str(clean)], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0
    assert "1 files clean" in result.stdout


def test_the_checker_exits_non_zero_on_a_problem(tmp_path) -> None:
    dirty = tmp_path / "dirty.py"
    dirty.write_text("import os\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, CHECKER, str(dirty)], capture_output=True, text=True, check=False
    )

    assert result.returncode == 1
    assert "unused import 'os'" in result.stdout


def test_this_repository_is_clean() -> None:
    """``make lint`` passes on the tree it ships with, not just on fixtures."""

    checker = _load()
    files = checker.python_files(["packages", "tests", "scripts"])
    assert files, "the checker found no files, which means it is looking in the wrong place"

    problems: list[str] = []
    for path in files:
        problems.extend(str(problem) for problem in checker.check_file(path))

    assert problems == [], "\n".join(problems[:20])
