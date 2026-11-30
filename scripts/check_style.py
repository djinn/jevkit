#!/usr/bin/env python3
"""Standard-library style checks, so ``make lint`` works on an air-gapped machine.

`ruff` is the intended linter and stays in the dev extras. It is not a runtime
dependency, and a build machine that cannot reach a package index cannot install it,
so the alternative to this script is a lint target that fails for a reason unrelated
to the code.

What is checked here is the small set of things that have actually bitten this
repository:

* every file parses (a syntax error found by lint is cheaper than by pytest);
* no unused imports - they survive review because nothing exercises the namespace
  they pollute;
* no bare ``except:`` - it swallows KeyboardInterrupt and turns a bug into silence;
* no ``print`` in library modules. Output belongs to the CLI, which is where a
  caller expects it; a stray print inside the inference path corrupts a JSON stream.

It is deliberately not a formatter and does not pretend to be one.
"""

from __future__ import annotations

import argparse
import ast
import os
import sys
from typing import Iterable, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_TARGETS = ("packages", "tests", "scripts")
SKIP_DIRECTORIES = {"__pycache__", ".git", "build", "dist", "artifacts"}

# The CLI is allowed to print: that is its job. Everything else returns data.
PRINT_ALLOWED = ("cli", "scripts", "tests", "acceptance")


class Problem:
    def __init__(self, path: str, line: int, message: str) -> None:
        self.path = path
        self.line = line
        self.message = message

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.message}"


def python_files(targets: Iterable[str]) -> list[str]:
    found: list[str] = []
    for target in targets:
        path = target if os.path.isabs(target) else os.path.join(ROOT, target)
        if os.path.isfile(path):
            found.append(path)
            continue
        for root, directories, files in os.walk(path):
            directories[:] = sorted(name for name in directories if name not in SKIP_DIRECTORIES)
            for name in sorted(files):
                if name.endswith(".py"):
                    found.append(os.path.join(root, name))
    return sorted(set(found))


def _bound_names(node: ast.AST) -> list[str]:
    names: list[str] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            names.append(alias.asname or alias.name.split(".")[0])
    elif isinstance(node, ast.ImportFrom):
        for alias in node.names:
            if alias.name == "*":
                continue
            names.append(alias.asname or alias.name)
    return names


def _used_names(tree: ast.AST) -> set[str]:
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            base = node
            while isinstance(base, ast.Attribute):
                base = base.value
            if isinstance(base, ast.Name):
                used.add(base.id)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # ``__all__`` and annotations spelled as strings both reference names.
            used.add(node.value.split(".")[0])
    return used


def check_file(path: str) -> list[Problem]:
    problems: list[Problem] = []
    try:
        with open(path, encoding="utf-8") as handle:
            source = handle.read()
    except OSError as exc:
        return [Problem(path, 0, f"could not be read: {exc}")]
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return [Problem(path, exc.lineno or 0, f"syntax error: {exc.msg}")]

    display = os.path.relpath(path, ROOT)
    used = _used_names(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            problems.append(Problem(display, node.lineno, "bare 'except:' swallows everything"))
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                continue
            for name in _bound_names(node):
                if name not in used:
                    problems.append(
                        Problem(display, node.lineno, f"unused import {name!r}")
                    )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
            parts = display.split(os.sep)
            printable = any(part in PRINT_ALLOWED for part in parts) or any(
                os.path.splitext(part)[0] in {"cli", "server", "__main__"} for part in parts
            )
            if not printable:
                problems.append(
                    Problem(
                        display,
                        node.lineno,
                        "print() in a library module; return the value and let the CLI print it",
                    )
                )
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="check_style.py", description=__doc__.splitlines()[0])
    parser.add_argument("targets", nargs="*", default=list(DEFAULT_TARGETS))
    args = parser.parse_args(argv)

    files = python_files(args.targets)
    if not files:
        print("no Python files found", file=sys.stderr)
        return 1

    problems: list[Problem] = []
    for path in files:
        problems.extend(check_file(path))

    for problem in problems:
        print(problem)
    print("")
    if problems:
        print(f"{len(problems)} problem(s) in {len(files)} file(s)")
        return 1
    print(f"{len(files)} files clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
