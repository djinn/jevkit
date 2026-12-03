#!/usr/bin/env python3
"""Run the SPECS.md §36 release checklist and write the report.

Exit codes: 0 no check failed, 1 a check failed, 2 usage or unexpected error.

Blocked checks do not fail the command by default: a machine without the pinned
checkpoint or a signed bundle should still be able to run the gate and show what
it could verify. Pass --require-release-ready when the pipeline must not ship
until all 22 pass.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def _bootstrap_source_checkout() -> None:
    """Let the script run from a checkout before anything is installed."""

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for package in ("jevkit-contracts", "jevkit-bench", "jevkit"):
        candidate = os.path.join(root, "packages", package, "src")
        if os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.insert(0, candidate)


_bootstrap_source_checkout()

from jevkit.acceptance import render_report, run_release_checks  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_acceptance",
        description="Run the 22-check release gate against a project built from nothing.",
    )
    parser.add_argument("--workdir", default=".acceptance", help="working directory for the run")
    parser.add_argument("--data", default=None, help="labelled CSV/JSONL; default: synthetic")
    parser.add_argument("--bundle", default=None, help="offline bundle to verify (installation checks)")
    parser.add_argument("--runs", type=int, default=3, help="reference runs (SPECS.md §35 asks for 3)")
    parser.add_argument("--critical-class", default=None, help="class whose recall must be >= 0.95")
    parser.add_argument("--max-minutes", type=float, default=60.0, help="budget for all reference runs")
    parser.add_argument("--output", default=None, help="write report.json and report.md here")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument(
        "--require-release-ready",
        action="store_true",
        help="exit 1 unless all 22 checks pass (blocked counts as not ready)",
    )
    parser.add_argument("--quiet", action="store_true", help="do not print per-check progress")
    args = parser.parse_args(argv)

    report = run_release_checks(
        args.workdir,
        data=args.data,
        bundle=args.bundle,
        runs=args.runs,
        critical_class=args.critical_class,
        max_minutes=args.max_minutes,
        log=None if args.quiet else (lambda message: print(message, file=sys.stderr)),
    )

    if args.output:
        os.makedirs(args.output, exist_ok=True)
        with open(os.path.join(args.output, "report.json"), "w", encoding="utf-8") as handle:
            json.dump(report.to_dict(), handle, indent=2, sort_keys=True)
            handle.write("\n")
        with open(os.path.join(args.output, "report.md"), "w", encoding="utf-8") as handle:
            handle.write(render_report(report) + "\n")

    print(json.dumps(report.to_dict(), indent=2, sort_keys=True) if args.json else render_report(report))

    counts = report.to_dict()["counts"]
    print(
        f"\n{counts['passed']} passed, {counts['failed']} failed, {counts['blocked']} blocked "
        f"of {counts['total']}",
        file=sys.stderr,
    )
    if report.failed:
        return 1
    if args.require_release_ready and not report.release_ready:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
