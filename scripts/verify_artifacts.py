#!/usr/bin/env python3
"""Verify an offline bundle (SPECS.md §27, §36) before it is installed or shipped.

This is the check the release checklist starts with. It answers one question -
"is this directory the bundle its manifest says it is?" - and refuses to answer a
different one ("is it trustworthy?"). Hashes prove the bytes were not altered;
only a signature proves who produced them, so an unsigned bundle passes integrity
and is labelled unsigned.

Exit codes: 0 verified, 1 failed, 2 the bundle is unsigned and a signature was
required.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def _bootstrap_source_checkout() -> None:
    """Let the script run from a checkout before anything is installed.

    An operator building a bundle on a clean machine installs the suite first;
    a developer running it from the repository should not need to. This adds the
    three package directories only if the import below would otherwise fail.
    """

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for package in ("jevkit-contracts", "jevkit-bench", "jevkit"):
        candidate = os.path.join(root, "packages", package, "src")
        if os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.insert(0, candidate)


_bootstrap_source_checkout()

from jevkit.export.offline import verify_offline_bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="verify_artifacts",
        description="Check an offline bundle against its manifest and checksums.",
    )
    parser.add_argument("bundle", help="bundle directory to verify")
    parser.add_argument(
        "--require-signature",
        action="store_true",
        help="fail unless a detached signature is present (exit 2 when it is absent)",
    )
    parser.add_argument(
        "--no-model-check",
        action="store_true",
        help="only check bundle hashes; do not load the included model bundle",
    )
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)

    result = verify_offline_bundle(
        args.bundle,
        require_signature=args.require_signature,
        check_model=not args.no_model_check,
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    else:
        print(result.render())

    if result.ok:
        return 0
    if args.require_signature and not result.signed:
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
