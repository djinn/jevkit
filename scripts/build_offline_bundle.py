#!/usr/bin/env python3
"""Build the SPECS.md §27 air-gapped distribution bundle.

Run this on a machine that has the artefacts (a verified model export, a
wheelhouse, documentation, licences) and carry the resulting directory to the
site. The bundle verifies itself: ``scripts/verify_artifacts.py <bundle>``.

Exit codes: 0 built, 1 refused (nothing was written), 2 usage.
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

from jevkit.export.offline import OfflineBundleError, build_offline_bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="build_offline_bundle",
        description="Assemble a self-verifying offline distribution bundle.",
    )
    parser.add_argument("output", help="bundle directory to create (must be empty or absent)")
    parser.add_argument("--model", default=None, help="verified model bundle from 'jevkit export'")
    parser.add_argument("--wheelhouse", default=None, help="directory of .whl files to include")
    parser.add_argument("--docs", default=None, help="documentation directory")
    parser.add_argument("--licences", default=None, help="licence file or directory")
    parser.add_argument("--containers", default=None, help="container artefacts directory (§28)")
    parser.add_argument(
        "--signature",
        default=None,
        help="detached signature produced by the operator's PKI over checksums.sha256",
    )
    parser.add_argument("--version", default="0.1.0", help="suite version recorded in the manifest")
    parser.add_argument("--bundle-id", default=None, help="bundle id (default: directory name)")
    parser.add_argument(
        "--development",
        action="store_true",
        help="allow a bundle whose model is not a pinned UltraBERT checkpoint (status "
        "'development'); without this the builder refuses",
    )
    parser.add_argument("--json", action="store_true", help="print the manifest summary as JSON")
    args = parser.parse_args(argv)

    try:
        report = build_offline_bundle(
            args.output,
            model=args.model,
            wheelhouse=args.wheelhouse,
            documentation=args.docs,
            licences=args.licences,
            containers=args.containers,
            signature=args.signature,
            version=args.version,
            bundle_id=args.bundle_id,
            development=args.development,
        )
    except OfflineBundleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    print(f"Built {report['format']} at {report['directory']}")
    print(f"  status: {report['status']}   version: {report['version']}")
    print(f"  files: {report['files']} ({report['bytes']} bytes)")
    for name, detail in sorted(report["components"].items()):
        if name in report["absent"]:
            continue
        if isinstance(detail, dict):
            print(f"  {name}: {detail.get('files', 0)} file(s)")
    for name, reason in sorted(report["absent"].items()):
        print(f"  {name}: absent ({reason.split(';')[0]})")
    if report["warnings"]:
        print("")
        for warning in report["warnings"]:
            print(f"  note: {warning}")
    print("")
    print("Verify before shipping:")
    print(f"  python3 scripts/verify_artifacts.py {report['directory']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
