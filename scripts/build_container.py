#!/usr/bin/env python3
"""Assemble the build context for a Jevkit container image and build it.

The image itself is thin (``containers/cpu/Dockerfile``): what makes it work is the
context, which must contain the three package source trees, the entrypoint, and -
when a bundle is supplied - the exported model and any wheelhouse. Assembling that
by hand is where people accidentally ship a stale ``__pycache__`` or an unverified
bundle, so this script does it, refuses a bundle that does not verify, and records
what went into the context.

Two deliberate refusals:

* a cuda or rocm variant, because nothing in this repository would use the GPU
  until JEV-002 pins a checkpoint and a runtime (``containers/cuda/README.md``);
* an existing context directory that this script did not create, because deleting
  somebody's directory is not a build step.

The runtime has no third-party dependencies, so the image needs no network at build
time. If a wheelhouse is present it is installed with ``--no-index``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from typing import Any, Sequence

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PRODUCTS = {
    "kit": {"distribution": "jevkit", "packages": ("jevkit-contracts", "jevkit-bench", "jevkit")},
    # Bench does not import Kit at runtime (SPECS.md §40), so its image carries
    # the contracts it does need and nothing else from Kit.
    "bench": {"distribution": "jevkit-bench", "packages": ("jevkit-contracts", "jevkit-bench")},
}

AVAILABLE_VARIANTS = ("cpu",)
REFUSED_VARIANTS = {
    "cuda": "an image installs nothing from PyPI, so the only neural backbone cannot run "
    "inside it today, and no CUDA runtime has been verified for that backbone (JEV-030 030.8). "
    "A CUDA base that runs the CPU reference encoder would be a tag, not a capability. "
    "Use --variant cpu.",
    "rocm": "an image installs nothing from PyPI, so the only neural backbone cannot run "
    "inside it today, and no ROCm runtime has been verified for that backbone (JEV-030 030.8). "
    "A ROCm base that runs the CPU reference encoder would be a tag, not a capability. "
    "Use --variant cpu.",
}

CONTEXT_MARKER = "container-context.json"
CONTEXT_FORMAT = "jevkit-container-context/1"
IGNORED_DIRECTORIES = {"__pycache__", ".pytest_cache", ".mypy_cache"}
IGNORED_SUFFIXES = (".pyc", ".pyo")


class ContainerBuildError(RuntimeError):
    """The build cannot proceed; the message says what to change."""


def _bootstrap_source_checkout() -> None:
    """Allow running from a checkout without installing the packages."""

    for package in ("jevkit-contracts", "jevkit-bench", "jevkit"):
        candidate = os.path.join(HERE, "packages", package, "src")
        if os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.insert(0, candidate)


def _copy_tree(source: str, destination: str) -> int:
    copied = 0
    for root, directories, files in os.walk(source):
        directories[:] = [name for name in directories if name not in IGNORED_DIRECTORIES]
        relative = os.path.relpath(root, source)
        target = destination if relative == "." else os.path.join(destination, relative)
        os.makedirs(target, exist_ok=True)
        for name in files:
            if name.endswith(IGNORED_SUFFIXES):
                continue
            shutil.copy2(os.path.join(root, name), os.path.join(target, name))
            copied += 1
    return copied


def _count_files(directory: str) -> int:
    return sum(
        1
        for root, directories, files in os.walk(directory)
        for name in files
        if not name.endswith(IGNORED_SUFFIXES)
    )


def _prepare_context_directory(context: str) -> None:
    """Clear our own previous context, refuse anybody else's directory."""

    if not os.path.exists(context):
        os.makedirs(context)
        return
    if not os.path.isdir(context):
        raise ContainerBuildError(f"{context} exists and is not a directory")
    entries = [name for name in os.listdir(context) if name != CONTEXT_MARKER]
    if not entries:
        return
    if not os.path.exists(os.path.join(context, CONTEXT_MARKER)):
        raise ContainerBuildError(
            f"{context} is not empty and was not created by this script; refusing to delete it. "
            "Pass an empty --context directory."
        )
    for name in entries:
        path = os.path.join(context, name)
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.remove(path)


def _bundle_contents(bundle: str | None) -> dict[str, Any]:
    """Verify the bundle, then report what the image will carry from it."""

    if bundle is None:
        return {"supplied": False, "verified": False, "models": 0, "wheels": 0, "notes": []}
    from jevkit.export.offline import verify_offline_bundle

    if not os.path.isdir(bundle):
        raise ContainerBuildError(f"no bundle directory at {bundle}")
    verification = verify_offline_bundle(bundle, check_model=True)
    if not verification.ok:
        problems = "; ".join(verification.problems) or "the verifier reported no detail"
        raise ContainerBuildError(
            f"the bundle at {bundle} does not verify, so the image built from it would ship an "
            f"unverified model: {problems}"
        )
    models = os.path.join(bundle, "models")
    wheels = os.path.join(bundle, "wheels")
    return {
        "supplied": True,
        "verified": True,
        "unsigned": not verification.signed,
        "models": _count_files(models) if os.path.isdir(models) else 0,
        "wheels": len([name for name in os.listdir(wheels) if name.endswith(".whl")])
        if os.path.isdir(wheels)
        else 0,
        "notes": list(verification.warnings),
    }


def assemble_context(
    *,
    product: str,
    variant: str,
    context: str,
    bundle: str | None = None,
) -> dict[str, Any]:
    if product not in PRODUCTS:
        raise ContainerBuildError(
            f"unknown product {product!r}; choose from {', '.join(sorted(PRODUCTS))}"
        )
    if variant in REFUSED_VARIANTS:
        distribution = PRODUCTS.get(product, {}).get("distribution", f"jevkit-{product}")
        raise ContainerBuildError(
            f"the {variant} variant of {distribution} is not available: {REFUSED_VARIANTS[variant]}"
        )
    if variant not in AVAILABLE_VARIANTS:
        raise ContainerBuildError(
            f"unknown variant {variant!r}; available variants are {', '.join(AVAILABLE_VARIANTS)}"
        )

    bundle_report = _bundle_contents(bundle)
    _prepare_context_directory(context)

    packages = {}
    for package in PRODUCTS[product]["packages"]:
        source = os.path.join(HERE, "packages", package, "src")
        if not os.path.isdir(source):
            raise ContainerBuildError(f"no source for {package} at {source}")
        packages[package] = _copy_tree(source, os.path.join(context, "packages", package, "src"))

    entrypoint = os.path.join(HERE, "containers", "entrypoint.sh")
    shutil.copy2(entrypoint, os.path.join(context, "entrypoint.sh"))

    # Both directories must exist even when empty: the Dockerfile copies them
    # unconditionally, and a missing directory fails the build with a message
    # about COPY rather than about the bundle.
    for name in ("models", "wheels"):
        os.makedirs(os.path.join(context, name), exist_ok=True)
    if bundle is not None:
        for name in ("models", "wheels"):
            source = os.path.join(bundle, name)
            if os.path.isdir(source):
                _copy_tree(source, os.path.join(context, name))

    report = {
        "format": CONTEXT_FORMAT,
        "product": product,
        "variant": variant,
        "distribution": PRODUCTS[product]["distribution"],
        "context": os.path.abspath(context),
        "packages": packages,
        "entrypoint": os.path.basename(entrypoint),
        "bundle": bundle_report,
    }
    with open(os.path.join(context, CONTEXT_MARKER), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return report


def build_command(*, product: str, variant: str, tag: str, context: str) -> list[str]:
    return [
        "docker",
        "build",
        "-f",
        os.path.join(HERE, "containers", variant, "Dockerfile"),
        "--build-arg",
        f"PRODUCT={product}",
        "--build-arg",
        f"JEVKIT_VERSION={tag.rsplit(':', 1)[-1].rsplit('-', 1)[0]}",
        "-t",
        tag,
        context,
    ]


def main(argv: Sequence[str] | None = None) -> int:
    _bootstrap_source_checkout()
    parser = argparse.ArgumentParser(
        prog="build_container.py",
        description="Assemble and build a Jevkit container image (SPECS.md §28)",
    )
    parser.add_argument("--product", choices=sorted(PRODUCTS), default="kit")
    parser.add_argument("--variant", default="cpu", help="cpu (cuda and rocm are unavailable)")
    parser.add_argument("--version", default="1.0", help="image version tag (default: 1.0)")
    parser.add_argument(
        "--tag",
        default=None,
        help="full image tag (default: <distribution>:<version>-<variant>, "
        "so 'jevkit:1.0-cpu' and 'jevkit-bench:1.0-cpu')",
    )
    parser.add_argument(
        "--bundle", default=None, help="verified offline bundle whose models/ and wheels/ the image carries"
    )
    parser.add_argument("--context", default=None, help="build context directory (default: build/container-<product>-<variant>)")
    parser.add_argument("--dry-run", action="store_true", help="assemble the context and print the build command")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    # The image is named after the distribution it carries, not after the
    # product key: 'jevkit:1.0-cpu' is the thing an operator pulls, and
    # 'jevkit-kit:1.0-cpu' would be a second name for the same artefact.
    tag = args.tag or f"{PRODUCTS[args.product]['distribution']}:{args.version}-{args.variant}"
    context = args.context or os.path.join(HERE, "build", f"container-{args.product}-{args.variant}")

    try:
        report = assemble_context(
            product=args.product,
            variant=args.variant,
            context=context,
            bundle=args.bundle,
        )
    except ContainerBuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    command = build_command(product=args.product, variant=args.variant, tag=tag, context=context)
    report["image"] = tag
    report["command"] = command

    if args.dry_run:
        report["built"] = False
    else:
        if shutil.which("docker") is None:
            print(
                "error: docker is not on PATH; assemble the context with --dry-run and build elsewhere",
                file=sys.stderr,
            )
            return 1
        completed = subprocess.run(command, check=False)  # noqa: S603 - fixed argv, no shell
        report["built"] = completed.returncode == 0
        if completed.returncode != 0:
            print(json.dumps(report, indent=2, sort_keys=True) if args.json else "error: docker build failed", file=sys.stderr)
            return completed.returncode

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        bundle = report["bundle"]
        if bundle["supplied"]:
            print(
                f"verified bundle {bundle['models']} model files, {bundle['wheels']} wheels"
                + (" (unsigned)" if bundle["unsigned"] else "")
            )
        print(
            f"assembled context {report['context']} (packages: "
            + ", ".join(report["packages"])
            + f"; models: {_count_files(os.path.join(context, 'models'))} files; "
            + f"wheels: {len(os.listdir(os.path.join(context, 'wheels')))} files)"
        )
        print(" ".join(command))
        if report["built"]:
            print(f"built {tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
