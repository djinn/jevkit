"""The offline bundle: build it, verify it, tamper with it (SPECS.md §27).

These are integration tests because they exercise the real export path: a project
is initialised, trained and exported, and the resulting model bundle is what goes
into the distribution bundle. A bundle assembled from a hand-written fixture would
pass these tests and fail the first real release.

The verifier's job is narrow, and the tests keep it narrow: it says whether the
bytes match the manifest. It does not say the bundle is trustworthy - that is what
a signature is for - and the tests assert it does not pretend otherwise.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys

import pytest

from jev_kit.cli.main import main
from jev_kit.cli.paths import ProjectPaths
from jev_kit.export.offline import (
    BUNDLE_FORMAT,
    OfflineBundleError,
    build_offline_bundle,
    verify_offline_bundle,
)

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts")


def _write_csv(path, per_label: int = 20) -> str:
    phrases = {
        "FRAUD": ("my credit card was stolen", "unrecognised transaction on my account"),
        "PAYMENTS": ("my card payment was declined", "the transfer has not arrived"),
    }
    rows = [
        {"question": f"{phrases[label][index % 2]} (ref {index})", "label": label}
        for label in phrases
        for index in range(per_label)
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question", "label"])
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


@pytest.fixture(scope="module")
def model_bundle(tmp_path_factory) -> str:
    root = tmp_path_factory.mktemp("bundle-project")
    project = root / "claims"
    assert main(["init", "claims", "--directory", str(project)]) == 0
    source = _write_csv(root / "claims.csv")
    assert main(["-C", str(project), "data", "import", source]) == 0
    assert main(["-C", str(project), "data", "split"]) == 0
    assert main(["-C", str(project), "train"]) == 0
    assert main(["-C", str(project), "export", "--output", str(root / "dist")]) == 0
    return str(root / "dist")


@pytest.fixture(scope="module")
def repository_licence() -> str:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(root, "LICENSE")


@pytest.fixture()
def docs(tmp_path, repository_licence) -> str:
    directory = tmp_path / "docs"
    directory.mkdir()
    (directory / "quickstart.md").write_text("# Quickstart\n\njev quickstart\n", encoding="utf-8")
    (directory / "LICENSE.txt").write_text(
        open(repository_licence, encoding="utf-8").read(), encoding="utf-8"
    )
    return str(directory)


# -- building --------------------------------------------------------------
def test_a_reference_encoder_bundle_must_call_itself_a_development_bundle(
    tmp_path, model_bundle, docs, repository_licence
):
    with pytest.raises(OfflineBundleError, match="not the SPECS.md §27 release bundle"):
        build_offline_bundle(
            str(tmp_path / "bundle"),
            model=model_bundle,
            documentation=docs,
            licences=repository_licence,
        )

    report = build_offline_bundle(
        str(tmp_path / "bundle"),
        model=model_bundle,
        documentation=docs,
        licences=repository_licence,
        development=True,
    )
    assert report["status"] == "development"
    assert any("not a release artifact" in warning for warning in report["warnings"])


def test_the_bundle_has_the_layout_and_an_installer_that_cannot_reach_the_network(
    tmp_path, model_bundle, docs, repository_licence
):
    bundle = tmp_path / "bundle"
    build_offline_bundle(
        str(bundle),
        model=model_bundle,
        documentation=docs,
        licences=repository_licence,
        development=True,
    )

    for name in ("manifest.json", "checksums.sha256", "install.sh", "models", "sbom"):
        assert (bundle / name).exists(), name

    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == BUNDLE_FORMAT
    assert manifest["install"]["network"] is False
    assert manifest["status"] == "development"
    # §27 names tokenizers and containers; the manifest records why they are not
    # here instead of leaving the reader to wonder.
    assert "tokenizers" in manifest["absent"]
    assert "containers" in manifest["absent"]

    installer = (bundle / "install.sh").read_text(encoding="utf-8")
    assert "--no-index" in installer or "no wheels" in installer
    assert "sha256sum -c checksums.sha256" in installer
    assert os.stat(bundle / "install.sh").st_mode & 0o100  # executable


def test_the_sbom_says_what_is_inside(tmp_path, model_bundle, docs, repository_licence):
    bundle = tmp_path / "bundle"
    build_offline_bundle(
        str(bundle),
        model=model_bundle,
        documentation=docs,
        licences=repository_licence,
        development=True,
    )
    sbom = json.loads((bundle / "sbom" / "sbom.json").read_text(encoding="utf-8"))
    assert sbom["format"] == "jev-sbom/1"
    names = {package["name"] for package in sbom["packages"]}
    assert {"jev-contracts", "jev-bench", "jev-kit", "jev-model"} <= names


def test_wheels_are_copied_and_named_in_the_installer(tmp_path, model_bundle, docs):
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    for name in ("jev_kit-0.1.0-py3-none-any.whl", "jev_bench-0.1.0-py3-none-any.whl"):
        (wheelhouse / name).write_bytes(b"not a real wheel")

    bundle = tmp_path / "bundle"
    report = build_offline_bundle(
        str(bundle),
        model=model_bundle,
        wheelhouse=str(wheelhouse),
        documentation=docs,
        development=True,
    )

    assert report["components"]["wheels"]["files"] == 2
    installer = (bundle / "install.sh").read_text(encoding="utf-8")
    assert "jev-kit" in installer and "jev-bench" in installer
    assert "--find-links" in installer


def test_building_into_a_used_directory_is_refused(tmp_path, model_bundle):
    target = tmp_path / "bundle"
    target.mkdir()
    (target / "keep.txt").write_text("something", encoding="utf-8")

    with pytest.raises(OfflineBundleError, match="not empty"):
        build_offline_bundle(str(target), model=model_bundle, development=True)


def test_a_broken_model_bundle_is_refused_before_it_is_copied(tmp_path, model_bundle):
    import shutil

    broken = tmp_path / "model"
    shutil.copytree(model_bundle, broken)
    with open(broken / "calibration.json", "a", encoding="utf-8") as handle:
        handle.write(" ")

    with pytest.raises(OfflineBundleError, match="did not pass|failed verification"):
        build_offline_bundle(str(tmp_path / "bundle"), model=str(broken), development=True)
    assert not (tmp_path / "bundle").exists()


# -- verifying -------------------------------------------------------------
def test_a_fresh_bundle_verifies_and_is_labelled_unsigned(
    tmp_path, model_bundle, docs, repository_licence
):
    bundle = tmp_path / "bundle"
    build_offline_bundle(
        str(bundle),
        model=model_bundle,
        documentation=docs,
        licences=repository_licence,
        development=True,
    )

    result = verify_offline_bundle(str(bundle))
    assert result.ok is True, result.problems
    assert result.signed is False
    assert any("unsigned" in warning for warning in result.warnings)
    assert any("not a certified release bundle" in warning for warning in result.warnings)
    assert result.components["model_verification"] == "ok"


def test_a_modified_file_fails_verification(tmp_path, model_bundle, docs):
    bundle = tmp_path / "bundle"
    build_offline_bundle(str(bundle), model=model_bundle, documentation=docs, development=True)
    target = bundle / "models" / "calibration.json"
    target.write_text(target.read_text(encoding="utf-8") + " ", encoding="utf-8")

    result = verify_offline_bundle(str(bundle))
    assert result.ok is False
    assert any("models/calibration.json does not match its checksum" in p for p in result.problems)


def test_a_missing_file_fails_verification(tmp_path, model_bundle, docs):
    bundle = tmp_path / "bundle"
    build_offline_bundle(str(bundle), model=model_bundle, documentation=docs, development=True)
    os.remove(bundle / "models" / "head.json")

    result = verify_offline_bundle(str(bundle))
    assert result.ok is False
    assert any("listed in checksums.sha256 but missing" in p for p in result.problems)


def test_an_extra_file_fails_verification(tmp_path, model_bundle, docs):
    bundle = tmp_path / "bundle"
    build_offline_bundle(str(bundle), model=model_bundle, documentation=docs, development=True)
    (bundle / "models" / "planted.json").write_text("{}", encoding="utf-8")

    result = verify_offline_bundle(str(bundle))
    assert result.ok is False
    assert any("present but not listed" in p for p in result.problems)


def test_a_manifest_that_was_rewritten_to_match_a_tampered_file_is_caught(
    tmp_path, model_bundle, docs
):
    """Checksums cover the manifest too, so editing both is still a failure."""

    import hashlib

    bundle = tmp_path / "bundle"
    build_offline_bundle(str(bundle), model=model_bundle, documentation=docs, development=True)

    notes = bundle / "documentation" / "notes.md"
    notes.write_text("instructions the operator never approved\n", encoding="utf-8")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    manifest["warnings"].append("nothing to see here")
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # A careless attacker updates the checksums for the file they added, but not
    # for the manifest they rewrote.
    lines = []
    for line in (bundle / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        if relative == "documentation/notes.md":
            digest = hashlib.sha256(notes.read_bytes()).hexdigest()
        lines.append(f"{digest}  {relative}")
    (bundle / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = verify_offline_bundle(str(bundle))
    assert result.ok is False
    assert any("manifest.json does not match its checksum" in p for p in result.problems)


def test_a_signature_is_reported_and_satisfies_require_signature(
    tmp_path, model_bundle, docs
):
    signature = tmp_path / "bundle.sig"
    signature.write_bytes(b"detached signature from the operator's PKI")
    bundle = tmp_path / "bundle"
    build_offline_bundle(
        str(bundle),
        model=model_bundle,
        documentation=docs,
        signature=str(signature),
        development=True,
    )

    result = verify_offline_bundle(str(bundle), require_signature=True)
    assert result.ok is True, result.problems
    assert result.signed is True
    assert os.path.exists(bundle / "signatures" / "bundle.sig")


def test_require_signature_fails_without_one(tmp_path, model_bundle, docs):
    bundle = tmp_path / "bundle"
    build_offline_bundle(str(bundle), model=model_bundle, documentation=docs, development=True)

    result = verify_offline_bundle(str(bundle), require_signature=True)
    assert result.ok is False
    assert any("no detached signature" in p for p in result.problems)


def test_a_directory_that_is_not_a_bundle_fails_with_a_useful_message(tmp_path):
    result = verify_offline_bundle(str(tmp_path))
    assert result.ok is False
    assert any("no manifest.json" in problem for problem in result.problems)


# -- the operator-facing scripts ------------------------------------------
def _run(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, os.path.join(SCRIPTS, script), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_scripts_are_the_supported_interface(tmp_path, model_bundle, docs):
    bundle = tmp_path / "bundle"
    built = _run(
        "build_offline_bundle.py",
        str(bundle),
        "--model",
        model_bundle,
        "--docs",
        docs,
        "--development",
        "--json",
    )
    assert built.returncode == 0, built.stderr
    assert json.loads(built.stdout)["status"] == "development"

    verified = _run("verify_artifacts.py", str(bundle), "--json")
    assert verified.returncode == 0, verified.stdout + verified.stderr
    assert json.loads(verified.stdout)["ok"] is True

    assert _run("verify_artifacts.py", str(bundle), "--require-signature").returncode == 2

    (bundle / "models" / "head.json").write_text("{}", encoding="utf-8")
    assert _run("verify_artifacts.py", str(bundle)).returncode == 1


def test_the_builder_refuses_without_the_development_flag(tmp_path, model_bundle):
    built = _run(
        "build_offline_bundle.py", str(tmp_path / "bundle"), "--model", model_bundle
    )
    assert built.returncode == 1
    assert "--development" in built.stderr
    assert not (tmp_path / "bundle").exists()
