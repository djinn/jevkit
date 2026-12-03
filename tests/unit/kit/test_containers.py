"""The container distribution (SPECS.md §28).

There is no Docker daemon in the environment these tests run in, so they check the
artefacts that decide what an image *is*: the Dockerfile's base image, the user it
runs as, whether a build can reach the network, and whether the entrypoint can run
the wrong product. A Dockerfile that looks fine and installs from PyPI at build time
is the failure mode this file exists to catch.

The GPU variants are tested for their refusal. An image named `1.0-cuda` that runs a
CPU encoder is a lie with a tag, and a Dockerfile that fails halfway through a build
is a worse answer than a directory that explains itself.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CONTAINERS = os.path.join(ROOT, "containers")
BUILDER = os.path.join(ROOT, "scripts", "build_container.py")


def _read(*parts: str) -> str:
    with open(os.path.join(CONTAINERS, *parts), encoding="utf-8") as handle:
        return handle.read()


def _dockerfile_lines() -> list[str]:
    return [
        line.strip()
        for line in _read("cpu", "Dockerfile").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _builder(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, BUILDER, *args],
        capture_output=True,
        text=True,
        check=False,
    )


# -- what the image is -----------------------------------------------------
def test_the_base_image_is_pinned_not_latest() -> None:
    from_lines = [line for line in _dockerfile_lines() if line.upper().startswith("FROM ")]
    assert len(from_lines) == 1
    base = from_lines[0].split(None, 1)[1]
    assert base == "${BASE_IMAGE}"
    assert "ARG BASE_IMAGE=python:" in _read("cpu", "Dockerfile")
    assert ":latest" not in _read("cpu", "Dockerfile")


def test_the_image_runs_as_a_fixed_non_root_user() -> None:
    users = [line for line in _dockerfile_lines() if line.upper().startswith("USER ")]
    assert users[-1].split()[1] == "10001:10001"
    assert "useradd --uid 10001 --gid 10001" in _read("cpu", "Dockerfile")


def test_nothing_in_the_build_can_reach_the_network() -> None:
    text = _read("cpu", "Dockerfile")
    for forbidden in ("apt-get", "apk add", "curl ", "wget ", "git clone"):
        assert forbidden not in text, f"{forbidden.strip()} would need the network at build time"
    assert "--no-index" in text


def test_the_image_documents_its_resource_requirements() -> None:
    readme = _read("README.md")
    assert "Resource requirements" in readme
    assert "2 cores" in readme
    assert "READY_WITH_NOTES" in readme


def test_mps_is_not_offered_inside_a_linux_container() -> None:
    readme = _read("README.md")
    assert "MPS" in readme
    assert "not** available in a Linux container" in readme or "not available in a Linux container" in readme


# -- the GPU variants ------------------------------------------------------
@pytest.mark.parametrize("variant", ["cuda", "rocm"])
def test_gpu_variants_refuse_instead_of_mislabelling(variant: str) -> None:
    directory = os.path.join(CONTAINERS, variant)
    assert not os.path.exists(os.path.join(directory, "Dockerfile"))
    readme = _read(variant, "README.md")
    assert "not available" in readme
    assert "JEV-002" in readme
    assert "--variant cpu" in readme


def test_the_builder_refuses_a_gpu_variant_with_the_reason() -> None:
    result = _builder("--product", "kit", "--variant", "cuda", "--dry-run")
    assert result.returncode == 1
    assert "not available" in result.stderr
    assert "JEV-002" in result.stderr
    assert "--variant cpu" in result.stderr


def test_the_builder_refuses_an_unknown_variant() -> None:
    result = _builder("--variant", "tpu", "--dry-run")
    assert result.returncode == 1
    assert "available variants are cpu" in result.stderr


# -- the entrypoint --------------------------------------------------------
def _entrypoint(*args: str, product: str) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment["JEVKIT_PRODUCT"] = product
    # The image sets PYTHONPATH; the checkout has to do the same.
    environment["PYTHONPATH"] = os.pathsep.join(
        os.path.join(ROOT, "packages", package, "src")
        for package in ("jevkit-contracts", "jevkit-bench", "jevkit")
    )
    return subprocess.run(
        ["sh", os.path.join(CONTAINERS, "entrypoint.sh"), *args],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )


def test_the_entrypoint_runs_the_kit_cli() -> None:
    result = _entrypoint("--version", product="kit")
    assert result.returncode == 0, result.stderr
    assert "jevkit" in result.stdout.lower()


def test_the_entrypoint_refuses_an_unknown_product() -> None:
    result = _entrypoint("--help", product="both")
    assert result.returncode == 2
    assert "unknown JEVKIT_PRODUCT 'both'" in result.stderr


def test_the_entrypoint_has_no_network_commands() -> None:
    text = _read("entrypoint.sh")
    for forbidden in ("curl", "wget", "pip install"):
        assert forbidden not in text


# -- the build context -----------------------------------------------------
def _assemble(tmp_path, *args: str):
    result = _builder("--context", str(tmp_path / "context"), "--dry-run", "--json", *args)
    return result


def test_the_builder_assembles_the_packages_without_caches(tmp_path) -> None:
    result = _assemble(tmp_path)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)

    context = tmp_path / "context"
    for package in ("jevkit-contracts", "jevkit-bench", "jevkit"):
        assert (context / "packages" / package / "src").is_dir()
    assert (context / "entrypoint.sh").is_file()
    assert (context / "models").is_dir() and (context / "wheels").is_dir()
    assert report["format"] == "jevkit-container-context/1"

    for root, directories, _files in os.walk(context):
        assert "__pycache__" not in directories
        assert root  # os.walk always yields something


def test_the_bench_image_carries_no_kit_sources(tmp_path) -> None:
    """Bench must not import Kit at runtime (§40), so its image cannot ship it."""

    result = _assemble(tmp_path, "--product", "bench", "--tag", "jevkit-bench:1.0-cpu")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert sorted(report["packages"]) == ["jevkit-bench", "jevkit-contracts"]
    assert not (tmp_path / "context" / "packages" / "jevkit").exists()


def test_the_build_command_passes_the_product_and_version(tmp_path) -> None:
    result = _assemble(tmp_path, "--product", "kit", "--version", "1.0")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    command = report["command"]
    assert command[:2] == ["docker", "build"]
    assert "PRODUCT=kit" in command
    assert "JEVKIT_VERSION=1.0" in command
    assert report["image"] == "jevkit:1.0-cpu"


def test_the_builder_refuses_a_directory_it_did_not_create(tmp_path) -> None:
    stranger = tmp_path / "context"
    stranger.mkdir()
    (stranger / "important.txt").write_text("do not delete\n", encoding="utf-8")

    result = _builder("--context", str(stranger), "--dry-run")
    assert result.returncode == 1
    assert "refusing to delete" in result.stderr
    assert (stranger / "important.txt").exists()


def test_the_builder_refuses_a_bundle_that_does_not_verify(tmp_path) -> None:
    broken = tmp_path / "bundle"
    broken.mkdir()
    (broken / "manifest.json").write_text('{"format": "not-a-bundle"}', encoding="utf-8")

    result = _builder("--context", str(tmp_path / "context"), "--bundle", str(broken), "--dry-run")
    assert result.returncode == 1
    assert "does not verify" in result.stderr


def test_the_builder_refuses_a_bundle_that_is_not_there(tmp_path) -> None:
    result = _builder("--context", str(tmp_path / "context"), "--bundle", str(tmp_path / "nope"))
    assert result.returncode == 1
    assert "no bundle directory" in result.stderr


def test_an_existing_context_from_this_script_is_rebuilt(tmp_path) -> None:
    first = _assemble(tmp_path)
    assert first.returncode == 0, first.stderr
    stale = tmp_path / "context" / "stale.txt"
    stale.write_text("old\n", encoding="utf-8")

    second = _assemble(tmp_path)
    assert second.returncode == 0, second.stderr
    assert not stale.exists(), "a stale file in our own context must not survive a rebuild"
