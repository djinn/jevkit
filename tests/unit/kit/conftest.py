"""Shared fixtures for the Kit unit tests.

The API tests need a real bundle, not a mock: the point of ``DecisionApi`` is that
it serves the same artefacts the CLI writes, so the fixture drives the CLI end to
end. It is session scoped because training a 60-example model takes milliseconds
and every test benefits from one consistent model version.
"""

from __future__ import annotations

import csv

import pytest

from jevkit.cli.main import main

PHRASES = {
    "FRAUD": [
        "my credit card was stolen",
        "unrecognised transaction on my account",
        "someone used my card overseas",
        "i did not authorise this payment",
    ],
    "PAYMENTS": [
        "my card payment was declined at the store",
        "the transfer has not arrived yet",
        "direct debit failed this month",
        "refund not showing on my statement",
    ],
    "GENERAL_SUPPORT": [
        "how do i reset my password",
        "the app crashes when i log in",
        "how do i close my account",
        "i cannot see my statements online",
    ],
}


def write_dataset(path, per_label: int = 20) -> str:
    rows = []
    for label, phrases in PHRASES.items():
        for index in range(per_label):
            rows.append(
                {"question": f"{phrases[index % len(phrases)]} (ref {index})", "label": label}
            )
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question", "label"])
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


@pytest.fixture(scope="session")
def trained_project(tmp_path_factory) -> str:
    """A project with splits, a trained bundle and an export, from the real CLI."""

    root = tmp_path_factory.mktemp("jevkit-api-project")
    project = str(root / "claims")
    dataset = write_dataset(root / "claims.csv")
    assert main(["init", "claims", "--directory", project]) == 0
    assert main(["-C", project, "data", "import", dataset]) == 0
    assert main(["-C", project, "data", "split"]) == 0
    assert main(["-C", project, "train", "--epochs", "2"]) == 0
    assert main(["-C", project, "export", "--output", "dist"]) == 0
    return project


@pytest.fixture(scope="session")
def bundle_directory(trained_project) -> str:
    import os

    return os.path.join(trained_project, "dist")
