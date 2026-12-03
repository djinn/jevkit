"""Where a Jevkit project keeps its files.

One layout, created by ``jevkit init`` and never guessed at elsewhere. Every path a
command needs is a property here, so "what does ``jevkit train`` write?" is a
question with one answer that can be read in one place.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

__all__ = ["ProjectPaths"]

SPLIT_NAMES = ("train", "validation", "test")


@dataclass(frozen=True, slots=True)
class ProjectPaths:
    root: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", os.path.abspath(self.root))

    # -- configuration ---------------------------------------------------
    @property
    def config(self) -> str:
        return os.path.join(self.root, "jevkit.yaml")

    # -- data ------------------------------------------------------------
    @property
    def data_dir(self) -> str:
        return os.path.join(self.root, "data")

    @property
    def raw_dir(self) -> str:
        return os.path.join(self.data_dir, "raw")

    @property
    def examples(self) -> str:
        return os.path.join(self.raw_dir, "examples.jsonl")

    @property
    def import_report(self) -> str:
        return os.path.join(self.raw_dir, "import.json")

    @property
    def splits_dir(self) -> str:
        return os.path.join(self.data_dir, "splits")

    def split(self, name: str) -> str:
        if name not in SPLIT_NAMES:
            raise KeyError(f"unknown split {name!r}; choose from {', '.join(SPLIT_NAMES)}")
        return os.path.join(self.splits_dir, f"{name}.jsonl")

    @property
    def dataset_manifest(self) -> str:
        return os.path.join(self.data_dir, "dataset_manifest.json")

    # -- model -----------------------------------------------------------
    @property
    def model_dir(self) -> str:
        return os.path.join(self.root, "model")

    @property
    def artifacts_dir(self) -> str:
        return os.path.join(self.root, "artifacts")

    @property
    def checkpoints_dir(self) -> str:
        return os.path.join(self.artifacts_dir, "checkpoints")

    @property
    def training_history(self) -> str:
        return os.path.join(self.artifacts_dir, "training_history.json")

    @property
    def evaluation_report(self) -> str:
        return os.path.join(self.artifacts_dir, "evaluation.json")

    @property
    def knowledge_dir(self) -> str:
        return os.path.join(self.root, "knowledge")

    @property
    def sessions_dir(self) -> str:
        return os.path.join(self.root, "sessions")

    def ensure(self) -> None:
        for directory in (
            self.raw_dir,
            self.splits_dir,
            self.artifacts_dir,
            self.checkpoints_dir,
        ):
            os.makedirs(directory, exist_ok=True)
