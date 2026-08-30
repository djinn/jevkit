"""Training profiles (SPECS.md §14.3).

The profile decides the training budget: how many epochs, how aggressively to
stop, and how long the run may take. It exists because the product promise is
about a *workload*, not about a hyperparameter set - "quickstart" means
50-500 labelled examples on commodity hardware inside a coffee break, and the
numbers below are the settings that were tested against that workload.

A dataset outside the profile's range is reported, not silently absorbed: the
alternative is a customer believing a 40,000-example run is still covered by the
one-hour promise.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..training.trainer import TrainConfig

__all__ = ["TrainingProfile", "PROFILES", "resolve_profile", "train_config", "describe_profiles"]


@dataclass(frozen=True, slots=True)
class TrainingProfile:
    name: str
    min_examples: int
    max_examples: int | None
    epochs: int
    learning_rate: float
    early_stopping_patience: int
    max_minutes: int
    note: str

    def covers(self, n_examples: int) -> bool:
        if n_examples < self.min_examples:
            return False
        return self.max_examples is None or n_examples <= self.max_examples

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "min_examples": self.min_examples,
            "max_examples": self.max_examples,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "early_stopping_patience": self.early_stopping_patience,
            "max_minutes": self.max_minutes,
            "note": self.note,
        }


PROFILES: dict[str, TrainingProfile] = {
    "quickstart": TrainingProfile(
        name="quickstart",
        min_examples=50,
        max_examples=500,
        epochs=3,
        learning_rate=0.75,
        early_stopping_patience=2,
        max_minutes=30,
        note="50-500 labelled examples; the profile covered by the 60-minute promise",
    ),
    "standard": TrainingProfile(
        name="standard",
        min_examples=500,
        max_examples=10_000,
        epochs=4,
        learning_rate=0.5,
        early_stopping_patience=2,
        max_minutes=120,
        note="500-10,000 examples; more passes, smaller steps, same head-only method",
    ),
    "advanced": TrainingProfile(
        name="advanced",
        min_examples=10_000,
        max_examples=None,
        epochs=5,
        learning_rate=0.35,
        early_stopping_patience=3,
        max_minutes=480,
        note="beyond 10,000 examples; outside the certified one-hour envelope",
    ),
}


def resolve_profile(
    name: str, n_examples: int | None = None
) -> tuple[TrainingProfile, tuple[str, ...]]:
    """Return the named profile and any mismatch between it and the dataset."""

    if name not in PROFILES:
        raise KeyError(f"unknown training profile {name!r}; choose from {', '.join(PROFILES)}")
    profile = PROFILES[name]
    notes: list[str] = []
    if n_examples is None:
        return profile, ()
    if not profile.covers(n_examples):
        suggestion = _suggest(n_examples)
        notes.append(
            f"{n_examples} training examples do not fit the {profile.name!r} profile "
            f"({_span(profile)}); {suggestion}"
        )
    return profile, tuple(notes)


def _suggest(n_examples: int) -> str:
    for profile in PROFILES.values():
        if profile.covers(n_examples):
            return f"the {profile.name!r} profile covers this dataset size"
    return "no shipped profile covers this dataset size"


def _span(profile: TrainingProfile) -> str:
    if profile.max_examples is None:
        return f">= {profile.min_examples} examples"
    return f"{profile.min_examples}-{profile.max_examples} examples"


def train_config(
    profile: TrainingProfile,
    *,
    seed: int = 42,
    epochs: int | None = None,
    resume: str = "auto",
    checkpoint_dir: str | None = None,
    max_seconds: float | None = None,
) -> TrainConfig:
    """Turn a profile into the trainer's configuration.

    ``max_seconds`` wins over the profile's minute budget when both are given:
    an explicit wall-clock limit from the command line is the operator's
    decision, and the profile budget is only a default.
    """

    budget_seconds = float(profile.max_minutes * 60) if max_seconds is None else max_seconds
    return TrainConfig(
        epochs=epochs if epochs is not None else profile.epochs,
        learning_rate=profile.learning_rate,
        early_stopping_patience=profile.early_stopping_patience,
        seed=seed,
        checkpoint_dir=checkpoint_dir,
        max_seconds=budget_seconds,
    )


def describe_profiles() -> list[dict[str, object]]:
    return [profile.to_dict() for profile in PROFILES.values()]
