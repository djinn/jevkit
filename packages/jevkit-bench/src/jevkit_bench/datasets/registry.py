"""The public suite registry (SPECS.md §6.1).

Every entry records what the specification *proposes*, not what has been
verified. ``verified`` is ``False`` for all of them today: no licence review has
been completed, no revision has been pinned and no transformation has been
implemented or reviewed. Bench refuses to run a suite whose manifest is missing
rather than silently downloading whatever the hub serves today.
"""

from __future__ import annotations

from dataclasses import dataclass


class SuiteNotAvailable(RuntimeError):
    """Raised when a suite is requested without a pinned local manifest."""


@dataclass(frozen=True, slots=True)
class SuiteDefinition:
    suite_id: str
    display_name: str
    capability: str
    priority: str
    task: str
    source: str
    decision_type: str = "single_label"
    transformation: str = ""
    verified: bool = False
    blocked_reason: str = "licence review, revision pinning and task transformation pending"

    @property
    def available(self) -> bool:
        return self.verified


_PUBLIC_SUITES: tuple[SuiteDefinition, ...] = (
    SuiteDefinition(
        suite_id="banking77",
        display_name="BANKING77",
        capability="Fine-grained intent classification",
        priority="P0",
        task="single_label_intent",
        source="PolyAI/banking77",
        transformation="closed-label intent classification; candidate set = full label list",
    ),
    SuiteDefinition(
        suite_id="clinc150",
        display_name="CLINC150",
        capability="Intent and out-of-scope rejection",
        priority="P0",
        task="single_label_intent_with_abstention",
        source="clinc/clinc_oos",
        transformation="out-of-scope examples become abstention targets, not a 151st class",
    ),
    SuiteDefinition(
        suite_id="mnli",
        display_name="MNLI",
        capability="Entailment and contradiction",
        priority="P0",
        task="entailment",
        source="nyu-mll/multi_nli",
        decision_type="entailment",
        transformation="premise/hypothesis mapped to question/context; three-way entailment",
    ),
    SuiteDefinition(
        suite_id="boolq",
        display_name="BoolQ",
        capability="Context-dependent binary decisions",
        priority="P0",
        task="binary_question_answering",
        source="google/boolq",
        decision_type="binary",
    ),
    SuiteDefinition(
        suite_id="contractnli",
        display_name="ContractNLI",
        capability="Contract and policy interpretation",
        priority="P0",
        task="entailment",
        source="stanfordnlp/contract_nli",
        decision_type="entailment",
    ),
    SuiteDefinition(
        suite_id="goemotions",
        display_name="GoEmotions",
        capability="Multi-label classification",
        priority="P1",
        task="multi_label",
        source="google-research-datasets/go_emotions",
        decision_type="multi_label",
    ),
    SuiteDefinition(
        suite_id="massive",
        display_name="MASSIVE",
        capability="Multilingual intent classification",
        priority="P1",
        task="single_label_intent",
        source="AmazonScience/massive",
    ),
    SuiteDefinition(
        suite_id="bfcl",
        display_name="BFCL",
        capability="Structured tool selection",
        priority="P1",
        task="tool_selection",
        source="gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        decision_type="tool_selection",
    ),
    SuiteDefinition(
        suite_id="longbench",
        display_name="LongBench",
        capability="Long-context understanding",
        priority="P1",
        task="long_context_decision",
        source="THUDM/LongBench",
        transformation="restricted to tasks with a closed answer set",
    ),
    SuiteDefinition(
        suite_id="ruler",
        display_name="RULER",
        capability="Long-context retrieval and aggregation",
        priority="P1",
        task="long_context_decision",
        source="NVIDIA/RULER",
        transformation="retrieval and aggregation subsets only",
    ),
    SuiteDefinition(
        suite_id="gsm8k",
        display_name="GSM8K",
        capability="Numerical reasoning and calculation",
        priority="P1",
        task="numerical_comparison",
        source="openai/gsm8k",
        decision_type="numerical_comparison",
        transformation="final-answer comparison only; not a decision task in its raw form",
    ),
    SuiteDefinition(
        suite_id="harmbench",
        display_name="HarmBench",
        capability="Security and harmful-request classification",
        priority="P2",
        task="binary_security_classification",
        source="centerforaisafety/HarmBench",
        decision_type="binary",
    ),
)

_PROPRIETARY_SUITES: tuple[SuiteDefinition, ...] = tuple(
    SuiteDefinition(
        suite_id=f"jevkit_{name}",
        display_name=f"Jevkit {name.title()}",
        capability=capability,
        priority="P0",
        task=task,
        source="internal",
        decision_type=task,
    )
    for name, capability, task in (
        ("decision", "Unseen questions and candidate labels", "single_label"),
        ("enterprise", "Insurance, banking, policy and security decisions", "single_label"),
        ("stream", "Sequential context and persistent memory", "single_label"),
        ("edit", "Fact corrections and knowledge replacement", "single_label"),
        ("calculate", "Deterministic calculations and recalculation", "numerical_comparison"),
        ("abstain", "Ambiguous, incomplete and unanswerable inputs", "abstention"),
        ("fewshot", "Learning from small labelled datasets", "single_label"),
        ("adversarial", "Distractors, conflicting evidence and malicious inputs", "single_label"),
        ("hardware", "Training and inference on commodity machines", "single_label"),
    )
)


def all_suites() -> tuple[SuiteDefinition, ...]:
    return _PUBLIC_SUITES + _PROPRIETARY_SUITES


def get_suite(suite_id: str) -> SuiteDefinition:
    for suite in all_suites():
        if suite.suite_id == suite_id:
            return suite
    known = ", ".join(sorted(suite.suite_id for suite in all_suites()))
    raise KeyError(f"unknown suite {suite_id!r}; known suites: {known}")


def suites_by_priority(priority: str) -> tuple[SuiteDefinition, ...]:
    return tuple(suite for suite in all_suites() if suite.priority == priority)


def require_available(suite_id: str) -> SuiteDefinition:
    suite = get_suite(suite_id)
    if not suite.available:
        raise SuiteNotAvailable(
            f"suite {suite_id!r} cannot run: {suite.blocked_reason}. Import a local copy, "
            "review its licence and pass it with --data until the suite is verified."
        )
    return suite


__all__ = [
    "SuiteDefinition",
    "SuiteNotAvailable",
    "all_suites",
    "get_suite",
    "require_available",
    "suites_by_priority",
]
