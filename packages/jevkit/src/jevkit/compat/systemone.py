"""The SystemOne wire contract, served by Jevkit (JEV-029).

TypeSafe's Jev and Cloudflare's Clef speak the same HTTP API: a POST with a
``state`` and a map of named, typed ``questions``, answered with a map of answers
under the same names. A client written against either can be pointed at Jevkit if
Jevkit serves that contract, so this module translates between it and the decision
engine rather than introducing a second inference path.

The contract is served only when the operator asks for it (``jevkit serve
--systemone``). It is not the default surface, because it changes what
``GET /v1/models`` returns.

What this deployment can and cannot answer is decided by the model, not by the
protocol, and the rules are enforced rather than papered over:

* a ``choice`` question is answered when its criteria are a subset of the labels
  the bundle was trained on. The reference head scores a candidate from the
  question text and the candidate's name; a criterion the model has never seen
  would be scored as if it were noise, so it is refused instead - 422, naming the
  labels this deployment does have.
* a ``score`` question needs ordered criteria whose *descriptions* are trained
  labels, in ascending order. The answer is the probability-weighted mean of the
  level indices, which is what the contract calls an expected score.
* a ``noul`` question needs a binary deployment trained on ``yes``/``no`` or
  ``true``/``false``. ``noul`` is a probability of yes; a three-way classifier
  cannot supply one, and averaging its classes would produce a number that looks
  calibrated and is not.
* ``box`` questions and image ``assets`` are refused with 400. They need a vision
  model; nothing here reads pixels.

Consequently: the wire format is compatible, the answers are the answers of the
trained classifier behind it. A Jev client that sent arbitrary questions to Jev
will find that Jevkit only answers questions about the task it was trained for,
and will get a typed error rather than a plausible number when it asks for
something else.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from jevkit_contracts.decision import DecisionRequest

SYSTEMONE_PATH = "/v1/systemone"
SUPPORTED_TYPES = ("choice", "score", "noul")
YES_LABELS = ("yes", "true")
NO_LABELS = ("no", "false")
UNSUPPORTED_TYPE = "box"
MAX_DEPTH = 64
"""The contract's nesting limit, per ``state``, ``instructions`` and ``criteria``.

Checked rather than trusted: a body that nests deeper is refused with the 400 the
protocol specifies, because the limit is what bounds the work a request can ask
for. Python would happily parse a hundred levels before its own recursion limit
noticed, which would make this deployment accept what a Jev client's validator
calls invalid.
"""

__all__ = [
    "NO_LABELS",
    "SUPPORTED_TYPES",
    "SYSTEMONE_PATH",
    "SystemOneError",
    "answer_systemone",
    "model_document",
    "YES_LABELS",
]


class SystemOneError(Exception):
    """A request the contract describes but this deployment cannot answer.

    ``status`` is 400 for a request that breaks a rule the protocol itself states,
    422 for a body that fails validation. Both carry the ``detail`` shapes the
    contract specifies, so a client's error handling works unchanged.
    """

    def __init__(self, status: int, detail: str | list[dict[str, Any]]):
        super().__init__(detail if isinstance(detail, str) else "invalid request")
        self.status = status
        self.detail = detail


@dataclass(frozen=True, slots=True)
class _Question:
    name: str
    type: str
    instructions: str
    levels: tuple[str, ...]
    descriptions: Mapping[str, str] = field(default_factory=dict)
    """What each candidate means, in the words of the request.

    A ``choice`` question's criteria are exactly that: the sentence behind a
    label. They are carried through to the scorer instead of being validated and
    thrown away, which is the difference between accepting a document and
    answering it.
    """


def answer_systemone(
    engine: Any, payload: Any, *, known_labels: tuple[str, ...]
) -> dict[str, Any]:
    """Answer one ``/v1/systemone`` body. Returns the response document."""

    state, questions = _parse(payload)
    if not known_labels:
        raise SystemOneError(
            400,
            "this deployment's bundle does not record the labels it was trained on, so no "
            "SystemOne question can be matched to it; re-export the model to write "
            "decision_schema.json",
        )

    answers: dict[str, Any] = {}
    input_words = _words(state)
    for question in questions:
        _check_capability(question, known_labels)
        candidates = _candidates(question, known_labels)
        response = engine.decide(
            DecisionRequest(
                question=question.instructions or question.name,
                context=state,
                choices=tuple(candidates),
                # SystemOne calls this "criteria". It is the same sentence a
                # Jevkit caller passes as a candidate description, and validating
                # it and then throwing it away would mean answering a different
                # question than the document asked.
                descriptions={
                    label: question.descriptions[label]
                    for label in candidates
                    if label in question.descriptions
                },
            )
        )
        answers[question.name] = _answer(question, response, candidates)
        input_words += _words(question.instructions)

    return {
        "model": engine.model_version,
        "answers": answers,
        # The contract calls these billable tokens. Nothing here tokenises for a
        # model or bills for one: this is a word count of what was sent, and zero
        # output tokens because no text is generated. Said in the docs, because a
        # client multiplying it by a price would otherwise be multiplying a guess.
        "usage": {"input_tokens": input_words, "output_tokens": 0},
    }


def model_document(model_version: str, *, description: str, release_date: str) -> dict[str, Any]:
    return {
        "models": [
            {
                "name": model_version,
                "description": description,
                "release_date": release_date,
            }
        ]
    }


# -- parsing --------------------------------------------------------------
def _parse(payload: Any) -> tuple[str, list[_Question]]:
    if not isinstance(payload, dict):
        raise SystemOneError(422, [_issue(["body"], "must be a JSON object", "type_error")])

    issues: list[dict[str, Any]] = []
    model = payload.get("model")
    if "model" not in payload:
        issues.append(_issue(["body", "model"], "Field required", "missing"))
    elif not isinstance(model, str) or not model.strip():
        issues.append(_issue(["body", "model"], "must be a non-empty string", "value_error"))

    if "state" not in payload:
        issues.append(_issue(["body", "state"], "Field required", "missing"))
        state = ""
    else:
        _check_depth(payload["state"], ["body", "state"])
        state = _flatten(payload["state"])

    assets = payload.get("assets")
    if assets:
        # Raised rather than collected: every remaining question would be answered
        # without the image the caller asked about.
        raise SystemOneError(
            400,
            "image assets are not supported by this deployment: it serves a trained text "
            "classifier, and answering a question about an image it cannot read would be "
            "worse than refusing",
        )

    raw_questions = payload.get("questions")
    questions: list[_Question] = []
    if not isinstance(raw_questions, dict) or not raw_questions:
        issues.append(
            _issue(["body", "questions"], "must be a non-empty object", "value_error")
        )
    else:
        for name, raw in raw_questions.items():
            question = _parse_question(str(name), raw, issues)
            if question is not None:
                questions.append(question)

    if issues:
        raise SystemOneError(422, issues)
    return state, questions


def _parse_question(
    name: str, raw: Any, issues: list[dict[str, Any]]
) -> _Question | None:
    loc = ["body", "questions", name]
    if not isinstance(raw, dict):
        issues.append(_issue(loc, "must be an object", "type_error"))
        return None
    kind = raw.get("type")
    if kind == UNSUPPORTED_TYPE:
        raise SystemOneError(
            400,
            f"question {name!r} is a box question: locating something in an image needs a "
            "vision model, and this deployment reads text only",
        )
    if kind not in SUPPORTED_TYPES:
        issues.append(
            _issue(
                loc + ["type"],
                f"{kind!r} is not a question type; this deployment answers "
                + ", ".join(SUPPORTED_TYPES),
                "value_error",
            )
        )
        return None

    raw_instructions = raw.get("instructions")
    if raw_instructions is not None:
        _check_depth(raw_instructions, loc + ["instructions"])
    instructions = _flatten(raw_instructions) if raw_instructions is not None else ""
    if raw.get("criteria") is not None:
        _check_depth(raw.get("criteria"), loc + ["criteria"])
    parsed = _parse_levels(name, kind, raw.get("criteria"), issues)
    if parsed is None:
        return None
    levels, descriptions = parsed
    return _Question(
        name=name,
        type=kind,
        instructions=instructions,
        levels=levels,
        descriptions=descriptions,
    )


def _parse_levels(
    name: str, kind: str, criteria: Any, issues: list[dict[str, Any]]
) -> tuple[tuple[str, ...], Mapping[str, str]] | None:
    loc = ["body", "questions", name, "criteria"]
    if kind == "noul":
        # criteria only explain what counts as yes; they do not name the candidates
        return (), {}
    if kind == "choice":
        if not isinstance(criteria, dict) or not criteria:
            issues.append(_issue(loc, "must be a non-empty object of choice names", "missing"))
            return None
        if len(criteria) > 255:
            issues.append(_issue(loc, "must hold at most 255 choices", "value_error"))
            return None
        names = tuple(str(key) for key in criteria)
        if any(not key.strip() for key in names):
            issues.append(_issue(loc, "choice names must be non-empty", "value_error"))
            return None
        descriptions = {str(key): _flatten(value) for key, value in criteria.items()}
        if any(not text.strip() for text in descriptions.values()):
            # An empty criterion is not a description; treat it as absent rather
            # than scoring a blank sentence.
            descriptions = {key: text for key, text in descriptions.items() if text.strip()}
        return names, descriptions
    if not isinstance(criteria, list) or not criteria:
        issues.append(_issue(loc, "must be a non-empty list of ordered levels", "missing"))
        return None
    if len(criteria) > 10:
        issues.append(_issue(loc, "must hold at most 10 levels", "value_error"))
        return None
    levels = tuple(_flatten(item) for item in criteria)
    # For a score question the levels *are* their own descriptions: the contract
    # says the criteria explain each level, and the level text is what it gives.
    return levels, {level: level for level in levels}


# -- capability and answers ----------------------------------------------
def _check_capability(question: _Question, known_labels: tuple[str, ...]) -> None:
    loc = ["body", "questions", question.name, "criteria"]
    trained = ", ".join(known_labels)
    if question.type == "noul":
        lowered = {label.lower() for label in known_labels}
        if len(known_labels) != 2 or not lowered.issubset({*YES_LABELS, *NO_LABELS}):
            raise SystemOneError(
                422,
                [
                    _issue(
                        ["body", "questions", question.name, "type"],
                        "a noul question asks for the probability of yes, which needs a binary "
                        f"deployment trained on yes/no; this deployment answers {trained}",
                        "value_error",
                    )
                ],
            )
        return
    unknown = [level for level in question.levels if level not in known_labels]
    if unknown:
        listed = ", ".join(repr(item) for item in unknown)
        raise SystemOneError(
            422,
            [
                _issue(
                    loc,
                    f"this deployment was trained on {trained}; {listed} "
                    f"{'is' if len(unknown) == 1 else 'are'} not among them, so a choice among "
                    "them would be scored from a label the model has never seen",
                    "value_error",
                )
            ],
        )


def _candidates(question: _Question, known_labels: tuple[str, ...]) -> list[str]:
    if question.type == "noul":
        yes = next(label for label in known_labels if label.lower() in YES_LABELS)
        no = next(label for label in known_labels if label.lower() in NO_LABELS)
        return [no, yes]
    return list(question.levels)


def _answer(question: _Question, response: Any, candidates: list[str]) -> dict[str, Any]:
    probabilities = {label: round(float(p), 6) for label, p in response.probabilities.items()}
    if question.type == "choice":
        return {
            "type": "choice",
            "choice": response.decision,
            "confidence": round(float(response.confidence), 6),
            "probabilities": probabilities,
        }
    if question.type == "noul":
        yes = next(label for label in candidates if label.lower() in YES_LABELS)
        return {"type": "noul", "noul": round(float(probabilities[yes]), 6)}
    expected = sum(index * probabilities[label] for index, label in enumerate(candidates))
    return {
        "type": "score",
        "score": round(expected, 6),
        "confidence": round(float(response.confidence), 6),
        "legend": {str(index): label for index, label in enumerate(candidates)},
        "probabilities": {str(index): probabilities[label] for index, label in enumerate(candidates)},
    }


# -- helpers --------------------------------------------------------------
def _check_depth(value: Any, path: list[str], depth: int = 0) -> None:
    if isinstance(value, (dict, list)):
        depth += 1
        if depth > MAX_DEPTH:
            raise SystemOneError(
                400,
                f"{'.'.join(path)} nests more than {MAX_DEPTH} levels of objects and arrays; "
                "flatten it before sending",
            )
        for child in value.values() if isinstance(value, dict) else value:
            _check_depth(child, path, depth)


def _flatten(value: Any) -> str:
    """A string as itself; structured content as deterministic JSON.

    The contract lets ``state`` and ``instructions`` be objects or arrays. The
    reference encoder hashes text, so structure becomes JSON with sorted keys -
    the same bytes for the same content, which is what keeps a cached or replayed
    request producing the same decision.
    """

    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _words(text: str) -> int:
    return len(text.split())


def _issue(loc: list[str], msg: str, kind: str) -> dict[str, Any]:
    return {"loc": loc, "msg": msg, "type": kind}
