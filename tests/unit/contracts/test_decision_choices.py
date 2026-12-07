"""The candidate cap, and why it moved (JEV-031/JEV-032).

64 was a Jevkit-only number. The SystemOne contract allows 255 choice names, so a
document a Jev client may legally send was being refused by the implementation that
claims to speak that contract. BANKING77 made it concrete: 77 intents do not fit in
a 64-candidate request.
"""

from __future__ import annotations

import pytest

from jevkit_contracts.decision import MAX_CHOICES, DecisionRequest
from jevkit_contracts.validation import SchemaError


def test_the_cap_matches_the_systemone_contract() -> None:
    assert MAX_CHOICES == 255


def test_a_sixty_four_candidate_request_is_not_special_any_more() -> None:
    choices = tuple(f"class_{index:03d}" for index in range(64))
    request = DecisionRequest(question="pick one", choices=choices)
    assert len(request.choices) == 64


def test_a_banking77_sized_candidate_set_is_accepted() -> None:
    choices = tuple(f"banking_intent_{index:03d}" for index in range(77))
    request = DecisionRequest(question="which intent?", choices=choices, context="my card is stuck")
    assert len(request.choices) == 77


def test_two_hundred_and_fifty_five_is_the_edge_and_two_hundred_and_fifty_six_is_not() -> None:
    allowed = tuple(f"c{index}" for index in range(255))
    assert len(DecisionRequest(question="q", choices=allowed).choices) == 255
    with pytest.raises(SchemaError, match="at most 255"):
        DecisionRequest(question="q", choices=allowed + ("one_too_many",))
