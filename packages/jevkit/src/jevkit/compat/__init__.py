"""Wire compatibility with other System One deployments (JEV-029).

A client written against TypeSafe's Jev or Cloudflare's Clef posts a ``state``
and a map of typed questions and reads a map of answers. That is a protocol, not
a model: serving it here means a team can point an existing client at a Jevkit
deployment and keep its request and error handling, without Jevkit pretending to
be either product.

What compatibility does NOT mean, and the modules here say so in their own
docstrings:

* the answers are this deployment's trained classifier, not Jev's or Clef's;
* the wire format is what is compatible - the capabilities are the model's, and a
  question the model was not trained to answer is refused with the protocol's own
  error shape rather than answered with a plausible number;
* ``usage`` is not a bill: nothing here tokenises for a model.

Compatibility is opt-in (``jevkit serve --systemone``) because it takes over
``GET /v1/models``, which otherwise describes the deployment in Jevkit's own
shape.
"""

from __future__ import annotations

from .systemone import (
    NO_LABELS,
    SUPPORTED_TYPES,
    SYSTEMONE_PATH,
    YES_LABELS,
    SystemOneError,
    answer_systemone,
    model_document,
)

__all__ = [
    "NO_LABELS",
    "SUPPORTED_TYPES",
    "SYSTEMONE_PATH",
    "SystemOneError",
    "YES_LABELS",
    "answer_systemone",
    "model_document",
]
