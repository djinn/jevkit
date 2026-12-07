"""What the licence of the data allows, attached to every report (JEV-038).

A benchmark report is a derived work. If the corpus is CC BY, the report should
say so and carry the attribution; if it is share-alike, the report inherits that;
if the grants differ per source inside one corpus, the report must not imply a
single licence. None of that is enforceable by a comment in a document nobody
reads, so it travels with the result dictionary and appears in every format the
report is written in.

Three cases, in the order they are resolved:

1. **A local copy with a manifest.** ``scripts/fetch_suite.py`` writes
   ``manifest.json`` beside the splits. Its licence record is the most specific
   thing available, so it wins.
2. **A named suite.** ``--suite`` (or a caller that knows the id) resolves against
   the review register.
3. **A file the operator supplied.** Nothing is known. The report says exactly
   that instead of guessing from a filename, because "unknown" is a fact and a
   guess is a liability.
"""

from __future__ import annotations

import json
import os
from typing import Any

from .licences import get_review

UNKNOWN_NOTICE = (
    "This run used a file supplied by the operator. Its licence was not reviewed here, so this "
    "report makes no statement about whether its examples may be redistributed or published."
)

__all__ = ["UNKNOWN_NOTICE", "caveat_for", "caveat_from_manifest", "caveat_from_review"]


def caveat_from_review(suite_id: str) -> dict[str, Any] | None:
    review = get_review(suite_id)
    if review is None:
        return None
    return {
        "status": "reviewed",
        "suite_id": suite_id,
        "spdx": list(review.spdx),
        "redistribution": review.redistribution,
        "revision": review.revision,
        "source": review.source,
        "reviewed_on": review.reviewed_on,
        "evidence": list(review.evidence),
        "notice": _notice(review.spdx, review.redistribution, review.source, review.revision),
    }


def caveat_from_manifest(directory: str) -> dict[str, Any] | None:
    path = os.path.join(directory, "manifest.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError):
        return None
    if manifest.get("format") != "jevkit-suite/1":
        return None
    licence = manifest.get("licence") or {}
    spdx = list(licence.get("spdx") or ())
    redistribution = str(licence.get("redistribution") or "")
    if not spdx:
        return None
    return {
        "status": "reviewed",
        "suite_id": manifest.get("suite_id"),
        "spdx": spdx,
        "redistribution": redistribution,
        "revision": manifest.get("revision"),
        "source": manifest.get("source"),
        "reviewed_on": licence.get("reviewed_on"),
        "evidence": list(licence.get("evidence") or ()),
        "restricted_override": bool(manifest.get("restricted_override")),
        "notice": _notice(
            spdx, redistribution, str(manifest.get("source") or ""), str(manifest.get("revision") or "")
        ),
    }


def caveat_for(path: str | None, *, suite_id: str | None = None) -> dict[str, Any]:
    """Resolve the licence statement for a dataset path, never inventing one."""

    if path:
        found = caveat_from_manifest(os.path.dirname(os.path.abspath(path)))
        if found is not None:
            return found
    if suite_id:
        found = caveat_from_review(suite_id)
        if found is not None:
            return found
    return {
        "status": "unknown",
        "suite_id": suite_id,
        "spdx": [],
        "redistribution": "unknown",
        "revision": None,
        "source": None,
        "evidence": [],
        "notice": UNKNOWN_NOTICE,
    }


def _notice(spdx: list[str], redistribution: str, source: str, revision: str) -> str:
    licences = ", ".join(spdx) if spdx else "no recorded licence"
    parts = [f"Data licence: {licences} ({source}" + (f" at {revision[:12]}" if revision else "") + ")."]
    if redistribution == "permitted-with-attribution":
        parts.append("Redistribution is permitted with attribution; keep the notice with the report.")
    elif redistribution == "permitted-share-alike":
        parts.append(
            "Share-alike: a derived suite or report inherits this licence and cannot be relicensed."
        )
    elif redistribution == "restricted":
        parts.append(
            "Per-source terms: no single grant covers the corpus, so nothing derived from it may "
            "be redistributed without a per-source reading."
        )
    else:
        parts.append("Redistribution terms were not reviewed here.")
    return " ".join(parts)
