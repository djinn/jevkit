"""Shared contracts for the JEV Suite.

This package has no third-party dependencies by design: it is imported by the
benchmark runner, the training harness, the inference API and the offline
bundle verifier, all of which must work inside an air-gapped distribution.
"""

from __future__ import annotations

__version__ = "0.1.0"
SCHEMA_VERSION = "1.0"
"""Wire schema version for decision requests and responses (SPECS.md §13)."""

__all__ = ["__version__", "SCHEMA_VERSION"]
