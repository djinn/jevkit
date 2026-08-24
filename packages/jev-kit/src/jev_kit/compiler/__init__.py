"""JEV Compiler: programmable knowledge, experimental and disabled by default.

Nothing in this package is on the critical path of a deployment. The compiler is
disabled in the configuration contract until it demonstrates the promotion criteria
in SPECS.md §17.2 on the reference workload.
"""

from __future__ import annotations

from .artifact import (
    KNOWLEDGE_SCHEMA_VERSION,
    ContaminationError,
    KnowledgeArtifact,
    KnowledgeError,
    KnowledgeStore,
    measure_update_latency_micros,
)
from .fusion.gate import GateConfig, GateReport, LearnedGate, fit_gate
from .fusion.provider import CompiledKnowledgeProvider
from .promotion import PromotionCriteria, PromotionReport, evaluate_promotion
from .sparse_tables.csr import (
    AssociationBuilder,
    CSRTable,
    SparseTableError,
    build_class_associations,
    merge_tables,
)

__all__ = [
    "KNOWLEDGE_SCHEMA_VERSION",
    "AssociationBuilder",
    "CSRTable",
    "CompiledKnowledgeProvider",
    "ContaminationError",
    "GateConfig",
    "GateReport",
    "KnowledgeArtifact",
    "KnowledgeError",
    "KnowledgeStore",
    "LearnedGate",
    "PromotionCriteria",
    "PromotionReport",
    "SparseTableError",
    "build_class_associations",
    "evaluate_promotion",
    "fit_gate",
    "measure_update_latency_micros",
    "merge_tables",
]
