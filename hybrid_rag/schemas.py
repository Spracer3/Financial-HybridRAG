from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


RetrievalMode = Literal["vector", "vectorless", "hybrid"]


@dataclass(slots=True)
class RetrievalResult:
    retrieval_mode: RetrievalMode
    source_id: str
    source_title: str
    page: int | str | None
    text: str
    citation: str
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievalDecision:
    mode: RetrievalMode
    reason: str


@dataclass(slots=True)
class RetrievalBundle:
    decision: RetrievalDecision
    results: list[RetrievalResult]
    fallback_used: bool = False
    fallback_reason: str | None = None

