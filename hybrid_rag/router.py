from __future__ import annotations

from dataclasses import asdict

from .schemas import RetrievalBundle, RetrievalDecision, RetrievalResult
from .vector_retriever import VectorRetriever
from .vectorless_retriever import VectorlessRetriever


class HybridRetrievalRouter:
    def __init__(
        self,
        vector_retriever: VectorRetriever,
        vectorless_retriever: VectorlessRetriever,
        vectorless_confidence_threshold: float | None = None,
    ) -> None:
        self.vector_retriever = vector_retriever
        self.vectorless_retriever = vectorless_retriever
        self.vectorless_confidence_threshold = (
            vectorless_confidence_threshold
            or vectorless_retriever.traversal_confidence_threshold
        )

    def route(self, query: str, doc_filter: str | None = None) -> RetrievalBundle:
        decision = self._decide_mode(query)

        if decision.mode == "vector":
            return RetrievalBundle(
                decision=decision,
                results=self.vector_retriever.retrieve(query, doc_filter=doc_filter),
            )

        if decision.mode == "vectorless":
            return self._run_vectorless_with_fallback(
                query=query, decision=decision, doc_filter=doc_filter
            )

        vector_results = self.vector_retriever.retrieve(query, doc_filter=doc_filter)
        vectorless_results, vectorless_confidence, diagnostics = self.vectorless_retriever.retrieve(query)
        merged_results = self._merge_results(vector_results, vectorless_results)

        fallback_used = False
        fallback_reason = None
        if vectorless_confidence < self.vectorless_confidence_threshold and not vector_results:
            fallback_used = True
            fallback_reason = (
                "Vectorless confidence was low and vector retrieval produced no overlap candidates."
            )

        return RetrievalBundle(
            decision=decision,
            results=merged_results,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason or diagnostics.get("reasoning"),
        )

    def _run_vectorless_with_fallback(
        self,
        query: str,
        decision: RetrievalDecision,
        doc_filter: str | None = None,
    ) -> RetrievalBundle:
        vectorless_results, vectorless_confidence, diagnostics = self.vectorless_retriever.retrieve(query)
        if vectorless_confidence >= self.vectorless_confidence_threshold and vectorless_results:
            return RetrievalBundle(decision=decision, results=vectorless_results)

        vector_results = self.vector_retriever.retrieve(query, doc_filter=doc_filter)
        merged_results = self._merge_results(vector_results, vectorless_results)
        return RetrievalBundle(
            decision=decision,
            results=merged_results,
            fallback_used=True,
            fallback_reason=(
                "Vectorless confidence fell below threshold; merged in vector retrieval fallback. "
                f"Diagnostics: {diagnostics.get('reasoning', '')}"
            ).strip(),
        )

    def _decide_mode(self, query: str) -> RetrievalDecision:
        query_lower = query.lower()
        vectorless_markers = (
            "section",
            "page",
            "where in the report",
            "which note",
            "which chapter",
            "what does section",
            "explain",
        )
        vector_markers = (
            "compare",
            "trend",
            "ratio",
            "growth",
            "how much",
            "highest",
            "lowest",
            "vs",
            "versus",
        )

        if any(marker in query_lower for marker in vectorless_markers):
            return RetrievalDecision(
                mode="vectorless",
                reason="Query appears section-aware or asks for targeted document navigation.",
            )

        if any(marker in query_lower for marker in vector_markers):
            return RetrievalDecision(
                mode="hybrid",
                reason="Query appears comparative or numeric, so both retrieval paths are useful.",
            )

        return RetrievalDecision(
            mode="vector",
            reason="Defaulted to vector retrieval for direct semantic lookup.",
        )

    def _merge_results(
        self,
        vector_results: list[RetrievalResult],
        vectorless_results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        merged: list[RetrievalResult] = []
        seen_keys: set[str] = set()

        for result in sorted(
            [*vector_results, *vectorless_results],
            key=lambda item: item.confidence,
            reverse=True,
        ):
            dedupe_key = f"{result.source_title}|{result.page}|{result.text[:120]}"
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)
            merged.append(result)

        if vector_results and vectorless_results and merged:
            merged[0].retrieval_mode = "hybrid"

        return merged

    @staticmethod
    def bundle_to_dict(bundle: RetrievalBundle) -> dict:
        return {
            "decision": asdict(bundle.decision),
            "results": [asdict(result) for result in bundle.results],
            "fallback_used": bundle.fallback_used,
            "fallback_reason": bundle.fallback_reason,
        }

