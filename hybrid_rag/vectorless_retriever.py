from __future__ import annotations

import json
import logging
from typing import Any

from openai import OpenAI

from .schemas import RetrievalResult

LOGGER = logging.getLogger(__name__)


class VectorlessRetriever:
    def __init__(
        self,
        tree: list[dict[str, Any]],
        llm_client: OpenAI,
        model: str,
        traversal_confidence_threshold: float = 0.45,
    ) -> None:
        self.tree = tree
        self.llm_client = llm_client
        self.model = model
        self.traversal_confidence_threshold = traversal_confidence_threshold

    def retrieve(self, query: str) -> tuple[list[RetrievalResult], float, dict[str, Any]]:
        # Shallow-tree guard: if PageIndex produced ≤2 nodes the document has no
        # meaningful hierarchy (e.g. a resume or single-page memo).  Skip LLM
        # traversal entirely and signal zero confidence so the router falls back
        # to vector search without wasting an API call.
        total_nodes = self._count_nodes(self.tree)
        if total_nodes <= 2:
            LOGGER.info(
                "Vectorless skipped: tree has only %d node(s) — falling back to vector retrieval.",
                total_nodes,
            )
            return (
                [],
                0.0,
                {
                    "reasoning": (
                        f"Document tree has only {total_nodes} node(s) — not enough structure "
                        "for tree-based navigation. Vector retrieval will be used instead."
                    ),
                    "node_ids": [],
                    "confidence": 0.0,
                },
            )

        search_payload = self._llm_tree_search(query=query, tree=self.tree)
        node_ids = search_payload.get("node_list", [])
        reasoning = search_payload.get("thinking", "")
        nodes = self._find_nodes_by_ids(self.tree, node_ids)
        confidence = self._estimate_confidence(query=query, node_ids=node_ids, nodes=nodes)

        results = [
            RetrievalResult(
                retrieval_mode="vectorless",
                source_id=node["node_id"],
                source_title=node.get("title", "Untitled Section"),
                page=node.get("page_index"),
                text=node.get("text") or node.get("summary") or "",
                citation=self._format_citation(node.get("title", "Untitled Section"), node.get("page_index")),
                confidence=round(confidence, 3),
                metadata={"reasoning": reasoning, "node": node},
            )
            for node in nodes
        ]

        diagnostics = {
            "reasoning": reasoning,
            "node_ids": node_ids,
            "confidence": confidence,
        }
        return results, confidence, diagnostics

    def _llm_tree_search(self, query: str, tree: list[dict[str, Any]]) -> dict[str, Any]:
        compressed_tree = self._compress_tree(tree)
        prompt = f"""You are given a query and a document's tree structure.
Your task is to identify which node IDs most likely contain the answer.
Prefer the most specific sections that directly answer the query.

Query: {query}

Document Tree:
{json.dumps(compressed_tree, indent=2)}

Reply ONLY as valid JSON in this format:
{{
  "thinking": "<brief reasoning>",
  "node_list": ["node_id1", "node_id2"]
}}"""

        completion = self.llm_client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.1,
        )
        content = completion.choices[0].message.content or "{}"
        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            LOGGER.warning("Vectorless traversal returned invalid JSON: %s", exc)
            return {"thinking": "", "node_list": []}

    def _compress_tree(self, nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        compressed: list[dict[str, Any]] = []
        for node in nodes:
            entry = {
                "node_id": node["node_id"],
                "title": node.get("title", "Untitled Section"),
                "page": node.get("page_index", "?"),
                "summary": (node.get("summary") or node.get("text") or "")[:180],
            }
            if node.get("nodes"):
                entry["children"] = self._compress_tree(node["nodes"])
            compressed.append(entry)
        return compressed

    def _count_nodes(self, nodes: list[dict[str, Any]]) -> int:
        """Recursively count all nodes in the tree."""
        count = 0
        for node in nodes:
            count += 1
            count += self._count_nodes(node.get("nodes") or [])
        return count

    def _find_nodes_by_ids(
        self,
        tree: list[dict[str, Any]],
        target_ids: list[str],
    ) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        for node in tree:
            if node.get("node_id") in target_ids:
                found.append(node)
            children = node.get("nodes") or []
            if children:
                found.extend(self._find_nodes_by_ids(children, target_ids))
        return found

    def _estimate_confidence(
        self,
        query: str,
        node_ids: list[str],
        nodes: list[dict[str, Any]],
    ) -> float:
        if not node_ids or not nodes:
            return 0.0

        query_terms = self._tokenize(query)
        node_terms = set()
        for node in nodes:
            node_terms.update(self._tokenize(node.get("title", "")))
            node_terms.update(self._tokenize((node.get("summary") or node.get("text") or "")[:300]))

        overlap = len(query_terms & node_terms) / max(len(query_terms), 1)
        specificity_bonus = min(len(node_ids), 3) * 0.12
        return min(0.95, round(0.2 + overlap + specificity_bonus, 3))

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return {
            token.strip(".,:;!?()[]{}\"'").lower()
            for token in text.split()
            if token.strip(".,:;!?()[]{}\"'")
        }

    @staticmethod
    def _format_citation(title: str, page: int | str | None) -> str:
        return f"({title}, p.{page})" if page not in (None, "") else f"({title})"

