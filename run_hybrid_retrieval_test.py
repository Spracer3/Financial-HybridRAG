from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import requests
import httpx
from dotenv import load_dotenv
from openai import OpenAI
from pageindex import PageIndexClient, PageIndexAPIError

from hybrid_rag import HybridRetrievalRouter, VectorRetriever, VectorlessRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test hybrid vector + vectorless retrieval.")
    parser.add_argument(
        "--doc-id",
        default=os.getenv("PAGEINDEX_DOC_ID"),
        help="PageIndex document id to fetch the tree from.",
    )
    parser.add_argument(
        "--query",
        action="append",
        dest="queries",
        help="Query to run. Pass multiple times for multiple queries.",
    )
    parser.add_argument(
        "--persist-directory",
        default="db/chroma_db",
        help="Local Chroma persistence directory.",
    )
    parser.add_argument(
        "--pdf-path",
        default="docs/hdfc_sep_2025.pdf",
        help="PDF to upload to PageIndex if no doc id is provided.",
    )
    parser.add_argument(
        "--pageindex-insecure",
        action="store_true",
        help="Disable TLS certificate verification for PageIndex (testing only).",
    )
    return parser.parse_args()


def _resolve_doc_id(
    pageindex_client: PageIndexClient,
    doc_id: str | None,
    pdf_path: str,
) -> str:
    if doc_id:
        return doc_id

    pdf = Path(pdf_path)
    if not pdf.is_file():
        raise ValueError(
            f"Missing PageIndex document id and PDF file not found at '{pdf_path}'. "
            "Pass --doc-id or --pdf-path with an existing PDF."
        )

    print(f"No PAGEINDEX_DOC_ID found. Uploading '{pdf_path}' to PageIndex...")
    submit_result = pageindex_client.submit_document(str(pdf))
    uploaded_doc_id = submit_result["doc_id"]
    print(f"Uploaded to PageIndex. New doc id: {uploaded_doc_id}")
    print("Waiting for PageIndex tree build to complete...")

    for _ in range(60):
        status_result = pageindex_client.get_document(uploaded_doc_id)
        status = status_result.get("status")
        print(f"  PageIndex status: {status}")
        if status == "completed":
            return uploaded_doc_id
        if status == "failed":
            raise RuntimeError("PageIndex failed to process the uploaded PDF.")
        time.sleep(5)

    raise TimeoutError("Timed out waiting for PageIndex to finish building the document tree.")


def main() -> int:
    load_dotenv()
    args = parse_args()

    if args.pageindex_insecure:
        print("WARNING: PageIndex insecure mode: requests will use verify=False (TLS cert checks disabled).")

        _orig_get = requests.get
        _orig_post = requests.post
        _orig_session_request = requests.sessions.Session.request

        def _insecure_get(*a, **kw):
            kw["verify"] = False
            return _orig_get(*a, **kw)

        def _insecure_post(*a, **kw):
            kw["verify"] = False
            return _orig_post(*a, **kw)

        def _insecure_session_request(self, method, url, **kw):
            kw["verify"] = False
            return _orig_session_request(self, method, url, **kw)

        requests.get = _insecure_get  # type: ignore[assignment]
        requests.post = _insecure_post  # type: ignore[assignment]
        requests.sessions.Session.request = _insecure_session_request  # type: ignore[assignment]

    groq_api_key = os.getenv("GROQ_API_KEY")
    pageindex_api_key = os.getenv("PAGEINDEX_API_KEY")
    groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

    if not groq_api_key:
        raise ValueError("Missing GROQ_API_KEY in .env")
    if not pageindex_api_key:
        raise ValueError("Missing PAGEINDEX_API_KEY in .env")
    # Some API keys may be 32-hex like document ids; avoid brittle format checks.

    http_client = None
    if args.pageindex_insecure:
        # Groq/OpenAI SDK uses httpx; disable TLS verification for testing.
        http_client = httpx.Client(verify=False)

    groq_client = OpenAI(
        api_key=groq_api_key,
        base_url="https://api.groq.com/openai/v1",
        http_client=http_client,
    )
    pageindex_client = PageIndexClient(api_key=pageindex_api_key)
    resolved_doc_id = _resolve_doc_id(
        pageindex_client=pageindex_client,
        doc_id=args.doc_id,
        pdf_path=args.pdf_path,
    )

    try:
        tree_result = pageindex_client.get_tree(resolved_doc_id, node_summary=True)
    except PageIndexAPIError as exc:
        # If the configured doc id doesn't exist for the connected account,
        # upload the PDF and retry using the newly created doc id.
        if "Document not found" in str(exc):
            print("PageIndex: configured doc id not found. Re-uploading PDF and retrying...")
            resolved_doc_id = _resolve_doc_id(
                pageindex_client=pageindex_client,
                doc_id=None,
                pdf_path=args.pdf_path,
            )
            tree_result = pageindex_client.get_tree(resolved_doc_id, node_summary=True)
        else:
            raise

    tree = tree_result.get("result", [])
    if not tree:
        raise ValueError("PageIndex returned an empty tree for the resolved doc id.")

    vector_retriever = VectorRetriever.from_persisted_store(
        persist_directory=args.persist_directory,
    )
    vectorless_retriever = VectorlessRetriever(
        tree=tree,
        llm_client=groq_client,
        model=groq_model,
    )
    router = HybridRetrievalRouter(
        vector_retriever=vector_retriever,
        vectorless_retriever=vectorless_retriever,
    )

    queries = args.queries or [
        "Which section explains the bank's asset quality metrics?",
        "Compare the bank's profitability and NPA trends.",
        "What happened in the board meeting?",
    ]

    for query in queries:
        bundle = router.route(query)
        print("=" * 80)
        print(f"Query: {query}")
        print(json.dumps(router.bundle_to_dict(bundle), indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

