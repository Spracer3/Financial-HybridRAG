import time
import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from pageindex import PageIndexClient
from hybrid_rag import HybridRetrievalRouter, VectorRetriever, VectorlessRetriever, ComplianceEngine

def run_benchmarks():
    load_dotenv()
    
    groq_api_key = os.getenv("GROQ_API_KEY")
    pageindex_api_key = os.getenv("PAGEINDEX_API_KEY")
    doc_id = os.getenv("PAGEINDEX_DOC_ID")
    groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    
    if not groq_api_key or not pageindex_api_key or not doc_id:
        print("Missing environment configurations for benchmarking.")
        return
        
    groq_client = OpenAI(
        api_key=groq_api_key,
        base_url="https://api.groq.com/openai/v1",
    )
    pageindex_client = PageIndexClient(api_key=pageindex_api_key)
    
    print("Fetching PageIndex document tree...")
    tree_result = pageindex_client.get_tree(doc_id, node_summary=True)
    tree = tree_result.get("result", [])
    
    vector_retriever = VectorRetriever.from_persisted_store()
    vectorless_retriever = VectorlessRetriever(tree=tree, llm_client=groq_client, model=groq_model)
    router = HybridRetrievalRouter(vector_retriever=vector_retriever, vectorless_retriever=vectorless_retriever)
    compliance = ComplianceEngine()
    
    test_queries = [
        ("Which section explains the bank's asset quality metrics?", "vectorless"),
        ("Compare the bank's profitability and NPA trends.", "hybrid"),
        ("What happened in the board meeting?", "vector"),
    ]
    
    results = []
    
    for query, expected_mode in test_queries:
        print(f"\nBenchmarking Query: '{query}' (Expected Mode: {expected_mode})")
        start_time = time.perf_counter()
        
        # Route and Retrieve
        bundle = router.route(query)
        
        duration = time.perf_counter() - start_time
        
        # Apply Compliance Checks & Audit Logging
        accessible_results = []
        for r in bundle.results:
            r.text = compliance.redact_pii(r.text)
            audit = compliance.generate_audit_trail(r)
            accessible_results.append((r, audit))
            
        print(f"Routed Mode: {bundle.decision.mode}")
        print(f"Latency: {duration:.4f}s")
        print(f"Fallback Used: {bundle.fallback_used}")
        print(f"Retrieved Chunks: {len(accessible_results)}")
        
        results.append({
            "query": query,
            "expected_mode": expected_mode,
            "actual_mode": bundle.decision.mode,
            "latency": duration,
            "chunks_count": len(accessible_results),
            "fallback": bundle.fallback_used
        })
        
    print("\n" + "="*40)
    print("BENCHMARK SUMMARY")
    print("="*40)
    print(f"{'Query':<50} | {'Expected':<10} | {'Actual':<10} | {'Latency':<10}")
    print("-"*90)
    for res in results:
        print(f"{res['query'][:48]:<50} | {res['expected_mode']:<10} | {res['actual_mode']:<10} | {res['latency']:.4f}s")

if __name__ == "__main__":
    run_benchmarks()
