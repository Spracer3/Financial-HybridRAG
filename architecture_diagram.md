# Banking RAG Architecture Diagram

The system integrates Vector RAG and PageIndex Tree-Based (Vectorless) RAG with a private banking compliance and audit layer.

```mermaid
graph TD
    A[Client Query] --> B[Hybrid Retrieval Router]
    
    subgraph Routing Decision Layer
        B -->|Keyword-based Classification| C{Decision}
        C -->|Section/Page Aware| D[Vectorless Retriever]
        C -->|Comparative/Numeric| E[Hybrid: Both Paths]
        C -->|Default Semantic| F[Vector Retriever]
    end

    subgraph Ingestion & Storage
        G[(Local Chroma DB)] --- F
        H[(PageIndex Document Tree)] --- D
    end

    D --> I[Tree Search & Path Traversal via LLM]
    F --> J[Chroma Vector Query]

    I --> K[Confidence Evaluator]
    K -->|Confidence < Threshold| L[Fallback to Vector RAG]
    K -->|Confidence >= Threshold| M[Vectorless Results]
    
    L --> N[Merge & Deduplicate Results]
    M --> N
    J --> N
    E --> N

    subgraph Compliance & Audit Layer
        N --> O[Compliance Engine]
        O --> P[PII Redactor / Role Access Check]
        P --> Q[Audit Trail Log Generator]
    end

    Q --> R[Streamlit UI & Wealth Management Dashboard]
```
