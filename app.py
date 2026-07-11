import os
import json
import time
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from pageindex import PageIndexClient
from pypdf import PdfReader
from langchain_core.documents import Document

# Import our retrieval engine and compliance module
from hybrid_rag import HybridRetrievalRouter, VectorRetriever, VectorlessRetriever, ComplianceEngine

# Load environment variables
load_dotenv()

# App Configuration & Title
st.set_page_config(
    page_title="Financial Document Intelligence Platform",
    page_icon="💼",
    layout="wide",
)

st.title("💼 Financial Document Intelligence Platform")
st.subheader("Private Banking Research & Risk Analysis Engine")

# Environment Checks
groq_api_key = os.getenv("GROQ_API_KEY")
pageindex_api_key = os.getenv("PAGEINDEX_API_KEY")
default_doc_id = os.getenv("PAGEINDEX_DOC_ID")
groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

if not groq_api_key or not pageindex_api_key or not default_doc_id:
    st.error("Missing required configuration variables in `.env`. Please verify PAGEINDEX_DOC_ID, PAGEINDEX_API_KEY, and GROQ_API_KEY.")
    st.stop()

# Load/Save Registered Documents Metadata
METADATA_PATH = "db/docs_metadata.json"

def load_documents_metadata():
    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    # Default initial document (HDFC)
    return {
        "hdfc_sep_2025.pdf": {
            "doc_id": default_doc_id,
            "title": "HDFC September 2025 Report",
            "added_on": "Initial Setup"
        }
    }

def save_documents_metadata(metadata):
    os.makedirs("db", exist_ok=True)
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=4)

docs_meta = load_documents_metadata()

# Sidebar: Controls & Configuration
st.sidebar.title("Configuration & Compliance")

role = st.sidebar.selectbox(
    "Active Role (Access Control)",
    ["Client Advisor", "Portfolio Manager", "Compliance Officer", "Guest Analyst"]
)

toggle_pii = st.sidebar.checkbox("Enforce PII Redaction", value=True)

# Select Active Document for Analysis
st.sidebar.markdown("---")
st.sidebar.markdown("**Select Active Document:**")
doc_options = ["All Documents"] + list(docs_meta.keys())
selected_doc_name = st.sidebar.selectbox("Document", doc_options)

if selected_doc_name == "All Documents":
    active_doc_id = None
    st.sidebar.text("Doc ID: N/A (All Docs)")
else:
    active_doc_id = docs_meta[selected_doc_name]["doc_id"]
    st.sidebar.text(f"Doc ID: {active_doc_id[:10]}...")

st.sidebar.text(f"Groq Model: {groq_model}")

# Instantiate Retrieval Router
def init_retrievers(doc_id):
    groq_client = OpenAI(
        api_key=groq_api_key,
        base_url="https://api.groq.com/openai/v1",
    )
    if doc_id is None:
        tree = []
    else:
        pageindex_client = PageIndexClient(api_key=pageindex_api_key)
        tree_result = pageindex_client.get_tree(doc_id, node_summary=True)
        tree = tree_result.get("result", [])
    
    vector_retriever = VectorRetriever.from_persisted_store()
    vectorless_retriever = VectorlessRetriever(
        tree=tree, 
        llm_client=groq_client, 
        model=groq_model
    )
    router = HybridRetrievalRouter(
        vector_retriever=vector_retriever, 
        vectorless_retriever=vectorless_retriever
    )
    return router

try:
    router = init_retrievers(active_doc_id)
except Exception as e:
    st.sidebar.error(f"Failed to initialize retrievers for this doc: {e}")
    router = None

# Tab Layout
tab1, tab2 = st.tabs(["Document Search & Analysis", "Document Manager"])

with tab1:
    # Query Section
    query = st.text_input("Enter your research or compliance query:", 
                         placeholder="e.g., Which section explains the bank's asset quality metrics?")

    if query:
        if not router:
            st.error("Retrieval router is not initialized. Please select or add a valid document.")
        else:
            # Instantiate Compliance Engine
            compliance = ComplianceEngine(active_role=role)

            # 1. Retrieve the relevant context chunks
            with st.spinner("Analyzing document tree & executing secure routing..."):
                processed_query = compliance.redact_pii(query) if toggle_pii else query
                doc_filter = None if selected_doc_name == "All Documents" else selected_doc_name
                bundle = router.route(processed_query, doc_filter=doc_filter)

            # 2. Generate the answer using Groq LLM with retrieved context
            with st.spinner("Synthesizing answer from retrieved sections..."):
                context_chunks = []
                for idx, result in enumerate(bundle.results):
                    # Check Access
                    if compliance.check_access(result.metadata):
                        text = result.text
                        if toggle_pii:
                            text = compliance.redact_pii(text)
                        context_chunks.append(f"Source: {result.citation}\nContent: {text}")
                
                if context_chunks:
                    context_str = "\n\n---\n\n".join(context_chunks)
                    system_prompt = (
                        "You are an expert financial analyst. Answer the user query clearly and accurately "
                        "using ONLY the provided retrieved context from the bank's documents. "
                        "Cite your sources (e.g. (Title, p.X)) in the text where appropriate.\n"
                        "If the context does not contain enough information to answer the question, state that "
                        "clearly instead of speculating."
                    )
                    prompt = f"User Query: {processed_query}\n\nRetrieved Context:\n{context_str}\n\nAnswer:"
                    
                    try:
                        groq_client = OpenAI(
                            api_key=groq_api_key,
                            base_url="https://api.groq.com/openai/v1",
                        )
                        completion = groq_client.chat.completions.create(
                            model=groq_model,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": prompt}
                            ],
                            temperature=0.2,
                        )
                        answer = completion.choices[0].message.content or "No response generated."
                    except Exception as e:
                        answer = f"Error generating response: {e}"
                else:
                    answer = "No accessible context chunks found to answer the query."

            # 3. Output Layout
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("### 💬 Synthesized Answer")
                st.info(answer)
                
                st.markdown("###  Retrieval Insights")
                
                # Router Decision Card
                decision = bundle.decision
                st.write(f"**Router Decision:** `{decision.mode.upper()}` mode\n\n*Reason:* {decision.reason}")
                
                if bundle.fallback_used:
                    st.warning(f"⚠️ **Fallback Activated:** {bundle.fallback_reason}")
                
                st.markdown("### 📄 Retrieved Context Chunks")
                if not bundle.results:
                    st.write("No matching sections or chunks were found.")
                else:
                    for idx, result in enumerate(bundle.results):
                        # Check Access
                        if not compliance.check_access(result.metadata):
                            st.error(f"🔒 Section {idx+1} Blocked: Insufficient Permissions (Classification: Highly Confidential)")
                            continue
                        
                        text = result.text
                        if toggle_pii:
                            text = compliance.redact_pii(text)
                        
                        with st.expander(f"Chunk {idx+1}: {result.source_title} - Citation: {result.citation} (Score: {result.confidence})"):
                            st.markdown(text)
            
            with col2:
                st.markdown("### 🛡️ Compliance Audit Trail")
                for result in bundle.results:
                    audit = compliance.generate_audit_trail(result)
                    st.json(audit)

with tab2:
    st.markdown("### 📂 Document Repository Management")
    
    # 1. List currently loaded documents
    st.write("#### Registered Documents")
    doc_table_data = []
    for name, details in docs_meta.items():
        doc_table_data.append({
            "Filename": name,
            "PageIndex Doc ID": details["doc_id"],
            "Title": details["title"],
            "Added On": details["added_on"]
        })
    st.table(doc_table_data)
    
    # Delete Option
    st.write("#### Delete a Document")
    doc_to_delete = st.selectbox("Select document to delete:", list(docs_meta.keys()), key="del_select")
    if st.button("🔴 Delete Selected Document", use_container_width=True):
        if len(docs_meta) <= 1:
            st.warning("Cannot delete the only remaining document. Please add a new one first.")
        else:
            # Delete from Chroma DB
            # We can delete by matching metadata source or title
            vector_retriever = VectorRetriever.from_persisted_store()
            try:
                # Get the collection and delete documents where source matches the deleted doc's name
                vector_retriever.vector_store.delete(where={"source": doc_to_delete})
            except Exception as e:
                st.warning(f"Note: Could not clear all chunks from Chroma store: {e}")
            
            del docs_meta[doc_to_delete]
            save_documents_metadata(docs_meta)
            st.success(f"Successfully deleted {doc_to_delete}. Refreshing...")
            time.sleep(1)
            st.rerun()

    st.markdown("---")
    
    # 2. Upload and Ingest new PDF Document
    st.write("#### Add / Import New Document")
    uploaded_file = st.file_uploader("Upload a PDF document to register & ingest", type=["pdf"])
    
    if uploaded_file is not None:
        if st.button("🚀 Process & Ingest Document", use_container_width=True):
            if uploaded_file.name in docs_meta:
                st.error("A document with this filename is already registered.")
            else:
                progress_text = st.empty()
                progress_bar = st.progress(0)
                
                # Step A: Save PDF locally
                os.makedirs("docs", exist_ok=True)
                local_path = os.path.join("docs", uploaded_file.name)
                with open(local_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                progress_text.text("1. Uploading PDF to PageIndex API (Vectorless Tree Generation)...")
                progress_bar.progress(25)
                
                # Step B: Register with PageIndex
                try:
                    pageindex_client = PageIndexClient(api_key=pageindex_api_key)
                    submit_result = pageindex_client.submit_document(local_path)
                    new_doc_id = submit_result["doc_id"]
                    
                    # Wait for PageIndex processing completion
                    completed = False
                    for check in range(60):
                        status_result = pageindex_client.get_document(new_doc_id)
                        status = status_result.get("status")
                        progress_text.text(f"2. Waiting for PageIndex processing (Status: {status})...")
                        if status == "completed":
                            completed = True
                            break
                        elif status == "failed":
                            break
                        time.sleep(3)
                    
                    if not completed:
                        st.error("PageIndex failed to process the PDF document.")
                    else:
                        progress_bar.progress(60)
                        progress_text.text("3. Extracting pages & generating embeddings for local Chroma vector store...")
                        
                        # Step C: Parse PDF and chunk by paragraphs/sections for
                        # fine-grained semantic retrieval (essential for short docs
                        # like resumes where a whole page is just one big chunk).
                        reader = PdfReader(local_path)
                        documents_to_add = []

                        for i, page in enumerate(reader.pages):
                            page_text = page.extract_text() or ""
                            if not page_text.strip():
                                continue

                            # Split on double newlines (blank lines separate sections)
                            raw_paragraphs = [
                                p.strip() for p in page_text.split("\n\n")
                                if p.strip()
                            ]

                            # Merge very short fragments (< 80 chars) with the
                            # next paragraph so we don't create tiny useless chunks
                            merged: list[str] = []
                            buffer = ""
                            for para in raw_paragraphs:
                                buffer = (buffer + " " + para).strip() if buffer else para
                                if len(buffer) >= 80:
                                    merged.append(buffer)
                                    buffer = ""
                            if buffer:
                                merged.append(buffer)

                            for chunk_idx, chunk_text in enumerate(merged):
                                documents_to_add.append(
                                    Document(
                                        page_content=chunk_text,
                                        metadata={
                                            "source": uploaded_file.name,
                                            "title": uploaded_file.name,
                                            "page": i + 1,
                                            "chunk": chunk_idx + 1,
                                            "original_content": json.dumps({
                                                "raw_text": chunk_text,
                                                "page": i + 1,
                                                "title": uploaded_file.name,
                                            }),
                                        },
                                    )
                                )

                        vector_retriever = VectorRetriever.from_persisted_store()
                        vector_retriever.vector_store.add_documents(documents_to_add)

                        
                        progress_bar.progress(100)
                        progress_text.text("4. Document ingestion complete!")
                        
                        # Save metadata
                        docs_meta[uploaded_file.name] = {
                            "doc_id": new_doc_id,
                            "title": uploaded_file.name.replace(".pdf", "").replace("_", " ").title(),
                            "added_on": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                        }
                        save_documents_metadata(docs_meta)
                        
                        st.success(f"Successfully processed, indexed, and ingested {uploaded_file.name}!")
                        time.sleep(1)
                        st.rerun()
                except Exception as e:
                    st.error(f"Failed to process document: {e}")
