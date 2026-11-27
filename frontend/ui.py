"""Streamlit frontend dashboard for KnowledgeAI."""

from pathlib import Path
import sys
from typing import Any

import requests
import streamlit as st

# Ensure project root is on sys.path when run via `streamlit run frontend/ui.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import get_settings  # noqa: E402


CUSTOM_CSS = """
<style>
    /* Global typography & layout polish */
    .stApp {
        background: linear-gradient(180deg, #0b1120 0%, #0f172a 100%);
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1e293b;
    }
    .brand-header {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 0.4rem 0 0.8rem 0;
        border-bottom: 1px solid #1e293b;
        margin-bottom: 1rem;
    }
    .brand-logo {
        width: 38px;
        height: 38px;
        border-radius: 10px;
        background: linear-gradient(135deg, #6366f1 0%, #3b82f6 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.25rem;
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.35);
    }
    .brand-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
    }
    .brand-sub {
        font-size: 0.75rem;
        color: #94a3b8;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.14) 0%, rgba(59, 130, 246, 0.08) 100%);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0 0 0.3rem 0;
    }
    .hero-subtitle {
        font-size: 0.92rem;
        color: #cbd5e1;
        margin: 0;
    }
    .status-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-top: 0.6rem;
        margin-right: 0.4rem;
    }
    .pill-ok {
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .pill-warn {
        background: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    .doc-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 0.6rem 0.75rem;
        margin-bottom: 0.45rem;
    }
    .doc-name {
        font-size: 0.85rem;
        font-weight: 600;
        color: #f1f5f9;
        word-break: break-word;
    }
    .doc-meta {
        font-size: 0.72rem;
        color: #94a3b8;
        margin-top: 2px;
    }
    .citation-card {
        background: rgba(30, 41, 59, 0.75);
        border-left: 3px solid #6366f1;
        border-radius: 6px;
        padding: 0.65rem 0.85rem;
        margin-top: 0.4rem;
        font-size: 0.84rem;
        color: #cbd5e1;
    }
    .citation-header {
        font-weight: 600;
        color: #a5b4fc;
        font-size: 0.8rem;
        margin-bottom: 0.25rem;
    }
    .welcome-box {
        background: rgba(30, 41, 59, 0.5);
        border: 1px dashed #334155;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        margin: 1rem 0;
    }
</style>
"""


def _api_url(path: str) -> str:
    settings = get_settings()
    base = settings.api_base_url.rstrip("/")
    return f"{base}{path}"


def _fetch_health() -> dict[str, Any] | None:
    try:
        resp = requests.get(_api_url("/api/health"), timeout=20)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def _fetch_documents() -> list[dict[str, Any]]:
    try:
        resp = requests.get(_api_url("/api/documents"), timeout=20)
        if resp.ok:
            return resp.json().get("documents", [])
    except requests.RequestException:
        pass
    return []


def _upload_files(uploaded_files: list[Any]) -> list[dict[str, Any]]:
    files_payload = [
        ("files", (f.name, f.getvalue(), "application/pdf"))
        for f in uploaded_files
    ]
    resp = requests.post(_api_url("/api/upload"), files=files_payload, timeout=120)
    resp.raise_for_status()
    return resp.json().get("results", [])


def _delete_document(filename: str) -> bool:
    resp = requests.delete(_api_url(f"/api/documents/{filename}"), timeout=10)
    return resp.ok


def _ask_question(
    question: str,
    chat_history: list[dict[str, Any]],
    provider: str | None,
    api_key: str | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "question": question,
        "chat_history": [
            {"role": m["role"], "content": m["content"]} for m in chat_history
        ],
    }
    if provider:
        payload["provider"] = provider
    if api_key:
        payload["api_key"] = api_key

    resp = requests.post(_api_url("/api/chat"), json=payload, timeout=60)
    if not resp.ok:
        detail = resp.json().get("detail", resp.text)
        raise RuntimeError(detail)
    return resp.json()


def _render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    with st.expander(f"📚 Source Citations ({len(citations)})", expanded=False):
        for idx, cite in enumerate(citations, start=1):
            score_pct = int(round(float(cite.get("score", 0)) * 100))
            filename = cite.get("filename", "Unknown")
            page = cite.get("page", "?")
            snippet = cite.get("snippet", "")
            st.markdown(
                f"""
                <div class="citation-card">
                    <div class="citation-header">
                        [{idx}] 📄 {filename} &nbsp;•&nbsp; Page {page} &nbsp;•&nbsp; {score_pct}% match
                    </div>
                    <div>{snippet}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_app() -> None:
    """Render the complete KnowledgeAI Streamlit dashboard."""
    st.set_page_config(
        page_title="KnowledgeAI – Intelligent Document Assistant",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    if "custom_provider" not in st.session_state:
        st.session_state.custom_provider = ""
    if "custom_api_key" not in st.session_state:
        st.session_state.custom_api_key = ""

    health = _fetch_health()
    documents = _fetch_documents() if health else []

    # -------------------------------------------------------------------------
    # SIDEBAR: Branding, PDF Upload, Document Management, Controls
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-header">
                <div class="brand-logo">🧠</div>
                <div>
                    <div class="brand-title">KnowledgeAI</div>
                    <div class="brand-sub">RAG Document Assistant</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("📤 Upload PDFs")
        uploaded_files = st.file_uploader(
            "Select one or more PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"pdf_uploader_{st.session_state.uploader_key}",
            help="Upload PDFs to index them into the ChromaDB knowledge base.",
        )

        if uploaded_files:
            if st.button("⚡ Process & Index PDFs", use_container_width=True, type="primary"):
                with st.spinner("Extracting text, chunking, and generating embeddings..."):
                    try:
                        results = _upload_files(uploaded_files)
                        for res in results:
                            status = res.get("status")
                            fname = res.get("filename")
                            msg = res.get("message")
                            if status == "success":
                                st.success(f"✅ **{fname}**: {msg}")
                            elif status == "duplicate":
                                st.warning(f"⚠️ **{fname}**: {msg}")
                            else:
                                st.error(f"❌ **{fname}**: {msg}")
                        st.session_state.uploader_key += 1
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Upload failed: {exc}")

        st.divider()
        st.subheader(f"📁 Uploaded Documents ({len(documents)})")

        if not documents:
            st.caption("No documents indexed yet. Upload a PDF above to get started.")
        else:
            for doc in documents:
                fname = doc["filename"]
                pages = doc.get("total_pages", "?")
                chunks = doc.get("chunk_count", "?")
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.markdown(
                        f"""
                        <div class="doc-card">
                            <div class="doc-name">📄 {fname}</div>
                            <div class="doc-meta">{pages} page(s) • {chunks} chunks</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with col2:
                    if st.button("🗑️", key=f"del_{fname}", help=f"Delete {fname}"):
                        if _delete_document(fname):
                            st.toast(f"Deleted {fname}")
                            st.rerun()
                        else:
                            st.error(f"Failed to delete {fname}")

        st.divider()
        if st.button("🧹 Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        with st.expander("⚙️ AI Model Settings", expanded=False):
            settings = get_settings()
            default_prov = settings.llm_provider.lower()
            provider_choice = st.selectbox(
                "LLM Provider",
                options=["openai", "gemini"],
                index=0 if default_prov == "openai" else 1,
            )
            key_input = st.text_input(
                "API Key (optional override)",
                type="password",
                value=st.session_state.custom_api_key,
                placeholder="Uses .env key if left blank",
                help="Overrides the .env API key for this browser session only.",
            )
            st.session_state.custom_provider = provider_choice
            st.session_state.custom_api_key = key_input

    # -------------------------------------------------------------------------
    # MAIN CONTENT: Header, Status, Chat History, Input
    # -------------------------------------------------------------------------
    doc_count = len(documents)
    llm_ready = bool(
        (health and health.get("llm_configured"))
        or st.session_state.custom_api_key.strip()
    )

    backend_badge = (
        '<span class="status-pill pill-ok">● Backend Online</span>'
        if health
        else '<span class="status-pill pill-warn">● Backend Offline</span>'
    )
    docs_badge = f'<span class="status-pill pill-ok">📚 {doc_count} Document(s) Indexed</span>'
    llm_badge = (
        '<span class="status-pill pill-ok">🤖 LLM Ready</span>'
        if llm_ready
        else '<span class="status-pill pill-warn">🔑 Add API Key in .env or Sidebar</span>'
    )

    st.markdown(
        f"""
        <div class="hero-card">
            <h1 class="hero-title">KnowledgeAI – Intelligent Document Assistant</h1>
            <p class="hero-subtitle">
                Upload PDF documents and ask questions. Every answer is grounded in your files with verifiable page-level citations.
            </p>
            <div>{backend_badge}{docs_badge}{llm_badge}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not health:
        st.error(
            "Cannot connect to the FastAPI backend. Start it with `uvicorn backend.api:app --reload` "
            "or run `streamlit run app.py`."
        )
        return

    if not st.session_state.messages:
        st.markdown(
            """
            <div class="welcome-box">
                <h3>👋 Welcome to KnowledgeAI</h3>
                <p style="color:#94a3b8; margin-bottom:0;">
                    1. Upload one or more PDF files in the sidebar.<br/>
                    2. Click <b>Process & Index PDFs</b> to store embeddings in ChromaDB.<br/>
                    3. Ask any question below and inspect the source citations!
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("citations"):
                _render_citations(msg["citations"])

    # Chat input
    prompt = st.chat_input("Ask a question about your uploaded PDFs...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):
                try:
                    response = _ask_question(
                        question=prompt,
                        chat_history=st.session_state.messages[:-1],
                        provider=st.session_state.custom_provider or None,
                        api_key=st.session_state.custom_api_key or None,
                    )
                    answer = response["answer"]
                    citations = response.get("citations", [])
                    st.markdown(answer)
                    _render_citations(citations)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "citations": citations,
                        }
                    )
                except Exception as exc:
                    error_msg = f"⚠️ {exc}"
                    st.error(error_msg)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": error_msg,
                            "citations": [],
                        }
                    )


if __name__ == "__main__":
    render_app()
