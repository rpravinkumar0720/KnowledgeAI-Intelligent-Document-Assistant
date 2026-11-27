"""End-to-end test suite for KnowledgeAI covering all 10 required scenarios."""

from pathlib import Path
import sys
from typing import Any

from fastapi.testclient import TestClient
from fpdf import FPDF
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.api import app, get_vector_store  # noqa: E402
from backend.document_processor import (  # noqa: E402
    PDFProcessingError,
    compute_file_hash,
    load_and_split_pdf,
    validate_pdf_bytes,
)
from backend.rag_pipeline import INSUFFICIENT_INFO_MSG, RAGPipeline  # noqa: E402
from backend.vector_store import VectorStoreManager  # noqa: E402


def _make_pdf_bytes(pages_text: list[str]) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    for text in pages_text:
        pdf.add_page()
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 7, text)
    return bytes(pdf.output())


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated ChromaDB & upload directory per test."""
    upload_dir = tmp_path / "uploads"
    chroma_dir = tmp_path / "chroma_db"
    upload_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("CHROMA_DB_DIR", str(chroma_dir))

    from backend.config import get_settings

    get_settings.cache_clear()
    get_vector_store.cache_clear()

    vs = VectorStoreManager(
        persist_dir=chroma_dir,
        collection_name="test_collection",
        upload_dir=upload_dir,
    )
    yield {
        "upload_dir": upload_dir,
        "chroma_dir": chroma_dir,
        "vs": vs,
    }
    get_settings.cache_clear()
    get_vector_store.cache_clear()


def test_pdf_validation_rejects_non_pdf_empty_and_corrupted() -> None:
    with pytest.raises(PDFProcessingError):
        validate_pdf_bytes("notes.txt", b"hello")

    with pytest.raises(PDFProcessingError):
        validate_pdf_bytes("empty.pdf", b"")

    with pytest.raises(PDFProcessingError):
        validate_pdf_bytes("fake.pdf", b"NOT_A_PDF_HEADER")


def test_extract_chunk_embed_and_persist(isolated_env: dict[str, Any]) -> None:
    """Scenarios 1, 3, 4, 5, 10: Upload one PDF, extract, embed, store, and verify persistence."""
    upload_dir: Path = isolated_env["upload_dir"]
    chroma_dir: Path = isolated_env["chroma_dir"]
    vs: VectorStoreManager = isolated_env["vs"]

    pdf_bytes = _make_pdf_bytes(
        [
            "Acme Cloud Corp provides 22 days of Paid Time Off per year.",
            "Employees receive a $1,500 annual Learning & Development budget.",
        ]
    )
    validate_pdf_bytes("handbook.pdf", pdf_bytes)
    file_hash = compute_file_hash(pdf_bytes)
    pdf_path = upload_dir / "handbook.pdf"
    pdf_path.write_bytes(pdf_bytes)

    chunks, total_pages = load_and_split_pdf(
        file_path=pdf_path,
        filename="handbook.pdf",
        file_hash=file_hash,
        chunk_size=500,
        chunk_overlap=50,
    )
    assert total_pages == 2
    assert len(chunks) >= 2
    assert chunks[0].metadata["source"] == "handbook.pdf"
    assert chunks[0].metadata["page"] == 1

    vs.add_documents(chunks, "handbook.pdf", file_hash, total_pages)
    assert len(vs.list_documents()) == 1

    # Simulate application restart by creating a new VectorStoreManager pointing to same dir
    restarted_vs = VectorStoreManager(
        persist_dir=chroma_dir,
        collection_name="test_collection",
        upload_dir=upload_dir,
    )
    docs_after_restart = restarted_vs.list_documents()
    assert len(docs_after_restart) == 1
    assert docs_after_restart[0]["filename"] == "handbook.pdf"

    results = restarted_vs.similarity_search_with_scores(
        "How many days of Paid Time Off do employees get?", k=2
    )
    assert len(results) > 0
    assert results[0][0].metadata["source"] == "handbook.pdf"
    assert results[0][0].metadata["page"] == 1


def test_rag_pipeline_answers_with_citations_and_rejects_unrelated(
    isolated_env: dict[str, Any],
) -> None:
    """Scenarios 2, 6, 7, 8: Multiple PDFs, grounded answer with citations, unrelated question."""
    upload_dir: Path = isolated_env["upload_dir"]
    vs: VectorStoreManager = isolated_env["vs"]

    files = {
        "handbook.pdf": _make_pdf_bytes(
            ["Acme Cloud Corp offers 22 days of Paid Time Off (PTO) annually."]
        ),
        "architecture.pdf": _make_pdf_bytes(
            ["NovaSearch Engine supports 120 requests per minute on the Standard tier."]
        ),
    }

    for fname, content in files.items():
        path = upload_dir / fname
        path.write_bytes(content)
        fhash = compute_file_hash(content)
        chunks, pages = load_and_split_pdf(path, fname, fhash)
        vs.add_documents(chunks, fname, fhash, pages)

    assert len(vs.list_documents()) == 2

    # Deterministic fake LLM for offline automated verification
    fake_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="Acme Cloud Corp offers 22 days of Paid Time Off (PTO) annually [handbook.pdf, p. 1]."
                ),
                AIMessage(content=INSUFFICIENT_INFO_MSG),
            ]
        )
    )
    pipeline = RAGPipeline(vector_store_manager=vs, llm=fake_llm)

    # Scenario 6 & 7: Answer & verify source citations
    res = pipeline.ask("How many PTO days does Acme Cloud Corp offer?")
    assert res["found_in_docs"] is True
    assert "22 days" in res["answer"]
    assert len(res["citations"]) >= 1
    assert res["citations"][0]["filename"] == "handbook.pdf"
    assert res["citations"][0]["page"] == 1
    assert "Paid Time Off" in res["citations"][0]["snippet"]

    # Scenario 8: Unrelated question
    unrelated = pipeline.ask("What is the capital of Mars in 3050?")
    assert unrelated["found_in_docs"] is False
    assert unrelated["answer"] == INSUFFICIENT_INFO_MSG
    assert unrelated["citations"] == []


def test_fastapi_upload_duplicate_and_delete(isolated_env: dict[str, Any]) -> None:
    """Scenario 9 & API integration: Upload via FastAPI, deduplicate, and delete."""
    client = TestClient(app)

    pdf_bytes = _make_pdf_bytes(["FastAPI and ChromaDB power KnowledgeAI."])

    # Upload
    resp = client.post(
        "/api/upload",
        files=[("files", ("guide.pdf", pdf_bytes, "application/pdf"))],
    )
    assert resp.status_code == 200
    assert resp.json()["results"][0]["status"] == "success"

    # Duplicate upload should be skipped
    dup_resp = client.post(
        "/api/upload",
        files=[("files", ("guide.pdf", pdf_bytes, "application/pdf"))],
    )
    assert dup_resp.status_code == 200
    assert dup_resp.json()["results"][0]["status"] == "duplicate"

    # List documents
    list_resp = client.get("/api/documents")
    assert list_resp.status_code == 200
    assert len(list_resp.json()["documents"]) == 1

    # Delete document
    del_resp = client.delete("/api/documents/guide.pdf")
    assert del_resp.status_code == 200
    assert del_resp.json()["status"] == "deleted"

    # Confirm empty
    assert len(client.get("/api/documents").json()["documents"]) == 0
