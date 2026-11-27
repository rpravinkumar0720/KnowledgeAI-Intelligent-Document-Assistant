"""FastAPI backend server for KnowledgeAI."""

from functools import lru_cache
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.config import get_settings
from backend.document_processor import (
    PDFProcessingError,
    compute_file_hash,
    load_and_split_pdf,
    sanitize_filename,
    save_uploaded_pdf,
    validate_pdf_bytes,
)
from backend.rag_pipeline import (
    LLMConfigurationError,
    RAGPipeline,
    is_llm_configured,
)
from backend.vector_store import VectorStoreManager


app = FastAPI(
    title="KnowledgeAI API",
    description="RAG-powered Knowledge Base API built with FastAPI, LangChain, and ChromaDB",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache
def get_vector_store() -> VectorStoreManager:
    """Return a singleton VectorStoreManager."""
    return VectorStoreManager()


def get_rag_pipeline() -> RAGPipeline:
    """Return a RAGPipeline backed by the persistent VectorStoreManager."""
    return RAGPipeline(vector_store_manager=get_vector_store())


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    chat_history: list[ChatMessage] = Field(default_factory=list)
    provider: str | None = None
    api_key: str | None = None
    model_name: str | None = None


class Citation(BaseModel):
    filename: str
    page: int | str
    snippet: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    found_in_docs: bool


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Return backend health, document count, and LLM configuration status."""
    settings = get_settings()
    vs = get_vector_store()
    return {
        "status": "ok",
        "documents_count": len(vs.list_documents()),
        "llm_provider": settings.llm_provider,
        "llm_configured": is_llm_configured(),
        "embedding_model": settings.embedding_model,
    }


@app.get("/api/documents")
def list_documents() -> dict[str, Any]:
    """List all uploaded and indexed PDF documents."""
    vs = get_vector_store()
    return {"documents": vs.list_documents()}


@app.post("/api/upload")
async def upload_pdfs(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Upload, validate, chunk, embed, and store one or more PDF documents."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    settings = get_settings()
    vs = get_vector_store()
    results: list[dict[str, Any]] = []

    for upload in files:
        raw_name = upload.filename or "untitled.pdf"
        safe_name = sanitize_filename(raw_name)
        try:
            file_bytes = await upload.read()
            validate_pdf_bytes(safe_name, file_bytes)
            file_hash = compute_file_hash(file_bytes)

            is_dup, dup_reason = vs.is_duplicate(safe_name, file_hash)
            if is_dup:
                results.append(
                    {
                        "filename": safe_name,
                        "status": "duplicate",
                        "message": dup_reason,
                    }
                )
                continue

            saved_path = save_uploaded_pdf(
                safe_name, file_bytes, settings.upload_path
            )
            try:
                chunks, total_pages = load_and_split_pdf(
                    file_path=saved_path,
                    filename=safe_name,
                    file_hash=file_hash,
                    chunk_size=settings.chunk_size,
                    chunk_overlap=settings.chunk_overlap,
                )
            except Exception:
                # Clean up invalid saved PDF if extraction failed
                if saved_path.exists():
                    saved_path.unlink()
                raise

            record = vs.add_documents(
                chunks=chunks,
                filename=safe_name,
                file_hash=file_hash,
                total_pages=total_pages,
            )
            results.append(
                {
                    "filename": safe_name,
                    "status": "success",
                    "message": f"Indexed {record['chunk_count']} chunks across {total_pages} page(s).",
                    "document": record,
                }
            )
        except PDFProcessingError as exc:
            results.append(
                {
                    "filename": safe_name,
                    "status": "error",
                    "message": str(exc),
                }
            )
        except Exception as exc:
            results.append(
                {
                    "filename": safe_name,
                    "status": "error",
                    "message": f"Unexpected error processing '{safe_name}': {exc}",
                }
            )

    return {"results": results}


@app.delete("/api/documents/{filename}")
def delete_document(filename: str) -> dict[str, Any]:
    """Delete an uploaded document and its embeddings from ChromaDB."""
    vs = get_vector_store()
    deleted = vs.delete_document(filename)
    if not deleted:
        raise HTTPException(
            status_code=404, detail=f"Document '{filename}' not found."
        )
    return {"status": "deleted", "filename": filename}


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> dict[str, Any]:
    """Answer a question using the RAG pipeline and return source citations."""
    pipeline = get_rag_pipeline()
    history_dicts = [m.model_dump() for m in request.chat_history]
    try:
        return pipeline.ask(
            question=request.question,
            chat_history=history_dicts,
            provider=request.provider,
            api_key=request.api_key,
            model_name=request.model_name,
        )
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Error generating response: {exc}"
        ) from exc
