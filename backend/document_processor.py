"""PDF validation, text extraction, and chunking utilities."""

import hashlib
import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class PDFProcessingError(Exception):
    """Raised when a PDF file is invalid, empty, or cannot be parsed."""


def compute_file_hash(file_bytes: bytes) -> str:
    """Compute SHA-256 hash of raw file bytes for duplicate detection."""
    return hashlib.sha256(file_bytes).hexdigest()


def sanitize_filename(filename: str) -> str:
    """Sanitize a user-supplied filename to prevent path traversal."""
    name = Path(filename).name
    name = re.sub(r"[^\w\-. ]", "_", name).strip()
    if not name:
        name = "document.pdf"
    return name


def validate_pdf_bytes(filename: str, file_bytes: bytes) -> None:
    """Validate that the uploaded file is a non-empty, valid PDF."""
    if not filename.lower().endswith(".pdf"):
        raise PDFProcessingError(
            f"Unsupported file type for '{filename}'. Only .pdf files are allowed."
        )
    if not file_bytes or len(file_bytes) < 5:
        raise PDFProcessingError(f"The file '{filename}' is empty.")
    if not file_bytes.lstrip().startswith(b"%PDF-"):
        raise PDFProcessingError(
            f"The file '{filename}' is not a valid PDF (missing %PDF header)."
        )


def save_uploaded_pdf(filename: str, file_bytes: bytes, upload_dir: Path) -> Path:
    """Save validated PDF bytes to the upload directory."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(filename)
    target_path = upload_dir / safe_name
    target_path.write_bytes(file_bytes)
    return target_path


def load_and_split_pdf(
    file_path: Path,
    filename: str,
    file_hash: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> tuple[list[Document], int]:
    """Extract text per page with PyPDFLoader and split into chunks.

    Returns:
        (chunks, total_pages)
    """
    try:
        loader = PyPDFLoader(str(file_path))
        pages = loader.load()
    except Exception as exc:
        raise PDFProcessingError(
            f"Failed to read '{filename}': it may be corrupted or encrypted ({exc})."
        ) from exc

    if not pages:
        raise PDFProcessingError(f"The PDF '{filename}' contains no pages.")

    total_pages = len(pages)
    non_empty_pages: list[Document] = []

    for page_doc in pages:
        text = (page_doc.page_content or "").strip()
        if not text:
            continue
        # PyPDFLoader uses 0-indexed page numbers; convert to 1-indexed for display
        raw_page = page_doc.metadata.get("page", 0)
        page_num = int(raw_page) + 1 if isinstance(raw_page, (int, float)) else 1
        non_empty_pages.append(
            Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "page": page_num,
                    "total_pages": total_pages,
                    "file_hash": file_hash,
                },
            )
        )

    if not non_empty_pages:
        raise PDFProcessingError(
            f"The PDF '{filename}' has no extractable text (it may be scanned or image-only)."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(non_empty_pages)

    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx

    return chunks, total_pages
