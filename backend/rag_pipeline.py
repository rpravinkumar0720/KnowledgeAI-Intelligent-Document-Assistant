"""Modern LangChain LCEL RAG pipeline with history-aware retrieval and citations."""

from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from backend.config import get_settings
from backend.vector_store import VectorStoreManager


INSUFFICIENT_INFO_MSG = (
    "I could not find sufficient information about this question in your uploaded documents."
)

_PLACEHOLDER_KEYS = {
    "",
    "your_openai_api_key_here",
    "your_google_api_key_here",
}


class LLMConfigurationError(Exception):
    """Raised when the LLM provider or API key is missing or invalid."""


def is_llm_configured(provider: str | None = None, api_key: str | None = None) -> bool:
    """Check if an API key is configured for the selected LLM provider."""
    settings = get_settings()
    prov = (provider or settings.llm_provider).lower().strip()
    if api_key and api_key.strip() not in _PLACEHOLDER_KEYS:
        return True
    if prov == "openai":
        return settings.openai_api_key.strip() not in _PLACEHOLDER_KEYS
    if prov == "gemini":
        return settings.google_api_key.strip() not in _PLACEHOLDER_KEYS
    return False


def get_llm(
    provider: str | None = None,
    api_key: str | None = None,
    model_name: str | None = None,
) -> Any:
    """Instantiate the configured LangChain chat model without hardcoding keys."""
    settings = get_settings()
    prov = (provider or settings.llm_provider).lower().strip()

    if prov == "openai":
        key = (api_key or settings.openai_api_key).strip()
        if key in _PLACEHOLDER_KEYS:
            raise LLMConfigurationError(
                "OpenAI API key is not configured. Add OPENAI_API_KEY to your .env file "
                "or enter it in the sidebar settings."
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name or settings.openai_model,
            api_key=key,
            temperature=0.1,
        )

    if prov == "gemini":
        key = (api_key or settings.google_api_key).strip()
        if key in _PLACEHOLDER_KEYS:
            raise LLMConfigurationError(
                "Google Gemini API key is not configured. Add GOOGLE_API_KEY to your .env file "
                "or enter it in the sidebar settings."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name or settings.gemini_model,
            google_api_key=key,
            temperature=0.1,
        )

    raise LLMConfigurationError(
        f"Unsupported LLM provider '{prov}'. Choose 'openai' or 'gemini'."
    )


def _format_chat_history(chat_history: list[dict[str, str]] | None) -> list[BaseMessage]:
    """Convert raw role/content dicts into LangChain message objects."""
    if not chat_history:
        return []
    messages: list[BaseMessage] = []
    # Keep last 6 turns to stay within context limits
    for item in chat_history[-12:]:
        role = item.get("role", "")
        content = item.get("content", "")
        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def _format_context(docs_with_scores: list[tuple[Document, float]]) -> str:
    """Format retrieved chunks with filename and page metadata for the LLM prompt."""
    blocks: list[str] = []
    for idx, (doc, score) in enumerate(docs_with_scores, start=1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "?")
        blocks.append(
            f"[Excerpt {idx} | Source: {source} | Page: {page} | Relevance: {score:.2f}]\n"
            f"{doc.page_content}"
        )
    return "\n\n---\n\n".join(blocks)


def _build_citations(docs_with_scores: list[tuple[Document, float]]) -> list[dict[str, Any]]:
    """Build structured citation objects for the UI."""
    citations: list[dict[str, Any]] = []
    seen: set[tuple[str, Any, str]] = set()
    for doc, score in docs_with_scores:
        source = str(doc.metadata.get("source", "Unknown"))
        page = doc.metadata.get("page", 1)
        snippet = doc.page_content.strip()
        dedup_key = (source, page, snippet[:80])
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        citations.append(
            {
                "filename": source,
                "page": page,
                "snippet": snippet,
                "score": round(score, 3),
            }
        )
    return citations


class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline."""

    def __init__(
        self,
        vector_store_manager: VectorStoreManager | None = None,
        llm: Any = None,
    ) -> None:
        self.vector_store = vector_store_manager or VectorStoreManager()
        self._override_llm = llm

    def _condense_question(
        self,
        question: str,
        history_messages: list[BaseMessage],
        llm: Any,
    ) -> str:
        """Rewrite a follow-up question into a standalone search query using chat history."""
        if not history_messages:
            return question

        condense_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Given a chat history and the latest user question which might reference "
                    "context in the chat history, formulate a standalone question that can be "
                    "understood without the chat history. Do NOT answer the question; only "
                    "reformulate it if needed, otherwise return it as is.",
                ),
                MessagesPlaceholder("chat_history"),
                ("human", "{question}"),
            ]
        )
        chain = condense_prompt | llm | StrOutputParser()
        try:
            standalone = chain.invoke(
                {"chat_history": history_messages, "question": question}
            )
            return standalone.strip() or question
        except Exception:
            return question

    def ask(
        self,
        question: str,
        chat_history: list[dict[str, str]] | None = None,
        provider: str | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Run the full RAG workflow: contextualize -> retrieve -> ground -> cite."""
        settings = get_settings()
        cleaned_question = question.strip()
        if not cleaned_question:
            return {
                "answer": "Please enter a question about your uploaded documents.",
                "citations": [],
                "found_in_docs": False,
            }

        if not self.vector_store.has_documents():
            return {
                "answer": "No documents are currently uploaded. Please upload one or more PDF files first.",
                "citations": [],
                "found_in_docs": False,
            }

        llm = self._override_llm or get_llm(
            provider=provider, api_key=api_key, model_name=model_name
        )

        history_messages = _format_chat_history(chat_history)
        search_query = self._condense_question(cleaned_question, history_messages, llm)

        k = top_k or settings.retrieval_top_k
        docs_with_scores = self.vector_store.similarity_search_with_scores(
            search_query, k=k
        )

        # Filter out chunks below the relevance threshold
        relevant_docs = [
            (doc, score)
            for doc, score in docs_with_scores
            if score >= settings.similarity_threshold
        ]

        if not relevant_docs:
            return {
                "answer": INSUFFICIENT_INFO_MSG,
                "citations": [],
                "found_in_docs": False,
            }

        context_text = _format_context(relevant_docs)

        qa_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are KnowledgeAI, a precise document assistant. "
                    "Answer the user's question ONLY using the provided document excerpts below.\n"
                    "Rules:\n"
                    "1. Do NOT use outside general knowledge or make assumptions.\n"
                    "2. If the provided excerpts do not contain enough information to answer the "
                    "question, reply with this exact sentence and nothing else:\n"
                    f'"{INSUFFICIENT_INFO_MSG}"\n'
                    "3. Be concise, accurate, and cite the document name and page number inline "
                    "when helpful (e.g., [report.pdf, p. 2]).\n\n"
                    "Document Excerpts:\n{context}",
                ),
                MessagesPlaceholder("chat_history"),
                ("human", "{question}"),
            ]
        )

        rag_chain = qa_prompt | llm | StrOutputParser()
        answer = rag_chain.invoke(
            {
                "context": context_text,
                "chat_history": history_messages,
                "question": cleaned_question,
            }
        ).strip()

        if INSUFFICIENT_INFO_MSG.lower() in answer.lower():
            return {
                "answer": INSUFFICIENT_INFO_MSG,
                "citations": [],
                "found_in_docs": False,
            }

        return {
            "answer": answer,
            "citations": _build_citations(relevant_docs),
            "found_in_docs": True,
        }
