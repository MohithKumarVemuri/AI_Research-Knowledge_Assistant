"""
Retrieval-Augmented Generation QA with strict grounding, citations,
and session-based conversation memory (so "its limitations" resolves
to whatever document was last discussed in that session).
"""
from typing import List, Dict, Any, Optional

from google import genai
from sqlalchemy.orm import Session

from config.settings import settings
from src.vector_store.manager import VectorStoreManager
from src.database.models import ChatMessage, Document

FALLBACK_MESSAGE = "I cannot determine the answer from the provided documents."

SYSTEM_PROMPT = """You are an AI Research Assistant. Answer the user's question using ONLY the
provided document context below. Do not use outside knowledge. If the context does not contain
sufficient information to answer, respond exactly with:
"{fallback}"

Conversation History (for resolving references like "it" / "its" / "that paper"):
{history}

Context:
{context}

Question: {question}

Respond with a direct answer. Do not repeat the source list in your answer text — citations
are attached separately.
"""


class RAGQuestionAnswering:
    def __init__(self, db: Session):
        self.db = db
        self.vector_store = VectorStoreManager()
        self.client = genai.Client(api_key=settings.gemini_api_key)

    def _get_history(self, session_id: str, limit: int = 6) -> str:
        msgs = (
            self.db.query(ChatMessage)
            .filter(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.timestamp.desc())
            .limit(limit)
            .all()
        )
        msgs.reverse()
        return "\n".join(f"{m.role}: {m.content}" for m in msgs) if msgs else "(none yet)"

    def _save_turn(self, session_id: str, doc_id: Optional[str], role: str, content: str):
        self.db.add(ChatMessage(session_id=session_id, doc_id=doc_id, role=role, content=content))
        self.db.commit()

    def answer_question(
        self,
        query: str,
        session_id: str,
        doc_ids: Optional[List[str]] = None,
        search_mode: str = "hybrid",
    ) -> Dict[str, Any]:
        history = self._get_history(session_id)

        if search_mode == "semantic":
            docs = self.vector_store.semantic_search(query, k=settings.top_k, doc_ids=doc_ids)
        elif search_mode == "keyword":
            docs = self.vector_store.keyword_search(query, k=settings.top_k, doc_ids=doc_ids)
        else:
            docs = self.vector_store.hybrid_search(query, k=settings.top_k, doc_ids=doc_ids)

        if not docs:
            answer_text = FALLBACK_MESSAGE
            citations = []
        else:
            context_str = ""
            citations = []
            for d in docs:
                meta = d["metadata"]
                doc_name = meta.get("file_name", "Unknown")
                page_no = meta.get("page_number", "N/A")
                context_str += f"\n--- Source: {doc_name} (Page {page_no}) ---\n{d['text']}\n"
                citations.append({"document": doc_name, "doc_id": meta.get("doc_id"), "page": page_no})

            prompt = SYSTEM_PROMPT.format(
                fallback=FALLBACK_MESSAGE, history=history, context=context_str, question=query
            )
            response = self.client.models.generate_content(
                model=settings.gemini_chat_model, contents=prompt
            )
            answer_text = response.text.strip()

            # bump query_count for touched documents (analytics)
            touched_doc_ids = {c["doc_id"] for c in citations if c["doc_id"]}
            for did in touched_doc_ids:
                doc_row = self.db.query(Document).filter(Document.doc_id == did).first()
                if doc_row:
                    doc_row.query_count = (doc_row.query_count or 0) + 1
            self.db.commit()

        primary_doc = doc_ids[0] if doc_ids else (citations[0]["doc_id"] if citations else None)
        self._save_turn(session_id, primary_doc, "user", query)
        self._save_turn(session_id, primary_doc, "assistant", answer_text)

        return {
            "answer": answer_text,
            "citations": citations,
            "retrieved_context": [d["text"] for d in docs],
            "grounded": answer_text != FALLBACK_MESSAGE,
        }
