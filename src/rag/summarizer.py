"""
Document summarization: Executive, Technical, Bullet-point, and Key Takeaways.
Pulls every chunk belonging to a doc_id directly from the vector store, so the
summary is grounded in the actual indexed content rather than the raw file.
"""
from google import genai

from config.settings import settings
from src.vector_store.manager import VectorStoreManager

SUMMARY_PROMPT = """You are summarizing a technical document based only on the excerpts below.
Produce four clearly labeled sections:

## Executive Summary
(2-4 sentences, plain-language overview for a non-technical stakeholder)

## Technical Summary
(a denser paragraph covering methodology, architecture, or technical approach)

## Bullet Point Summary
(5-8 concise bullets covering the main points)

## Key Takeaways
(3-5 bullets: the most important conclusions or action items)

Document excerpts:
{context}
"""


class Summarizer:
    def __init__(self):
        self.vector_store = VectorStoreManager()
        self.client = genai.Client(api_key=settings.gemini_api_key)

    def summarize_document(self, doc_id: str, file_name: str = "") -> dict:
        chunks = self.vector_store.collection.get(
            where={"doc_id": doc_id}, include=["documents", "metadatas"]
        )
        texts = chunks.get("documents", [])
        if not texts:
            return {"error": f"No indexed content found for doc_id={doc_id}"}

        # sort by page number for coherent reading order
        metas = chunks.get("metadatas", [])
        paired = sorted(zip(metas, texts), key=lambda x: x[0].get("page_number", 0))
        context = "\n\n".join(t for _, t in paired)

        # guard against extremely large docs blowing the prompt budget
        max_chars = 60000
        if len(context) > max_chars:
            context = context[:max_chars]

        prompt = SUMMARY_PROMPT.format(context=context)
        response = self.client.models.generate_content(
            model=settings.gemini_chat_model, contents=prompt
        )

        return {
            "doc_id": doc_id,
            "file_name": file_name,
            "summary": response.text.strip(),
        }
