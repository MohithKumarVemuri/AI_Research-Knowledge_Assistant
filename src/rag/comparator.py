"""
Multi-document comparison engine. Pulls representative chunks from each
selected doc_id (via semantic search against a comparison-oriented query)
and prompts the LLM to compare across the requested dimensions.
"""
from typing import List

from google import genai

from config.settings import settings
from src.vector_store.manager import VectorStoreManager

COMPARE_PROMPT = """You are comparing {n} technical documents based only on the excerpts below.
Structure your response with these headers:

## Methodologies
## Advantages / Disadvantages
## Similarities
## Differences
## Implementation Approaches
## Conclusions

Use ONLY the content in the excerpts. If a document lacks information for a given section,
say so explicitly for that document rather than guessing.

{context}
"""


class DocumentComparator:
    def __init__(self):
        self.vector_store = VectorStoreManager()
        self.client = genai.Client(api_key=settings.gemini_api_key)

    def compare_documents(self, doc_ids: List[str], file_names: dict, focus_query: str = None) -> dict:
        if len(doc_ids) < 2:
            return {"error": "Provide at least two doc_ids to compare."}

        query = focus_query or "methodology approach conclusion advantages disadvantages"
        context_blocks = []
        for did in doc_ids:
            results = self.vector_store.semantic_search(query, k=6, doc_ids=[did])
            fname = file_names.get(did, did)
            block_text = "\n".join(r["text"] for r in results) or "(no relevant content retrieved)"
            context_blocks.append(f"=== Document: {fname} (doc_id={did}) ===\n{block_text}")

        context = "\n\n".join(context_blocks)
        prompt = COMPARE_PROMPT.format(n=len(doc_ids), context=context)
        response = self.client.models.generate_content(
            model=settings.gemini_chat_model, contents=prompt
        )

        return {
            "doc_ids": doc_ids,
            "comparison": response.text.strip(),
        }
