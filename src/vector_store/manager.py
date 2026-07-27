"""
Vector database indexing & retrieval.

Uses ChromaDB for persistence and Gemini's embedding model to convert text
into vectors. Also supports a lightweight keyword (BM25-style) search and a
hybrid mode that merges both rankings, per assignment section 4.9.

When to use which search mode:
- Semantic: best for conceptual/natural-language questions ("how does the
  system handle failures?") where exact wording may differ from the source.
- Keyword: best for exact-term lookups (a specific API name, acronym, or
  number) where semantic search can drift toward loosely related text.
- Hybrid: best default for general QA — combines both so rare exact terms
  aren't lost while still capturing conceptual matches.
"""
import re
from collections import Counter
from typing import List, Dict, Any

import chromadb
from google import genai
from google.genai import types

from config.settings import settings

COLLECTION_NAME = "document_chunks"


class VectorStoreManager:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=settings.vector_db_dir)
        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME)
        self._genai_client = None

    def _get_genai_client(self):
        if self._genai_client is None:
            self._genai_client = genai.Client(api_key=settings.gemini_api_key)
        return self._genai_client

    # ---------- embeddings ----------
    def _embed(self, texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
        resp = self._get_genai_client().models.embed_content(
            model=settings.gemini_embed_model,
            contents=texts,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        return [e.values for e in resp.embeddings]

    # ---------- indexing ----------
    def index_chunks(self, chunks: List[Dict[str, Any]]):
        if not chunks:
            return
        texts = [c["text"] for c in chunks]
        embeddings = self._embed(texts, task_type="RETRIEVAL_DOCUMENT")
        ids = [c["chunk_id"] for c in chunks]
        metadatas = [
            {"doc_id": c["doc_id"], "page_number": c["page_number"], "file_name": c.get("file_name", "")}
            for c in chunks
        ]
        self.collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)

    def delete_document(self, doc_id: str):
        self.collection.delete(where={"doc_id": doc_id})

    # ---------- search ----------
    def semantic_search(self, query: str, k: int = 4, doc_ids: List[str] = None) -> List[Dict[str, Any]]:
        query_embedding = self._embed([query], task_type="RETRIEVAL_QUERY")[0]
        where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        results = self.collection.query(query_embeddings=[query_embedding], n_results=k, where=where)
        return self._format_results(results)

    def keyword_search(self, query: str, k: int = 4, doc_ids: List[str] = None) -> List[Dict[str, Any]]:
        """Simple TF overlap scoring — a lightweight stand-in for BM25."""
        where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        all_docs = self.collection.get(where=where, include=["documents", "metadatas"])
        query_terms = Counter(re.findall(r"\w+", query.lower()))

        scored = []
        for doc_id, text, meta in zip(all_docs["ids"], all_docs["documents"], all_docs["metadatas"]):
            terms = Counter(re.findall(r"\w+", text.lower()))
            score = sum(min(query_terms[t], terms[t]) for t in query_terms)
            if score > 0:
                scored.append((score, doc_id, text, meta))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:k]
        return [
            {"chunk_id": cid, "text": text, "metadata": meta, "score": score}
            for score, cid, text, meta in top
        ]

    def hybrid_search(self, query: str, k: int = 4, doc_ids: List[str] = None) -> List[Dict[str, Any]]:
        """Merge semantic + keyword results, deduping by chunk_id, ranked by combined score."""
        semantic = self.semantic_search(query, k=k, doc_ids=doc_ids)
        keyword = self.keyword_search(query, k=k, doc_ids=doc_ids)

        combined: Dict[str, Dict[str, Any]] = {}
        for rank, item in enumerate(semantic):
            combined[item["chunk_id"]] = {**item, "combined_score": (k - rank) * 1.0}
        for rank, item in enumerate(keyword):
            if item["chunk_id"] in combined:
                combined[item["chunk_id"]]["combined_score"] += (k - rank) * 0.5
            else:
                combined[item["chunk_id"]] = {**item, "combined_score": (k - rank) * 0.5}

        ranked = sorted(combined.values(), key=lambda x: x["combined_score"], reverse=True)
        return ranked[:k]

    @staticmethod
    def _format_results(chroma_results) -> List[Dict[str, Any]]:
        formatted = []
        ids = chroma_results.get("ids", [[]])[0]
        docs = chroma_results.get("documents", [[]])[0]
        metas = chroma_results.get("metadatas", [[]])[0]
        distances = chroma_results.get("distances", [[]])[0] if chroma_results.get("distances") else [None] * len(ids)
        for cid, text, meta, dist in zip(ids, docs, metas, distances):
            formatted.append({"chunk_id": cid, "text": text, "metadata": meta, "distance": dist})
        return formatted
