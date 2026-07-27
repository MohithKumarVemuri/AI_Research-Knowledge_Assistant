"""
Tests the parts of the RAG pipeline that don't require a live Gemini API key
(keyword search uses local TF overlap scoring, not embeddings).
"""
import shutil
import tempfile

import pytest

from config.settings import settings
from src.vector_store.manager import VectorStoreManager


@pytest.fixture
def temp_vector_store(monkeypatch):
    tmp_dir = tempfile.mkdtemp()
    monkeypatch.setattr(settings, "vector_db_dir", tmp_dir)
    store = VectorStoreManager()

    # bypass embeddings entirely for keyword-search testing
    store.collection.add(
        ids=["c1", "c2"],
        embeddings=[[0.0] * 8, [0.0] * 8],
        documents=[
            "The vector database stores embeddings for semantic retrieval.",
            "Robots use SLAM for localization and mapping in unknown environments.",
        ],
        metadatas=[
            {"doc_id": "docA", "page_number": 1, "file_name": "a.pdf"},
            {"doc_id": "docB", "page_number": 1, "file_name": "b.pdf"},
        ],
    )
    yield store
    shutil.rmtree(tmp_dir, ignore_errors=True)


def test_keyword_search_finds_relevant_chunk(temp_vector_store):
    results = temp_vector_store.keyword_search("vector database embeddings", k=2)
    assert len(results) >= 1
    assert results[0]["metadata"]["doc_id"] == "docA"


def test_keyword_search_respects_doc_id_filter(temp_vector_store):
    results = temp_vector_store.keyword_search("robots mapping", k=2, doc_ids=["docB"])
    assert all(r["metadata"]["doc_id"] == "docB" for r in results)
