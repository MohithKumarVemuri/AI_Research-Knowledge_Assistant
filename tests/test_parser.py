from src.document_processing.chunker import Chunker


def test_chunker_respects_size_and_overlap():
    chunker = Chunker(chunk_size=50, chunk_overlap=10)
    pages = [{"doc_id": "d1", "page_number": 1, "text": "A" * 120}]
    chunks = chunker.create_chunks(pages)

    assert len(chunks) >= 2
    for c in chunks:
        assert c["doc_id"] == "d1"
        assert c["page_number"] == 1
        assert len(c["text"]) <= 50


def test_chunker_handles_empty_page():
    chunker = Chunker()
    chunks = chunker.create_chunks([{"doc_id": "d1", "page_number": 1, "text": ""}])
    assert chunks == []


def test_chunk_ids_are_unique():
    chunker = Chunker(chunk_size=20, chunk_overlap=5)
    pages = [
        {"doc_id": "d1", "page_number": 1, "text": "word " * 20},
        {"doc_id": "d1", "page_number": 2, "text": "word " * 20},
    ]
    chunks = chunker.create_chunks(pages)
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
