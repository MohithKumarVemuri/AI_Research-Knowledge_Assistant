"""
Chunking strategy: sliding-window character split with overlap.

Justification (documented per assignment requirement 4.2):
- Chunk size ~1000 chars keeps each chunk small enough for precise retrieval
  while large enough to retain a coherent idea/paragraph.
- Overlap ~150 chars prevents sentences that straddle a chunk boundary from
  losing context in either half, which matters for RAG accuracy.
- Splitting is done per-page (not across the whole doc) so every chunk keeps
  a single, correct page_number for citation purposes.
- We prefer breaking on paragraph/sentence boundaries when one exists within
  the window to avoid slicing mid-sentence.
"""
from typing import List, Dict, Any


class Chunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def create_chunks(self, pages_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        chunks = []
        chunk_id = 0

        for page in pages_data:
            text = page["text"]
            start = 0
            text_len = len(text)

            while start < text_len:
                end = min(start + self.chunk_size, text_len)

                # try to break on a paragraph or sentence boundary near `end`
                if end < text_len:
                    boundary = self._find_boundary(text, start, end)
                    if boundary > start:
                        end = boundary

                chunk_text = text[start:end].strip()
                if chunk_text:
                    chunks.append({
                        "chunk_id": f"{page['doc_id']}_c{chunk_id}",
                        "doc_id": page["doc_id"],
                        "page_number": page["page_number"],
                        "text": chunk_text,
                    })
                    chunk_id += 1

                if end >= text_len:
                    break
                start = max(end - self.chunk_overlap, start + 1)

        return chunks

    @staticmethod
    def _find_boundary(text: str, start: int, end: int) -> int:
        """Look backwards from `end` for a paragraph or sentence break."""
        window = text[start:end]
        for sep in ["\n\n", ". ", "\n"]:
            idx = window.rfind(sep)
            if idx != -1 and idx > (end - start) * 0.5:
                return start + idx + len(sep)
        return end
