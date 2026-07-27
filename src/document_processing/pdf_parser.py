"""
PDF text extraction using pypdf.
Preserves page numbers so downstream chunks can be cited accurately.
"""
from typing import List, Dict, Any
import re
from pypdf import PdfReader


class PDFParser:
    def get_page_count(self, pdf_path: str) -> int:
        reader = PdfReader(pdf_path)
        return len(reader.pages)

    def extract_text_with_metadata(self, pdf_path: str, doc_id: str):
        reader = PdfReader(pdf_path)
        pages = []

        print(f"PDF has {len(reader.pages)} pages")

        for page_num, page in enumerate(reader.pages):
            raw_text = page.extract_text() or ""

            print("=" * 60)
            print(f"PAGE {page_num + 1}")
            print("Length:", len(raw_text))
            print(raw_text[:300])
            print("=" * 60)

            if len(raw_text) == 0:
                print(f"⚠️ No text found on page {page_num + 1}")

            cleaned = self._clean_text(raw_text)

            if cleaned:
                pages.append({
                "doc_id": doc_id,
                "page_number": page_num + 1,
                "text": cleaned,
            })

        print(f"Extracted {len(pages)} pages with text")
        return pages

    @staticmethod
    def _clean_text(text: str) -> str:
        """Basic cleanup: collapse whitespace, drop stray control chars."""
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()