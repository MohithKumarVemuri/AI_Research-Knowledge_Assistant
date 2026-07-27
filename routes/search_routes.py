from typing import List, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.database.base import get_db
from src.database.models import QueryLog
from src.vector_store.manager import VectorStoreManager
from src.rag.qa_chain import RAGQuestionAnswering

router = APIRouter(prefix="/search", tags=["Search & QA"])


class SearchRequest(BaseModel):
    query: str
    doc_ids: Optional[List[str]] = None
    mode: str = "hybrid"   # semantic | keyword | hybrid
    top_k: int = 4


class QARequest(BaseModel):
    query: str
    session_id: str
    doc_ids: Optional[List[str]] = None
    mode: str = "hybrid"


@router.post("/query")
def search(req: SearchRequest, db: Session = Depends(get_db)):
    """Raw retrieval only, no LLM generation — inspect what the retriever finds."""
    store = VectorStoreManager()
    if req.mode == "semantic":
        results = store.semantic_search(req.query, k=req.top_k, doc_ids=req.doc_ids)
    elif req.mode == "keyword":
        results = store.keyword_search(req.query, k=req.top_k, doc_ids=req.doc_ids)
    else:
        results = store.hybrid_search(req.query, k=req.top_k, doc_ids=req.doc_ids)

    db.add(QueryLog(session_id="anonymous", query_type="search", doc_ids=",".join(req.doc_ids or [])))
    db.commit()

    return {"query": req.query, "mode": req.mode, "results": results}


@router.post("/ask")
def ask(req: QARequest, db: Session = Depends(get_db)):
    """RAG question answering with citations and conversation memory."""
    qa = RAGQuestionAnswering(db)
    result = qa.answer_question(req.query, session_id=req.session_id, doc_ids=req.doc_ids, search_mode=req.mode)

    db.add(QueryLog(session_id=req.session_id, query_type="qa", doc_ids=",".join(req.doc_ids or [])))
    db.commit()

    return result
