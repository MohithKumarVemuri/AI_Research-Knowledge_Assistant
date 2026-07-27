from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.database.base import get_db
from src.database.models import Document, QueryLog
from src.rag.summarizer import Summarizer
from src.rag.comparator import DocumentComparator
from src.ml.predictor import DocumentClassifier
from src.vector_store.manager import VectorStoreManager

router = APIRouter(prefix="/analysis", tags=["Analysis"])


class CompareRequest(BaseModel):
    doc_ids: List[str]
    focus_query: Optional[str] = None


class ClassifyRequest(BaseModel):
    doc_id: str


@router.get("/summarize/{doc_id}")
def summarize(doc_id: str, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.doc_id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    result = Summarizer().summarize_document(doc_id, file_name=doc.file_name)
    db.add(QueryLog(session_id="anonymous", query_type="summarize", doc_ids=doc_id))
    db.commit()
    return result


@router.post("/compare")
def compare(req: CompareRequest, db: Session = Depends(get_db)):
    if len(req.doc_ids) < 2:
        raise HTTPException(status_code=400, detail="Provide at least two doc_ids to compare.")

    docs = db.query(Document).filter(Document.doc_id.in_(req.doc_ids)).all()
    found_ids = {d.doc_id for d in docs}
    missing = set(req.doc_ids) - found_ids
    if missing:
        raise HTTPException(status_code=404, detail=f"Documents not found: {missing}")

    file_names = {d.doc_id: d.file_name for d in docs}
    result = DocumentComparator().compare_documents(req.doc_ids, file_names, req.focus_query)

    db.add(QueryLog(session_id="anonymous", query_type="compare", doc_ids=",".join(req.doc_ids)))
    db.commit()
    return result


@router.post("/classify")
def classify(req: ClassifyRequest, db: Session = Depends(get_db)):
    """Re-run classification on an already-indexed document (e.g. after retraining)."""
    doc = db.query(Document).filter(Document.doc_id == req.doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    store = VectorStoreManager()
    chunks = store.collection.get(where={"doc_id": req.doc_id}, include=["documents"])
    full_text = "\n".join(chunks.get("documents", []))
    if not full_text:
        raise HTTPException(status_code=400, detail="Document has no indexed content yet.")

    prediction = DocumentClassifier.predict(full_text)
    if not prediction:
        raise HTTPException(status_code=503, detail="Classifier model not trained yet.")

    doc.category = prediction["category"]
    doc.category_confidence = int(prediction["confidence"])
    db.commit()

    return {"doc_id": req.doc_id, **prediction}
