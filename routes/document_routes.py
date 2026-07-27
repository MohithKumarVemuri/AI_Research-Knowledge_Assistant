import os
import uuid
import logging

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from sqlalchemy.orm import Session

from config.settings import settings
from src.database.base import get_db
from src.database.models import Document, ProcessingStatus
from src.document_processing.pdf_parser import PDFParser
from src.document_processing.chunker import Chunker
from src.vector_store.manager import VectorStoreManager
from src.ml.predictor import DocumentClassifier

logger = logging.getLogger("document_routes")
router = APIRouter(prefix="/documents", tags=["Document Management"])

os.makedirs(settings.raw_docs_dir, exist_ok=True)


def _process_pipeline(doc_id: str, file_path: str, db: Session):
    """Synchronous processing pipeline: parse -> classify -> chunk -> embed -> index."""
    doc_row = db.query(Document).filter(Document.doc_id == doc_id).first()

    try:
        parser = PDFParser()
        pages = parser.extract_text_with_metadata(file_path, doc_id)

        if not pages:
            raise ValueError(
                "No extractable text found in the PDF. Please upload a text-based PDF."
            )

        full_text = "\n".join(p["text"] for p in pages)

        prediction = DocumentClassifier.predict(full_text)
        if prediction:
            doc_row.category = prediction["category"]
            doc_row.category_confidence = int(prediction["confidence"])

        chunker = Chunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        chunks = chunker.create_chunks(pages)

        for c in chunks:
            c["file_name"] = doc_row.file_name

        vector_store = VectorStoreManager()
        vector_store.index_chunks(chunks)

        doc_row.total_pages = len(pages)
        doc_row.total_chunks = len(chunks)
        doc_row.processing_status = ProcessingStatus.PROCESSED

        db.commit()

    except Exception:
        logger.exception("Processing failed for doc_id=%s", doc_id)

        doc_row.processing_status = ProcessingStatus.FAILED
        db.commit()

        raise


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    doc_id = str(uuid.uuid4())
    file_path = os.path.join(
        settings.raw_docs_dir,
        f"{doc_id}_{file.filename}",
    )

    with open(file_path, "wb") as f:
        f.write(await file.read())

    doc_row = Document(
        doc_id=doc_id,
        file_name=file.filename,
        file_path=file_path,
        processing_status=ProcessingStatus.PROCESSING,
    )

    db.add(doc_row)
    db.commit()

    try:
        _process_pipeline(doc_id, file_path, db)

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception:
        logger.exception("Unexpected processing error")

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing the document.",
        )

    db.refresh(doc_row)

    return {
        "message": "Document uploaded and processed.",
        "document": _serialize(doc_row),
    }


@router.get("/")
def list_documents(db: Session = Depends(get_db)):
    docs = db.query(Document).order_by(
        Document.upload_timestamp.desc()
    ).all()

    return {
        "documents": [_serialize(d) for d in docs]
    }


@router.get("/{doc_id}")
def get_document(doc_id: str, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(
        Document.doc_id == doc_id
    ).first()

    if not doc:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    return _serialize(doc)


@router.delete("/{doc_id}")
def delete_document(doc_id: str, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(
        Document.doc_id == doc_id
    ).first()

    if not doc:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    VectorStoreManager().delete_document(doc_id)

    if os.path.exists(doc.file_path):
        os.remove(doc.file_path)

    db.delete(doc)
    db.commit()

    return {
        "message": f"Document {doc_id} deleted."
    }


@router.post("/{doc_id}/reprocess")
def reprocess_document(
    doc_id: str,
    db: Session = Depends(get_db),
):
    doc = db.query(Document).filter(
        Document.doc_id == doc_id
    ).first()

    if not doc:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    VectorStoreManager().delete_document(doc_id)

    doc.processing_status = ProcessingStatus.PROCESSING
    db.commit()

    try:
        _process_pipeline(doc_id, doc.file_path, db)

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception:
        logger.exception("Unexpected reprocessing error")

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while reprocessing the document.",
        )

    db.refresh(doc)

    return {
        "message": "Document reprocessed.",
        "document": _serialize(doc),
    }


def _serialize(doc: Document) -> dict:
    return {
        "doc_id": doc.doc_id,
        "file_name": doc.file_name,
        "upload_timestamp": (
            doc.upload_timestamp.isoformat()
            if doc.upload_timestamp
            else None
        ),
        "total_pages": doc.total_pages,
        "total_chunks": doc.total_chunks,
        "processing_status": (
            doc.processing_status.value
            if doc.processing_status
            else None
        ),
        "category": doc.category,
        "category_confidence": doc.category_confidence,
        "query_count": doc.query_count,
    }