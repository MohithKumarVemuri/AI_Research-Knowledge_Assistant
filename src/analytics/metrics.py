"""
Basic knowledge-base analytics (assignment 4.10).
"""
from sqlalchemy import func
from sqlalchemy.orm import Session

from src.database.models import Document, QueryLog


def get_analytics(db: Session) -> dict:
    total_documents = db.query(Document).count()
    total_chunks = db.query(func.sum(Document.total_chunks)).scalar() or 0
    total_questions = db.query(QueryLog).filter(QueryLog.query_type == "qa").count()

    category_counts = dict(
        db.query(Document.category, func.count(Document.doc_id))
        .filter(Document.category.isnot(None))
        .group_by(Document.category)
        .all()
    )

    most_queried = (
        db.query(Document.doc_id, Document.file_name, Document.query_count)
        .order_by(Document.query_count.desc())
        .limit(5)
        .all()
    )

    return {
        "total_documents": total_documents,
        "total_chunks": int(total_chunks),
        "total_embeddings_generated": int(total_chunks),  # 1 embedding per chunk
        "total_questions_answered": total_questions,
        "documents_by_category": category_counts,
        "most_queried_documents": [
            {"doc_id": d, "file_name": f, "query_count": q or 0} for d, f, q in most_queried
        ],
    }
