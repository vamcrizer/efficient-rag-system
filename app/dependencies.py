"""
Dependency Injection
Provides dependencies for FastAPI endpoints
"""

from app.services import (
    get_embeddings,
    get_vector_db,
    get_pdf_service,
    get_improved_chunking_service
)


def get_embeddings_service():
    """Dependency for embeddings service"""
    return get_embeddings()


def get_vector_db_service():
    """Dependency for vector DB service"""
    return get_vector_db()


def get_pdf_processing_service():
    """Dependency for PDF service"""
    return get_pdf_service()


def get_chunking_processing_service():
    """Dependency for chunking service (IMPROVED V2)"""
    embeddings = get_embeddings()
    vector_db = get_vector_db()
    return get_improved_chunking_service(embeddings, vector_db.get_store())

