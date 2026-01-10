"""
Vector Database Service
Handles Milvus vector store operations
"""

from langchain_milvus import Milvus
from app.config import settings
from app.services.embeddings import get_embeddings


class VectorDBService:
    """
    Vector database service using Milvus
    """
    
    def __init__(self):
        self.vector_store = None
        self._initialize()
    
    def _initialize(self):
        """Initialize Milvus vector store"""
        embeddings = get_embeddings()
        
        self.vector_store = Milvus(
            embedding_function=embeddings,
            collection_name=settings.MILVUS_COLLECTION_NAME,
            connection_args={"uri": settings.MILVUS_URI},
            auto_id=True,
            drop_old=False
        )
        
        print(f"✅ Initialized Milvus: {settings.MILVUS_COLLECTION_NAME}")
    
    def get_store(self) -> Milvus:
        """Get vector store instance"""
        return self.vector_store
    
    def is_healthy(self) -> bool:
        """Check if Milvus is healthy"""
        try:
            return self.vector_store is not None
        except:
            return False


# Singleton instance
_vector_db_instance = None


def get_vector_db() -> VectorDBService:
    """Get or create vector DB instance"""
    global _vector_db_instance
    if _vector_db_instance is None:
        _vector_db_instance = VectorDBService()
    return _vector_db_instance
