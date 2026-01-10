"""
Documents Router
Handles document management endpoints
"""

from fastapi import APIRouter, HTTPException, Depends
from typing import List
from app.models import DocumentInfo, HealthResponse
from app.services import VectorDBService, LlamaServerEmbeddings
from app.dependencies import get_vector_db_service, get_embeddings_service
from datetime import datetime


router = APIRouter(prefix="/documents", tags=["Documents"])


@router.get(
    "",
    response_model=List[DocumentInfo],
    summary="List all documents",
    description="Get list of all documents stored in the vector database"
)
async def list_documents(
    vector_db: VectorDBService = Depends(get_vector_db_service)
):
    """
    List all documents in the database
    
    Returns:
        List of documents with statistics
    """
    
    try:
        vector_store = vector_db.get_store()
        
        # Get all documents (simplified - in production use proper aggregation)
        results = vector_store.similarity_search("", k=1000)
        
        # Group by source
        sources_dict = {}
        for doc in results:
            source = doc.metadata.get("source", "unknown")
            chunk_type = doc.metadata.get("chunk_type", "unknown")
            
            if source not in sources_dict:
                sources_dict[source] = {"total": 0, "types": {}}
            
            sources_dict[source]["total"] += 1
            sources_dict[source]["types"][chunk_type] = \
                sources_dict[source]["types"].get(chunk_type, 0) + 1
        
        # Format response
        documents = []
        for source, data in sources_dict.items():
            documents.append(
                DocumentInfo(
                    source=source,
                    total_chunks=data["total"],
                    chunk_types=data["types"]
                )
            )
        
        return documents
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error listing documents: {str(e)}"
        )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check health status of all services"
)
async def health_check(
    vector_db: VectorDBService = Depends(get_vector_db_service),
    embeddings: LlamaServerEmbeddings = Depends(get_embeddings_service)
):
    """
    Health check for all services
    
    Returns:
        Health status of llama-server and Milvus
    """
    
    services = {
        "llama_server": embeddings.is_healthy(),
        "milvus": vector_db.is_healthy()
    }
    
    status = "healthy" if all(services.values()) else "degraded"
    
    return HealthResponse(
        status=status,
        services=services,
        timestamp=datetime.now().isoformat()
    )


@router.get(
    "/stats",
    summary="Get database statistics",
    description="Get overall statistics about the vector database"
)
async def get_stats(
    vector_db: VectorDBService = Depends(get_vector_db_service)
):
    """
    Get database statistics
    
    Returns:
        Overall statistics
    """
    
    try:
        vector_store = vector_db.get_store()
        results = vector_store.similarity_search("", k=10000)
        
        total_chunks = len(results)
        chunk_types = {}
        sources = set()
        
        for doc in results:
            chunk_type = doc.metadata.get("chunk_type", "unknown")
            chunk_types[chunk_type] = chunk_types.get(chunk_type, 0) + 1
            sources.add(doc.metadata.get("source", "unknown"))
        
        return {
            "total_chunks": total_chunks,
            "total_documents": len(sources),
            "chunk_types": chunk_types,
            "sources": list(sources)
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error getting stats: {str(e)}"
        )
