"""
Search Router
Handles search endpoints
"""

from fastapi import APIRouter, HTTPException, Depends
from app.models import SearchRequest, SearchResponse, SearchResult
from app.services import VectorDBService
from app.dependencies import get_vector_db_service


router = APIRouter(prefix="/search", tags=["Search"])


@router.post(
    "",
    response_model=SearchResponse,
    summary="Search in vector database",
    description="Perform semantic search in the vector database with optional filters"
)
async def search(
    request: SearchRequest,
    vector_db: VectorDBService = Depends(get_vector_db_service)
):
    """
    Search for similar documents in the vector database
    
    Args:
        request: Search request with query, k, and optional filters
        
    Returns:
        Search results with similarity scores
    """
    
    try:
        vector_store = vector_db.get_store()
        
        # Build filter expression
        filter_dict = {}
        if request.chunk_type:
            filter_dict["chunk_type"] = request.chunk_type
        if request.source:
            filter_dict["source"] = request.source
        
        expr = None
        if filter_dict:
            conditions = []
            for key, value in filter_dict.items():
                conditions.append(f'{key} == "{value}"')
            expr = " and ".join(conditions)
        
        # Perform search
        if expr:
            docs_and_scores = vector_store.similarity_search_with_score(
                request.query,
                k=request.k,
                expr=expr
            )
        else:
            docs_and_scores = vector_store.similarity_search_with_score(
                request.query,
                k=request.k
            )
        
        # Format results
        results = []
        for doc, score in docs_and_scores:
            results.append(
                SearchResult(
                    text=doc.page_content,
                    score=float(score),
                    metadata=doc.metadata
                )
            )
        
        return SearchResponse(
            results=results,
            total=len(results),
            query=request.query
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Search error: {str(e)}"
        )


@router.get(
    "/test",
    summary="Test search endpoint",
    description="Quick test endpoint for search functionality"
)
async def test_search(
    query: str = "test",
    k: int = 3,
    vector_db: VectorDBService = Depends(get_vector_db_service)
):
    """
    Quick test search endpoint
    
    Args:
        query: Search query
        k: Number of results
        
    Returns:
        Search results
    """
    request = SearchRequest(query=query, k=k)
    return await search(request, vector_db)
