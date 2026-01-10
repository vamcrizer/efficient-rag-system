"""
Pydantic Models (Request/Response Schemas)
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional


# ============================================================
# REQUEST MODELS
# ============================================================

class SearchRequest(BaseModel):
    """Search request schema"""
    query: str = Field(..., description="Search query text", min_length=1)
    k: int = Field(5, description="Number of results to return", ge=1, le=50)
    chunk_type: Optional[str] = Field(None, description="Filter by chunk type: 'parent' or 'child'")
    source: Optional[str] = Field(None, description="Filter by source document")
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "artificial intelligence in healthcare",
                "k": 5,
                "chunk_type": "child"
            }
        }


class UploadParams(BaseModel):
    """Upload parameters"""
    similarity_threshold: float = Field(0.5, ge=0.0, le=1.0)
    max_tokens_per_child: int = Field(512, ge=100, le=2048)
    overlap_sentences: int = Field(1, ge=0, le=5)


# ============================================================
# RESPONSE MODELS
# ============================================================

class SearchResult(BaseModel):
    """Single search result"""
    text: str
    score: float
    metadata: Dict[str, Any]


class SearchResponse(BaseModel):
    """Search response with results"""
    results: List[SearchResult]
    total: int
    query: str


class UploadResponse(BaseModel):
    """Upload response"""
    message: str
    source: str
    stats: Dict[str, Any]


class DocumentInfo(BaseModel):
    """Document information"""
    source: str
    total_chunks: int
    chunk_types: Dict[str, int]


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    services: Dict[str, bool]
    timestamp: str


class ErrorResponse(BaseModel):
    """Error response"""
    error: str
    detail: Optional[str] = None
    code: int
