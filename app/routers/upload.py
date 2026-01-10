"""
Upload Router
Handles PDF upload and processing endpoints
"""

from fastapi import APIRouter, File, UploadFile, HTTPException, Depends, Query
from app.models import UploadResponse
from app.services import PDFService, ChunkingService
from app.dependencies import get_pdf_processing_service, get_chunking_processing_service
from app.config import settings
from datetime import datetime


router = APIRouter(prefix="/upload", tags=["Upload"])


@router.post(
    "",
    response_model=UploadResponse,
    summary="Upload and process PDF",
    description="Upload a PDF file, extract text, chunk it hierarchically, and store in vector database"
)
async def upload_pdf(
    file: UploadFile = File(..., description="PDF file to upload"),
    # Parent chunk settings (token-based)
    max_tokens_per_parent: int = Query(
        512,
        ge=100,
        le=2048,
        description="Maximum tokens per parent chunk (token-based chunking)"
    ),
    overlap_tokens_parent: int = Query(
        50,
        ge=0,
        le=200,
        description="Token overlap between parent chunks"
    ),
    # Child chunk settings (semantic)
    similarity_threshold: float = Query(
        0.5,
        ge=0.0,
        le=1.0,
        description="Similarity threshold for semantic chunking of child chunks"
    ),
    min_sentences_per_child: int = Query(
        2,
        ge=1,
        le=10,
        description="Minimum sentences per child chunk"
    ),
    max_sentences_per_child: int = Query(
        15,
        ge=5,
        le=50,
        description="Maximum sentences per child chunk"
    ),
    pdf_service: PDFService = Depends(get_pdf_processing_service),
    chunking_service: ChunkingService = Depends(get_chunking_processing_service)
):
    """
    Upload and process a PDF document with REVERSED hierarchical chunking
    
    Chunking Strategy:
    - **Parent chunks**: Token-based (512 tokens using Snowflake tokenizer)
    - **Child chunks**: Semantic chunking within each parent (embeddings-based)
    
    Steps:
    1. Validate PDF file
    2. Extract text from PDF
    3. Create parent chunks (token-based, 512 tokens)
    4. Create child chunks within each parent (semantic similarity)
    5. Store child chunks in Milvus vector database
    
    Returns:
        Upload response with processing statistics
    """
    
    # Validate file extension
    if not file.filename.endswith('.pdf'):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported"
        )
    
    # Validate file size
    file_size_mb = 0
    
    try:
        # Read PDF
        pdf_bytes = await file.read()
        file_size_mb = len(pdf_bytes) / (1024 * 1024)
        
        # Check size limit
        if file_size_mb > settings.MAX_UPLOAD_SIZE_MB:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Max size: {settings.MAX_UPLOAD_SIZE_MB}MB"
            )
        
        # Validate PDF
        if not pdf_service.validate_pdf(pdf_bytes):
            raise HTTPException(
                status_code=400,
                detail="Invalid or corrupted PDF file"
            )
        
        # Extract text
        text = pdf_service.extract_text(pdf_bytes)
        
        if not text.strip():
            raise HTTPException(
                status_code=400,
                detail="PDF contains no extractable text"
            )
        
        # Process and store
        stats = chunking_service.process_and_store(
            text=text,
            source=file.filename,
            metadata={
                "upload_timestamp": datetime.now().isoformat(),
                "file_size_mb": round(file_size_mb, 2),
                "page_count": pdf_service.get_page_count(pdf_bytes)
            },
            # Parent settings (token-based)
            max_tokens_per_parent=max_tokens_per_parent,
            overlap_tokens_parent=overlap_tokens_parent,
            # Child settings (semantic)
            similarity_threshold=similarity_threshold,
            min_sentences_per_child=min_sentences_per_child,
            max_sentences_per_child=max_sentences_per_child
        )
        
        return UploadResponse(
            message="PDF processed and stored successfully",
            source=file.filename,
            stats=stats
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing PDF: {str(e)}"
        )
