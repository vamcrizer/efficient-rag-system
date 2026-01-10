"""
FastAPI Main Application
RAG Service with Hierarchical Semantic Chunking + Milvus
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.config import settings
from app.routers import upload_router, search_router, documents_router
from app.services import get_embeddings, get_vector_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup/shutdown events
    """
    # Startup
    print("=" * 60)
    print(f"Starting {settings.APP_NAME} v{settings.VERSION}")
    print("=" * 60)
    
    # Initialize services
    try:
        embeddings = get_embeddings()
        vector_db = get_vector_db()
        print("✅ All services initialized successfully")
    except Exception as e:
        print(f"❌ Error initializing services: {e}")
        raise
    
    yield
    
    # Shutdown
    print("\n" + "=" * 60)
    print("Shutting down...")
    print("=" * 60)


# Create FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    description="Hierarchical Semantic Chunking + Milvus Vector Database for RAG",
    version=settings.VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(upload_router, prefix=settings.API_PREFIX)
app.include_router(search_router, prefix=settings.API_PREFIX)
app.include_router(documents_router, prefix=settings.API_PREFIX)


@app.get("/", tags=["General"])
async def root():
    """Root endpoint"""
    return {
        "name": settings.APP_NAME,
        "version": settings.VERSION,
        "status": "running",
        "docs": "/docs",
        "openapi": "/openapi.json"
    }


@app.get("/health", tags=["General"])
async def health():
    """Quick health check"""
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )
