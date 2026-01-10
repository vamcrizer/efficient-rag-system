"""
Application Configuration
"""

from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings"""
    
    # API Settings
    APP_NAME: str = "RAG Service API"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api/v1"
    DEBUG: bool = True
    
    # Server Settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # Llama Server Settings
    LLAMA_SERVER_URL: str = "http://localhost:8080"
    LLAMA_SERVER_TIMEOUT: int = 30
    
    # Milvus Settings
    MILVUS_URI: str = "./milvus_rag.db"  # Local file or server URL
    MILVUS_COLLECTION_NAME: str = "pdf_chunks"
    
    # Chunking Settings
    DEFAULT_SIMILARITY_THRESHOLD: float = 0.5
    DEFAULT_MAX_TOKENS_PER_CHILD: int = 512
    DEFAULT_OVERLAP_SENTENCES: int = 1
    MIN_SENTENCES_PER_PARENT: int = 3
    MAX_SENTENCES_PER_PARENT: int = 20
    
    # Upload Settings
    MAX_UPLOAD_SIZE_MB: int = 50
    ALLOWED_EXTENSIONS: list = [".pdf"]
    
    class Config:
        env_file = ".env"
        case_sensitive = True


# Global settings instance
settings = Settings()
