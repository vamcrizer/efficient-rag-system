"""
Embeddings Service
Handles communication with llama-server for embeddings
"""

import requests
from typing import List
from langchain_core.embeddings import Embeddings
from app.config import settings


class LlamaServerEmbeddings(Embeddings):
    """
    Custom Embeddings class for LangChain using llama-server
    """
    
    def __init__(self, server_url: str = None):
        self.server_url = server_url or settings.LLAMA_SERVER_URL
        self.timeout = settings.LLAMA_SERVER_TIMEOUT
        self._test_connection()
    
    def _test_connection(self):
        """Test llama-server connection"""
        try:
            response = requests.get(
                f"{self.server_url}/health",
                timeout=5
            )
            if response.status_code != 200:
                raise Exception(f"Server returned status {response.status_code}")
            print(f"✅ Connected to llama-server at {self.server_url}")
        except Exception as e:
            raise Exception(f"Cannot connect to llama-server: {e}")
    
    def _get_embedding(self, text: str) -> List[float]:
        """Get single embedding from llama-server"""
        try:
            response = requests.post(
                f"{self.server_url}/embedding",
                json={"content": text},
                headers={"Content-Type": "application/json"},
                timeout=self.timeout
            )
            response.raise_for_status()
            
            # llama-server returns: [{"index": 0, "embedding": [[...]]}]
            data = response.json()
            
            # Handle different response formats
            if isinstance(data, list) and len(data) > 0:
                embedding = data[0].get("embedding", [])
                # Embedding might be nested: [[...]]
                if embedding and isinstance(embedding[0], list):
                    return embedding[0]
                return embedding
            elif isinstance(data, dict):
                embedding = data.get("embedding", [])
                if embedding and isinstance(embedding[0], list):
                    return embedding[0]
                return embedding
            else:
                raise Exception(f"Unexpected response format: {data}")
                
        except requests.RequestException as e:
            raise Exception(f"Error getting embedding: {e}")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed multiple documents (required by LangChain)
        
        Args:
            texts: List of text documents
            
        Returns:
            List of embedding vectors
        """
        embeddings = []
        total = len(texts)
        
        for i, text in enumerate(texts):
            if (i + 1) % 10 == 0 or i == total - 1:
                print(f"    Embedding {i+1}/{total}...", end='\r')
            embeddings.append(self._get_embedding(text))
        
        if total > 1:
            print()  # New line after progress
        
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """
        Embed single query (required by LangChain)
        
        Args:
            text: Query text
            
        Returns:
            Embedding vector
        """
        return self._get_embedding(text)
    
    def is_healthy(self) -> bool:
        """Check if llama-server is healthy"""
        try:
            response = requests.get(f"{self.server_url}/health", timeout=2)
            return response.status_code == 200
        except:
            return False


# Singleton instance
_embeddings_instance = None


def get_embeddings() -> LlamaServerEmbeddings:
    """Get or create embeddings instance"""
    global _embeddings_instance
    if _embeddings_instance is None:
        _embeddings_instance = LlamaServerEmbeddings()
    return _embeddings_instance
