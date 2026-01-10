# RAG Service API

Production-ready FastAPI service for Retrieval-Augmented Generation with hierarchical semantic chunking and Milvus vector database.

## 📁 Project Structure

```
rag/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI application entry point
│   ├── config.py            # Configuration management
│   ├── dependencies.py      # Dependency injection
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py       # Pydantic request/response models
│   ├── services/
│   │   ├── __init__.py
│   │   ├── embeddings.py    # Llama-server embeddings service
│   │   ├── vector_db.py     # Milvus vector database service
│   │   ├── pdf.py           # PDF processing service
│   │   └── chunking.py      # Hierarchical semantic chunking
│   └── routers/
│       ├── __init__.py
│       ├── upload.py        # Upload endpoints
│       ├── search.py        # Search endpoints
│       └── documents.py     # Document management endpoints
├── requirements.txt
├── .env.example
└── README.md
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your settings
```

### 3. Start Llama Server (Embedding Model)

```bash
llama-server \
  -m ./models/snowflake-arctic-embed-l-v2.0-bf16.gguf \
  --embeddings \
  -ngl 999 \
  -c 2048
```

### 4. Run FastAPI Server

```bash
# Development mode (auto-reload)
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Production mode
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### 5. Access API Documentation

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **OpenAPI JSON**: http://localhost:8000/openapi.json

## 📚 API Endpoints

### Upload

**POST** `/api/v1/upload`

Upload and process PDF document

```bash
curl -X POST "http://localhost:8000/api/v1/upload" \
  -F "file=@document.pdf" \
  -F "similarity_threshold=0.5" \
  -F "max_tokens_per_child=512"
```

### Search

**POST** `/api/v1/search`

Search in vector database

```bash
curl -X POST "http://localhost:8000/api/v1/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "artificial intelligence",
    "k": 5,
    "chunk_type": "child"
  }'
```

### Documents

**GET** `/api/v1/documents`

List all documents

```bash
curl "http://localhost:8000/api/v1/documents"
```

**GET** `/api/v1/documents/health`

Health check

```bash
curl "http://localhost:8000/api/v1/documents/health"
```

**GET** `/api/v1/documents/stats`

Database statistics

```bash
curl "http://localhost:8000/api/v1/documents/stats"
```

## ⚙️ Configuration

Edit `.env` file to configure:

- **LLAMA_SERVER_URL**: URL of llama-server (default: http://localhost:8080)
- **MILVUS_URI**: Milvus connection (file: `./milvus.db` or server: `http://localhost:19530`)
- **DEFAULT_SIMILARITY_THRESHOLD**: Semantic chunking threshold (0-1)
- **DEFAULT_MAX_TOKENS_PER_CHILD**: Max tokens per chunk
- **MAX_UPLOAD_SIZE_MB**: Maximum PDF upload size

## 🏗️ Architecture

### Services

1. **Embeddings Service** (`embeddings.py`)
   - Handles communication with llama-server
   - Generates embeddings for text chunks

2. **Vector DB Service** (`vector_db.py`)
   - Manages Milvus vector database connection
   - Handles vector storage and retrieval

3. **PDF Service** (`pdf.py`)
   - Extracts text from PDF files
   - Validates PDF documents

4. **Chunking Service** (`chunking.py`)
   - Hierarchical semantic chunking
   - Parent chunks: Semantic similarity-based
   - Child chunks: Sentence-based with token limits

### Routers

- **Upload Router**: PDF upload and processing
- **Search Router**: Semantic search functionality
- **Documents Router**: Document management and stats

## 🔧 Development

### Run in Development Mode

```bash
uvicorn app.main:app --reload
```

### Run Tests

```bash
pytest tests/
```

### Code Style

```bash
black app/
flake8 app/
mypy app/
```

## 📝 License

MIT License

## 👥 Contributors

Your Name
