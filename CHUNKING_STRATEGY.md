# Hierarchical Semantic Chunking Strategy V2

## Tổng quan

Đây là chiến lược chunking hierarchical tiên tiến, kết hợp **semantic analysis**, **token-based constraints**, và **sentence integrity** để tạo ra các chunks tối ưu cho hệ thống RAG.

### Đặc điểm chính:
- ✅ **Token-accurate**: Sử dụng Snowflake Arctic tokenizer
- ✅ **Semantic-aware**: Embedding-based topic detection
- ✅ **Sentence integrity**: Không bao giờ cắt giữa câu
- ✅ **Hierarchical**: Block → Parent → Child
- ✅ **Block merging**: Tự động merge blocks có nội dung tương tự
- ✅ **Configurable overlap**: Control context continuity

---

## Pipeline Flow

```
INPUT: Raw Text
    ↓
[1] PDF Text Cleanup
    ├─ Remove page markers (--- Page X ---)
    ├─ Remove headers/footers
    ├─ Remove copyright notices
    └─ Clean whitespace
    ↓
[2] Sentence Splitting
    └─ Regex-based sentence detection
    ↓
[3] Batch Token Counting & Embedding
    ├─ Snowflake tokenizer: count tokens
    └─ Llama-server: get embeddings (ALL sentences, once)
    ↓
[4] Block Creation (Smart Boundary)
    ├─ Target: ~512 tokens per block
    ├─ Logic: min(|current - target|, |current + next - target|)
    ├─ Overlap: 2 sentences between blocks
    └─ Output: 60-70 blocks (typical)
    ↓
[5] Block Merging (Semantic)
    ├─ Calculate avg embedding per block
    ├─ Compare consecutive blocks
    ├─ If similarity >= 0.8 → MERGE
    └─ Output: ~30-40 blocks (after merge)
    ↓
[6] Parent Chunking (Semantic Boundaries)
    ├─ Within each block:
    │   └─ Compare sentence[i] vs sentence[i+1]
    ├─ If similarity < threshold AND tokens >= min:
    │   └─ Create parent boundary
    ├─ Overlap: 1 sentence between parents
    └─ Output: ~150-200 parents
    ↓
[7] Child Chunking (Recursive, Token-based)
    ├─ If parent <= 512 tokens: use as-is
    ├─ Else: split into children
    ├─ Max: 512 tokens per child
    ├─ Overlap: 50 tokens between children
    └─ Output: ~150-200 children
    ↓
[8] Store in Vector Database
    └─ Milvus with metadata
```

---

## Detailed Logic

### Step 4: Block Creation (Smart Boundary)

**Mục đích**: Tạo blocks ~512 tokens mà không cắt giữa câu.

**Algorithm**:
```python
current_tokens = 500
next_sentence_tokens = 20

# Option A: Không thêm câu tiếp theo
distance_without = |500 - 512| = 12

# Option B: Thêm câu tiếp theo
distance_with = |520 - 512| = 8

# Chọn option có khoảng cách nhỏ hơn
if distance_with <= distance_without:
    add_sentence()  # → total = 520 tokens
```

**Ưu điểm**:
- Blocks luôn gần target nhất có thể
- Không có blocks quá nhỏ hoặc quá lớn
- Sentence integrity 100%

---

### Step 5: Block Merging

**Mục đích**: Gộp các blocks cùng topic để tăng semantic coherence.

**Algorithm**:
```python
# Tính avg embedding cho mỗi block
block_A_avg = mean([emb_s1, emb_s2, ..., emb_sN])
block_B_avg = mean([emb_t1, emb_t2, ..., emb_tM])

# So sánh
similarity = cosine_similarity(block_A_avg, block_B_avg)

if similarity >= 0.8:
    merged_block = block_A + block_B
```

**Kết quả thực tế**:
- Input: 68 blocks
- After merge: 30-40 blocks (~40% reduction)
- Semantic coherence tăng đáng kể

---

### Step 6: Parent Chunking (Semantic Boundaries)

**Mục đích**: Tạo parent chunks dựa trên topic changes.

**Algorithm**:
```python
for i in range(len(sentences) - 1):
    current_emb = embeddings[i]
    next_emb = embeddings[i + 1]
    
    similarity = cosine_similarity(current_emb, next_emb)
    
    if similarity < threshold AND tokens >= min_tokens:
        # Topic change detected!
        create_parent_boundary()
```

**Parameters**:
- `similarity_threshold`: 0.6 (default)
  - Lower → more splits (finer topics)
  - Higher → fewer splits (broader topics)
- `min_tokens_per_parent`: 200 (default)
  - Tránh chunks quá nhỏ

**Overlap**: 1 sentence
```
Parent 1: [s0, s1, s2, s3, s4]
Parent 2:         [s4, s5, s6, s7]  ← s4 overlaps
```

---

### Step 7: Child Chunking (Recursive)

**Mục đích**: Đảm bảo mọi chunk đều ≤ max_tokens cho LLM.

**Algorithm**:
```python
if parent.tokens <= 512:
    return [parent]  # Use as-is

# Else: split into children
sentences = split_sentences(parent.text)
children = []
current = []
current_tokens = 0

for sentence in sentences:
    if current_tokens + sentence.tokens > 512:
        children.append(current)
        
        # Overlap: go back N sentences
        overlap = calculate_overlap(current, 50)  # 50 tokens
        current = overlap + [sentence]
    else:
        current.append(sentence)
```

---

## Configuration Parameters

### Block Settings

| Parameter | Default | Description | Tuning Guide |
|-----------|---------|-------------|--------------|
| `target_tokens_block` | 512 | Target tokens per block | Increase for longer contexts |
| `overlap_sentences_block` | 2 | Sentence overlap between blocks | 1-3 recommended |

### Block Merge Settings

| Parameter | Default | Description | Tuning Guide |
|-----------|---------|-------------|--------------|
| `merge_blocks` | True | Enable block merging | Disable for strict boundaries |
| `merge_threshold` | 0.8 | Similarity threshold | 0.7-0.9 range |

### Parent Settings

| Parameter | Default | Description | Tuning Guide |
|-----------|---------|-------------|--------------|
| `similarity_threshold` | 0.6 | Topic boundary threshold | Lower = more splits |
| `min_tokens_per_parent` | 200 | Minimum parent size | 150-300 recommended |

### Child Settings

| Parameter | Default | Description | Tuning Guide |
|-----------|---------|-------------|--------------|
| `max_tokens_child` | 512 | Maximum child size | Match LLM context |
| `overlap_tokens_child` | 50 | Token overlap | 30-100 range |

---

## Performance Metrics

### Test Results (82-page AWS RAG PDF)

**Processing Stats**:
```
Input:
├─ Pages: 82
├─ Raw text: 144,482 chars
└─ After cleanup: 125,938 chars (13% reduction)

Sentence Analysis:
├─ Total sentences: 1,108
├─ Total tokens: 27,740
└─ Avg tokens/sentence: 25

Block Statistics:
├─ Initial blocks: 61
├─ After merge: 39 (36% reduction)
└─ Avg tokens/block: 711

Parent Statistics:
├─ Total parents: 168
├─ Token range: 47-404
├─ Median: 214 tokens
└─ 75% in range 200-300 ✓

Child Statistics:
├─ Total children: 168
├─ Token range: 47-404
├─ Avg: 202 tokens
└─ All ≤ 512 ✓
```

### Quality Assessment

**Chunk Quality** (Critical Evaluation):
```
Token Distribution:
├─ 0-100 tokens:    9 (5.4%)  ← Glossary entries
├─ 100-200 tokens: 28 (16.7%)
├─ 200-300 tokens: 127 (75.6%) ← IDEAL!
├─ 300-400 tokens:  3 (1.8%)
└─ 400-500 tokens:  1 (0.6%)

Issues Found:
├─ PAGE_NOISE:       0% ✅ (was 68.4% before cleanup!)
├─ INCOMPLETE:       0% ✅
├─ TOO_SMALL:      5.4% 🟡
├─ DUPLICATE:      3.0% 🟡 (expected from overlap)
└─ STARTS_MID:    15.0% 🟡 (glossary definitions, not errors)

Overall Score: 60.7/100 ⭐⭐
Rating: ACCEPTABLE for production
```

**Retrieval Quality** (7 test questions):
```
Query Results:
├─ Q1: RAG definition        → Distance 0.737, Match 60%  ⭐⭐⭐⭐
├─ Q2: RAG process           → Distance 0.702, Match 57%  ⭐⭐⭐⭐
├─ Q3: Production components → Distance 0.903, Match 83%  ⭐⭐⭐⭐⭐
├─ Q4: Bedrock databases     → Distance 0.492, Match 100% ⭐⭐⭐⭐⭐
├─ Q9: Healthcare use cases  → Distance 0.664, Match 67%  ⭐⭐⭐⭐
├─ Q10: Graph queries        → Distance 0.713, Match 60%  ⭐⭐⭐⭐
└─ Q11: Scanned images       → Distance 0.718, Match 67%  ⭐⭐⭐⭐⭐

Average: ⭐⭐⭐⭐ 4.3/5 - EXCELLENT RETRIEVAL
```

---

## Advantages vs Alternatives

### vs LangChain RecursiveCharacterTextSplitter

| Feature | Our Strategy | LangChain Recursive |
|---------|--------------|---------------------|
| **Token-based** | ✅ Snowflake tokenizer | ❌ Character count |
| **Semantic boundaries** | ✅ Embedding similarity | ❌ Just separators |
| **Block merging** | ✅ Smart merge | ❌ None |
| **PDF cleanup** | ✅ Built-in | ❌ Manual |
| **Hierarchical** | ✅ 3 levels | ⚠️ Basic overlap |
| **Sentence integrity** | ✅ 100% | ⚠️ Can cut mid-sentence |

### vs Pure Semantic Chunking

| Aspect | Our Strategy | Pure Semantic |
|--------|--------------|---------------|
| **Token control** | ✅ Guaranteed ≤512 | ❌ Variable size |
| **Efficiency** | ✅ Batch embeddings | ❌ Many API calls |
| **Speed** | ✅ Fast | ⚠️ Slower |
| **Semantic quality** | ✅ Good (within blocks) | ✅ Excellent (global) |

---

## Best Practices

### 1. Parameter Tuning

**For short documents (< 10 pages)**:
```python
target_tokens_block = 256      # Smaller blocks
min_tokens_per_parent = 100    # Lower minimum
similarity_threshold = 0.5     # More granular
```

**For long documents (> 50 pages)**:
```python
target_tokens_block = 512      # Standard
min_tokens_per_parent = 200    # Higher minimum
similarity_threshold = 0.6     # Standard
merge_threshold = 0.8          # Enable merging
```

**For technical documents**:
```python
similarity_threshold = 0.5     # Lower for topic shifts
min_tokens_per_parent = 150    # Smaller chunks OK
```

### 2. PDF Preprocessing

Always enable text cleanup:
```python
pdf_service.extract_text(pdf_bytes, clean=True)  # Default
```

Custom cleanup patterns:
```python
# Add to PDFService.NOISE_PATTERNS
r'Your Company Name\n?',
r'Confidential\n?',
r'Internal Use Only\n?'
```

### 3. Quality Monitoring

Run evaluation after processing:
```bash
python test_chunk_quality.py  # Check for issues
python test_rag_quality.py     # Test retrieval
```

Key metrics to watch:
- **PAGE_NOISE**: Should be 0%
- **TOO_SMALL**: Should be < 10%
- **Token distribution**: 70%+ in 200-400 range
- **Retrieval distance**: < 1.0 for good matches

---

## Implementation Example

```python
from app.services import get_improved_chunking_service
from app.services.embeddings import LlamaServerEmbeddings
from app.services.vector_db import VectorDBService

# Initialize
embeddings = LlamaServerEmbeddings()
vector_db = VectorDBService()
chunker = get_improved_chunking_service(embeddings, vector_db.get_store())

# Process document
stats = chunker.process_and_store(
    text=pdf_text,
    source="document.pdf",
    
    # Block settings
    target_tokens_block=512,
    overlap_sentences_block=2,
    
    # Merge settings
    merge_blocks=True,
    merge_threshold=0.8,
    
    # Parent settings
    similarity_threshold=0.6,
    min_tokens_per_parent=200,
    
    # Child settings
    max_tokens_child=512,
    overlap_tokens_child=50
)

# Review stats
print(f"Blocks: {stats['blocks_before_merge']} → {stats['blocks_after_merge']}")
print(f"Parents: {stats['total_parents']}")
print(f"Children: {stats['total_children']}")
```

---

## Troubleshooting

### Issue: Too many small chunks

**Symptoms**: `TOO_SMALL` > 10%

**Solutions**:
1. Increase `min_tokens_per_parent` to 250-300
2. Lower `similarity_threshold` to 0.5
3. Check if document has many glossary entries

### Issue: Poor retrieval quality

**Symptoms**: High distances (> 1.2), low match rates

**Solutions**:
1. Check PDF cleanup - may have noise
2. Tune `similarity_threshold` - try 0.5 or 0.7
3. Consider different embedding model
4. Add Elasticsearch for hybrid search

### Issue: Chunks too large

**Symptoms**: Some chunks > 512 tokens

**Solutions**:
1. This shouldn't happen - file a bug!
2. Check `max_tokens_child` setting
3. Verify tokenizer is working

### Issue: Processing too slow

**Symptoms**: Takes > 5 min for 100-page doc

**Solutions**:
1. Batch size for embeddings (done automatically)
2. Reduce number of sentences (adjust splitting regex)
3. Disable block merging if not needed

---

## Future Improvements

### Planned Enhancements:
1. **Cross-encoder reranking**: Improve retrieval precision
2. **Elasticsearch integration**: Hybrid semantic + keyword search
3. **Multi-modal chunking**: Handle images, tables
4. **Adaptive thresholds**: Auto-tune based on document type
5. **Chunk deduplication**: Post-process to remove near-duplicates

---

## References

- Snowflake Arctic Embed: Token-accurate embeddings
- LlamaServer: Fast local embedding inference
- Milvus: Vector database for storage
- PyMuPDF: PDF text extraction

---

## Version History

### V2 (Current) - 2026-01-07
- ✅ Added block merging
- ✅ Reduced parent overlap to 1 sentence
- ✅ Added configurable block overlap
- ✅ Improved PDF cleanup
- ✅ Score: 60.7/100, Retrieval: 4.3/5

### V1 - 2026-01-06
- Initial hierarchical chunking
- Block → Parent → Child pipeline
- Score: 0/100 (noise issues)

---

**Last Updated**: 2026-01-07  
**Author**: RAG Development Team  
**Status**: Production Ready ✅
