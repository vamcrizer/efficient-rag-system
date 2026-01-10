"""
IMPROVED Hierarchical Chunking V2 (Enhanced Version)

Improvements:
1. Block overlap: Configurable overlap between blocks
2. Block merging: Merge consecutive blocks if avg similarity >= 0.8
3. Parent overlap: Reduced to 1 sentence only
4. Cross-block awareness: Check similarity between blocks before/after
"""

import re
import numpy as np
from typing import List, Dict, Any, Tuple
from langchain_core.documents import Document
from langchain_milvus import Milvus
from transformers import AutoTokenizer

from app.services.embeddings import LlamaServerEmbeddings


class ImprovedChunkingService:
    """
    Enhanced hierarchical chunking with:
    - Smart block boundary (min distance to target)
    - Block overlap (configurable sentences)
    - Block merging (avg similarity >= 0.8)
    - Semantic parent splits (1 sentence overlap)
    """
    
    def __init__(self, embeddings: LlamaServerEmbeddings, vector_store: Milvus):
        self.embeddings = embeddings
        self.vector_store = vector_store
        
        # Load Snowflake tokenizer
        print("🔄 Loading Snowflake Arctic Embed tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            "Snowflake/snowflake-arctic-embed-l-v2.0"
        )
        print("✅ Tokenizer loaded successfully")
    
    def count_tokens(self, text: str) -> int:
        """Count tokens using Snowflake tokenizer"""
        if not text.strip():
            return 0
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        return len(tokens)
    
    @staticmethod
    def split_into_sentences(text: str) -> List[str]:
        """Split text into sentences"""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    @staticmethod
    def calculate_similarity(emb1: List[float], emb2: List[float]) -> float:
        """Calculate cosine similarity"""
        emb1 = np.array(emb1)
        emb2 = np.array(emb2)
        return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))
    
    def calculate_average_embedding(self, embeddings: List[List[float]]) -> List[float]:
        """Calculate average embedding for a list of embeddings"""
        if not embeddings:
            return []
        return np.mean(embeddings, axis=0).tolist()
    
    # =========================================================================
    # STEP 1: Create Blocks (~512 tokens, smart boundary, WITH OVERLAP)
    # =========================================================================
    
    def create_blocks_smart(
        self,
        sentences: List[str],
        sentence_tokens: List[int],
        target_tokens: int = 512,
        overlap_sentences_block: int = 2
    ) -> List[Dict]:
        """
        Create blocks with smart sentence boundary AND block overlap.
        
        Args:
            sentences: List of sentences
            sentence_tokens: Pre-calculated token count for each sentence
            target_tokens: Target tokens per block (~512)
            overlap_sentences_block: Sentences to overlap between blocks
            
        Returns:
            List of block dictionaries
        """
        print(f"  ➤ Creating blocks (~{target_tokens} tokens, {overlap_sentences_block} overlap)...")
        
        blocks = []
        block_id = 0
        
        i = 0
        while i < len(sentences):
            current_sentences = []
            current_indices = []
            current_tokens = 0
            
            while i < len(sentences):
                next_tokens = sentence_tokens[i]
                
                # If current is empty, must add at least one sentence
                if not current_sentences:
                    current_sentences.append(sentences[i])
                    current_indices.append(i)
                    current_tokens += next_tokens
                    i += 1
                    continue
                
                # Calculate distances to target
                distance_without = abs(current_tokens - target_tokens)
                tokens_with_next = current_tokens + next_tokens
                distance_with = abs(tokens_with_next - target_tokens)
                
                # Pick option with smaller distance
                if distance_with <= distance_without:
                    current_sentences.append(sentences[i])
                    current_indices.append(i)
                    current_tokens += next_tokens
                    i += 1
                    
                    if tokens_with_next > target_tokens:
                        break
                else:
                    break
            
            # Create block
            if current_sentences:
                blocks.append({
                    "sentences": current_sentences.copy(),
                    "sentence_indices": current_indices.copy(),
                    "token_count": current_tokens,
                    "block_id": block_id
                })
                block_id += 1
                
                # BLOCK OVERLAP: Go back N sentences for next block
                if i < len(sentences) and overlap_sentences_block > 0:
                    overlap_count = min(overlap_sentences_block, len(current_indices))
                    i = current_indices[-overlap_count]  # Start next block from overlap point
        
        print(f"    ✅ Created {len(blocks)} blocks (before merging)")
        return blocks
    
    # =========================================================================
    # STEP 2: Merge Blocks by Average Similarity
    # =========================================================================
    
    def merge_similar_blocks(
        self,
        blocks: List[Dict],
        sentence_embeddings: Dict[int, List[float]],
        merge_threshold: float = 0.8
    ) -> List[Dict]:
        """
        Merge consecutive blocks if their average embedding similarity >= threshold.
        
        Logic:
        - Calculate average embedding for each block
        - Compare consecutive blocks
        - If sim(avg_block_i, avg_block_i+1) >= 0.8, merge them
        
        Args:
            blocks: List of block dictionaries
            sentence_embeddings: Pre-calculated embeddings {index: embedding}
            merge_threshold: Similarity threshold for merging (default: 0.8)
            
        Returns:
            List of merged block dictionaries
        """
        if len(blocks) <= 1:
            return blocks
        
        print(f"  ➤ Checking blocks for merging (threshold={merge_threshold})...")
        
        # Calculate average embedding for each block
        block_avg_embeddings = []
        for block in blocks:
            embeddings = [sentence_embeddings[idx] for idx in block["sentence_indices"]]
            avg_emb = self.calculate_average_embedding(embeddings)
            block_avg_embeddings.append(avg_emb)
        
        # Merge similar consecutive blocks
        merged_blocks = []
        i = 0
        
        while i < len(blocks):
            current_block = {
                "sentences": blocks[i]["sentences"].copy(),
                "sentence_indices": blocks[i]["sentence_indices"].copy(),
                "token_count": blocks[i]["token_count"],
                "block_id": len(merged_blocks),
                "merged_from": [blocks[i]["block_id"]]
            }
            current_avg_emb = block_avg_embeddings[i]
            
            # Try to merge with next blocks
            j = i + 1
            while j < len(blocks):
                next_avg_emb = block_avg_embeddings[j]
                
                # Calculate similarity between current merged block and next block
                sim = self.calculate_similarity(current_avg_emb, next_avg_emb)
                
                if sim >= merge_threshold:
                    # Merge: add next block's sentences
                    # Remove duplicate sentences from overlap
                    existing_indices = set(current_block["sentence_indices"])
                    
                    for k, idx in enumerate(blocks[j]["sentence_indices"]):
                        if idx not in existing_indices:
                            current_block["sentences"].append(blocks[j]["sentences"][k])
                            current_block["sentence_indices"].append(idx)
                            current_block["token_count"] += self.count_tokens(blocks[j]["sentences"][k])
                    
                    current_block["merged_from"].append(blocks[j]["block_id"])
                    
                    # Update average embedding for merged block
                    all_embeddings = [sentence_embeddings[idx] for idx in current_block["sentence_indices"]]
                    current_avg_emb = self.calculate_average_embedding(all_embeddings)
                    
                    j += 1
                else:
                    break
            
            merged_blocks.append(current_block)
            i = j
        
        merge_count = len(blocks) - len(merged_blocks)
        if merge_count > 0:
            print(f"    ✅ Merged {merge_count} blocks → {len(merged_blocks)} blocks remaining")
        else:
            print(f"    No blocks merged (all below threshold)")
        
        # Reassign block IDs
        for idx, block in enumerate(merged_blocks):
            block["block_id"] = idx
        
        return merged_blocks
    
    # =========================================================================
    # STEP 3: Split Blocks into Parents (Semantic, 1 sentence overlap)
    # =========================================================================
    
    def split_block_into_parents(
        self,
        block: Dict,
        sentence_embeddings: Dict[int, List[float]],
        sentence_tokens: List[int],
        similarity_threshold: float = 0.6,
        min_tokens_per_parent: int = 100
    ) -> List[Dict]:
        """
        Split a block into parent chunks using semantic boundaries.
        Fixed: 1 sentence overlap between parents.
        
        Args:
            block: Block dictionary
            sentence_embeddings: Pre-calculated embeddings
            sentence_tokens: Token counts for all sentences
            similarity_threshold: Threshold for topic boundary
            min_tokens_per_parent: Minimum tokens for a parent
            
        Returns:
            List of parent chunk dictionaries
        """
        sentences = block["sentences"]
        indices = block["sentence_indices"]
        block_id = block["block_id"]
        
        # If block has very few sentences, return as single parent
        if len(sentences) <= 2:
            return [{
                "text": " ".join(sentences),
                "block_id": block_id,
                "parent_id": 0,
                "sentence_count": len(sentences),
                "token_count": block["token_count"],
                "sentence_indices": indices
            }]
        
        parents = []
        parent_id = 0
        
        current_sentences = []
        current_indices = []
        current_tokens = 0
        
        for j in range(len(sentences)):
            idx = indices[j]
            
            # Add sentence to current parent
            current_sentences.append(sentences[j])
            current_indices.append(idx)
            current_tokens += sentence_tokens[idx]
            
            # Check if we should create boundary here
            should_split = False
            
            if j < len(sentences) - 1:  # Not last sentence
                next_idx = indices[j + 1]
                
                emb_current = sentence_embeddings[idx]
                emb_next = sentence_embeddings[next_idx]
                
                similarity = self.calculate_similarity(emb_current, emb_next)
                
                # Split if low similarity AND enough tokens
                if similarity < similarity_threshold and current_tokens >= min_tokens_per_parent:
                    should_split = True
            else:
                # Last sentence in block
                should_split = True
            
            if should_split:
                # Create parent
                parent_text = " ".join(current_sentences)
                parents.append({
                    "text": parent_text,
                    "block_id": block_id,
                    "parent_id": parent_id,
                    "sentence_count": len(current_sentences),
                    "token_count": current_tokens,
                    "sentence_indices": current_indices.copy()
                })
                parent_id += 1
                
                # FIXED: 1 sentence overlap only
                if j < len(sentences) - 1:
                    # Keep ONLY last 1 sentence
                    last_sentence = current_sentences[-1]
                    last_index = current_indices[-1]
                    last_tokens = sentence_tokens[last_index]
                    
                    current_sentences = [last_sentence]
                    current_indices = [last_index]
                    current_tokens = last_tokens
                else:
                    current_sentences = []
                    current_indices = []
                    current_tokens = 0
        
        return parents
    
    # =========================================================================
    # STEP 4: Create Child Chunks (Recursive, sentence-aware, token overlap)
    # =========================================================================
    
    def create_child_chunks_recursive(
        self,
        parent: Dict,
        max_tokens_child: int = 512,
        overlap_tokens: int = 50
    ) -> List[Dict]:
        """
        Create child chunks using SMART RECURSIVE chunking.
        
        Strategy:
        - Split by sentences (never cut mid-sentence)
        - Hard limit: max_tokens_child
        - Overlap: overlap_tokens between consecutive children
        - Smart boundary: Pick sentence closest to overlap point
        
        Args:
            parent: Parent chunk dictionary
            max_tokens_child: Maximum tokens per child chunk
            overlap_tokens: Token overlap between consecutive children
            
        Returns:
            List of child chunk dictionaries
        """
        parent_text = parent["text"]
        parent_id = parent["global_parent_id"]
        parent_tokens = parent["token_count"]
        
        # If parent is small enough, return as single child
        if parent_tokens <= max_tokens_child:
            return [{
                "text": parent_text,
                "parent_id": parent_id,
                "child_id": 0,
                "sentence_count": parent["sentence_count"],
                "token_count": parent_tokens
            }]
        
        # Split into sentences
        sentences = self.split_into_sentences(parent_text)
        sentence_tokens = [self.count_tokens(s) for s in sentences]
        
        children = []
        child_id = 0
        i = 0
        
        while i < len(sentences):
            current_sentences = []
            current_tokens = 0
            start_idx = i
            
            # Add sentences until we hit max_tokens
            while i < len(sentences):
                s_tokens = sentence_tokens[i]
                
                # Must add at least one sentence
                if not current_sentences:
                    current_sentences.append(sentences[i])
                    current_tokens += s_tokens
                    i += 1
                    continue
                
                # Check if adding would exceed limit
                if current_tokens + s_tokens > max_tokens_child:
                    break
                
                current_sentences.append(sentences[i])
                current_tokens += s_tokens
                i += 1
            
            # Create child chunk
            if current_sentences:
                children.append({
                    "text": " ".join(current_sentences),
                    "parent_id": parent_id,
                    "child_id": child_id,
                    "sentence_count": len(current_sentences),
                    "token_count": current_tokens,
                    "start_sentence_idx": start_idx,
                    "end_sentence_idx": i - 1
                })
                child_id += 1
                
                # Calculate overlap: go back by overlap_tokens worth of sentences
                if i < len(sentences) and overlap_tokens > 0:
                    overlap_token_count = 0
                    overlap_sentences = 0
                    
                    # Count backwards to find overlap point
                    for j in range(len(current_sentences) - 1, -1, -1):
                        s_idx = start_idx + j
                        overlap_token_count += sentence_tokens[s_idx]
                        overlap_sentences += 1
                        
                        # Found enough overlap OR at least 1 sentence
                        if overlap_token_count >= overlap_tokens:
                            break
                    
                    # Move back
                    i = i - overlap_sentences
                    i = max(i, start_idx + 1)  # At least move forward 1
        
        return children
    
    # =========================================================================
    # MAIN PROCESSING PIPELINE
    # =========================================================================
    
    def process_and_store(
        self,
        text: str,
        source: str,
        metadata: Dict[str, Any] = None,
        # Block settings
        target_tokens_block: int = 512,
        overlap_sentences_block: int = 2,
        # Block merge settings
        merge_blocks: bool = True,
        merge_threshold: float = 0.8,
        # Parent settings
        similarity_threshold: float = 0.6,
        min_tokens_per_parent: int = 100,
        # Child settings
        max_tokens_child: int = 512,
        overlap_tokens_child: int = 50
    ) -> Dict[str, Any]:
        """
        Process text with IMPROVED V2 hierarchical chunking.
        
        Pipeline:
        1. Split text into sentences
        2. Pre-calculate tokens and embeddings
        3. Create blocks with overlap
        4. Merge similar blocks (avg sim >= 0.8)
        5. Split blocks into parents (1 sentence overlap)
        6. Create children (recursive, sentence-aware, token overlap)
        7. Store in vector database
        
        Args:
            text: Input text
            source: Source document name
            metadata: Additional metadata
            target_tokens_block: Target tokens per block
            overlap_sentences_block: Block overlap (sentences)
            merge_blocks: Whether to merge similar blocks
            merge_threshold: Similarity threshold for merging (0.8)
            similarity_threshold: Threshold for parent boundaries
            min_tokens_per_parent: Minimum tokens for a parent
            max_tokens_child: Max tokens for child chunks
            overlap_tokens_child: Token overlap between children
            
        Returns:
            Statistics dictionary
        """
        if metadata is None:
            metadata = {}
        
        print("="*70)
        print("IMPROVED HIERARCHICAL CHUNKING V2")
        print("="*70)
        print(f"Source: {source}")
        print(f"Block: ~{target_tokens_block} tokens, {overlap_sentences_block} sentence overlap")
        print(f"Merge: {'Yes (>={})'.format(merge_threshold) if merge_blocks else 'No'}")
        print(f"Parent: Semantic (threshold={similarity_threshold}), 1 sentence overlap")
        print(f"Child: Recursive (max={max_tokens_child}, overlap={overlap_tokens_child} tokens)")
        print("="*70)
        
        # Step 1: Split into sentences
        print("\n  ➤ Splitting into sentences...")
        sentences = self.split_into_sentences(text)
        print(f"    Total sentences: {len(sentences)}")
        
        # Step 2: Pre-calculate tokens
        print("  ➤ Calculating tokens...")
        sentence_tokens = [self.count_tokens(s) for s in sentences]
        total_tokens = sum(sentence_tokens)
        print(f"    Total tokens: {total_tokens}")
        
        # Step 3: Get embeddings (batch)
        print("  ➤ Getting embeddings...")
        all_embeddings = self.embeddings.embed_documents(sentences)
        sentence_embeddings = {i: all_embeddings[i] for i in range(len(sentences))}
        
        # Step 4: Create blocks with overlap
        blocks = self.create_blocks_smart(
            sentences,
            sentence_tokens,
            target_tokens=target_tokens_block,
            overlap_sentences_block=overlap_sentences_block
        )
        
        blocks_before_merge = len(blocks)
        
        # Step 5: Merge similar blocks
        if merge_blocks:
            blocks = self.merge_similar_blocks(
                blocks,
                sentence_embeddings,
                merge_threshold=merge_threshold
            )
        
        # Step 6: Split blocks into parents
        print(f"\n  ➤ Splitting blocks into parents...")
        all_parents = []
        
        for block in blocks:
            parents = self.split_block_into_parents(
                block,
                sentence_embeddings,
                sentence_tokens,
                similarity_threshold=similarity_threshold,
                min_tokens_per_parent=min_tokens_per_parent
            )
            all_parents.extend(parents)
        
        print(f"    ✅ Created {len(all_parents)} parent chunks")
        
        # Step 7: Assign global parent IDs
        for i, parent in enumerate(all_parents):
            parent["global_parent_id"] = i
        
        # Step 8: Create children (recursive with token overlap)
        print(f"\n  ➤ Creating child chunks (recursive, {overlap_tokens_child} token overlap)...")
        all_children = []
        
        for parent in all_parents:
            children = self.create_child_chunks_recursive(
                parent,
                max_tokens_child=max_tokens_child,
                overlap_tokens=overlap_tokens_child
            )
            all_children.extend(children)
        
        print(f"    ✅ Created {len(all_children)} child chunks")
        
        # Step 9: Prepare documents with pre-computed embeddings
        documents = []
        
        for child in all_children:
            doc = Document(
                page_content=child["text"],
                metadata={
                    "source": source,
                    "parent_id": child["parent_id"],
                    "child_id": child["child_id"],
                    "chunk_type": "child",
                    "sentence_count": child["sentence_count"],
                    "token_count": child["token_count"],
                    **metadata
                }
            )
            documents.append(doc)
        
        # Step 10: Store using add_embeddings with pre-computed embeddings
        if documents:
            print(f"\n  ➤ Storing {len(documents)} chunks...")
            
            # Get embeddings for all children in batch
            print(f"    Getting embeddings for storage...")
            child_texts = [child["text"] for child in all_children]
            child_embeddings = self.embeddings.embed_documents(child_texts)
            
            # Prepare data
            texts = [doc.page_content for doc in documents]
            metadatas = [doc.metadata for doc in documents]
            
            # Store in batches
            batch_size = 20
            total_stored = 0
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size]
                batch_embeddings = child_embeddings[i:i+batch_size]
                batch_metadatas = metadatas[i:i+batch_size]
                
                try:
                    # Use add_embeddings with correct signature
                    self.vector_store.add_embeddings(
                        texts=batch_texts,
                        embeddings=batch_embeddings,
                        metadatas=batch_metadatas
                    )
                    total_stored += len(batch_texts)
                    print(f"    Stored batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}...")
                except Exception as e:
                    print(f"    ⚠️ Batch {i//batch_size + 1} error: {e}")
                    # Try without metadatas
                    try:
                        self.vector_store.add_embeddings(
                            texts=batch_texts,
                            embeddings=batch_embeddings
                        )
                        total_stored += len(batch_texts)
                        print(f"    Stored batch {i//batch_size + 1} (no metadata)...")
                    except Exception as e2:
                        print(f"    ❌ Batch {i//batch_size + 1} failed: {e2}")
            
            print(f"    ✅ Stored {total_stored}/{len(documents)} chunks successfully")
        
        print("\n" + "="*70)
        
        # Statistics
        block_tokens = [b["token_count"] for b in blocks]
        parent_tokens = [p["token_count"] for p in all_parents]
        child_tokens = [c["token_count"] for c in all_children]
        
        return {
            "total_sentences": len(sentences),
            "total_tokens": total_tokens,
            "blocks_before_merge": blocks_before_merge,
            "blocks_after_merge": len(blocks),
            "blocks_merged": blocks_before_merge - len(blocks),
            "total_parents": len(all_parents),
            "total_children": len(all_children),
            "stored_documents": len(documents),
            "block_token_stats": {
                "min": min(block_tokens),
                "max": max(block_tokens),
                "avg": sum(block_tokens) // len(block_tokens)
            },
            "parent_token_stats": {
                "min": min(parent_tokens),
                "max": max(parent_tokens),
                "avg": sum(parent_tokens) // len(parent_tokens)
            },
            "child_token_stats": {
                "min": min(child_tokens),
                "max": max(child_tokens),
                "avg": sum(child_tokens) // len(child_tokens)
            }
        }


def get_improved_chunking_service(
    embeddings: LlamaServerEmbeddings,
    vector_store: Milvus
) -> ImprovedChunkingService:
    """Get improved chunking service instance"""
    return ImprovedChunkingService(embeddings, vector_store)
