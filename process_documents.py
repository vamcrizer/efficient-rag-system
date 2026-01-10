"""
Process Documents Script
Process all PDFs in /documents folder using Improved Chunking V2
"""

import os
import sys

# Add project root to path
sys.path.insert(0, '/Users/vamcrizer/Desktop/rag')

from app.services.embeddings import LlamaServerEmbeddings
from app.services.vector_db import VectorDBService
from app.services.pdf import PDFService
from app.services.chunking_improved import ImprovedChunkingService


def process_all_documents(
    documents_dir: str = "./documents",
    # Block settings
    target_tokens_block: int = 512,
    overlap_sentences_block: int = 2,
    # Merge settings
    merge_blocks: bool = True,
    merge_threshold: float = 0.8,
    # Parent settings
    similarity_threshold: float = 0.6,
    min_tokens_per_parent: int = 256,  # Updated to 256
    # Child settings
    max_tokens_child: int = 512,
    overlap_tokens_child: int = 50
):
    """
    Process all PDF documents in a directory
    """
    print("="*70)
    print("DOCUMENT PROCESSING PIPELINE")
    print("="*70)
    print(f"Documents directory: {documents_dir}")
    print(f"Min tokens per parent: {min_tokens_per_parent}")
    print("="*70)
    
    # Initialize services
    print("\n📌 Initializing services...")
    
    try:
        embeddings = LlamaServerEmbeddings()
    except Exception as e:
        print(f"❌ Failed to connect to llama-server: {e}")
        print("   Make sure llama-server is running!")
        return
    
    vector_db = VectorDBService()
    pdf_service = PDFService()
    chunker = ImprovedChunkingService(embeddings, vector_db.get_store())
    
    print("✅ All services initialized")
    
    # Find PDF files
    pdf_files = []
    for filename in os.listdir(documents_dir):
        if filename.lower().endswith('.pdf'):
            pdf_files.append(os.path.join(documents_dir, filename))
    
    if not pdf_files:
        print(f"\n❌ No PDF files found in {documents_dir}")
        return
    
    print(f"\n📄 Found {len(pdf_files)} PDF file(s):")
    for f in pdf_files:
        print(f"   - {os.path.basename(f)}")
    
    # Process each PDF
    all_stats = []
    
    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        print(f"\n{'='*70}")
        print(f"📄 Processing: {filename}")
        print(f"{'='*70}")
        
        try:
            # Read PDF
            with open(pdf_path, 'rb') as f:
                pdf_bytes = f.read()
            
            # Validate
            if not pdf_service.validate_pdf(pdf_bytes):
                print(f"⚠️ Invalid PDF: {filename}")
                continue
            
            # Extract text
            print("  ➤ Extracting text from PDF...")
            text = pdf_service.extract_text(pdf_bytes)
            
            if not text.strip():
                print(f"⚠️ No text found in: {filename}")
                continue
            
            page_count = pdf_service.get_page_count(pdf_bytes)
            print(f"    Pages: {page_count}")
            print(f"    Text length: {len(text)} characters")
            
            # Process and store
            stats = chunker.process_and_store(
                text=text,
                source=filename,
                metadata={
                    "file_path": pdf_path,
                    "page_count": page_count
                },
                # Block settings
                target_tokens_block=target_tokens_block,
                overlap_sentences_block=overlap_sentences_block,
                # Merge settings
                merge_blocks=merge_blocks,
                merge_threshold=merge_threshold,
                # Parent settings
                similarity_threshold=similarity_threshold,
                min_tokens_per_parent=min_tokens_per_parent,
                # Child settings
                max_tokens_child=max_tokens_child,
                overlap_tokens_child=overlap_tokens_child
            )
            
            stats["filename"] = filename
            all_stats.append(stats)
            
            print(f"\n✅ Completed: {filename}")
            
        except Exception as e:
            print(f"❌ Error processing {filename}: {e}")
            import traceback
            traceback.print_exc()
    
    # Summary
    print("\n" + "="*70)
    print("PROCESSING SUMMARY")
    print("="*70)
    
    total_parents = sum(s.get("total_parents", 0) for s in all_stats)
    total_children = sum(s.get("total_children", 0) for s in all_stats)
    total_stored = sum(s.get("stored_documents", 0) for s in all_stats)
    
    print(f"\n📊 Results:")
    print(f"   Files processed: {len(all_stats)}/{len(pdf_files)}")
    print(f"   Total parents: {total_parents}")
    print(f"   Total children: {total_children}")
    print(f"   Total stored: {total_stored}")
    
    print("\n📈 Per-file breakdown:")
    for stats in all_stats:
        print(f"\n   📄 {stats.get('filename', 'unknown')}:")
        print(f"      Sentences: {stats.get('total_sentences', 0)}")
        print(f"      Tokens: {stats.get('total_tokens', 0)}")
        print(f"      Blocks: {stats.get('blocks_before_merge', 0)} → {stats.get('blocks_after_merge', 0)} (merged: {stats.get('blocks_merged', 0)})")
        print(f"      Parents: {stats.get('total_parents', 0)}")
        print(f"      Children: {stats.get('total_children', 0)}")
    
    print("\n" + "="*70)
    print("✅ ALL DOCUMENTS PROCESSED!")
    print("="*70)
    
    return all_stats


if __name__ == "__main__":
    # Process documents with min_tokens_per_parent = 256
    stats = process_all_documents(
        documents_dir="./documents",
        min_tokens_per_parent=200,  # Higher to avoid glossary-style small chunks
        target_tokens_block=512,
        overlap_sentences_block=2,
        merge_blocks=True,
        merge_threshold=0.8,
        similarity_threshold=0.6,
        max_tokens_child=512,
        overlap_tokens_child=50
    )
