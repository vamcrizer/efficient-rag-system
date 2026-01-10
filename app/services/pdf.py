"""
PDF Processing Service
Handles PDF text extraction and cleanup
"""

import io
import re
import fitz  # PyMuPDF
from typing import Union, List


class PDFService:
    """Service for PDF processing with text cleanup"""
    
    # Common header/footer patterns to remove
    NOISE_PATTERNS = [
        # Page markers
        r'--- Page \d+ ---\n?',
        r'Page \d+ of \d+',
        r'^\d+$',  # Standalone page numbers
        
        # Common document headers/footers
        r'AWS Prescriptive Guidance\n?',
        r'Retrieval Augmented Generation options and architectures on AWS\n?',
        
        # Copyright notices
        r'Copyright © \d{4}.*?(?:reserved|affiliates)\.?\n?',
        r'All rights reserved\.?\n?',
        r'©\s*\d{4}.*?\n',
        
        # Table of contents artifacts
        r'\.{5,}',  # Long dot sequences
        r'\.\s*\.\s*\.\s*\.\s*\.+',
        
        # Excessive whitespace
        r'\n{4,}',  # More than 3 newlines
        r'[ \t]{3,}',  # More than 2 spaces/tabs
    ]
    
    @classmethod
    def clean_text(cls, text: str) -> str:
        """
        Clean extracted PDF text by removing artifacts.
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Apply noise pattern removal
        for pattern in cls.NOISE_PATTERNS:
            try:
                text = re.sub(pattern, ' ', text, flags=re.IGNORECASE | re.MULTILINE)
            except:
                pass
        
        # Clean up whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)  # Max 2 newlines
        text = re.sub(r'[ \t]+', ' ', text)  # Single spaces
        text = re.sub(r' \n', '\n', text)  # Space before newline
        text = re.sub(r'\n ', '\n', text)  # Space after newline
        
        # Remove lines that are just numbers or very short
        lines = text.split('\n')
        cleaned_lines = []
        for line in lines:
            stripped = line.strip()
            # Keep line if it has meaningful content
            if len(stripped) > 3 and not stripped.isdigit():
                cleaned_lines.append(line)
            elif stripped.isdigit() and len(stripped) > 2:
                # Keep if it's a year or meaningful number
                cleaned_lines.append(line)
        
        text = '\n'.join(cleaned_lines)
        
        return text.strip()
    
    @classmethod
    def extract_text(cls, pdf_bytes: bytes, clean: bool = True) -> str:
        """
        Extract text from PDF bytes with optional cleanup.
        
        Args:
            pdf_bytes: PDF file as bytes
            clean: Whether to clean the extracted text (default: True)
            
        Returns:
            Extracted (and optionally cleaned) text
        """
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        text_parts = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            
            if text.strip():
                # Don't add page markers - they're noise!
                text_parts.append(text)
        
        doc.close()
        
        full_text = "\n\n".join(text_parts)
        
        if clean:
            full_text = cls.clean_text(full_text)
        
        return full_text
    
    @classmethod
    def extract_text_raw(cls, pdf_bytes: bytes) -> str:
        """
        Extract raw text without cleaning (for debugging).
        
        Args:
            pdf_bytes: PDF file as bytes
            
        Returns:
            Raw extracted text with page markers
        """
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        text_parts = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            
            if text.strip():
                text_parts.append(f"\n--- Page {page_num + 1} ---\n{text}")
        
        doc.close()
        return "\n".join(text_parts)
    
    @staticmethod
    def validate_pdf(pdf_bytes: bytes) -> bool:
        """
        Validate if bytes represent a valid PDF.
        
        Args:
            pdf_bytes: PDF file as bytes
            
        Returns:
            True if valid PDF
        """
        try:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            is_valid = len(doc) > 0
            doc.close()
            return is_valid
        except:
            return False
    
    @staticmethod
    def get_page_count(pdf_bytes: bytes) -> int:
        """
        Get number of pages in PDF.
        
        Args:
            pdf_bytes: PDF file as bytes
            
        Returns:
            Number of pages
        """
        try:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            count = len(doc)
            doc.close()
            return count
        except:
            return 0


def get_pdf_service() -> PDFService:
    """Get PDF service instance"""
    return PDFService()

