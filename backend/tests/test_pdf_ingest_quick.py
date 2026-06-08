"""
Quick test for PDF ingestion.

Downloads a tiny dummy PDF if one doesn't exist,
then runs document_service.ingest_pdf to verify:
1. Pages are processed
2. Chunks are generated
3. Chunks are upserted into the vector store

Usage::
    cd backend && python tests/test_pdf_ingest_quick.py
"""

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.document_service import ingest_pdf
from app.services.vector_store_service import VectorStoreService

SAMPLE_PDF_URL = "https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf"
SAMPLE_PDF_PATH = Path(__file__).parent / "sample.pdf"


def main():
    print("Running PDF ingest quick test...\n")

    if not SAMPLE_PDF_PATH.exists():
        print(f"Downloading sample PDF from {SAMPLE_PDF_URL}...")
        try:
            urllib.request.urlretrieve(SAMPLE_PDF_URL, SAMPLE_PDF_PATH)
            print("Download complete.\n")
        except Exception as e:
            print(f"Failed to download sample PDF: {e}")
            print(f"Please manually place a small PDF at {SAMPLE_PDF_PATH} and run again.")
            sys.exit(1)

    pdf_bytes = SAMPLE_PDF_PATH.read_bytes()
    filename = "sample.pdf"

    print(f"Ingesting '{filename}' ({len(pdf_bytes)} bytes)...")
    
    # Optional: Reset the collection to get an accurate count
    # vector_store = VectorStoreService()
    # vector_store.reset_collection()
    
    try:
        summary = ingest_pdf(pdf_bytes, filename)
    except Exception as e:
        print(f"✗ FAIL: Exception during ingest_pdf: {e}")
        sys.exit(1)

    print("\n✓ Ingestion successful!")
    print(f"  Document ID: {summary['document_id']}")
    print(f"  Pages Processed: {summary['pages_processed']}")
    print(f"  Chunks Indexed: {summary['chunks_indexed']}")
    print(f"  Raw Path: {summary['raw_path']}")
    print(f"  Processed Path: {summary['processed_path']}")
    print(f"  Chunks Path: {summary['chunks_path']}")

    if summary['pages_processed'] <= 0:
        print("✗ FAIL: Expected > 0 pages processed.")
        sys.exit(1)

    if summary['chunks_indexed'] <= 0:
        print("✗ FAIL: Expected > 0 chunks indexed.")
        sys.exit(1)

    # Verify vector store count
    vector_store = VectorStoreService()
    count = vector_store.count()
    print(f"\n✓ Vector store total chunks: {count}")
    if count <= 0:
        print("✗ FAIL: Vector store is empty.")
        sys.exit(1)
        
    print("\nAll PDF ingest checks passed!")


if __name__ == "__main__":
    main()