"""
Quick test for RAG Evaluation.

Verifies:
1. Vector store has chunks (if not, prints instruction to run ingest).
2. Runs the evaluation script.
3. Asserts the evaluation_results.json is created.

Usage::
    cd backend && python tests/test_evaluation_quick.py
"""

import sys
from pathlib import Path

# Add project root to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.vector_store_service import VectorStoreService
from app.evaluation.rag_evaluator import run_evaluation


def main():
    print("Running RAG evaluation quick test...\n")

    # 1. Check if we have chunks in vector store
    vector_store = VectorStoreService()
    try:
        count = vector_store.count()
    except Exception as e:
        print(f"Error connecting to vector store: {e}")
        print("Please ensure Qdrant is running or properly configured.")
        sys.exit(1)

    print(f"Current collection chunk count: {count}")
    if count == 0:
        print("✗ ERROR: Vector store is empty.")
        print("Please run the PDF ingest test first to index sample data:")
        print("    cd backend && uv run python tests/test_pdf_ingest_quick.py")
        sys.exit(1)

    # 2. Run evaluation
    csv_file = Path(__file__).resolve().parent.parent / "app" / "evaluation" / "benchmark_rag.csv"
    results_file = Path(__file__).resolve().parent.parent / "app" / "evaluation" / "results" / "evaluation_results.json"

    # Clean up results file if it already exists from a previous run
    if results_file.exists():
        results_file.unlink()

    print(f"\nRunning evaluation on benchmark CSV: {csv_file}")
    
    try:
        output_data = run_evaluation(csv_file, results_file, vector_store=vector_store)
    except Exception as e:
        print(f"✗ FAIL: Exception during evaluation: {e}")
        sys.exit(1)

    # 3. Assert results file is created
    if not results_file.exists():
        print("✗ FAIL: Evaluation results JSON file was not created.")
        sys.exit(1)
        
    print("✓ Output results file created.")

    # 4. Check contents briefly
    assert "summary" in output_data, "Missing 'summary' in output data."
    assert "results" in output_data, "Missing 'results' in output data."
    assert len(output_data["results"]) > 0, "Expected at least one result in output data."

    print("\nAll evaluation quick checks passed!")


if __name__ == "__main__":
    main()