"""
Phase 7: RAG Evaluator.
Performs lightweight evaluation of retrieval and generation quality.
"""

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

# Ensure backend directory is in the Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.services.rag_service import RagService
from app.services.vector_store_service import VectorStoreService


def run_evaluation(
    csv_path: Path,
    output_json_path: Path,
    top_k: int = 3,
    vector_store: VectorStoreService = None
) -> Dict[str, Any]:
    """
    Run evaluation on the questions from benchmark_rag.csv.
    """
    if vector_store is None:
        vector_store = VectorStoreService()
    rag_service = RagService(vector_store=vector_store)

    results = []
    
    if not csv_path.exists():
        raise FileNotFoundError(f"Benchmark CSV not found at {csv_path}")

    # Read the benchmark CSV
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"Starting RAG evaluation on {len(rows)} benchmark questions...")

    for idx, row in enumerate(rows, 1):
        question = row.get("question", "").strip()
        ground_truth = row.get("ground_truth", "").strip()

        if not question:
            continue

        print(f"[{idx}/{len(rows)}] Evaluating: '{question}'")

        # 1. Retrieve chunks
        try:
            chunks = rag_service.retrieve(question, top_k=top_k)
        except Exception as e:
            print(f"  Error retrieving chunks: {e}")
            chunks = []

        # 2. Get answer & citations
        answer = ""
        citations_data = []
        try:
            ans_obj = rag_service.answer(question, top_k=top_k)
            answer = ans_obj.answer
            citations_data = [c.model_dump() for c in ans_obj.citations]
        except Exception as e:
            # Fall back or log warning if LLM API is unavailable/offline
            print(f"  Warning: LLM generation failed or was skipped ({e}). Falling back to citation-only check.")
            answer = f"[LLM Generation Skipped/Failed: {e}]"
            # Attempt to at least format citations locally if we retrieved chunks
            if chunks:
                try:
                    local_citations = rag_service.format_citations(chunks)
                    citations_data = [c.model_dump() for c in local_citations]
                except Exception as ex:
                    print(f"  Error formatting citations: {ex}")

        # 3. Compute lightweight retrieval metrics
        retrieved_count = len(chunks)
        has_citations = len(citations_data) > 0
        avg_score = sum(c.distance for c in chunks) / retrieved_count if retrieved_count > 0 else 0.0

        # RAGAS Future Placeholder Info:
        # TODO: Add Ragas metrics here:
        # - faithfulness (Is the generated answer grounded in the retrieved context?)
        # - answer_relevancy (Is the generated answer relevant to the user question?)
        # - context_precision (Are the relevant chunks ranked highly?)
        # - context_recall (Does the retrieved context contain all the facts present in the ground truth?)

        results.append({
            "question": question,
            "ground_truth": ground_truth,
            "answer": answer,
            "retrieved_contexts": [c.text for c in chunks],
            "citations": citations_data,
            "metrics": {
                "retrieved_count": retrieved_count,
                "has_citations": has_citations,
                "avg_score": avg_score
            }
        })

    # 4. Compute aggregate metrics
    total_questions = len(results)
    avg_retrieved_count = sum(r["metrics"]["retrieved_count"] for r in results) / total_questions if total_questions > 0 else 0.0
    has_citations_rate = sum(1 for r in results if r["metrics"]["has_citations"]) / total_questions if total_questions > 0 else 0.0
    avg_score = sum(r["metrics"]["avg_score"] for r in results) / total_questions if total_questions > 0 else 0.0

    summary = {
        "total_questions": total_questions,
        "avg_retrieved_count": avg_retrieved_count,
        "has_citations_rate": has_citations_rate,
        "avg_score": avg_score
    }

    output_data = {
        "summary": summary,
        "results": results
    }

    # Ensure target directory exists
    output_json_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_json_path, mode="w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print(f"Evaluation complete. Results exported to {output_json_path}\n")
    print("--- Summary Metrics ---")
    print(f"Total Questions: {summary['total_questions']}")
    print(f"Average Chunks Retrieved: {summary['avg_retrieved_count']:.2f}")
    print(f"Citations Present Rate: {summary['has_citations_rate'] * 100:.1f}%")
    print(f"Average Similarity Score: {summary['avg_score']:.4f}")

    return output_data


if __name__ == "__main__":
    csv_file = Path(__file__).parent / "benchmark_rag.csv"
    results_file = Path(__file__).parent / "results" / "evaluation_results.json"
    run_evaluation(csv_file, results_file)


# =====================================================================
# FUTURE RAGAS INTEGRATION (TODO)
# =====================================================================
# To compute Ragas metrics such as faithfulness, answer_relevancy, 
# context_precision, and context_recall, you can run the following setup:
#
# 1. Install ragas:
#    uv add ragas
#
# 2. Update the evaluation code to compile evaluation datasets:
#    from datasets import Dataset
#    from ragas import evaluate
#    from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
#
#    data = {
#        "question": [r["question"] for r in results],
#        "contexts": [r["retrieved_contexts"] for r in results],
#        "answer": [r["answer"] for r in results],
#        "ground_truth": [r["ground_truth"] for r in results]
#    }
#    dataset = Dataset.from_dict(data)
#    score = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision, context_recall])
#    # Export score.to_pandas().to_json() or display results.