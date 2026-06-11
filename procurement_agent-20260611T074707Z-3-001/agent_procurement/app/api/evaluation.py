"""
/evaluate endpoint: RAG quality evaluation.
"""
from fastapi import APIRouter, HTTPException
from app.core.logging import get_logger
from app.api.schemas import EvaluateRequest, EvaluateResponse
from app.evaluation.evaluator import evaluation_framework, EvalSample

logger = get_logger(__name__)
router = APIRouter(prefix="/evaluate", tags=["Evaluation"])


@router.post("/", response_model=EvaluateResponse)
async def evaluate(request: EvaluateRequest):
    """Evaluate RAG pipeline: precision, recall, relevancy, hallucination rate."""
    try:
        samples = [
            EvalSample(
                question=s.question,
                expected_answer=s.expected_answer,
                context=s.context,
            )
            for s in request.samples
        ]
        result = await evaluation_framework.evaluate_batch(samples, doc_ids=request.doc_ids)
        return EvaluateResponse(**result)
    except Exception as e:
        logger.error(f"Evaluation error: {e}")
        raise HTTPException(500, f"Evaluation error: {str(e)}")


@router.post("/single")
async def evaluate_single(question: str, expected_answer: str = None, doc_ids: list = None):
    """Evaluate a single question."""
    sample = EvalSample(question=question, expected_answer=expected_answer)
    result = await evaluation_framework.evaluate_sample(sample, doc_ids=doc_ids)
    return {
        "question": result.question,
        "answer": result.generated_answer,
        "relevancy_score": round(result.relevancy_score, 3),
        "faithfulness_score": round(result.faithfulness_score, 3),
        "hallucination_rate": round(result.hallucination_rate, 3),
        "answer_correctness": round(result.answer_correctness, 3),
        "precision": round(result.precision, 3),
        "recall": round(result.recall, 3),
        "sources": result.sources,
    }
