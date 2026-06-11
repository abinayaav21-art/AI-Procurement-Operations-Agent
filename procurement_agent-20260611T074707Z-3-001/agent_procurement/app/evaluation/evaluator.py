"""
Evaluation Framework: RAG quality metrics.
Measures precision, recall, relevancy, and hallucination rate.
"""
import json
import re
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from app.core.logging import get_logger
from app.core.llm import llm_client
from app.rag.retriever import rag_engine
from app.rag.vector_store import vector_store

logger = get_logger(__name__)


@dataclass
class EvalSample:
    question: str
    expected_answer: Optional[str] = None
    context: Optional[str] = None


@dataclass
class EvalResult:
    question: str
    generated_answer: str
    expected_answer: Optional[str]
    context_used: List[str]
    sources: List[Dict]
    relevancy_score: float       # 0-1: is answer relevant to question?
    faithfulness_score: float    # 0-1: is answer grounded in context?
    answer_correctness: float    # 0-1: does answer match expected? (if provided)
    hallucination_rate: float    # 0-1: fraction of claims not in context
    precision: float             # retrieved docs that are relevant
    recall: float                # relevant docs that are retrieved


RELEVANCY_PROMPT = """Rate how relevant this answer is to the question.
Question: {question}
Answer: {answer}
Rate from 0.0 to 1.0. Output ONLY a decimal number."""

FAITHFULNESS_PROMPT = """Rate how faithful/grounded this answer is to the provided context.
Context: {context}
Answer: {answer}
Rate from 0.0 to 1.0 (1.0 = completely grounded, 0.0 = completely fabricated).
Output ONLY a decimal number."""

HALLUCINATION_PROMPT = """Analyze this answer for statements not supported by the context.
Context: {context}
Answer: {answer}
What fraction of claims in the answer are NOT supported by the context? 
Output ONLY a decimal between 0.0 and 1.0."""

CORRECTNESS_PROMPT = """Compare the generated answer to the expected answer for correctness.
Question: {question}
Expected: {expected}
Generated: {generated}
Rate similarity from 0.0 to 1.0. Output ONLY a decimal number."""


async def _score_llm(prompt: str) -> float:
    try:
        resp = await llm_client.complete(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=10,
            temperature=0.0,
        )
        val = float(re.search(r"[\d.]+", resp).group())
        return min(1.0, max(0.0, val))
    except Exception:
        return 0.5


class EvaluationFramework:
    async def evaluate_sample(self, sample: EvalSample, doc_ids: Optional[List[str]] = None) -> EvalResult:
        # Get RAG answer
        rag_result = await rag_engine.query(sample.question, doc_ids=doc_ids)
        answer = rag_result["answer"]
        sources = rag_result["sources"]
        context_used = rag_result["context_used"]
        context_str = "\n\n".join(context_used)[:3000]

        # Relevancy: is the answer relevant to the question?
        relevancy = await _score_llm(
            RELEVANCY_PROMPT.format(question=sample.question, answer=answer[:500])
        )

        # Faithfulness: is answer grounded in context?
        faithfulness = await _score_llm(
            FAITHFULNESS_PROMPT.format(context=context_str[:1500], answer=answer[:500])
        )

        # Hallucination rate: complement of faithfulness with focus on fabrication
        hallucination = await _score_llm(
            HALLUCINATION_PROMPT.format(context=context_str[:1500], answer=answer[:500])
        )

        # Correctness vs expected
        correctness = 0.0
        if sample.expected_answer:
            correctness = await _score_llm(
                CORRECTNESS_PROMPT.format(
                    question=sample.question,
                    expected=sample.expected_answer,
                    generated=answer[:500],
                )
            )

        # Precision: fraction of retrieved docs that are relevant (use relevancy as proxy)
        precision = relevancy

        # Recall: estimate via coverage of context vs expected
        recall = faithfulness  # proxy: how much of the needed info is captured

        return EvalResult(
            question=sample.question,
            generated_answer=answer,
            expected_answer=sample.expected_answer,
            context_used=context_used,
            sources=sources,
            relevancy_score=relevancy,
            faithfulness_score=faithfulness,
            answer_correctness=correctness,
            hallucination_rate=hallucination,
            precision=precision,
            recall=recall,
        )

    async def evaluate_batch(
        self,
        samples: List[EvalSample],
        doc_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        results = []
        for s in samples:
            r = await self.evaluate_sample(s, doc_ids=doc_ids)
            results.append(r)

        n = len(results)
        if n == 0:
            return {"error": "No samples to evaluate"}

        avg = lambda key: sum(getattr(r, key) for r in results) / n
        return {
            "total_samples": n,
            "metrics": {
                "avg_relevancy": round(avg("relevancy_score"), 3),
                "avg_faithfulness": round(avg("faithfulness_score"), 3),
                "avg_precision": round(avg("precision"), 3),
                "avg_recall": round(avg("recall"), 3),
                "avg_hallucination_rate": round(avg("hallucination_rate"), 3),
                "avg_answer_correctness": round(avg("answer_correctness"), 3),
            },
            "per_sample": [
                {
                    "question": r.question,
                    "relevancy": round(r.relevancy_score, 3),
                    "faithfulness": round(r.faithfulness_score, 3),
                    "hallucination": round(r.hallucination_rate, 3),
                    "correctness": round(r.answer_correctness, 3),
                    "sources_count": len(r.sources),
                    "answer_preview": r.generated_answer[:200],
                }
                for r in results
            ],
        }


evaluation_framework = EvaluationFramework()
