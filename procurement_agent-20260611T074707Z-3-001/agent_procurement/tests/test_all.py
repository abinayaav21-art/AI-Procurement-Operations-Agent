"""
Test suite for the AI Procurement Operations Agent.
Tests: document processing, vector store, memory, agent orchestration, API endpoints.
"""
import os
import sys
import asyncio
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set dummy env vars for tests
os.environ.setdefault("LLM_PROVIDER", "anthropic")
os.environ.setdefault("ANTHROPIC_API_KEY", "sk-test-dummy-key-for-testing")


class TestDocumentProcessor(unittest.IsolatedAsyncioTestCase):
    async def test_txt_extraction(self):
        from app.rag.document_processor import DocumentProcessor
        proc = DocumentProcessor()
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
            f.write("Procurement contract for office supplies. Vendor: ABC Corp. Value: $50,000. " * 20)
            tmp = f.name
        try:
            chunks = await proc.process(tmp, "doc-test-001")
            self.assertGreater(len(chunks), 0)
            self.assertEqual(chunks[0].doc_id, "doc-test-001")
            self.assertTrue(all(len(c.content) > 0 for c in chunks))
        finally:
            os.unlink(tmp)

    async def test_docx_extraction(self):
        from docx import Document as DocxDoc
        from app.rag.document_processor import DocumentProcessor
        proc = DocumentProcessor()
        with tempfile.NamedTemporaryFile(suffix='.docx', delete=False) as f:
            tmp = f.name
        doc = DocxDoc()
        doc.add_paragraph("This is a procurement document for testing purposes.")
        doc.add_paragraph("Vendor selection criteria: quality, price, delivery time.")
        doc.save(tmp)
        try:
            chunks = await proc.process(tmp, "doc-test-002")
            self.assertGreater(len(chunks), 0)
        finally:
            os.unlink(tmp)

    async def test_unsupported_file_raises(self):
        from app.rag.document_processor import DocumentProcessor
        from app.core.exceptions import DocumentProcessingError
        proc = DocumentProcessor()
        with self.assertRaises(DocumentProcessingError):
            await proc.process("/tmp/test.xyz", "doc-test-bad")

    def test_chunking(self):
        from app.rag.document_processor import DocumentProcessor
        proc = DocumentProcessor()
        text = "word " * 1000
        chunks = proc._chunk_text(text, 0)
        self.assertGreater(len(chunks), 1)
        # Check overlap
        self.assertTrue(len(chunks[0].split()) <= proc.chunk_size + 5)


class TestEmbeddingService(unittest.TestCase):
    def test_embed_returns_correct_shape(self):
        from app.rag.embeddings import embedding_service
        vecs = embedding_service.embed(["test procurement document", "another document"])
        self.assertEqual(vecs.shape[0], 2)
        self.assertEqual(vecs.shape[1], 384)

    def test_embed_single(self):
        from app.rag.embeddings import embedding_service
        vec = embedding_service.embed_single("procurement")
        self.assertEqual(vec.shape[0], 384)


class TestVectorStore(unittest.TestCase):
    def setUp(self):
        """Use temp directory for test index."""
        self.tmpdir = tempfile.mkdtemp()

    def test_faiss_add_and_search(self):
        import faiss
        import numpy as np
        from app.rag.document_processor import DocumentChunk
        from app.rag.embeddings import embedding_service

        # Direct FAISS test
        dim = 384
        index = faiss.IndexFlatIP(dim)
        texts = ["supplier evaluation criteria", "contract payment terms", "delivery schedule"]
        vecs = embedding_service.embed(texts).astype(np.float32)
        faiss.normalize_L2(vecs)
        index.add(vecs)
        query = embedding_service.embed(["payment terms"]).astype(np.float32)
        faiss.normalize_L2(query)
        scores, indices = index.search(query, 2)
        self.assertEqual(len(indices[0]), 2)
        # "contract payment terms" should rank highest
        self.assertIn(1, indices[0])


class TestMemoryManager(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import os
        os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///data/test_memory.db"
        from app.memory.manager import init_db, memory_manager
        self.memory = memory_manager
        await init_db()

    async def test_session_memory(self):
        self.memory.add_to_session("sess-1", "user", "What is the contract value?")
        self.memory.add_to_session("sess-1", "assistant", "The contract value is $50,000.")
        history = self.memory.get_session_history("sess-1")
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["role"], "user")

    async def test_clear_session(self):
        self.memory.add_to_session("sess-clear", "user", "test message")
        self.memory.clear_session("sess-clear")
        self.assertEqual(len(self.memory.get_session_history("sess-clear")), 0)

    async def test_save_and_get_messages(self):
        await self.memory.save_message("sess-db", "user", "Hello")
        await self.memory.save_message("sess-db", "assistant", "Hi there!")
        msgs = await self.memory.get_session_messages("sess-db")
        self.assertGreaterEqual(len(msgs), 2)

    async def test_long_term_memory(self):
        await self.memory.store_long_term("vendor:abc", {"name": "ABC Corp", "score": 85})
        val = await self.memory.get_long_term("vendor:abc")
        self.assertEqual(val["name"], "ABC Corp")


class TestTools(unittest.IsolatedAsyncioTestCase):
    async def test_vector_search_empty(self):
        from app.tools.tools import vector_search_tool
        result = await vector_search_tool("non-existent query xyz abc", k=3)
        self.assertEqual(result.tool_name, "vector_search")
        # Should succeed even with no results
        self.assertTrue(result.success)

    async def test_risk_analyzer(self):
        from app.tools.tools import risk_analyzer_tool
        with patch("app.tools.tools.llm_client") as mock_llm:
            mock_llm.complete = AsyncMock(return_value='[{"risk_category": "financial", "description": "High cost", "severity": "high", "mitigation_strategy": "Negotiate", "probability": 0.7, "impact_score": 8}]')
            result = await risk_analyzer_tool("Single vendor dependency for critical components")
            self.assertEqual(result.tool_name, "risk_analyzer")
            self.assertTrue(result.success)
            self.assertIn("risks", result.result)
            self.assertEqual(result.result["overall_risk_level"], "HIGH")

    async def test_contract_summarizer(self):
        from app.tools.tools import contract_summarizer_tool
        with patch("app.tools.tools.llm_client") as mock_llm:
            mock_llm.complete = AsyncMock(return_value='{"parties": ["CompanyA", "VendorB"], "contract_value": "$100,000"}')
            result = await contract_summarizer_tool("This agreement is between CompanyA and VendorB for $100,000.")
            self.assertTrue(result.success)

    async def test_execute_unknown_tool(self):
        from app.tools.tools import execute_tool
        result = await execute_tool("nonexistent_tool", query="test")
        self.assertFalse(result.success)
        self.assertIn("Unknown tool", result.error)


class TestAgentOrchestration(unittest.IsolatedAsyncioTestCase):
    async def test_orchestrator_plan(self):
        from app.agents.orchestrator import OrchestratorAgent
        orch = OrchestratorAgent()
        with patch("app.agents.orchestrator.llm_client") as mock_llm:
            mock_llm.complete = AsyncMock(return_value='{"plan": [{"agent": "DocumentAgent", "subtask": "test", "reason": "need docs"}], "strategy": "document lookup"}')
            plan = await orch.plan("What are the contract terms?")
            self.assertIn("plan", plan)
            self.assertGreater(len(plan["plan"]), 0)

    async def test_document_agent(self):
        from app.agents.orchestrator import DocumentAgent
        agent = DocumentAgent()
        with patch("app.agents.orchestrator.rag_engine") as mock_rag:
            mock_rag.query = AsyncMock(return_value={
                "answer": "The contract value is $50,000.",
                "sources": [{"filename": "contract.pdf", "page": 1, "score": 0.9, "doc_id": "doc1"}],
                "context_used": ["contract text"],
            })
            result = await agent.run("What is the contract value?")
            self.assertEqual(result.agent_name, "DocumentAgent")
            self.assertTrue(result.success)
            self.assertIn("$50,000", result.final_answer)

    async def test_decision_agent(self):
        from app.agents.orchestrator import DecisionAgent
        agent = DecisionAgent()
        with patch("app.agents.orchestrator.llm_client") as mock_llm, \
             patch("app.agents.orchestrator.execute_tool") as mock_tool:
            mock_llm.complete = AsyncMock(return_value="1. EXECUTIVE SUMMARY\nApprove vendor ABC. 2. KEY FINDINGS\nGood pricing.")
            from app.tools.tools import ToolResult
            mock_tool.return_value = ToolResult("risk_analyzer", True, {"overall_risk_level": "LOW", "risks": []})
            result = await agent.run("Should we approve vendor ABC?", doc_findings="Good docs", research_findings="Positive reviews")
            self.assertTrue(result.success)
            self.assertIn("EXECUTIVE SUMMARY", result.final_answer)


class TestAPI(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from httpx import AsyncClient, ASGITransport
        from app.main import app
        self.client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_root_endpoint(self):
        resp = await self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("name", data)

    async def test_health_endpoint(self):
        resp = await self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "healthy")

    async def test_list_documents_empty(self):
        resp = await self.client.get("/documents/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("documents", resp.json())

    async def test_list_tools(self):
        resp = await self.client.get("/agent/tools")
        self.assertEqual(resp.status_code, 200)
        tools = resp.json()["tools"]
        names = [t["name"] for t in tools]
        self.assertIn("vector_search", names)
        self.assertIn("risk_analyzer", names)

    async def test_upload_invalid_file_type(self):
        resp = await self.client.post(
            "/documents/upload",
            files={"file": ("test.xyz", b"content", "application/octet-stream")},
        )
        self.assertEqual(resp.status_code, 400)

    async def test_upload_txt_document(self):
        content = b"Procurement contract terms and conditions. Vendor: TestCorp. Value: $25,000." * 10
        resp = await self.client.post(
            "/documents/upload",
            files={"file": ("test_contract.txt", content, "text/plain")},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("doc_id", data)
        self.assertGreater(data["chunk_count"], 0)
        return data["doc_id"]

    async def test_chat_endpoint(self):
        with patch("app.api.chat.rag_engine") as mock_rag:
            mock_rag.query = AsyncMock(return_value={
                "answer": "Based on documents, the contract value is $25,000.",
                "sources": [{"filename": "test.pdf", "page": 1, "score": 0.9, "doc_id": "doc1"}],
                "context_used": [],
            })
            resp = await self.client.post("/chat/", json={
                "message": "What is the contract value?",
                "session_id": "test-session",
            })
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertIn("answer", data)
            self.assertIn("sources", data)

    async def test_agent_endpoint(self):
        with patch("app.api.agent.orchestrator") as mock_orch:
            mock_orch.run = AsyncMock(return_value={
                "task": "Analyze vendor risk",
                "plan": {"strategy": "doc + research", "plan": []},
                "agent_results": {},
                "steps": [{"type": "thought", "content": "Analyzing...", "tool": None}],
                "final_answer": "Vendor risk is LOW based on analysis.",
                "success": True,
            })
            resp = await self.client.post("/agent/run", json={
                "task": "Analyze vendor risk for ABC Corp",
                "session_id": "test-agent",
            })
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertTrue(data["success"])

    async def test_evaluate_endpoint(self):
        with patch("app.api.evaluation.evaluation_framework") as mock_eval:
            mock_eval.evaluate_batch = AsyncMock(return_value={
                "total_samples": 1,
                "metrics": {
                    "avg_relevancy": 0.85, "avg_faithfulness": 0.90,
                    "avg_precision": 0.85, "avg_recall": 0.80,
                    "avg_hallucination_rate": 0.10, "avg_answer_correctness": 0.88,
                },
                "per_sample": [{"question": "test?", "relevancy": 0.85, "faithfulness": 0.90,
                                "hallucination": 0.10, "correctness": 0.88,
                                "sources_count": 2, "answer_preview": "Based on docs..."}],
            })
            resp = await self.client.post("/evaluate/", json={
                "samples": [{"question": "What are the payment terms?", "expected_answer": "Net 30 days"}]
            })
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertIn("metrics", data)
            self.assertAlmostEqual(data["metrics"]["avg_relevancy"], 0.85)

    async def test_get_document_not_found(self):
        resp = await self.client.get("/documents/nonexistent-id")
        self.assertEqual(resp.status_code, 404)


def run_tests():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestDocumentProcessor))
    suite.addTests(loader.loadTestsFromTestCase(TestEmbeddingService))
    suite.addTests(loader.loadTestsFromTestCase(TestVectorStore))
    suite.addTests(loader.loadTestsFromTestCase(TestMemoryManager))
    suite.addTests(loader.loadTestsFromTestCase(TestTools))
    suite.addTests(loader.loadTestsFromTestCase(TestAgentOrchestration))
    suite.addTests(loader.loadTestsFromTestCase(TestAPI))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    exit(run_tests())
