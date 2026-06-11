"""
Procurement Agent Tools: VectorSearch, WebSearch, ContractSummarizer, RiskAnalyzer.
"""
import json
import asyncio
import re
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from app.core.config import settings
from app.core.logging import get_logger
from app.core.llm import llm_client
from app.rag.vector_store import vector_store

logger = get_logger(__name__)


@dataclass
class ToolResult:
    tool_name: str
    success: bool
    result: Any
    error: Optional[str] = None


# ── Tool 1: Vector Search ──────────────────────────────────────────────────

async def vector_search_tool(query: str, k: int = 5, doc_ids: Optional[List[str]] = None) -> ToolResult:
    """Search the vector store for relevant procurement document chunks."""
    try:
        results = vector_store.search(query, k=k, doc_ids=doc_ids)
        output = []
        for r in results:
            output.append({
                "content": r.chunk.content[:500],
                "source": r.chunk.filename,
                "page": r.chunk.page_num,
                "score": round(r.score, 4),
                "doc_id": r.chunk.doc_id,
            })
        return ToolResult(tool_name="vector_search", success=True, result=output)
    except Exception as e:
        logger.error(f"VectorSearch error: {e}")
        return ToolResult(tool_name="vector_search", success=False, result=[], error=str(e))


# ── Tool 2: Web Search (DuckDuckGo, no API key) ────────────────────────────

async def web_search_tool(query: str, max_results: int = 5) -> ToolResult:
    """Search the web for procurement market intelligence."""
    if not settings.ENABLE_WEB_SEARCH:
        return ToolResult(tool_name="web_search", success=False, result=[], error="Web search disabled")
    try:
        import httpx
        # Use DuckDuckGo Lite (HTML scrape) or instant answers API
        url = "https://api.duckduckgo.com/"
        params = {"q": query, "format": "json", "no_html": 1, "skip_disambig": 1}
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(url, params=params)
            data = resp.json()

        results = []
        # Abstract
        if data.get("Abstract"):
            results.append({"title": data.get("Heading", ""), "snippet": data["Abstract"], "url": data.get("AbstractURL", "")})
        # Related topics
        for topic in data.get("RelatedTopics", [])[:max_results]:
            if isinstance(topic, dict) and topic.get("Text"):
                results.append({
                    "title": topic.get("Text", "")[:80],
                    "snippet": topic.get("Text", ""),
                    "url": topic.get("FirstURL", ""),
                })
            if len(results) >= max_results:
                break

        return ToolResult(tool_name="web_search", success=True, result=results)
    except Exception as e:
        logger.error(f"WebSearch error: {e}")
        return ToolResult(tool_name="web_search", success=False, result=[], error=str(e))


# ── Tool 3: Contract Summarizer ────────────────────────────────────────────

CONTRACT_SUMMARY_PROMPT = """You are a procurement contract analysis expert.
Analyze the following contract text and extract:
1. Parties involved
2. Contract value and payment terms
3. Key deliverables and timelines
4. Termination clauses
5. Penalty and SLA clauses
6. Renewal/extension terms
7. Key risks and concerns

Respond in structured JSON format."""

async def contract_summarizer_tool(text: str) -> ToolResult:
    """Summarize and extract key clauses from a contract document."""
    try:
        if len(text) > 4000:
            text = text[:4000] + "...[truncated]"
        response = await llm_client.complete(
            messages=[{"role": "user", "content": f"Contract text:\n\n{text}"}],
            system=CONTRACT_SUMMARY_PROMPT,
            max_tokens=1024,
        )
        # Try JSON parse
        try:
            clean = re.sub(r"```json|```", "", response).strip()
            return ToolResult(tool_name="contract_summarizer", success=True, result=json.loads(clean))
        except Exception:
            return ToolResult(tool_name="contract_summarizer", success=True, result={"summary": response})
    except Exception as e:
        logger.error(f"ContractSummarizer error: {e}")
        return ToolResult(tool_name="contract_summarizer", success=False, result={}, error=str(e))


# ── Tool 4: Risk Analyzer ──────────────────────────────────────────────────

RISK_ANALYSIS_PROMPT = """You are a procurement risk management expert.
Analyze the following procurement context and identify risks.
For each risk provide:
- risk_category (financial/compliance/supply_chain/legal/operational)
- description
- severity (low/medium/high/critical)
- mitigation_strategy
- probability (0.0-1.0)
- impact_score (1-10)

Respond ONLY with a valid JSON array of risk objects."""

async def risk_analyzer_tool(context: str, vendor_info: Optional[str] = None) -> ToolResult:
    """Analyze procurement risks from context and vendor information."""
    try:
        content = f"Procurement context:\n{context}"
        if vendor_info:
            content += f"\n\nVendor information:\n{vendor_info}"
        response = await llm_client.complete(
            messages=[{"role": "user", "content": content}],
            system=RISK_ANALYSIS_PROMPT,
            max_tokens=1024,
        )
        try:
            clean = re.sub(r"```json|```", "", response).strip()
            risks = json.loads(clean)
            # Compute overall risk score
            if risks:
                avg_impact = sum(r.get("impact_score", 5) for r in risks) / len(risks)
                critical_count = sum(1 for r in risks if r.get("severity") == "critical")
                overall = "CRITICAL" if critical_count > 0 else ("HIGH" if avg_impact > 7 else ("MEDIUM" if avg_impact > 4 else "LOW"))
            else:
                overall = "LOW"
            return ToolResult(tool_name="risk_analyzer", success=True, result={
                "risks": risks, "overall_risk_level": overall, "risk_count": len(risks)
            })
        except Exception:
            return ToolResult(tool_name="risk_analyzer", success=True, result={"raw_analysis": response})
    except Exception as e:
        logger.error(f"RiskAnalyzer error: {e}")
        return ToolResult(tool_name="risk_analyzer", success=False, result={}, error=str(e))


# ── Tool Registry ──────────────────────────────────────────────────────────

TOOL_REGISTRY = {
    "vector_search": {
        "fn": vector_search_tool,
        "description": "Search procurement documents by semantic similarity",
        "params": ["query", "k?", "doc_ids?"],
    },
    "web_search": {
        "fn": web_search_tool,
        "description": "Search the web for market intelligence and vendor information",
        "params": ["query", "max_results?"],
    },
    "contract_summarizer": {
        "fn": contract_summarizer_tool,
        "description": "Extract and summarize key clauses from contract text",
        "params": ["text"],
    },
    "risk_analyzer": {
        "fn": risk_analyzer_tool,
        "description": "Analyze procurement risks from context",
        "params": ["context", "vendor_info?"],
    },
}


async def execute_tool(tool_name: str, **kwargs) -> ToolResult:
    if tool_name not in TOOL_REGISTRY:
        return ToolResult(tool_name=tool_name, success=False, result=None, error=f"Unknown tool: {tool_name}")
    fn = TOOL_REGISTRY[tool_name]["fn"]
    return await fn(**kwargs)
