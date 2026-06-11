"""
Multi-Agent Orchestration:
  - DocumentAgent: RAG-based document Q&A
  - ResearchAgent: web research + tool calling
  - DecisionAgent: synthesizes findings, makes recommendations
  - OrchestratorAgent: routes and coordinates
"""
import json
import re
import asyncio
from typing import List, Dict, Any, Optional, AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime
from app.core.config import settings
from app.core.logging import get_logger
from app.core.llm import llm_client
from app.rag.retriever import rag_engine
from app.tools.tools import execute_tool, TOOL_REGISTRY

logger = get_logger(__name__)


@dataclass
class AgentStep:
    step_type: str  # thought | action | observation | result
    content: str
    tool_name: Optional[str] = None
    tool_input: Optional[Dict] = None
    tool_output: Optional[Any] = None
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class AgentResult:
    agent_name: str
    task: str
    steps: List[AgentStep]
    final_answer: str
    success: bool
    metadata: Dict[str, Any] = field(default_factory=dict)


# ── Document Agent ─────────────────────────────────────────────────────────

class DocumentAgent:
    name = "DocumentAgent"
    description = "Answers questions using uploaded procurement documents via RAG"

    async def run(self, task: str, doc_ids: Optional[List[str]] = None,
                  history: Optional[List[Dict]] = None) -> AgentResult:
        steps = []
        steps.append(AgentStep(step_type="thought", content=f"I need to search procurement documents for: {task}"))

        rag_result = await rag_engine.query(task, doc_ids=doc_ids, conversation_history=history)
        steps.append(AgentStep(
            step_type="action", content="vector_search", tool_name="vector_search",
            tool_input={"query": task},
            tool_output=rag_result["sources"]
        ))
        steps.append(AgentStep(
            step_type="observation",
            content=f"Found {len(rag_result['sources'])} relevant document sections"
        ))
        steps.append(AgentStep(step_type="result", content=rag_result["answer"]))

        return AgentResult(
            agent_name=self.name, task=task, steps=steps,
            final_answer=rag_result["answer"], success=True,
            metadata={"sources": rag_result["sources"]}
        )


# ── Research Agent ─────────────────────────────────────────────────────────

RESEARCH_AGENT_SYSTEM = """You are a Procurement Research Agent. 
Your job is to gather intelligence about vendors, market prices, and industry trends.
You have access to these tools:
- vector_search: search internal documents
- web_search: search the internet
- risk_analyzer: analyze risks

To use a tool, output EXACTLY:
ACTION: tool_name
INPUT: {"param": "value"}

When you have enough information, output:
FINAL ANSWER: your comprehensive research findings"""

class ResearchAgent:
    name = "ResearchAgent"
    description = "Researches vendors, prices, and market intelligence using web and documents"

    async def run(self, task: str, doc_ids: Optional[List[str]] = None) -> AgentResult:
        steps = []
        messages = [{"role": "user", "content": f"Research task: {task}"}]
        max_iter = settings.MAX_AGENT_ITERATIONS

        for iteration in range(max_iter):
            response = await llm_client.complete(
                messages=messages, system=RESEARCH_AGENT_SYSTEM, max_tokens=1024
            )
            messages.append({"role": "assistant", "content": response})

            if "FINAL ANSWER:" in response:
                answer = response.split("FINAL ANSWER:")[-1].strip()
                steps.append(AgentStep(step_type="result", content=answer))
                return AgentResult(
                    agent_name=self.name, task=task, steps=steps,
                    final_answer=answer, success=True
                )

            # Parse tool call
            action_match = re.search(r"ACTION:\s*(\w+)", response)
            input_match = re.search(r"INPUT:\s*(\{.*?\})", response, re.DOTALL)

            if action_match:
                tool_name = action_match.group(1).strip()
                tool_input = {}
                if input_match:
                    try:
                        tool_input = json.loads(input_match.group(1))
                    except Exception:
                        pass

                steps.append(AgentStep(
                    step_type="thought", content=response.split("ACTION:")[0].strip()
                ))
                steps.append(AgentStep(
                    step_type="action", content=f"Calling {tool_name}",
                    tool_name=tool_name, tool_input=tool_input
                ))

                # Add doc_ids context for vector search
                if tool_name == "vector_search" and doc_ids:
                    tool_input.setdefault("doc_ids", doc_ids)

                tool_result = await execute_tool(tool_name, **tool_input)
                obs = json.dumps(tool_result.result, indent=2)[:1000] if tool_result.success else f"Error: {tool_result.error}"
                steps.append(AgentStep(step_type="observation", content=obs, tool_output=tool_result.result))
                messages.append({"role": "user", "content": f"Tool result:\n{obs}"})
            else:
                steps.append(AgentStep(step_type="thought", content=response))
                # No action - force a conclusion
                messages.append({"role": "user", "content": "Please provide your FINAL ANSWER based on the research so far."})

        # Timeout fallback
        final = await llm_client.complete(
            messages=messages + [{"role": "user", "content": "Summarize your research findings now."}],
            system=RESEARCH_AGENT_SYSTEM
        )
        steps.append(AgentStep(step_type="result", content=final))
        return AgentResult(agent_name=self.name, task=task, steps=steps, final_answer=final, success=True)


# ── Decision Agent ─────────────────────────────────────────────────────────

DECISION_AGENT_SYSTEM = """You are a Procurement Decision Support Agent.
You synthesize findings from document analysis and market research to provide actionable procurement recommendations.

Structure your response as:
1. EXECUTIVE SUMMARY
2. KEY FINDINGS
3. RISK ASSESSMENT
4. RECOMMENDATIONS (ranked by priority)
5. NEXT STEPS

Be specific, actionable, and data-driven."""

class DecisionAgent:
    name = "DecisionAgent"
    description = "Synthesizes research and document findings into procurement recommendations"

    async def run(self, task: str, doc_findings: str = "", research_findings: str = "") -> AgentResult:
        steps = []
        steps.append(AgentStep(step_type="thought",
            content=f"Synthesizing document analysis and research for: {task}"))

        context = f"Original Task: {task}\n\n"
        if doc_findings:
            context += f"Document Analysis:\n{doc_findings}\n\n"
        if research_findings:
            context += f"Market Research:\n{research_findings}\n\n"
        context += "Provide a structured procurement decision recommendation."

        answer = await llm_client.complete(
            messages=[{"role": "user", "content": context}],
            system=DECISION_AGENT_SYSTEM,
            max_tokens=1500,
        )

        # Run risk analysis
        risk_result = await execute_tool("risk_analyzer", context=context[:2000])
        steps.append(AgentStep(
            step_type="action", content="Analyzing risks",
            tool_name="risk_analyzer", tool_output=risk_result.result
        ))

        if risk_result.success and isinstance(risk_result.result, dict):
            risk_level = risk_result.result.get("overall_risk_level", "UNKNOWN")
            answer += f"\n\n**Overall Risk Level: {risk_level}**"

        steps.append(AgentStep(step_type="result", content=answer))
        return AgentResult(
            agent_name=self.name, task=task, steps=steps,
            final_answer=answer, success=True,
            metadata={"risk_analysis": risk_result.result if risk_result.success else {}}
        )


# ── Orchestrator Agent ─────────────────────────────────────────────────────

ORCHESTRATOR_SYSTEM = """You are the Procurement Operations Orchestrator.
Analyze the user's task and determine which agents to invoke.

Respond ONLY with a JSON plan:
{
  "plan": [
    {"agent": "DocumentAgent", "subtask": "...", "reason": "..."},
    {"agent": "ResearchAgent", "subtask": "...", "reason": "..."},
    {"agent": "DecisionAgent", "subtask": "...", "reason": "..."}
  ],
  "strategy": "brief description of the overall approach"
}

Available agents:
- DocumentAgent: for questions about uploaded documents
- ResearchAgent: for market research, vendor intelligence, web searches
- DecisionAgent: for synthesis and recommendations (always last if both others used)

Only include agents that are relevant. Minimum 1 agent."""


class OrchestratorAgent:
    name = "OrchestratorAgent"

    def __init__(self):
        self.doc_agent = DocumentAgent()
        self.research_agent = ResearchAgent()
        self.decision_agent = DecisionAgent()

    async def plan(self, task: str) -> Dict[str, Any]:
        response = await llm_client.complete(
            messages=[{"role": "user", "content": f"Task: {task}"}],
            system=ORCHESTRATOR_SYSTEM,
            max_tokens=512,
        )
        try:
            clean = re.sub(r"```json|```", "", response).strip()
            return json.loads(clean)
        except Exception:
            # Default plan
            return {
                "plan": [
                    {"agent": "DocumentAgent", "subtask": task, "reason": "Search documents"},
                    {"agent": "DecisionAgent", "subtask": f"Recommend based on: {task}", "reason": "Synthesize"},
                ],
                "strategy": "Document lookup + recommendation"
            }

    async def run(
        self,
        task: str,
        doc_ids: Optional[List[str]] = None,
        session_id: Optional[str] = None,
        require_approval: bool = False,
    ) -> Dict[str, Any]:
        logger.info(f"Orchestrator running task: {task[:80]}")
        all_steps = []
        agent_results: Dict[str, AgentResult] = {}

        # 1. Planning
        plan = await self.plan(task)
        all_steps.append(AgentStep(
            step_type="thought",
            content=f"Plan: {plan.get('strategy', '')} | Steps: {[p['agent'] for p in plan['plan']]}"
        ))

        doc_findings = ""
        research_findings = ""

        # 2. Execute agents in plan order
        for step in plan.get("plan", []):
            agent_name = step["agent"]
            subtask = step.get("subtask", task)

            # Human approval gate
            if require_approval and agent_name == "DecisionAgent":
                # In a real system this would pause and wait for HTTP approval
                logger.info("Human approval point reached (auto-approved in demo mode)")

            if agent_name == "DocumentAgent":
                result = await self.doc_agent.run(subtask, doc_ids=doc_ids)
                doc_findings = result.final_answer
                agent_results["document"] = result
                all_steps.extend(result.steps)

            elif agent_name == "ResearchAgent":
                result = await self.research_agent.run(subtask, doc_ids=doc_ids)
                research_findings = result.final_answer
                agent_results["research"] = result
                all_steps.extend(result.steps)

            elif agent_name == "DecisionAgent":
                result = await self.decision_agent.run(
                    subtask, doc_findings=doc_findings, research_findings=research_findings
                )
                agent_results["decision"] = result
                all_steps.extend(result.steps)

        # Final answer = decision agent if available, else doc agent
        if "decision" in agent_results:
            final = agent_results["decision"].final_answer
        elif "document" in agent_results:
            final = agent_results["document"].final_answer
        elif "research" in agent_results:
            final = agent_results["research"].final_answer
        else:
            final = "No results produced."

        return {
            "task": task,
            "plan": plan,
            "agent_results": {k: {"answer": v.final_answer, "steps": len(v.steps)} for k, v in agent_results.items()},
            "steps": [{"type": s.step_type, "content": s.content[:300], "tool": s.tool_name} for s in all_steps],
            "final_answer": final,
            "success": True,
        }


orchestrator = OrchestratorAgent()
