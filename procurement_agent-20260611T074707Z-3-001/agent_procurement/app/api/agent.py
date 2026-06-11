"""
/agent/run endpoint: multi-agent workflow with observability and streaming.
"""
import json
import asyncio
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from app.core.logging import get_logger
from app.api.schemas import AgentRunRequest, AgentRunResponse, AgentStep
from app.agents.orchestrator import orchestrator

logger = get_logger(__name__)
router = APIRouter(prefix="/agent", tags=["Agent"])


@router.post("/run", response_model=AgentRunResponse)
async def run_agent(request: AgentRunRequest):
    """Run the multi-agent procurement workflow (Thought→Action→Observation→Result)."""
    if request.stream:
        return await _stream_agent(request)
    try:
        result = await orchestrator.run(
            task=request.task,
            doc_ids=request.doc_ids,
            session_id=request.session_id,
            require_approval=request.require_approval,
        )
        return AgentRunResponse(
            task=result["task"],
            plan=result["plan"],
            agent_results=result["agent_results"],
            steps=[AgentStep(**s) for s in result["steps"]],
            final_answer=result["final_answer"],
            success=result["success"],
        )
    except Exception as e:
        logger.error(f"Agent error: {e}", exc_info=True)
        raise HTTPException(500, f"Agent error: {str(e)}")


async def _stream_agent(request: AgentRunRequest):
    """Stream agent execution with Thought/Action/Observation/Result events."""
    async def generate():
        try:
            yield f"data: {json.dumps({'event': 'start', 'task': request.task})}\n\n"
            yield f"data: {json.dumps({'event': 'planning', 'message': 'Generating execution plan...'})}\n\n"

            plan = await orchestrator.plan(request.task)
            yield f"data: {json.dumps({'event': 'plan', 'data': plan})}\n\n"

            yield f"data: {json.dumps({'event': 'executing', 'message': 'Executing agent workflow...'})}\n\n"

            result = await orchestrator.run(
                task=request.task,
                doc_ids=request.doc_ids,
                session_id=request.session_id,
                require_approval=request.require_approval,
            )

            # Stream steps
            for step in result["steps"]:
                yield f"data: {json.dumps({'event': 'step', 'data': step})}\n\n"
                await asyncio.sleep(0.05)  # Small delay for UX

            yield f"data: {json.dumps({'event': 'result', 'data': {'answer': result['final_answer'], 'success': result['success']}})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'event': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.post("/approve/{task_id}")
async def approve_task(task_id: str, approved: bool = True):
    """Human approval gate for agent workflow steps."""
    # In production this would signal an asyncio.Event or queue
    return {
        "task_id": task_id,
        "approved": approved,
        "message": f"Task {'approved' if approved else 'rejected'}. Agent will {'continue' if approved else 'stop'}.",
    }


@router.get("/tools")
async def list_tools():
    """List available agent tools."""
    from app.tools.tools import TOOL_REGISTRY
    return {
        "tools": [
            {"name": k, "description": v["description"], "params": v["params"]}
            for k, v in TOOL_REGISTRY.items()
        ]
    }
