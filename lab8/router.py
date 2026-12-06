import os
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from langchain_core.messages import HumanMessage
from langgraph.types import Command, Overwrite

from lab8 import graph as graph_module
from lab8 import service
from lab8.schemas import (
    AuditLogEntry,
    ChatRequest,
    ChatResponse,
    ConfirmRequest,
    ConfirmResponse,
    ToolTrace,
)

router = APIRouter()


class _ResumeOnlyModel:
    """Placeholder model used when resuming a paused graph without LLM calls."""

    def bind_tools(self, _tools):
        return self


def current_customer(
    request: Request,
    x_customer_id: Annotated[str | None, Header()] = None,
) -> str:
    if not x_customer_id or not service.customer_exists(
        request.app.state.db_path, x_customer_id
    ):
        raise HTTPException(
            status_code=401,
            detail="Valid customer authentication (X-Customer-ID) is required.",
        )
    return x_customer_id


@router.get("/")
@router.get("/health")
def health() -> dict[str, str]:
    return {
        "application": "SwiftPay",
        "status": "running",
        "description": "LangGraph AI Banking Assistant Demo",
    }


@router.get("/balance")
def get_balance(
    request: Request,
    customer_id: Annotated[str, Depends(current_customer)],
) -> dict:
    return service.get_balance(request.app.state.db_path, customer_id)


@router.get("/audit", response_model=list[AuditLogEntry])
def get_audit_logs(
    request: Request,
    customer_id: Annotated[str, Depends(current_customer)],
) -> list[AuditLogEntry]:
    rows = service.list_audit_logs(request.app.state.db_path, customer_id)
    return [AuditLogEntry(**row) for row in rows]


@router.post("/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    request: Request,
    customer_id: Annotated[str, Depends(current_customer)],
) -> ChatResponse:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY is not configured.")

    model = graph_module.create_chat_model(
        api_key=api_key,
        model_name=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
    )
    compiled_graph = graph_module.build_swiftpay_graph(
        db_path=request.app.state.db_path,
        model=model,
        checkpointer=request.app.state.checkpointer,
    )

    thread_id = body.thread_id or str(uuid.uuid4())
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 12,
    }
    initial_state = {
        "messages": [HumanMessage(content=body.message)],
        "customer_id": customer_id,
        "thread_id": thread_id,
        "guardrail_blocked": False,
        "block_reason": "",
        "step_count": 0,
        "pending_confirmation_id": None,
        "pending_action_summary": None,
        "approval_status": None,
        "confirmation_result": None,
        "tool_trace": Overwrite([]),
        "final_reply": "",
    }

    result = await compiled_graph.ainvoke(initial_state, config=config)
    traces = [ToolTrace(**item) for item in result.get("tool_trace", [])]

    if result.get("__interrupt__"):
        confirmation_id = result.get("pending_confirmation_id")
        summary = result.get("pending_action_summary") or {}
        reply = (
            f"{summary.get('message', 'Action requires confirmation.')} "
            f"Please confirm via POST /confirm using confirmation_id: {confirmation_id}"
        )
        return ChatResponse(
            reply=reply,
            status="awaiting_confirmation",
            thread_id=thread_id,
            confirmation_id=confirmation_id,
            intent=result.get("intent", "general"),
            risk_level=result.get("risk_level", "high"),
            tool_trace=traces,
        )

    status = "blocked" if result.get("guardrail_blocked") else "completed"
    return ChatResponse(
        reply=result.get("final_reply") or "I couldn't generate a response.",
        status=status,
        thread_id=thread_id,
        intent=result.get("intent", "general"),
        risk_level=result.get("risk_level", "low"),
        tool_trace=traces,
    )


@router.post("/confirm", response_model=ConfirmResponse)
async def confirm_action(
    body: ConfirmRequest,
    request: Request,
    customer_id: Annotated[str, Depends(current_customer)],
) -> ConfirmResponse:
    db_path = request.app.state.db_path
    pending = service.get_pending_action(db_path, body.confirmation_id)
    if pending is None:
        raise HTTPException(status_code=404, detail="Request not found")
    if pending["customer_id"] != customer_id:
        raise HTTPException(status_code=403, detail="Not your request")
    if pending["status"] != "pending":
        raise HTTPException(status_code=409, detail="Request already processed")

    compiled_graph = graph_module.build_swiftpay_graph(
        db_path=db_path,
        model=_ResumeOnlyModel(),
        checkpointer=request.app.state.checkpointer,
    )
    config = {"configurable": {"thread_id": pending["thread_id"]}}
    snapshot = compiled_graph.get_state(config)

    if snapshot and snapshot.next:
        resumed = await compiled_graph.ainvoke(
            Command(resume={"approved": body.approved}),
            config=config,
        )
        outcome = resumed.get("confirmation_result") or {}
        if "detail" in outcome:
            raise HTTPException(status_code=400, detail=outcome["detail"])
        return ConfirmResponse(**outcome)

    status_code, outcome = service.execute_confirmed_action(
        db_path,
        body.confirmation_id,
        customer_id,
        approved=body.approved,
    )
    if status_code != 200:
        raise HTTPException(status_code=status_code, detail=outcome["detail"])
    return ConfirmResponse(**outcome)
