from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = Field(default=None, min_length=1, max_length=100)


class ConfirmRequest(BaseModel):
    confirmation_id: str = Field(min_length=1, max_length=100)
    approved: bool = True


class ToolTrace(BaseModel):
    name: str
    result: str


class ChatResponse(BaseModel):
    assistant: str = "SwiftPay"
    reply: str
    status: str = "completed"
    thread_id: str
    confirmation_id: str | None = None
    intent: str = "general"
    risk_level: str = "low"
    tool_trace: list[ToolTrace] = Field(default_factory=list)


class ConfirmResponse(BaseModel):
    message: str
    status: str
    action: str
    amount: float | None = None
    remaining_balance: float | None = None


class AuditLogEntry(BaseModel):
    id: int
    customer_id: str
    action: str
    risk_level: str
    status: str
    details: str
    created_at: str
