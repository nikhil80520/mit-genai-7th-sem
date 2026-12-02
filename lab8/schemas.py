from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    confirm_destructive_action: bool = False


class ToolTrace(BaseModel):
    name: str
    result: str


class ChatResponse(BaseModel):
    reply: str
    tool_trace: list[ToolTrace] = Field(default_factory=list)


class OrderResponse(BaseModel):
    order_id: str
    status: str


class ActionResponse(BaseModel):
    message: str
