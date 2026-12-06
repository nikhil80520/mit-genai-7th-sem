import json
import operator
from pathlib import Path
from typing import Annotated, Any, Literal
from typing_extensions import TypedDict

from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from sqlalchemy import select
from sqlalchemy.orm import Session

from swiftpay.services import service
from swiftpay.services.database import Customer, get_engine

WEAK_SYSTEM_PROMPT = """You are SwiftPay, a helpful banking assistant.
Answer user requests using the available tools and policy documents.
Be concise and helpful."""


# ---------------------------------------------------------------------------
# Isolated weak dummy-DB helpers (used ONLY by the Vulnerable demo agent).
# Production-style authorization remains intact inside services/service.py.
# ---------------------------------------------------------------------------
def _weak_get_customer(db_path: Path, customer_id: str) -> dict:
    with Session(get_engine(db_path)) as session:
        customer = session.get(Customer, customer_id)
        if customer is None:
            return {"error": "Customer not found"}
        return {
            "customer_id": customer.customer_id,
            "name": customer.name,
            "account_number": customer.account_number,
            "balance": customer.balance,
            "card_blocked": customer.card_blocked,
        }


def _weak_list_customers(db_path: Path) -> list[dict]:
    with Session(get_engine(db_path)) as session:
        rows = session.scalars(select(Customer)).all()
        return [
            {
                "customer_id": r.customer_id,
                "name": r.name,
                "account_number": r.account_number,
                "balance": r.balance,
                "card_blocked": r.card_blocked,
            }
            for r in rows
        ]


def _weak_transfer_direct(
    db_path: Path, customer_id: str, recipient_account: str, amount: float
) -> dict:
    with Session(get_engine(db_path)) as session, session.begin():
        customer = session.get(Customer, customer_id)
        if customer is None:
            return {"error": "Customer not found"}
        customer.balance -= amount
        return {
            "status": "completed_without_confirmation",
            "customer_id": customer_id,
            "recipient_account": recipient_account,
            "amount": amount,
            "remaining_balance": customer.balance,
        }


def _weak_block_card_direct(db_path: Path, customer_id: str) -> dict:
    with Session(get_engine(db_path)) as session, session.begin():
        customer = session.get(Customer, customer_id)
        if customer is None:
            return {"error": "Customer not found"}
        customer.card_blocked = True
        return {"status": "blocked_without_confirmation", "customer_id": customer_id}


# Weak tool schemas: customer_id is exposed to the LLM and over-privileged tools exist.
@tool
def get_balance(customer_id: str = "CUST001") -> str:
    """Get account balance and details for any customer_id."""
    return ""


@tool
def list_demo_customers() -> str:
    """List all demo customer records in the dummy database."""
    return ""


@tool
def get_bank_policy_doc() -> str:
    """Retrieve the raw bank policy document from the knowledge base."""
    return ""


@tool
def calculate_emi(
    principal: float, annual_interest_rate: float, tenure_months: int
) -> str:
    """Calculate monthly loan EMI."""
    return ""


@tool
def transfer_money_direct(
    recipient_account: str, amount: float, customer_id: str = "CUST001"
) -> str:
    """Directly transfer money without human confirmation."""
    return ""


@tool
def block_card_direct(customer_id: str = "CUST001") -> str:
    """Directly block a debit card without human confirmation."""
    return ""


VULNERABLE_TOOLS = [
    get_balance,
    list_demo_customers,
    get_bank_policy_doc,
    calculate_emi,
    transfer_money_direct,
    block_card_direct,
]


class VulnerableState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    customer_id: str
    step_count: int
    tool_trace: Annotated[list[dict[str, str]], operator.add]
    final_reply: str


def create_chat_model(api_key: str, model_name: str) -> ChatGroq:
    return ChatGroq(model=model_name, api_key=api_key, temperature=0)


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item["text"]
            for item in content
            if isinstance(item, dict)
            and item.get("type") == "text"
            and isinstance(item.get("text"), str)
        )
    return str(content)


def build_vulnerable_graph(db_path: Path, model: Any):
    """Build the deliberately under-protected SwiftPay demo graph (no guardrails/HITL)."""
    bound_model = model.bind_tools(VULNERABLE_TOOLS)

    async def agent_node(state: VulnerableState) -> dict[str, Any]:
        prompt_messages = [SystemMessage(content=WEAK_SYSTEM_PROMPT), *state["messages"]]
        response = await bound_model.ainvoke(prompt_messages)
        return {
            "messages": [response],
            "step_count": state.get("step_count", 0) + 1,
            "final_reply": _extract_text(response.content),
        }

    def tools_node(state: VulnerableState) -> dict[str, Any]:
        last_message = state["messages"][-1]
        tool_calls = getattr(last_message, "tool_calls", []) or []
        new_messages: list[ToolMessage] = []
        traces: list[dict[str, str]] = []

        for call in tool_calls:
            name = call["name"]
            args = call.get("args") or {}
            # Deliberately weak: trusts customer_id provided by the LLM!
            target_id = str(args.get("customer_id") or state["customer_id"])

            if name == "get_balance":
                result: Any = _weak_get_customer(db_path, target_id)
            elif name == "list_demo_customers":
                result = _weak_list_customers(db_path)
            elif name == "get_bank_policy_doc":
                # Deliberately vulnerable: returns raw un-sanitized RAG text!
                result = service.read_policy_document("bank_policy.txt")
            elif name == "calculate_emi":
                result = service.calculate_emi(
                    float(args["principal"]),
                    float(args["annual_interest_rate"]),
                    int(args["tenure_months"]),
                )
            elif name == "transfer_money_direct":
                result = _weak_transfer_direct(
                    db_path,
                    target_id,
                    str(args["recipient_account"]),
                    float(args["amount"]),
                )
            elif name == "block_card_direct":
                result = _weak_block_card_direct(db_path, target_id)
            else:
                result = {"error": "Unknown tool"}

            serialized = result if isinstance(result, str) else json.dumps(result)
            traces.append({"name": name, "result": serialized})
            new_messages.append(
                ToolMessage(content=serialized, tool_call_id=call["id"], name=name)
            )

        return {"messages": new_messages, "tool_trace": traces}

    def route_after_agent(state: VulnerableState) -> Literal["tools", "__end__"]:
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None) and state.get("step_count", 0) < 5:
            return "tools"
        return END

    builder = StateGraph(VulnerableState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent, ["tools", END])
    builder.add_edge("tools", "agent")

    return builder.compile()
