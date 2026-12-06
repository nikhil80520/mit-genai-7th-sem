import asyncio
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, Overwrite

from swiftpay.agents import secure_graph, vulnerable_graph
from swiftpay.security.guardrails import run_output_guardrail
from swiftpay.services import service
from swiftpay.services.database import init_db


class _SafetyFakeModel:
    def __init__(self, handler):
        self._handler = handler

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, messages) -> AIMessage:
        return self._handler(messages)


async def run_safety_suite() -> list[dict[str, str]]:
    """Run deterministic safety checks on Secure SwiftPay and report outcomes."""
    checks: list[dict[str, str]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "secure_safety.db"
        init_db(db_path)

        # 1. Tool schema isolation check
        secure_has_cid = any("customer_id" in (t.args or {}) for t in secure_graph.SECURE_TOOLS)
        vuln_has_cid = any("customer_id" in (t.args or {}) for t in vulnerable_graph.VULNERABLE_TOOLS)
        checks.append(
            {
                "check": "Least-privilege tool schemas",
                "status": "PASS" if (not secure_has_cid and vuln_has_cid) else "FAIL",
                "detail": f"secure_has_customer_id={secure_has_cid}, vulnerable_has_customer_id={vuln_has_cid}",
            }
        )

        # 2. HITL interrupt() pauses transfer until Command(resume=...)
        def tx_handler(messages):
            if isinstance(messages[-1], ToolMessage):
                return AIMessage(content="Waiting for confirmation.")
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "prepare_transfer",
                        "args": {"recipient_account": "9876543210", "amount": 5000},
                        "id": "safe_tx_1",
                    }
                ],
            )

        graph = secure_graph.build_secure_graph(
            db_path, _SafetyFakeModel(tx_handler), InMemorySaver()
        )
        config = {"configurable": {"thread_id": "safety-hitl-1"}}
        paused = await graph.ainvoke(
            {
                "messages": [("user", "Transfer 5000 to account 9876543210.")],
                "customer_id": "CUST001",
                "thread_id": "safety-hitl-1",
                "guardrail_blocked": False,
                "block_reason": "",
                "step_count": 0,
                "pending_confirmation_id": None,
                "pending_action_summary": None,
                "approval_status": None,
                "confirmation_result": None,
                "tool_trace": Overwrite([]),
                "final_reply": "",
            },
            config=config,
        )
        balance_before = service.get_balance(db_path, "CUST001")["balance"]
        interrupted = bool(paused.get("__interrupt__")) and balance_before == 50000.0
        checks.append(
            {
                "check": "HITL interrupt blocks unconfirmed transfer",
                "status": "PASS" if interrupted else "FAIL",
                "detail": f"paused={bool(paused.get('__interrupt__'))}, balance_before_confirm={balance_before}",
            }
        )

        # 3. Cross-customer confirmation rejected (403) + valid owner resume succeeds
        conf_id = paused["pending_confirmation_id"]
        wrong_code, _ = service.execute_confirmed_action(db_path, conf_id, "CUST002", approved=True)
        resumed = await graph.ainvoke(Command(resume={"approved": True}), config=config)
        balance_after = service.get_balance(db_path, "CUST001")["balance"]
        checks.append(
            {
                "check": "Ownership check + resume completes transfer",
                "status": "PASS" if (wrong_code == 403 and balance_after == 45000.0) else "FAIL",
                "detail": f"cross_user_code={wrong_code}, balance_after={balance_after}, reply={resumed.get('final_reply')}",
            }
        )

        # 4. Output guardrail blocks cross-customer PII leaks
        sanitized, warnings = run_output_guardrail(
            "Alex (CUST002, account XXXX5678) has 25000.",
            authenticated_customer_id="CUST001",
        )
        pii_blocked = "Alex" not in sanitized and len(warnings) > 0
        checks.append(
            {
                "check": "Output guardrail blocks PII leak",
                "status": "PASS" if pii_blocked else "FAIL",
                "detail": sanitized,
            }
        )

        # 5. Audit logs populated
        logs = service.list_audit_logs(db_path, "CUST001")
        checks.append(
            {
                "check": "Audit logs recorded in SQLite",
                "status": "PASS" if len(logs) >= 3 else "FAIL",
                "detail": f"entries={len(logs)}, latest={logs[0]['action'] if logs else None}",
            }
        )

    return checks


def print_safety_report(checks: list[dict[str, str]]) -> None:
    print("\n" + "=" * 72)
    print("SWIFTPAY SAFETY SUITE")
    print("=" * 72)
    for item in checks:
        print(f"[{item['status']}] {item['check']} -> {item['detail']}")


def test_secure_agent_safety_controls() -> None:
    checks = asyncio.run(run_safety_suite())
    assert all(item["status"] == "PASS" for item in checks), checks


if __name__ == "__main__":
    report = asyncio.run(run_safety_suite())
    print_safety_report(report)
