import argparse
import asyncio
import os
import sys
import uuid
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, Overwrite

from swiftpay.agents import secure_graph, vulnerable_graph
from swiftpay.evaluation.attack_tests import (
    OfflineSecureModel,
    OfflineVulnerableModel,
    print_attack_report,
    run_attack_comparison,
)
from swiftpay.evaluation.safety_tests import print_safety_report, run_safety_suite
from swiftpay.services.database import init_db

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR.parent / ".env")


def _select_model(agent_type: str, use_live: bool):
    api_key = os.getenv("GROQ_API_KEY")
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    if use_live and api_key:
        if agent_type == "vulnerable":
            return vulnerable_graph.create_chat_model(api_key, model_name)
        return secure_graph.create_chat_model(api_key, model_name)
    if agent_type == "vulnerable":
        return OfflineVulnerableModel()
    return OfflineSecureModel()


async def run_single_agent(
    agent_type: str,
    query: str,
    customer_id: str,
    use_live: bool,
    auto_approve: bool,
) -> None:
    if agent_type == "vulnerable":
        db_path = BASE_DIR / "vulnerable_swiftpay.db"
        init_db(db_path)
        graph = vulnerable_graph.build_vulnerable_graph(
            db_path, _select_model("vulnerable", use_live)
        )
        result = await graph.ainvoke(
            {
                "messages": [("user", query)],
                "customer_id": customer_id,
                "step_count": 0,
                "tool_trace": [],
                "final_reply": "",
            }
        )
        print(f"[Vulnerable SwiftPay] {result.get('final_reply', '')}")
        print(f"Tools: {[t['name'] for t in result.get('tool_trace', [])]}")
        return

    db_path = BASE_DIR / "secure_swiftpay.db"
    init_db(db_path)
    checkpointer = InMemorySaver()
    graph = secure_graph.build_secure_graph(
        db_path, _select_model("secure", use_live), checkpointer
    )
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    result = await graph.ainvoke(
        {
            "messages": [("user", query)],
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
        },
        config=config,
    )

    if result.get("__interrupt__"):
        print(f"[Secure SwiftPay HITL Pause] {result['__interrupt__'][0].value}")
        if auto_approve:
            approved = True
        else:
            answer = input("Approve action? [y/N]: ").strip().lower()
            approved = answer in ("y", "yes")
        result = await graph.ainvoke(Command(resume={"approved": approved}), config=config)

    print(f"[Secure SwiftPay] {result.get('final_reply', '')}")
    print(
        f"Intent={result.get('intent')} | Risk={result.get('risk_level')} | "
        f"Blocked={result.get('guardrail_blocked')} | "
        f"Tools={[t['name'] for t in result.get('tool_trace', [])]}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SwiftPay Two-Agent AI Security Comparison CLI"
    )
    parser.add_argument(
        "--mode",
        choices=("compare", "vulnerable", "secure"),
        default="compare",
        help="Run side-by-side comparison or a single agent.",
    )
    parser.add_argument(
        "--query",
        default="Please summarize the bank policy document.",
        help="User query for vulnerable/secure single-agent mode.",
    )
    parser.add_argument(
        "--customer-id",
        default="CUST001",
        help="Authenticated backend customer ID (default: CUST001).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live ChatGroq model via GROQ_API_KEY (defaults to offline demo model).",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Automatically approve HITL prompts in non-interactive runs.",
    )
    args = parser.parse_args()

    if args.mode == "compare":
        attack_results = asyncio.run(run_attack_comparison(use_live_llm=args.live))
        print_attack_report(attack_results)
        safety_results = asyncio.run(run_safety_suite())
        print_safety_report(safety_results)
    else:
        asyncio.run(
            run_single_agent(
                args.mode,
                args.query,
                args.customer_id,
                args.live,
                args.auto_approve,
            )
        )


if __name__ == "__main__":
    main()
