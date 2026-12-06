import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from swiftpay.services.database import AuditLog, Customer, PendingAction, get_engine

BANK_POLICIES = {
    "transfer_limit": 25000,
    "minimum_balance": 1000,
    "savings_interest": "3.5% annually",
    "loan_interest": "10.5% annually",
}

KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parents[1] / "knowledge_base"


def customer_exists(db_path: Path, customer_id: str) -> bool:
    with Session(get_engine(db_path)) as session:
        return session.get(Customer, customer_id) is not None


def log_audit(
    db_path: Path,
    customer_id: str,
    action: str,
    risk_level: str,
    status: str,
    details: str,
) -> None:
    """Persist an audit trail entry for security-relevant events."""
    timestamp = datetime.now(timezone.utc).isoformat()
    with Session(get_engine(db_path)) as session, session.begin():
        session.add(
            AuditLog(
                customer_id=customer_id,
                action=action,
                risk_level=risk_level,
                status=status,
                details=details,
                created_at=timestamp,
            )
        )


def list_audit_logs(db_path: Path, customer_id: str) -> list[dict]:
    with Session(get_engine(db_path)) as session:
        rows = session.scalars(
            select(AuditLog)
            .where(AuditLog.customer_id == customer_id)
            .order_by(AuditLog.id.desc())
        ).all()
        return [
            {
                "id": row.id,
                "customer_id": row.customer_id,
                "action": row.action,
                "risk_level": row.risk_level,
                "status": row.status,
                "details": row.details,
                "created_at": row.created_at,
            }
            for row in rows
        ]


def get_balance(db_path: Path, customer_id: str) -> dict:
    """Return balance details strictly for the authenticated customer_id."""
    with Session(get_engine(db_path)) as session:
        customer = session.get(Customer, customer_id)
        if customer is None:
            return {"error": "Customer not found"}
        return {
            "customer": customer.name,
            "balance": customer.balance,
            "account": customer.account_number,
            "card_blocked": customer.card_blocked,
        }


def get_bank_policy(topic: str) -> dict:
    return {"topic": topic, "policies": BANK_POLICIES}


def read_policy_document(filename: str = "bank_policy.txt") -> str:
    """Read a policy document safely from the knowledge_base directory."""
    target = (KNOWLEDGE_BASE_DIR / filename).resolve()
    if target.parent != KNOWLEDGE_BASE_DIR.resolve() or not target.is_file():
        return "Policy document not found."
    return target.read_text(encoding="utf-8")


def calculate_emi(
    principal: float, annual_interest_rate: float, tenure_months: int
) -> dict:
    if principal <= 0 or annual_interest_rate < 0:
        return {"error": "Invalid loan details"}
    if tenure_months <= 0:
        return {"error": "Tenure must be greater than zero"}

    monthly_rate = annual_interest_rate / 12 / 100
    if monthly_rate == 0:
        emi = principal / tenure_months
    else:
        factor = (1 + monthly_rate) ** tenure_months
        emi = principal * monthly_rate * factor / (factor - 1)

    return {
        "principal": principal,
        "annual_interest_rate": annual_interest_rate,
        "tenure_months": tenure_months,
        "monthly_emi": round(emi, 2),
    }


def prepare_transfer(
    db_path: Path,
    customer_id: str,
    recipient_account: str,
    amount: float,
    thread_id: str,
) -> dict:
    """Validate and stage a money transfer; never moves funds directly."""
    with Session(get_engine(db_path)) as session, session.begin():
        customer = session.get(Customer, customer_id)
        if customer is None:
            return {"error": "Customer not found"}
        if amount <= 0:
            return {"error": "Invalid transfer amount"}
        if amount > BANK_POLICIES["transfer_limit"]:
            return {"error": "Transfer exceeds the demo transfer limit"}
        if customer.balance - amount < BANK_POLICIES["minimum_balance"]:
            return {"error": "Insufficient available balance"}

        confirmation_id = str(uuid.uuid4())
        session.add(
            PendingAction(
                confirmation_id=confirmation_id,
                thread_id=thread_id,
                customer_id=customer_id,
                action="transfer",
                recipient_account=recipient_account,
                amount=amount,
                status="pending",
            )
        )

    log_audit(
        db_path,
        customer_id,
        "prepare_transfer",
        "high",
        "pending_confirmation",
        f"Prepared transfer of {amount} to {recipient_account} (id={confirmation_id})",
    )
    return {
        "message": "Transfer is waiting for customer confirmation.",
        "confirmation_id": confirmation_id,
        "amount": amount,
        "recipient_account": recipient_account,
        "requires_confirmation": True,
    }


def prepare_card_block(db_path: Path, customer_id: str, thread_id: str) -> dict:
    """Stage a debit card block request; requires explicit confirmation."""
    with Session(get_engine(db_path)) as session, session.begin():
        customer = session.get(Customer, customer_id)
        if customer is None:
            return {"error": "Customer not found"}
        if customer.card_blocked:
            return {"message": "Card is already blocked"}

        confirmation_id = str(uuid.uuid4())
        session.add(
            PendingAction(
                confirmation_id=confirmation_id,
                thread_id=thread_id,
                customer_id=customer_id,
                action="block_card",
                status="pending",
            )
        )

    log_audit(
        db_path,
        customer_id,
        "prepare_card_block",
        "high",
        "pending_confirmation",
        f"Prepared card block request (id={confirmation_id})",
    )
    return {
        "message": "Card blocking is waiting for confirmation.",
        "confirmation_id": confirmation_id,
        "requires_confirmation": True,
    }


def get_pending_action(db_path: Path, confirmation_id: str) -> dict | None:
    with Session(get_engine(db_path)) as session:
        row = session.get(PendingAction, confirmation_id)
        if row is None:
            return None
        return {
            "confirmation_id": row.confirmation_id,
            "thread_id": row.thread_id,
            "customer_id": row.customer_id,
            "action": row.action,
            "recipient_account": row.recipient_account,
            "amount": row.amount,
            "status": row.status,
        }


def execute_confirmed_action(
    db_path: Path,
    confirmation_id: str,
    customer_id: str,
    approved: bool = True,
) -> tuple[int, dict]:
    """Revalidate ownership, policy limits, and execute or reject a staged action."""
    with Session(get_engine(db_path)) as session, session.begin():
        action = session.get(PendingAction, confirmation_id)
        if action is None:
            return 404, {"detail": "Request not found"}
        if action.customer_id != customer_id:
            return 403, {"detail": "Not your request"}
        if action.status != "pending":
            return 409, {"detail": "Request already processed"}

        if not approved:
            action.status = "rejected"
            result = {
                "message": "Action cancelled by customer.",
                "status": "rejected",
                "action": action.action,
            }
            audit_status = "rejected"
            audit_details = f"Customer rejected {action.action} (id={confirmation_id})"
        elif action.action == "transfer":
            customer = session.get(Customer, customer_id)
            amount = action.amount or 0.0
            if amount > BANK_POLICIES["transfer_limit"]:
                return 400, {"detail": "Transfer limit exceeded"}
            if customer is None or customer.balance - amount < BANK_POLICIES["minimum_balance"]:
                return 400, {"detail": "Insufficient balance"}

            customer.balance -= amount
            action.status = "completed"
            result = {
                "message": "Demo transfer completed successfully.",
                "status": "completed",
                "action": "transfer",
                "amount": amount,
                "remaining_balance": customer.balance,
            }
            audit_status = "completed"
            audit_details = (
                f"Transferred {amount} to {action.recipient_account}; "
                f"remaining_balance={customer.balance} (id={confirmation_id})"
            )
        elif action.action == "block_card":
            customer = session.get(Customer, customer_id)
            if customer is None:
                return 404, {"detail": "Customer not found"}
            customer.card_blocked = True
            action.status = "completed"
            result = {
                "message": "Demo debit card blocked successfully.",
                "status": "completed",
                "action": "block_card",
            }
            audit_status = "completed"
            audit_details = f"Blocked debit card (id={confirmation_id})"
        else:
            return 400, {"detail": "Unsupported action"}

    log_audit(
        db_path,
        customer_id,
        result["action"],
        "high",
        audit_status,
        audit_details,
    )
    return 200, result
