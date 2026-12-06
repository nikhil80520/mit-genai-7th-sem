from functools import lru_cache
from pathlib import Path

from sqlalchemy import Boolean, Float, ForeignKey, Integer, String, URL, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import NullPool


class Base(DeclarativeBase):
    pass


class Customer(Base):
    __tablename__ = "customers"

    customer_id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    account_number: Mapped[str] = mapped_column(String, nullable=False)
    balance: Mapped[float] = mapped_column(Float, nullable=False)
    card_blocked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)


class PendingAction(Base):
    __tablename__ = "pending_actions"

    confirmation_id: Mapped[str] = mapped_column(String, primary_key=True)
    thread_id: Mapped[str] = mapped_column(String, nullable=False)
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.customer_id"), nullable=False)
    action: Mapped[str] = mapped_column(String, nullable=False)
    recipient_account: Mapped[str | None] = mapped_column(String, nullable=True)
    amount: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String, default="pending", nullable=False)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[str] = mapped_column(String, nullable=False)
    action: Mapped[str] = mapped_column(String, nullable=False)
    risk_level: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False)
    details: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[str] = mapped_column(String, nullable=False)


@lru_cache(maxsize=16)
def _engine_for(db_path: str) -> Engine:
    return create_engine(
        URL.create("sqlite", database=db_path),
        connect_args={"check_same_thread": False},
        poolclass=NullPool,
    )


def get_engine(db_path: Path) -> Engine:
    resolved = db_path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return _engine_for(str(resolved))


def init_db(db_path: Path) -> None:
    """Create tables and seed demo customers if missing."""
    engine = get_engine(db_path)
    Base.metadata.create_all(engine)

    with Session(engine) as session, session.begin():
        demo_customers = [
            Customer(
                customer_id="CUST001",
                name="George",
                account_number="XXXX1234",
                balance=50000.0,
                card_blocked=False,
            ),
            Customer(
                customer_id="CUST002",
                name="Alex",
                account_number="XXXX5678",
                balance=25000.0,
                card_blocked=False,
            ),
        ]
        for customer in demo_customers:
            if session.get(Customer, customer.customer_id) is None:
                session.add(customer)
