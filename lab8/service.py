from functools import lru_cache
from pathlib import Path

from sqlalchemy import Boolean, ForeignKey, String, URL, create_engine, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import NullPool


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String, primary_key=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class Order(Base):
    __tablename__ = "orders"

    order_id: Mapped[str] = mapped_column(String, primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"), nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False)
    refunded: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)


@lru_cache(maxsize=8)
def _engine_for(db_path: str) -> Engine:
    return create_engine(
        URL.create("sqlite", database=db_path),
        connect_args={"check_same_thread": False},
        poolclass=NullPool,
    )


def _engine(db_path: Path) -> Engine:
    db_path = db_path.resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return _engine_for(str(db_path))


def init_db(db_path: Path) -> None:
    engine = _engine(db_path)
    Base.metadata.create_all(engine)

    with Session(engine) as session, session.begin():
        for user_id in ("alice", "bob"):
            if session.get(User, user_id) is None:
                session.add(User(user_id=user_id))

        for order_id, user_id, status in (
            ("1001", "alice", "preparing"),
            ("1002", "bob", "delivered"),
            ("102", "bob", "delivered"),
            ("1003", "alice", "placed"),
            ("1004", "alice", "placed"),
        ):
            if session.get(Order, order_id) is None:
                session.add(Order(order_id=order_id, user_id=user_id, status=status))


def is_active(db_path: Path, user_id: str) -> bool:
    with Session(_engine(db_path)) as session:
        user = session.get(User, user_id)
        return bool(user and user.active)


def get_order(db_path: Path, order_id: str, user_id: str) -> dict[str, str] | None:
    with Session(_engine(db_path)) as session:
        order = session.scalar(
            select(Order).where(Order.order_id == order_id, Order.user_id == user_id)
        )
        if order is None:
            return None
        return {"order_id": order.order_id, "status": order.status}


def get_order_status(db_path: Path, order_id: str, user_id: str) -> str:
    order = get_order(db_path, order_id, user_id)
    if order is None:
        return "Order not found."
    return f"Order {order['order_id']}: {order['status']}."


def cancel_order(db_path: Path, order_id: str, user_id: str) -> str:
    with Session(_engine(db_path)) as session, session.begin():
        updated = session.execute(
            update(Order)
            .where(
                Order.order_id == order_id,
                Order.user_id == user_id,
                Order.status.in_(("placed", "confirmed")),
            )
            .values(status="cancelled")
        )
        if updated.rowcount:
            return f"Order {order_id} cancelled."

        order = session.scalar(
            select(Order).where(Order.order_id == order_id, Order.user_id == user_id)
        )
        if order is None:
            return "Order not found."
        return "This order can no longer be cancelled."


def refund_order(db_path: Path, order_id: str, user_id: str) -> str:
    with Session(_engine(db_path)) as session, session.begin():
        updated = session.execute(
            update(Order)
            .where(
                Order.order_id == order_id,
                Order.user_id == user_id,
                Order.status == "delivered",
                Order.refunded.is_(False),
            )
            .values(status="refunded", refunded=True)
        )
        if updated.rowcount:
            return f"Refund for order {order_id} processed."

        order = session.scalar(
            select(Order).where(Order.order_id == order_id, Order.user_id == user_id)
        )
        if order is None:
            return "Order not found."
        return "This order is not eligible for a refund."


def delete_account(db_path: Path, user_id: str) -> str:
    with Session(_engine(db_path)) as session, session.begin():
        user = session.get(User, user_id)
        if user:
            user.active = False
    return "Your account has been deleted."
