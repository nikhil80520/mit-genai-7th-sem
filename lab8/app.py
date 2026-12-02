import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI

from lab8.router import router
from lab8.service import init_db

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def create_app(db_path: Path | None = None) -> FastAPI:
    database = db_path or Path(
        os.getenv("FOODKART_DB_PATH", Path(__file__).with_name("foodkart.db"))
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        init_db(database)
        yield

    app = FastAPI(title="FoodKart chatbot demo", lifespan=lifespan)
    app.state.db_path = database
    app.include_router(router)
    return app


app = create_app()
