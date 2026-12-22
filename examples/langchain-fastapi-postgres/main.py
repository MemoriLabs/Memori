import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from memori import Memori


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)


class ChatResponse(BaseModel):
    response: str


def create_app(model: ChatOpenAI, memory: Memori, engine: Engine) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            memory.config.storage.build()
            yield
        finally:
            engine.dispose()

    app = FastAPI(title="Memori LangChain Example", lifespan=lifespan)

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        result = model.invoke(request.message)
        if not isinstance(result.content, str):
            raise HTTPException(
                status_code=502,
                detail="The model returned a non-text response.",
            )
        return ChatResponse(response=result.content)

    return app


def main() -> None:
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY must be set in the environment")

    connection_string = os.getenv("DATABASE_CONNECTION_STRING")
    if not connection_string:
        raise RuntimeError("DATABASE_CONNECTION_STRING must be set in the environment")

    engine = create_engine(connection_string)
    session_factory = sessionmaker(bind=engine)
    model = ChatOpenAI(model="gpt-4o-mini", api_key=api_key)
    memory = Memori(conn=session_factory).llm.register(chatopenai=model)
    memory.attribution(entity_id="demo-user", process_id="fastapi-demo")

    uvicorn.run(create_app(model, memory, engine), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
