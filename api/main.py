from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from api.schemas import AskRequest, AskResponse, Citation, HealthResponse, RagResponse
from harness.config import AppConfig, load_config
from harness.rag import answer_question
from harness.runner import run_task

CONFIG_PATH = "config/config.yaml"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.config = load_config(CONFIG_PATH)
    yield


app = FastAPI(title="信贷政策知识库 API", version="1.0.0", lifespan=lifespan)


def _map_error(exc: Exception) -> HTTPException:
    if isinstance(exc, (ValueError, FileNotFoundError)):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=f"服务内部错误: {exc}")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request) -> AskResponse:
    config: AppConfig = request.app.state.config
    try:
        response = run_task(config, "qa", {"question": req.question})
    except Exception as exc:
        raise _map_error(exc) from exc
    return AskResponse(answer=response.choices[0].message.content, model=response.model)


@app.post("/rag", response_model=RagResponse)
def rag(req: AskRequest, request: Request) -> RagResponse:
    config: AppConfig = request.app.state.config
    try:
        response, hits = answer_question(config, req.question)
    except Exception as exc:
        raise _map_error(exc) from exc
    citations = [
        Citation(
            rank=rank,
            source_file=chunk["source_file"],
            heading=chunk["heading"] or "正文",
            score=score,
            chunk_id=chunk["chunk_id"],
        )
        for rank, (score, chunk) in enumerate(hits, 1)
    ]
    return RagResponse(
        answer=response.choices[0].message.content,
        citations=citations,
        model=response.model,
    )
