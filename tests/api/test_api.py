from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api.main import app


def fake_llm_response(content="测试回答", model="deepseek-flash"):
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice], model=model)


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ask_success(client, monkeypatch):
    monkeypatch.setattr(
        api_main, "run_task", lambda config, task, variables: fake_llm_response("答案 A")
    )
    resp = client.post("/ask", json={"question": "什么是 FPD30？"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "答案 A"
    assert body["model"] == "deepseek-flash"


def test_ask_question_too_long(client):
    resp = client.post("/ask", json={"question": "问" * 2001})
    assert resp.status_code == 422


def test_ask_value_error_maps_to_400(client, monkeypatch):
    def boom(config, task, variables):
        raise ValueError("缺少 API Key：请在 .env 中设置 DEEPSEEK_API_KEY")

    monkeypatch.setattr(api_main, "run_task", boom)
    resp = client.post("/ask", json={"question": "hi"})
    assert resp.status_code == 400
    assert "DEEPSEEK_API_KEY" in resp.json()["detail"]


def test_rag_success_with_citations(client, monkeypatch):
    hits = [
        (0.766, {"source_file": "监管文件.md", "heading": "第六条", "score": 0.766, "chunk_id": "监管文件.md#7"}),
        (0.5, {"source_file": "口径问答.md", "heading": "", "score": 0.5, "chunk_id": "口径问答.md#3"}),
    ]

    def fake_answer(config, question, stream=False):
        return fake_llm_response("答案 B"), hits

    monkeypatch.setattr(api_main, "answer_question", fake_answer)
    resp = client.post("/rag", json={"question": "额度上限是多少？"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "答案 B"
    assert len(body["citations"]) == 2
    first = body["citations"][0]
    assert first["rank"] == 1
    assert first["source_file"] == "监管文件.md"
    assert first["heading"] == "第六条"
    assert first["chunk_id"] == "监管文件.md#7"
    # 空 heading 应回退为"正文"
    assert body["citations"][1]["heading"] == "正文"


def test_rag_index_missing_maps_to_400(client, monkeypatch):
    def no_index(config, question, stream=False):
        raise FileNotFoundError("索引不存在: data/index/credit_policy.faiss（请先运行 --build-index）")

    monkeypatch.setattr(api_main, "answer_question", no_index)
    resp = client.post("/rag", json={"question": "hi"})
    assert resp.status_code == 400
    assert "--build-index" in resp.json()["detail"]


def test_unexpected_error_maps_to_500(client, monkeypatch):
    def crash(config, task, variables):
        raise RuntimeError("意外错误")

    monkeypatch.setattr(api_main, "run_task", crash)
    resp = client.post("/ask", json={"question": "hi"})
    assert resp.status_code == 500
    assert "服务内部错误" in resp.json()["detail"]
