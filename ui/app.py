import os

import httpx
import streamlit as st

API_BASE = os.environ.get("API_BASE", "http://localhost:8000")
TIMEOUT = 120

st.set_page_config(page_title="信贷政策知识库助手", page_icon="🏦", layout="wide")
st.title("🏦 信贷政策知识库助手")


def call_api(path: str, question: str) -> dict:
    resp = httpx.post(f"{API_BASE}{path}", json={"question": question}, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def render_citations(citations: list[dict]) -> None:
    with st.expander(f"📚 引用来源（{len(citations)} 条）"):
        for c in citations:
            st.markdown(
                f"**[{c['rank']}]** {c['source_file']}｜{c['heading']}｜score={c['score']:.3f}"
            )


mode = st.sidebar.radio("问答模式", ["自由问答", "知识库问答（RAG）"])
st.sidebar.markdown(
    """
**说明**
- 自由问答：直接询问大模型
- 知识库问答：仅基于语料回答，附引用来源
- 语料：公开监管文件 + 合成文档
"""
)
st.sidebar.caption(f"API: {API_BASE}")

if "history" not in st.session_state or st.session_state.get("mode") != mode:
    st.session_state.history = []
    st.session_state.mode = mode

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            render_citations(msg["citations"])

if prompt := st.chat_input("输入你的问题"):
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        path = "/rag" if mode.startswith("知识库") else "/ask"
        try:
            with st.spinner("思考中…"):
                data = call_api(path, prompt)
            st.markdown(data["answer"])
            citations = data.get("citations", [])
            if citations:
                render_citations(citations)
            st.session_state.history.append(
                {"role": "assistant", "content": data["answer"], "citations": citations}
            )
        except httpx.ConnectError:
            st.error(f"无法连接 API 服务（{API_BASE}）。请确认服务已启动。")
        except httpx.HTTPStatusError as e:
            detail = e.response.json().get("detail", str(e)) if e.response else str(e)
            st.error(f"请求失败：{detail}")
