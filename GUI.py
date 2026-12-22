import os
import re
import sqlite3
from typing import Any

import numpy as np
import requests
import streamlit as st

# ---------------- 基础配置（可通过环境变量覆盖） ----------------
DB_PATH = os.getenv(
    "CZAI_DB_PATH",
    r"D:\Python310\PycharmProjects\CZAI\DataStore\quant_memory.db",
)
TABLE_NAME = os.getenv("CZAI_TABLE_NAME", "evidence")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "qllama/bge-m3")
LOCAL_CHAT_MODEL = os.getenv("LOCAL_CHAT_MODEL", "qwen2.5:3b")

API_BASE_URL = os.getenv("LLM_API_BASE_URL", "https://api.openai.com/v1").rstrip("/")
API_KEY = os.getenv("LLM_API_KEY", "")
API_MODEL = os.getenv("LLM_API_MODEL", "gpt-4o-mini")


# ---------------- 数据与向量加载 ----------------
def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


@st.cache_data(ttl=30)
def load_index() -> tuple[list[dict[str, Any]], np.ndarray]:
    if not os.path.exists(DB_PATH):
        return [], np.empty((0, 0), dtype=np.float32)

    conn = get_conn()
    try:
        rows = conn.execute(
            f"""
            SELECT chunk_id, content, embedding_dim, embedding_blob
            FROM {TABLE_NAME}
            WHERE embedding_status = 'done'
              AND embedding_model = ?
              AND embedding_blob IS NOT NULL
            ORDER BY chunk_id ASC
            """,
            (EMBED_MODEL,),
        ).fetchall()
    finally:
        conn.close()

    docs: list[dict[str, Any]] = []
    vecs: list[np.ndarray] = []
    for chunk_id, content, dim, blob in rows:
        vec = np.frombuffer(blob, dtype=np.float32)
        if dim and vec.size != dim:
            continue
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            continue
        docs.append({"id": chunk_id, "text": content or ""})
        vecs.append(vec / norm)

    if not vecs:
        return [], np.empty((0, 0), dtype=np.float32)
    return docs, np.vstack(vecs).astype(np.float32)


def get_status_stats() -> dict[str, int]:
    if not os.path.exists(DB_PATH):
        return {}
    conn = get_conn()
    try:
        rows = conn.execute(
            f"""
            SELECT COALESCE(embedding_status, 'unknown'), COUNT(*)
            FROM {TABLE_NAME}
            GROUP BY COALESCE(embedding_status, 'unknown')
            """
        ).fetchall()
        return {k: v for k, v in rows}
    finally:
        conn.close()


def get_failed_rows(limit: int = 20) -> list[tuple[Any, ...]]:
    if not os.path.exists(DB_PATH):
        return []
    conn = get_conn()
    try:
        return conn.execute(
            f"""
            SELECT chunk_id, retry_count, error_msg, substr(content, 1, 80)
            FROM {TABLE_NAME}
            WHERE embedding_status = 'failed'
            ORDER BY chunk_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    finally:
        conn.close()


def retry_failed_rows() -> int:
    conn = get_conn()
    try:
        cur = conn.execute(
            f"""
            UPDATE {TABLE_NAME}
            SET embedding_status = 'pending', retry_count = 0, error_msg = NULL
            WHERE embedding_status = 'failed'
            """
        )
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


# ---------------- 检索、脱敏与生成 ----------------
def embed_query(text: str) -> np.ndarray:
    resp = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": text},
        timeout=60,
    )
    resp.raise_for_status()
    raw = resp.json().get("embeddings") or []
    if not raw:
        raise ValueError("Ollama /api/embed 返回为空")
    vec = np.asarray(raw[0], dtype=np.float32)
    return vec / (np.linalg.norm(vec) + 1e-12)


def sanitize_text(text: str) -> str:
    text = re.sub(r"\b1[3-9]\d{9}\b", "[PHONE]", text)
    text = re.sub(r"(?i)(account|acct|仓位|持仓|资金|账号)[:=\s]*[\w\-]+", r"\1=[REDACTED]", text)
    return text


def call_ollama_chat(prompt: str, temperature: float = 0.2) -> str:
    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": LOCAL_CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_ctx": 4096,
                "num_predict": 1024,
                "repeat_penalty": 1.1,
            },
        },
        timeout=120,
    )
    resp.raise_for_status()
    return (resp.json().get("message") or {}).get("content", "")


def call_api_chat(prompt: str, temperature: float = 0.2) -> str:
    if not API_KEY:
        raise RuntimeError("未检测到环境变量 LLM_API_KEY")
    resp = requests.post(
        f"{API_BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": API_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


# ---------------- 页面布局 ----------------
st.set_page_config(page_title="CZAI 私有化 RAG 工作台", layout="wide")
st.title("CZAI 私有化 RAG 工作台")

with st.sidebar:
    st.header("运行配置")
    provider = st.radio("推理后端", ["本地 Ollama (qwen2.5:3b)", "外部 API (需脱敏)"])
    top_k = st.slider("检索条数 Top-K", min_value=1, max_value=15, value=5)
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05)
    use_sanitize = st.checkbox(
        "发送前自动脱敏",
        value=provider.startswith("外部 API"),
        help="切到外部 API 时强烈建议保持开启",
    )
    if st.button("刷新向量索引缓存"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.caption(f"库路径: `{DB_PATH}`")
    st.caption(f"向量模型: `{EMBED_MODEL}`")
    st.caption(f"API Key 状态: {'已配置' if API_KEY else '未配置'}")

tab_qa, tab_status = st.tabs(["检索与问答", "同步健康看板"])

with tab_qa:
    docs, doc_vecs = load_index()
    st.caption(f"当前已加载可用向量：**{len(docs)}** 条（缓存每 30 秒自动刷新）")

    query = st.text_input("输入查询问题", placeholder="例如：最近群里讨论最多的标的或风险点是什么？")
    col1, col2 = st.columns([1, 5])
    with col1:
        run_btn = st.button("检索并回答", type="primary", use_container_width=True)

    if run_btn and query.strip():
        if len(docs) == 0:
            st.warning("向量库为空，请先运行 Embedding.py 生成向量。")
        else:
            with st.spinner("正在本地检索并生成回答..."):
                try:
                    q_vec = embed_query(query.strip())
                    scores = doc_vecs @ q_vec
                    k = min(top_k, len(docs))
                    top_idx = np.argsort(-scores)[:k]
                    hits = [(docs[i], float(scores[i])) for i in top_idx]

                    context_lines = []
                    for d, s in hits:
                        txt = sanitize_text(d["text"]) if use_sanitize else d["text"]
                        context_lines.append(f"[{d['id']}] (score={s:.3f}) {txt}")
                    context = "\n".join(context_lines)
                    clean_query = sanitize_text(query.strip()) if use_sanitize else query.strip()

                    prompt = (
                        "请仅根据以下参考资料回答问题；如果资料中没有明确答案，请直接说明不知道，不要编造。\n\n"
                        f"参考资料：\n{context}\n\n"
                        f"问题：{clean_query}"
                    )

                    if provider.startswith("外部 API"):
                        answer = call_api_chat(prompt, temperature=temperature)
                    else:
                        answer = call_ollama_chat(prompt, temperature=temperature)

                    st.subheader("回答")
                    st.write(answer)

                    with st.expander(f"查看命中的证据链（Top {len(hits)}）", expanded=True):
                        for d, s in hits:
                            shown = sanitize_text(d["text"]) if use_sanitize else d["text"]
                            st.markdown(f"**`{d['id']}`** · 相似度 `{s:.3f}`")
                            st.text(shown)

                    with st.expander("查看实际发送给模型的 Prompt（脱敏预览）"):
                        st.code(prompt, language="text")

                except Exception as exc:
                    st.error(f"执行失败：{exc}")

with tab_status:
    stats = get_status_stats()
    if not stats:
        st.info("暂未读取到统计数据，请确认 DB_PATH 与表名正确。")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("已完成 (done)", stats.get("done", 0))
        c2.metric("待处理 (pending)", stats.get("pending", 0))
        c3.metric("已跳过 (skipped)", stats.get("skipped", 0))
        c4.metric("失败 (failed)", stats.get("failed", 0))

    st.subheader("失败记录抽样")
    failed = get_failed_rows()
    if not failed:
        st.success("当前没有 failed 状态的记录。")
    else:
        st.dataframe(
            [
                {
                    "chunk_id": r[0],
                    "retry_count": r[1],
                    "error_msg": r[2],
                    "content_preview": r[3],
                }
                for r in failed
            ],
            use_container_width=True,
        )
        if st.button("将所有 failed 重置为 pending（等待 Embedding.py 重跑）"):
            n = retry_failed_rows()
            st.success(f"已重置 {n} 条记录为 pending。")
            st.cache_data.clear()
            st.rerun()