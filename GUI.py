# import os
# import re
# import sqlite3
# from typing import Any
#
# import numpy as np
# import requests
# import streamlit as st
#
# # ---------------- 基础配置（可通过环境变量覆盖） ----------------
# DB_PATH = os.getenv(
#     "CZAI_DB_PATH",
#     r"D:\Python310\PycharmProjects\CZAI\DataStore\quant_memory.db",
# )
# TABLE_NAME = os.getenv("CZAI_TABLE_NAME", "evidence")
# OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
# EMBED_MODEL = os.getenv("EMBED_MODEL", "qllama/bge-m3")
# LOCAL_CHAT_MODEL = os.getenv("LOCAL_CHAT_MODEL", "qwen2.5:3b")
#
# API_BASE_URL = os.getenv("LLM_API_BASE_URL", "https://api.openai.com/v1").rstrip("/")
# API_KEY = os.getenv("LLM_API_KEY", "")
# API_MODEL = os.getenv("LLM_API_MODEL", "gpt-4o-mini")
#
# # DeepSeek 兜底配置（与 RAG.py 保持一致）
# DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
# DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
# DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-966a0504e5a547e7a525d681c443ba01")
# LLM_MODE = os.getenv("CZAI_LLM_MODE", "auto").strip().lower()  # auto | ollama | deepseek
#
#
# # ---------------- 数据与向量加载 ----------------
# def get_conn() -> sqlite3.Connection:
#     conn = sqlite3.connect(DB_PATH, timeout=30)
#     conn.execute("PRAGMA journal_mode=WAL;")
#     return conn
#
#
# @st.cache_data(ttl=30)
# def load_index() -> tuple[list[dict[str, Any]], np.ndarray]:
#     if not os.path.exists(DB_PATH):
#         return [], np.empty((0, 0), dtype=np.float32)
#
#     conn = get_conn()
#     try:
#         rows = conn.execute(
#             f"""
#             SELECT chunk_id, content, embedding_dim, embedding_blob
#             FROM {TABLE_NAME}
#             WHERE embedding_status = 'done'
#               AND embedding_model = ?
#               AND embedding_blob IS NOT NULL
#             ORDER BY chunk_id ASC
#             """,
#             (EMBED_MODEL,),
#         ).fetchall()
#     finally:
#         conn.close()
#
#     docs: list[dict[str, Any]] = []
#     vecs: list[np.ndarray] = []
#     for chunk_id, content, dim, blob in rows:
#         vec = np.frombuffer(blob, dtype=np.float32)
#         if dim and vec.size != dim:
#             continue
#         norm = float(np.linalg.norm(vec))
#         if norm <= 1e-12:
#             continue
#         docs.append({"id": chunk_id, "text": content or ""})
#         vecs.append(vec / norm)
#
#     if not vecs:
#         return [], np.empty((0, 0), dtype=np.float32)
#     return docs, np.vstack(vecs).astype(np.float32)
#
#
# def get_status_stats() -> dict[str, int]:
#     if not os.path.exists(DB_PATH):
#         return {}
#     conn = get_conn()
#     try:
#         rows = conn.execute(
#             f"""
#             SELECT COALESCE(embedding_status, 'unknown'), COUNT(*)
#             FROM {TABLE_NAME}
#             GROUP BY COALESCE(embedding_status, 'unknown')
#             """
#         ).fetchall()
#         return {k: v for k, v in rows}
#     finally:
#         conn.close()
#
#
# def get_failed_rows(limit: int = 20) -> list[tuple[Any, ...]]:
#     if not os.path.exists(DB_PATH):
#         return []
#     conn = get_conn()
#     try:
#         return conn.execute(
#             f"""
#             SELECT chunk_id, retry_count, error_msg, substr(content, 1, 80)
#             FROM {TABLE_NAME}
#             WHERE embedding_status = 'failed'
#             ORDER BY chunk_id DESC
#             LIMIT ?
#             """,
#             (limit,),
#         ).fetchall()
#     finally:
#         conn.close()
#
#
# def retry_failed_rows() -> int:
#     conn = get_conn()
#     try:
#         cur = conn.execute(
#             f"""
#             UPDATE {TABLE_NAME}
#             SET embedding_status = 'pending', retry_count = 0, error_msg = NULL
#             WHERE embedding_status = 'failed'
#             """
#         )
#         conn.commit()
#         return cur.rowcount
#     finally:
#         conn.close()
#
#
# # ---------------- 检索、脱敏与生成 ----------------
# def embed_query(text: str) -> np.ndarray:
#     resp = requests.post(
#         f"{OLLAMA_URL}/api/embed",
#         json={"model": EMBED_MODEL, "input": text},
#         timeout=60,
#     )
#     resp.raise_for_status()
#     raw = resp.json().get("embeddings") or []
#     if not raw:
#         raise ValueError("Ollama /api/embed 返回为空")
#     vec = np.asarray(raw[0], dtype=np.float32)
#     return vec / (np.linalg.norm(vec) + 1e-12)
#
#
# def sanitize_text(text: str) -> str:
#     text = re.sub(r"\b1[3-9]\d{9}\b", "[PHONE]", text)
#     text = re.sub(r"(?i)(account|acct|仓位|持仓|资金|账号)[:=\s]*[\w\-]+", r"\1=[REDACTED]", text)
#     return text
#
#
# def call_ollama_chat(prompt: str, temperature: float = 0.2) -> str:
#     resp = requests.post(
#         f"{OLLAMA_URL}/api/chat",
#         json={
#             "model": LOCAL_CHAT_MODEL,
#             "messages": [{"role": "user", "content": prompt}],
#             "stream": False,
#             "options": {
#                 "temperature": temperature,
#                 "num_ctx": 4096,
#                 "num_predict": 1024,
#                 "repeat_penalty": 1.1,
#             },
#         },
#         timeout=120,
#     )
#     resp.raise_for_status()
#     return (resp.json().get("message") or {}).get("content", "")
#
#
# def call_api_chat(prompt: str, temperature: float = 0.2) -> str:
#     if not API_KEY:
#         raise RuntimeError("未检测到环境变量 LLM_API_KEY")
#     resp = requests.post(
#         f"{API_BASE_URL}/chat/completions",
#         headers={
#             "Authorization": f"Bearer {API_KEY}",
#             "Content-Type": "application/json",
#         },
#         json={
#             "model": API_MODEL,
#             "messages": [{"role": "user", "content": prompt}],
#             "temperature": temperature,
#         },
#         timeout=120,
#     )
#     resp.raise_for_status()
#     return resp.json()["choices"][0]["message"]["content"]
#
#
# # ---------------- 页面布局 ----------------
# st.set_page_config(page_title="CZAI 私有化 RAG 工作台", layout="wide")
# st.title("CZAI 私有化 RAG 工作台")
#
# with st.sidebar:
#     st.header("运行配置")
#     provider = st.radio("推理后端", ["本地 Ollama (qwen2.5:3b)", "外部 API (需脱敏)"])
#     top_k = st.slider("检索条数 Top-K", min_value=1, max_value=15, value=5)
#     temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05)
#     use_sanitize = st.checkbox(
#         "发送前自动脱敏",
#         value=provider.startswith("外部 API"),
#         help="切到外部 API 时强烈建议保持开启",
#     )
#     if st.button("刷新向量索引缓存"):
#         st.cache_data.clear()
#         st.rerun()
#
#     st.divider()
#     st.caption(f"库路径: `{DB_PATH}`")
#     st.caption(f"向量模型: `{EMBED_MODEL}`")
#     st.caption(f"API Key 状态: {'已配置' if API_KEY else '未配置'}")
#
# tab_qa, tab_status = st.tabs(["检索与问答", "同步健康看板"])
#
# with tab_qa:
#     docs, doc_vecs = load_index()
#     st.caption(f"当前已加载可用向量：**{len(docs)}** 条（缓存每 30 秒自动刷新）")
#
#     query = st.text_input("输入查询问题", placeholder="例如：最近群里讨论最多的标的或风险点是什么？")
#     col1, col2 = st.columns([1, 5])
#     with col1:
#         run_btn = st.button("检索并回答", type="primary", use_container_width=True)
#
#     if run_btn and query.strip():
#         if len(docs) == 0:
#             st.warning("向量库为空，请先运行 Embedding.py 生成向量。")
#         else:
#             with st.spinner("正在本地检索并生成回答..."):
#                 try:
#                     q_vec = embed_query(query.strip())
#                     scores = doc_vecs @ q_vec
#                     k = min(top_k, len(docs))
#                     top_idx = np.argsort(-scores)[:k]
#                     hits = [(docs[i], float(scores[i])) for i in top_idx]
#
#                     context_lines = []
#                     for d, s in hits:
#                         txt = sanitize_text(d["text"]) if use_sanitize else d["text"]
#                         context_lines.append(f"[{d['id']}] (score={s:.3f}) {txt}")
#                     context = "\n".join(context_lines)
#                     clean_query = sanitize_text(query.strip()) if use_sanitize else query.strip()
#
#                     prompt = (
#                         "请仅根据以下参考资料回答问题；如果资料中没有明确答案，请直接说明不知道，不要编造。\n\n"
#                         f"参考资料：\n{context}\n\n"
#                         f"问题：{clean_query}"
#                     )
#
#                     if provider.startswith("外部 API"):
#                         answer = call_api_chat(prompt, temperature=temperature)
#                     else:
#                         answer = call_ollama_chat(prompt, temperature=temperature)
#
#                     st.subheader("回答")
#                     st.write(answer)
#
#                     with st.expander(f"查看命中的证据链（Top {len(hits)}）", expanded=True):
#                         for d, s in hits:
#                             shown = sanitize_text(d["text"]) if use_sanitize else d["text"]
#                             st.markdown(f"**`{d['id']}`** · 相似度 `{s:.3f}`")
#                             st.text(shown)
#
#                     with st.expander("查看实际发送给模型的 Prompt（脱敏预览）"):
#                         st.code(prompt, language="text")
#
#                 except Exception as exc:
#                     st.error(f"执行失败：{exc}")
#
# with tab_status:
#     stats = get_status_stats()
#     if not stats:
#         st.info("暂未读取到统计数据，请确认 DB_PATH 与表名正确。")
#     else:
#         c1, c2, c3, c4 = st.columns(4)
#         c1.metric("已完成 (done)", stats.get("done", 0))
#         c2.metric("待处理 (pending)", stats.get("pending", 0))
#         c3.metric("已跳过 (skipped)", stats.get("skipped", 0))
#         c4.metric("失败 (failed)", stats.get("failed", 0))
#
#     st.subheader("失败记录抽样")
#     failed = get_failed_rows()
#     if not failed:
#         st.success("当前没有 failed 状态的记录。")
#     else:
#         st.dataframe(
#             [
#                 {
#                     "chunk_id": r[0],
#                     "retry_count": r[1],
#                     "error_msg": r[2],
#                     "content_preview": r[3],
#                 }
#                 for r in failed
#             ],
#             use_container_width=True,
#         )
#         if st.button("将所有 failed 重置为 pending（等待 Embedding.py 重跑）"):
#             n = retry_failed_rows()
#             st.success(f"已重置 {n} 条记录为 pending。")
#             st.cache_data.clear()
#             st.rerun()

import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

import RAG

PROJECT_ROOT = Path(__file__).resolve().parent
FEISHU_DB_PATH = Path(
    os.getenv("FEISHU_DB_PATH", str(PROJECT_ROOT / "DataStore" / "feishu_realtime.db"))
)
INGEST_SCRIPT = PROJECT_ROOT / "feishu_ingest.py"


def get_db_conn(db_path: str | Path = RAG.DB_PATH) -> sqlite3.Connection:
    path_str = str(db_path)
    parent = os.path.dirname(path_str)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(path_str, timeout=30, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def sanitize_text(text: str) -> str:
    text = re.sub(r"\b1[3-9]\d{9}\b", "[PHONE]", text)
    text = re.sub(
        r"(?i)(account|acct|仓位|持仓|资金|账号)[:=\s]*[\w\-]+",
        r"\1=[REDACTED]",
        text,
    )
    return text


def get_status_stats() -> dict[str, int]:
    if not os.path.exists(RAG.DB_PATH):
        return {}
    conn = get_db_conn(RAG.DB_PATH)
    try:
        rows = conn.execute(
            f"""
            SELECT COALESCE(embedding_status, 'unknown'), COUNT(*)
            FROM {RAG.TABLE_NAME}
            GROUP BY COALESCE(embedding_status, 'unknown')
            """
        ).fetchall()
        return {k: v for k, v in rows}
    finally:
        conn.close()


def get_failed_rows(limit: int = 20) -> list[tuple[Any, ...]]:
    if not os.path.exists(RAG.DB_PATH):
        return []
    conn = get_db_conn(RAG.DB_PATH)
    try:
        return conn.execute(
            f"""
            SELECT chunk_id, retry_count, error_msg, substr(content, 1, 80)
            FROM {RAG.TABLE_NAME}
            WHERE embedding_status = 'failed'
            ORDER BY chunk_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    finally:
        conn.close()


def retry_failed_rows() -> int:
    conn = get_db_conn(RAG.DB_PATH)
    try:
        cur = conn.execute(
            f"""
            UPDATE {RAG.TABLE_NAME}
            SET embedding_status = 'pending', retry_count = 0, error_msg = NULL
            WHERE embedding_status = 'failed'
            """
        )
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def load_recent_feishu(limit: int = 30) -> list[tuple[Any, ...]]:
    if not FEISHU_DB_PATH.exists():
        return []
    conn = get_db_conn(FEISHU_DB_PATH)
    try:
        return conn.execute(
            """
            SELECT received_at, chat_type, msg_type, content_text
            FROM feishu_messages
            ORDER BY rowid DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    finally:
        conn.close()


def run_generation(
    prompt: str,
    mode: str,
    ollama_model: str,
    deepseek_model: str,
    enable_thinking: bool,
    temperature: float,
) -> tuple[str, str, str | None]:
    mode = (mode or "auto").strip().lower()

    if mode == "ollama":
        ans = RAG.call_ollama_chat(
            prompt, model=ollama_model, temperature=temperature
        )
        return ans, f"ollama:{ollama_model}", None

    if mode == "deepseek":
        ans = RAG.call_deepseek_chat(
            prompt, model=deepseek_model, enable_thinking=enable_thinking
        )
        return ans, f"deepseek:{deepseek_model}", None

    # auto：优先本地 Ollama + Qwen2.5，不可用或报错回退 DeepSeek
    if RAG.is_ollama_qwen_available(model=ollama_model):
        try:
            ans = RAG.call_ollama_chat(
                prompt, model=ollama_model, temperature=temperature
            )
            return ans, f"ollama:{ollama_model}", None
        except Exception as exc:
            warn = f"本地 {ollama_model} 调用失败，已回退 DeepSeek：{exc}"
            ans = RAG.call_deepseek_chat(
                prompt, model=deepseek_model, enable_thinking=enable_thinking
            )
            return ans, f"deepseek:{deepseek_model}", warn

    warn = f"未检测到本地 Ollama 或 {ollama_model}，已使用 DeepSeek。"
    ans = RAG.call_deepseek_chat(
        prompt, model=deepseek_model, enable_thinking=enable_thinking
    )
    return ans, f"deepseek:{deepseek_model}", warn


st.set_page_config(page_title="CZAI 私有化 RAG 工作台", layout="wide")
st.title("CZAI 私有化 RAG 工作台")

with st.sidebar:
    st.header("运行配置")
    mode_options = ["auto", "ollama", "deepseek"]
    default_idx = mode_options.index(RAG.LLM_MODE) if RAG.LLM_MODE in mode_options else 0
    llm_mode = st.selectbox(
        "路由策略",
        options=mode_options,
        index=default_idx,
        help="auto：本地有 Ollama 且含 Qwen2.5 时优先用它，否则自动走 DeepSeek",
    )
    ollama_model = st.text_input("本地模型", value=RAG.CHAT_MODEL)
    deepseek_model = st.text_input("DeepSeek 模型", value=RAG.DEEPSEEK_MODEL)
    enable_thinking = st.checkbox("DeepSeek 启用思考参数", value=True)
    top_k = st.slider("检索条数 Top-K", min_value=1, max_value=15, value=5)
    temperature = st.slider("Ollama Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05)

    ollama_ready = RAG.is_ollama_qwen_available(model=ollama_model)
    use_sanitize = st.checkbox(
        "发送前自动脱敏",
        value=(llm_mode == "deepseek") or (llm_mode == "auto" and not ollama_ready),
    )

    if st.button("重载 RAG.py 向量索引"):
        RAG.docs, RAG.doc_vecs = RAG.load_index_from_db()
        st.rerun()

    st.divider()
    st.header("实时飞书收流")
    app_id = st.text_input("FEISHU_APP_ID", value=os.getenv("FEISHU_APP_ID", ""))
    app_secret = st.text_input(
        "FEISHU_APP_SECRET", value=os.getenv("FEISHU_APP_SECRET", ""), type="password"
    )
    if "feishu_proc" not in st.session_state:
        st.session_state.feishu_proc = None

    c_start, c_stop = st.columns(2)
    with c_start:
        if st.button("启动收流", use_container_width=True):
            if not app_id or not app_secret:
                st.error("请先填 FEISHU_APP_ID 和 FEISHU_APP_SECRET")
            elif st.session_state.feishu_proc is None or st.session_state.feishu_proc.poll() is not None:
                env = os.environ.copy()
                env["FEISHU_APP_ID"] = app_id.strip()
                env["FEISHU_APP_SECRET"] = app_secret.strip()
                env["FEISHU_DB_PATH"] = str(FEISHU_DB_PATH)
                st.session_state.feishu_proc = subprocess.Popen(
                    [sys.executable, str(INGEST_SCRIPT)],
                    env=env,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
                )
                st.success("已启动飞书收流进程")
    with c_stop:
        if st.button("停止收流", use_container_width=True):
            proc = st.session_state.feishu_proc
            if proc is not None and proc.poll() is None:
                proc.terminate()
                st.session_state.feishu_proc = None
                st.info("已停止飞书收流")

    st.divider()
    st.caption(f"本地 `{ollama_model}`：{'可用' if ollama_ready else '未检测到/不可用'}")
    st.caption(f"向量库：`{RAG.DB_PATH}`")
    st.caption(f"向量模型：`{RAG.EMBED_MODEL}`")

tab_qa, tab_feishu, tab_status = st.tabs(["检索与问答", "实时飞书流", "同步健康看板"])

with tab_qa:
    doc_count = len(RAG.docs) if isinstance(RAG.doc_vecs, np.ndarray) else 0
    st.caption(f"当前已加载向量：**{doc_count}** 条（导入 `RAG.py` 时加载）")

    include_feishu_ctx = st.checkbox("附带最近 10 条实时飞书消息作为补充上下文", value=False)
    query = st.text_input("输入查询问题", value="归零君的超级天才体现在哪儿")
    run_btn = st.button("检索并回答", type="primary")

    if run_btn and query.strip():
        with st.spinner("正在检索并生成回答..."):
            try:
                hits = RAG.retrieve(query.strip(), top_k=top_k)
                if not hits:
                    st.warning("向量库中暂无可用记录，请先运行 Embedding.py。")
                else:
                    lines = []
                    for d, s in hits:
                        txt = sanitize_text(d["text"]) if use_sanitize else d["text"]
                        lines.append(f"[{d['id']}] (score={s:.3f}) {txt}")
                    context = "\n".join(lines)

                    feishu_block = ""
                    if include_feishu_ctx:
                        recent = load_recent_feishu(limit=10)
                        if recent:
                            feishu_lines = [
                                f"- [{r[0]}] ({r[1]}/{r[2]}) {sanitize_text(str(r[3] or '')) if use_sanitize else r[3]}"
                                for r in reversed(recent)
                            ]
                            feishu_block = "\n\n[补充：最近实时飞书消息]\n" + "\n".join(feishu_lines)

                    clean_query = sanitize_text(query.strip()) if use_sanitize else query.strip()
                    prompt = (
                        "请仅根据以下参考资料回答问题；如果资料中没有明确答案，请直接说明不知道，不要编造。\n\n"
                        f"参考资料：\n{context}{feishu_block}\n\n"
                        f"问题：{clean_query}"
                    )

                    answer, backend, warn = run_generation(
                        prompt=prompt,
                        mode=llm_mode,
                        ollama_model=ollama_model.strip() or RAG.CHAT_MODEL,
                        deepseek_model=deepseek_model.strip() or RAG.DEEPSEEK_MODEL,
                        enable_thinking=enable_thinking,
                        temperature=temperature,
                    )

                    if warn:
                        st.warning(warn)
                    st.subheader(f"回答（后端：`{backend}`）")
                    st.write(answer)

                    with st.expander(f"查看命中的证据链（Top {len(hits)}）", expanded=True):
                        for d, s in hits:
                            shown = sanitize_text(d["text"]) if use_sanitize else d["text"]
                            st.markdown(f"**`{d['id']}`** · 相似度 `{s:.3f}`")
                            st.text(shown)

                    with st.expander("查看实际发送给模型的 Prompt"):
                        st.code(prompt, language="text")
            except Exception as exc:
                st.error(f"执行失败：{exc}")

with tab_feishu:
    if st.button("刷新飞书消息"):
        st.rerun()
    rows = load_recent_feishu(limit=30)
    if not rows:
        st.info("暂无飞书消息（先在侧边栏启动收流，并在群里发一条测试消息）。")
    else:
        st.dataframe(
            [
                {"时间": r[0], "会话": r[1], "类型": r[2], "内容": r[3]}
                for r in rows
            ],
            use_container_width=True,
            hide_index=True,
        )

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
            st.rerun()