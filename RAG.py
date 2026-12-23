# import sqlite3
# from typing import Any
#
# import numpy as np
# import requests
#
# DB_PATH = r"D:\Python310\PycharmProjects\CZAI\DataStore\quant_memory.db"
# TABLE_NAME = "evidence"
#
# OLLAMA_URL = "http://localhost:11434"
# EMBED_MODEL = "qllama/bge-m3"  # 与 Embedding.py 保持一致
# CHAT_MODEL = "qwen2.5:3b"
#
#
# def load_index_from_db(
#     db_path: str = DB_PATH,
#     table_name: str = TABLE_NAME,
#     embed_model: str = EMBED_MODEL,
# ) -> tuple[list[dict[str, Any]], np.ndarray]:
#     conn = sqlite3.connect(db_path, timeout=30)
#     try:
#         rows = conn.execute(
#             f"""
#             SELECT chunk_id, content, embedding_dim, embedding_blob
#             FROM {table_name}
#             WHERE embedding_status = 'done'
#               AND embedding_model = ?
#               AND embedding_blob IS NOT NULL
#             ORDER BY chunk_id ASC
#             """,
#             (embed_model,),
#         ).fetchall()
#     finally:
#         conn.close()
#
#     docs: list[dict[str, Any]] = []
#     vecs: list[np.ndarray] = []
#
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
#
#     doc_vecs = np.vstack(vecs).astype(np.float32)
#     return docs, doc_vecs
#
#
# def embed_query(text: str) -> np.ndarray:
#     resp = requests.post(
#         f"{OLLAMA_URL}/api/embed",
#         json={"model": EMBED_MODEL, "input": text},
#         timeout=60,
#     )
#     resp.raise_for_status()
#     raw = resp.json().get("embeddings") or []
#     if not raw:
#         raise ValueError("Empty embedding response from Ollama")
#     vec = np.asarray(raw[0], dtype=np.float32)
#     return vec / (np.linalg.norm(vec) + 1e-12)
#
#
# docs, doc_vecs = load_index_from_db()
#
#
# def retrieve(query: str, top_k: int = 5) -> list[tuple[dict[str, Any], float]]:
#     if len(docs) == 0:
#         return []
#     q_vec = embed_query(query)
#     scores = doc_vecs @ q_vec
#     k = min(top_k, len(docs))
#     top_idx = np.argsort(-scores)[:k]
#     return [(docs[i], float(scores[i])) for i in top_idx]
#
#
# def call_ollama_chat(
#     prompt: str,
#     model: str = CHAT_MODEL,
#     temperature: float = 0.2,
#     num_ctx: int = 4096,
#     num_predict: int = 1024,
# ) -> str:
#     resp = requests.post(
#         f"{OLLAMA_URL}/api/chat",
#         json={
#             "model": model,
#             "messages": [{"role": "user", "content": prompt}],
#             "stream": False,
#             "options": {
#                 "temperature": temperature,
#                 "num_ctx": num_ctx,
#                 "num_predict": num_predict,
#                 "repeat_penalty": 1.1,
#             },
#         },
#         timeout=120,
#     )
#     resp.raise_for_status()
#     data = resp.json()
#     return (data.get("message") or {}).get("content", "")
#
#
# def ask_rag(query: str, top_k: int = 5) -> str:
#     hits = retrieve(query, top_k=top_k)
#     if not hits:
#         return "向量库中暂无可用记录，请先运行 Embedding.py。"
#
#     context = "\n".join(
#         f"[{d['id']}] (score={s:.3f}) {d['text']}" for d, s in hits
#     )
#
#     prompt = (
#         "请仅根据以下参考资料回答问题；如果资料中没有明确答案，请直接说明不知道，不要编造。\n\n"
#         f"参考资料：\n{context}\n\n"
#         f"问题：{query}"
#     )
#     return call_ollama_chat(prompt)
#
#
# if __name__ == "__main__":
#     print(f"已加载向量条数: {len(docs)}")
#     print(ask_rag("归零君的超级天才体现在哪儿"))

import os
import sqlite3
from typing import Any

import numpy as np
import requests

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment]

DB_PATH = r"D:\Python310\PycharmProjects\CZAI\DataStore\quant_memory.db"
TABLE_NAME = "evidence"

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "qllama/bge-m3")  # 与 Embedding.py 保持一致
CHAT_MODEL = os.environ.get("OLLAMA_CHAT_MODEL", "qwen2.5:3b")

DEEPSEEK_API_KEY="sk-966a0504e5a547e7a525d681c443ba01"
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash") or "sk-966a0504e5a547e7a525d681c443ba01"
LLM_MODE = os.environ.get("CZAI_LLM_MODE", "auto").strip().lower()  # auto | ollama | deepseek


def load_index_from_db(
    db_path: str = DB_PATH,
    table_name: str = TABLE_NAME,
    embed_model: str = EMBED_MODEL,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    conn = sqlite3.connect(db_path, timeout=30)
    try:
        rows = conn.execute(
            f"""
            SELECT chunk_id, content, embedding_dim, embedding_blob
            FROM {table_name}
            WHERE embedding_status = 'done'
              AND embedding_model = ?
              AND embedding_blob IS NOT NULL
            ORDER BY chunk_id ASC
            """,
            (embed_model,),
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

    doc_vecs = np.vstack(vecs).astype(np.float32)
    return docs, doc_vecs


def embed_query(text: str) -> np.ndarray:
    resp = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": text},
        timeout=60,
    )
    resp.raise_for_status()
    raw = resp.json().get("embeddings") or []
    if not raw:
        raise ValueError("Empty embedding response from Ollama")
    vec = np.asarray(raw[0], dtype=np.float32)
    return vec / (np.linalg.norm(vec) + 1e-12)


docs, doc_vecs = load_index_from_db()


def retrieve(query: str, top_k: int = 5) -> list[tuple[dict[str, Any], float]]:
    if len(docs) == 0:
        return []
    q_vec = embed_query(query)
    scores = doc_vecs @ q_vec
    k = min(top_k, len(docs))
    top_idx = np.argsort(-scores)[:k]
    return [(docs[i], float(scores[i])) for i in top_idx]


def is_ollama_qwen_available(
    model: str = CHAT_MODEL,
    ollama_url: str = OLLAMA_URL,
    timeout: float = 3.0,
) -> bool:
    """检查本地 Ollama 是否可达，且已安装目标 Qwen2.5 模型。"""
    target = model.strip().lower()
    target_base = target.split(":", 1)[0]
    try:
        resp = requests.get(f"{ollama_url}/api/tags", timeout=timeout)
        resp.raise_for_status()
        models = resp.json().get("models") or []
        for item in models:
            name = str(item.get("name") or "").strip().lower()
            if not name:
                continue
            if name == target or name.startswith(f"{target_base}:") or "qwen2.5" in name:
                return True
        return False
    except Exception:
        return False


def call_ollama_chat(
    prompt: str,
    model: str = CHAT_MODEL,
    temperature: float = 0.2,
    num_ctx: int = 4096,
    num_predict: int = 1024,
) -> str:
    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
                "repeat_penalty": 1.1,
            },
        },
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    return (data.get("message") or {}).get("content", "")


def _deepseek_chat_via_requests(
    prompt: str,
    model: str = DEEPSEEK_MODEL,
    system_prompt: str = "You are a helpful assistant.",
    enable_thinking: bool = True,
) -> str:
    """不依赖 openai SDK，直接用 requests 调用 DeepSeek Chat Completions API。"""
    api_key = "sk-966a0504e5a547e7a525d681c443ba01"
    if not api_key:
        raise RuntimeError("未检测到环境变量 DEEPSEEK_API_KEY，无法调用 DeepSeek API。")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if enable_thinking:
        payload["reasoning_effort"] = "high"
        payload["extra_body"] = {"thinking": {"type": "enabled"}}

    url = DEEPSEEK_BASE_URL.rstrip("/") + "/chat/completions"
    resp = requests.post(url, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    return (data.get("choices") or [{}])[0].get("message", {}).get("content", "")


def call_deepseek_chat(
    prompt: str,
    model: str = DEEPSEEK_MODEL,
    system_prompt: str = "You are a helpful assistant.",
    enable_thinking: bool = True,
) -> str:
    api_key = "sk-966a0504e5a547e7a525d681c443ba01"
    if not api_key:
        raise RuntimeError("未检测到环境变量 DEEPSEEK_API_KEY，无法调用 DeepSeek API。")

    # 优先使用 openai SDK（如已安装）
    if OpenAI is not None:
        try:
            client = OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    stream=False,
                    reasoning_effort="high",
                    extra_body={"thinking": {"type": "enabled"}},
                )
                return response.choices[0].message.content or ""
            except Exception:
                # 若当前模型或 SDK 版本不支持 thinking 参数，自动降级为标准调用
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    stream=False,
                )
                return response.choices[0].message.content or ""
        except Exception as exc:
            print(f"[WARN] openai SDK 调用失败，改用 requests 直接调用 DeepSeek: {exc}")

    # fallback：直接用 requests 调用 DeepSeek，无需安装 openai SDK
    return _deepseek_chat_via_requests(
        prompt=prompt,
        model=model,
        system_prompt=system_prompt,
        enable_thinking=enable_thinking,
    )


def generate_answer(
    prompt: str,
    mode: str = LLM_MODE,
    ollama_model: str = CHAT_MODEL,
    deepseek_model: str = DEEPSEEK_MODEL,
) -> tuple[str, str]:
    """返回 (回答文本, 实际使用的后端标识)。"""
    mode = (mode or "auto").strip().lower()

    if mode == "ollama":
        return call_ollama_chat(prompt, model=ollama_model), f"ollama:{ollama_model}"

    if mode == "deepseek":
        return call_deepseek_chat(prompt, model=deepseek_model), f"deepseek:{deepseek_model}"

    # auto 模式：优先本地 Ollama + Qwen2.5，失败或未安装则走 DeepSeek API
    if is_ollama_qwen_available(model=ollama_model):
        try:
            return call_ollama_chat(prompt, model=ollama_model), f"ollama:{ollama_model}"
        except Exception as exc:
            print(f"[WARN] 本地 Ollama 调用失败，回退至 DeepSeek API: {exc}")

    return call_deepseek_chat(prompt, model=deepseek_model), f"deepseek:{deepseek_model}"


def ask_rag(query: str, top_k: int = 5, mode: str = LLM_MODE) -> str:
    hits = retrieve(query, top_k=top_k)
    if not hits:
        return "向量库中暂无可用记录，请先运行 Embedding.py。"

    context = "\n".join(
        f"[{d['id']}] (score={s:.3f}) {d['text']}" for d, s in hits
    )

    prompt = (
        "请仅根据以下参考资料回答问题；如果资料中没有明确答案，请直接说明不知道，不要编造。\n\n"
        f"参考资料：\n{context}\n\n"
        f"问题：{query}"
    )
    answer, backend = generate_answer(prompt, mode=mode)
    return f"[{backend}]\n{answer}"


if __name__ == "__main__":
    print(f"已加载向量条数: {len(docs)}")
    print(ask_rag("归零君的超级天才体现在哪儿"))