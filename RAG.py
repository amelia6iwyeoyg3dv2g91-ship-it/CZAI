import sqlite3
from typing import Any

import numpy as np
import requests

DB_PATH = r"D:\Python310\PycharmProjects\CZAI\DataStore\quant_memory.db"
TABLE_NAME = "evidence"

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "qllama/bge-m3"  # 与 Embedding.py 保持一致
CHAT_MODEL = "qwen2.5:3b"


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


def ask_rag(query: str, top_k: int = 5) -> str:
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
    return call_ollama_chat(prompt)


if __name__ == "__main__":
    print(f"已加载向量条数: {len(docs)}")
    print(ask_rag("量化交易需要学什么"))