import numpy as np
import requests

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "bge-m3"
CHAT_MODEL = "qwen2.5:7b"

docs = [
    {"id": "doc_1", "text": "团队周会固定在每周三 10:00，导出记录需在会前归档。"},
    {"id": "doc_2", "text": "私有数据不得上传外部 API，本地推理需走内网 Ollama 服务。"},
]

def embed(text: str) -> np.ndarray:
    resp = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": text},
        timeout=60,
    )
    resp.raise_for_status()
    vec = np.array(resp.json()["embeddings"][0], dtype=np.float32)
    return vec / (np.linalg.norm(vec) + 1e-12)  # 归一化后点积即余弦相似度

# 1. 建索引
doc_vecs = np.stack([embed(d["text"]) for d in docs])

def retrieve(query: str, top_k: int = 2):
    q_vec = embed(query)
    scores = doc_vecs @ q_vec
    top_idx = np.argsort(-scores)[:top_k]
    return [(docs[i], float(scores[i])) for i in top_idx]

def ask_rag(query: str) -> str:
    hits = retrieve(query, top_k=2)
    context = "\n".join(
        f"[{d['id']}] (score={s:.3f}) {d['text']}" for d, s in hits
    )

    prompt = (
        "请仅根据以下参考资料回答问题；如果资料中没有明确答案，请直接说明不知道，不要编造。\n\n"
        f"参考资料：\n{context}\n\n"
        f"问题：{query}"
    )

    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0.2},
            "stream": False,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]

print(ask_rag("私有数据能用外部接口吗？"))