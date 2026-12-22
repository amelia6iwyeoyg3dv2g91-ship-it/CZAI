import hashlib
import json
import sqlite3
import time
from typing import Any

import numpy as np
import requests


DB_PATH = r"D:\Python310\PycharmProjects\CZAI\DataStore\quant_memory.db"
TABLE_NAME = "evidence"  # 改成你库里实际的表名
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "qllama/bge-m3"  # 已拉取的向量模型

BATCH_SIZE = 32
MAX_RETRIES = 3
TIMEOUT_SEC = 120

# 常见无意义短句/占位过滤（按你的导出数据调整）
SKIP_EXACT = {"", "撤回了一条消息", "[表情]", "[图片]", "嗯", "哦", "收到", "+1"}

def ensure_columns(conn: sqlite3.Connection) -> None:
    existing = {
        row[1] for row in conn.execute(f"PRAGMA table_info({TABLE_NAME})").fetchall()
    }
    needed = {
        "content_hash": "TEXT",
        "embedding_status": "TEXT DEFAULT 'pending'",
        "embedding_model": "TEXT",
        "embedding_dim": "INTEGER",
        "embedding_blob": "BLOB",
        "retry_count": "INTEGER DEFAULT 0",
        "error_msg": "TEXT",
        "embedded_at": "TEXT",
    }
    for col, col_type in needed.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE {TABLE_NAME} ADD COLUMN {col} {col_type}")
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_emb_status "
        f"ON {TABLE_NAME}(embedding_status, embedding_model)"
    )
    conn.commit()


def calc_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def is_skippable(content: str | None, msg_type: str | None = None) -> bool:
    if msg_type and msg_type in {"system", "revoke", "recall"}:
        return True
    if content is None:
        return True
    text = content.strip()
    if len(text) < 2 or text in SKIP_EXACT:
        return True
    return False


def ollama_embed_batch(texts: list[str]) -> list[np.ndarray]:
    resp = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=TIMEOUT_SEC,
    )
    resp.raise_for_status()
    data = resp.json()
    raw_vecs = data.get("embeddings")
    if not raw_vecs or len(raw_vecs) != len(texts):
        raise ValueError(f"Unexpected /api/embed response: {json.dumps(data)[:300]}")

    vecs: list[np.ndarray] = []
    for v in raw_vecs:
        arr = np.asarray(v, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr = arr / norm
        vecs.append(arr)
    return vecs


def sync_hashes_and_skips(conn: sqlite3.Connection) -> None:
    """把新入库但还没算 hash/状态的记录标记好。"""
    # 若你的表没有 msg_type 列，可把 SELECT 里的 msg_type 改成 NULL
    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({TABLE_NAME})").fetchall()}
    has_msg_type = "msg_type" in cols
    select_sql = (
        f"SELECT chunk_id, content, {'msg_type' if has_msg_type else 'NULL'}, content_hash, embedding_status "
        f"FROM {TABLE_NAME}"
    )

    updates: list[tuple[Any, ...]] = []
    for row_id, content, msg_type, old_hash, status in conn.execute(select_sql):
        text = (content or "").strip()
        new_hash = calc_hash(text) if text else ""
        if is_skippable(text, msg_type):
            if status != "skipped" or old_hash != new_hash:
                updates.append((new_hash, "skipped", row_id))
        else:
            # 内容变了，或从未标记过状态，则重新排入 pending
            if status is None or (old_hash and old_hash != new_hash):
                updates.append((new_hash, "pending", row_id))
            elif old_hash is None:
                updates.append((new_hash, status, row_id))

    if updates:
        conn.executemany(
            f"UPDATE {TABLE_NAME} SET content_hash = ?, embedding_status = ? WHERE chunk_id = ?",
            updates,
        )
        conn.commit()


def run_incremental_embed() -> None:
    conn = sqlite3.connect(DB_PATH)
    try:
        ensure_columns(conn)
        sync_hashes_and_skips(conn)

        total_done = 0
        while True:
            rows = conn.execute(
                f"""
                SELECT chunk_id, content, retry_count
                FROM {TABLE_NAME}
                WHERE embedding_status = 'pending'
                  AND (embedding_model IS NULL OR embedding_model != ? OR embedding_blob IS NULL)
                  AND retry_count < ?
                ORDER BY chunk_id ASC
                LIMIT ?
                """,
                (EMBED_MODEL, MAX_RETRIES, BATCH_SIZE),
            ).fetchall()

            if not rows:
                break

            ids = [r[0] for r in rows]
            texts = [(r[1] or "").strip() for r in rows]
            retries = [r[2] or 0 for r in rows]

            try:
                vecs = ollama_embed_batch(texts)
                now = time.strftime("%Y-%m-%d %H:%M:%S")
                payload = [
                    (
                        EMBED_MODEL,
                        int(vec.shape[0]),
                        vec.tobytes(),
                        now,
                        row_id,
                    )
                    for row_id, vec in zip(ids, vecs)
                ]
                conn.executemany(
                    f"""
                    UPDATE {TABLE_NAME}
                    SET embedding_status = 'done',
                        embedding_model = ?,
                        embedding_dim = ?,
                        embedding_blob = ?,
                        embedded_at = ?,
                        error_msg = NULL
                    WHERE chunk_id = ?
                    """,
                    payload,
                )
                conn.commit()
                total_done += len(ids)
                print(f"[OK] +{len(ids)} (累计 {total_done})")
            except Exception as exc:
                err = str(exc)[:500]
                fail_payload = [
                    (
                        next_retry,
                        "failed" if next_retry >= MAX_RETRIES else "pending",
                        err,
                        row_id,
                    )
                    for row_id, r_cnt in zip(ids, retries)
                    for next_retry in [r_cnt + 1]
                ]
                conn.executemany(
                    f"""
                    UPDATE {TABLE_NAME}
                    SET retry_count = ?,
                        embedding_status = ?,
                        error_msg = ?
                    WHERE chunk_id = ?
                    """,
                    fail_payload,
                )
                conn.commit()
                print(f"[ERR] 批次失败，已记录重试: {err}")
                time.sleep(2)
    finally:
        conn.close()


def search_similar(query: str, top_k: int = 5) -> list[tuple[Any, float, str]]:
    q_vec = ollama_embed_batch([query])[0]
    conn = sqlite3.connect(DB_PATH)
    try:
        rows = conn.execute(
            f"""
            SELECT chunk_id, content, embedding_dim, embedding_blob
            FROM {TABLE_NAME}
            WHERE embedding_status = 'done'
              AND embedding_model = ?
              AND embedding_blob IS NOT NULL
            """,
            (EMBED_MODEL,),
        ).fetchall()
    finally:
        conn.close()

    scored: list[tuple[Any, float, str]] = []
    for row_id, content, dim, blob in rows:
        vec = np.frombuffer(blob, dtype=np.float32)
        if dim and vec.size != dim:
            continue
        score = float(np.dot(vec, q_vec))
        scored.append((row_id, score, content))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


if __name__ == "__main__":
    run_incremental_embed()
    # 冒烟测试：
    # for row_id, score, text in search_similar("周会时间"):
    #     print(f"{score:.3f} | #{row_id} | {text[:80]}")