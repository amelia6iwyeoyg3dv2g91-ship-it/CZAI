"""
统一流水线：数据入库 + 向量嵌入

阶段1：从 messages.json 读取消息 -> 清洗 -> 切块 -> 写入 SQLite + ChromaDB
阶段2：对 SQLite 中 pending 的记录进行 Ollama 向量化 -> 写回 embedding_blob

用法：
    python pipeline.py                  # 完整流水线：入库 -> 向量化
    python pipeline.py --ingest-only    # 只执行数据入库
    python pipeline.py --embed-only     # 只执行向量嵌入
    python pipeline.py --search "查询词" # 相似度搜索测试
"""

import argparse
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests

# ========================= 配置 =========================
JSON_PATH = Path(r"D:\Python310\PycharmProjects\CZAI\messages.json")
STORE_DIR = Path(r"D:\Python310\PycharmProjects\CZAI\DataStore")
STORE_DIR.mkdir(parents=True, exist_ok=True)

SQLITE_PATH = STORE_DIR / "quant_memory.db"
CHROMA_DIR = STORE_DIR / "chroma_data"

TABLE_NAME = "evidence"
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "qllama/bge-m3"

ACL_TAG = "quant_internal"
MAX_GAP_SECONDS = 600
MAX_MSGS_PER_CHUNK = 12
OVERLAP_MSGS = 2

KEEP_TYPES = {"text", "quote", "chatHistory", "link", "file", "voice"}

BATCH_SIZE = 32
MAX_RETRIES = 3
TIMEOUT_SEC = 120

SKIP_EXACT = {"", "撤回了一条消息", "[表情]", "[图片]", "嗯", "哦", "收到", "+1"}


# ========================= 阶段1：数据入库 =========================
def init_sqlite(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
            chunk_id TEXT PRIMARY KEY,
            conversation_id TEXT,
            conversation_name TEXT,
            acl_tag TEXT,
            start_time INTEGER,
            end_time INTEGER,
            start_time_text TEXT,
            msg_ids TEXT,
            content TEXT,
            content_hash TEXT
        )
    """)
    conn.commit()
    return conn


def ensure_embedding_columns(conn: sqlite3.Connection) -> None:
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({TABLE_NAME})").fetchall()}
    needed = {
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


def clean_message(msg: dict) -> dict | None:
    rtype = msg.get("renderType", "")
    if rtype not in KEEP_TYPES:
        return None
    text = (msg.get("content") or "").strip()
    if rtype == "voice":
        text = (msg.get("voiceTranscript") or "").strip()
    elif rtype == "chatHistory":
        title = (msg.get("title") or "").strip()
        text = f"[合并转发: {title}] {text}".strip()
    elif rtype == "quote":
        q_content = (msg.get("quoteContent") or "").strip()
        if q_content:
            text = f"{text} (引用: {q_content})"
    if not text:
        return None
    return {
        "msg_id": msg.get("id") or str(msg.get("serverId", "")),
        "create_time": int(msg.get("createTime") or 0),
        "create_time_text": msg.get("createTimeText") or "",
        "sender": msg.get("senderDisplayName") or msg.get("senderUsername") or "未知",
        "text": text,
    }


def build_chunks(messages: list[dict], conv_id: str, conv_name: str) -> list[dict]:
    seen = set()
    cleaned = []
    for m in messages:
        item = clean_message(m)
        if not item or item["msg_id"] in seen:
            continue
        seen.add(item["msg_id"])
        cleaned.append(item)

    cleaned.sort(key=lambda x: (x["create_time"], x["msg_id"]))

    chunks = []
    buf = []
    for item in cleaned:
        time_gap_too_big = (
            buf and (item["create_time"] - buf[-1]["create_time"]) > MAX_GAP_SECONDS
        )
        if time_gap_too_big or len(buf) >= MAX_MSGS_PER_CHUNK:
            chunks.append(make_chunk_record(buf, conv_id, conv_name))
            buf = buf[-OVERLAP_MSGS:] if not time_gap_too_big else []
        buf.append(item)

    if buf:
        chunks.append(make_chunk_record(buf, conv_id, conv_name))

    return chunks


def make_chunk_record(buf: list[dict], conv_id: str, conv_name: str) -> dict:
    lines = [
        f"[{m['create_time_text']}] {m['sender']}: {m['text']}"
        for m in buf
    ]
    content = "\n".join(lines)
    msg_ids = [m["msg_id"] for m in buf]
    raw_key = f"{conv_id}|{'|'.join(msg_ids)}"
    chunk_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]
    chunk_id = f"E_{chunk_hash}"

    return {
        "chunk_id": chunk_id,
        "conversation_id": conv_id,
        "conversation_name": conv_name,
        "acl_tag": ACL_TAG,
        "start_time": buf[0]["create_time"],
        "end_time": buf[-1]["create_time"],
        "start_time_text": buf[0]["create_time_text"],
        "msg_ids": json.dumps(msg_ids, ensure_ascii=False),
        "content": content,
        "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }


def ingest_data(json_path: Path = JSON_PATH,
                sqlite_path: Path = SQLITE_PATH,
                chroma_dir: Path = CHROMA_DIR) -> int:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    conv = data.get("conversation", {})
    conv_id = conv.get("username", "unknown")
    conv_name = conv.get("displayName", "unknown")
    messages = data.get("messages", [])

    chunks = build_chunks(messages, conv_id, conv_name)
    print(f"原始消息 {len(messages)} 条 -> 清洗切块后 {len(chunks)} 块")

    import chromadb

    conn = init_sqlite(sqlite_path)
    with conn:
        for c in chunks:
            conn.execute(f"""
                INSERT OR REPLACE INTO {TABLE_NAME} (
                    chunk_id, conversation_id, conversation_name, acl_tag,
                    start_time, end_time, start_time_text, msg_ids, content, content_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                c["chunk_id"], c["conversation_id"], c["conversation_name"], c["acl_tag"],
                c["start_time"], c["end_time"], c["start_time_text"], c["msg_ids"],
                c["content"], c["content_hash"],
            ))
    conn.close()

    chroma = chromadb.PersistentClient(path=str(chroma_dir))
    col = chroma.get_or_create_collection("quant_archive")

    batch_size = 64
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        col.upsert(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["content"] for c in batch],
            metadatas=[{
                "acl_tag": c["acl_tag"],
                "conversation_id": c["conversation_id"],
                "conversation_name": c["conversation_name"],
                "start_time": c["start_time"],
                "start_time_text": c["start_time_text"],
            } for c in batch],
        )

    print(f"入库完成！SQLite: {sqlite_path} | ChromaDB: {chroma_dir}")
    return len(chunks)


# ========================= 阶段2：向量嵌入 =========================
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


def run_incremental_embed(db_path: Path = SQLITE_PATH) -> int:
    conn = sqlite3.connect(db_path)
    try:
        ensure_embedding_columns(conn)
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
                    (EMBED_MODEL, int(vec.shape[0]), vec.tobytes(), now, row_id)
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
                    (next_retry, "failed" if next_retry >= MAX_RETRIES else "pending", err, row_id)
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
    return total_done


def search_similar(query: str, top_k: int = 5, db_path: Path = SQLITE_PATH) -> list[tuple[Any, float, str]]:
    q_vec = ollama_embed_batch([query])[0]
    conn = sqlite3.connect(db_path)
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


# ========================= 主入口 =========================
def main():
    parser = argparse.ArgumentParser(description="统一入库 + 向量化流水线")
    parser.add_argument("--ingest-only", action="store_true", help="只执行数据入库")
    parser.add_argument("--embed-only", action="store_true", help="只执行向量嵌入")
    parser.add_argument("--search", type=str, metavar="QUERY", help="执行相似度搜索测试")
    args = parser.parse_args()

    if args.ingest_only:
        ingest_data()
    elif args.embed_only:
        run_incremental_embed()
    elif args.search:
        results = search_similar(args.search, top_k=3)
        print(f"找到 {len(results)} 条结果")
        for rid, score, txt in results:
            print(f"  {score:.3f} | #{rid} | {txt[:80]}")
    else:
        ingest_data()
        run_incremental_embed()


if __name__ == "__main__":
    main()