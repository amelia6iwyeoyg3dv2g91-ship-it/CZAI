"""
统一流水线：离线入库 + 飞书实时同步 + 向量嵌入

阶段0（可选）：从飞书 im/v1/message.list 拉取群聊消息 -> 写 feishu_messages -> 生成/更新 evidence 块 -> 同步 ChromaDB
阶段1：从 messages.json 读取消息 -> 清洗 -> 切块 -> 写入 SQLite + ChromaDB
阶段2：对 SQLite 中 pending 的记录进行 Ollama 向量化 -> 写回 embedding_blob

用法：
    python pipeline.py                       # 完整流水线：离线入库 -> 向量化
    python pipeline.py --feishu-sync         # 拉取飞书群聊 -> 落库/更新 evidence -> 增量向量化
    python pipeline.py --feishu-only         # 只拉取飞书并更新 SQLite/Chroma，不调 Ollama 向量化
    python pipeline.py --ingest-only         # 只执行 messages.json 数据入库
    python pipeline.py --embed-only          # 只执行向量嵌入
    python pipeline.py --search "查询词"      # 相似度搜索测试
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lark_oapi as lark
from lark_oapi.api.im.v1 import ListMessageRequest, ListMessageResponse
import numpy as np
import requests

# ========================= 配置 =========================
JSON_PATH = Path(r"D:\Python310\PycharmProjects\CZAI\messages.json")
STORE_DIR = Path(r"D:\Python310\PycharmProjects\CZAI\DataStore")
STORE_DIR.mkdir(parents=True, exist_ok=True)

SQLITE_PATH = STORE_DIR / "quant_memory.db"
CHROMA_DIR = STORE_DIR / "chroma_data"
CHROMA_COLLECTION = "quant_archive"

TABLE_NAME = "evidence"
FEISHU_TABLE = "feishu_messages"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "qllama/bge-m3")

FEISHU_APP_ID = os.getenv("FEISHU_APP_ID", "").strip()
FEISHU_APP_SECRET = os.getenv("FEISHU_APP_SECRET", "").strip()
FEISHU_CHAT_ID = os.getenv("FEISHU_CHAT_ID", "oc_dff34d86465c33d8a274720596b56fc7").strip()
FEISHU_PAGE_SIZE = int(os.getenv("FEISHU_PAGE_SIZE", "20"))
FEISHU_MAX_PAGES = int(os.getenv("FEISHU_MAX_PAGES", "20"))

ACL_TAG = "quant_internal"
MAX_GAP_SECONDS = 600
MAX_MSGS_PER_CHUNK = 12
OVERLAP_MSGS = 2

KEEP_TYPES = {"text", "quote", "chatHistory", "link", "file", "voice"}

BATCH_SIZE = 32
MAX_RETRIES = 3
TIMEOUT_SEC = 120

SKIP_EXACT = {"", "撤回了一条消息", "[表情]", "[图片]", "嗯", "哦", "收到", "+1"}


# ========================= 数据库初始化 =========================
def open_sqlite(db_path: Path = SQLITE_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_sqlite(db_path: Path) -> sqlite3.Connection:
    conn = open_sqlite(db_path)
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
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {FEISHU_TABLE} (
            message_id TEXT PRIMARY KEY,
            chat_id TEXT NOT NULL,
            msg_type TEXT,
            sender_id TEXT,
            sender_type TEXT,
            create_time_ms INTEGER,
            update_time_ms INTEGER,
            deleted INTEGER DEFAULT 0,
            updated INTEGER DEFAULT 0,
            content_text TEXT,
            raw_json TEXT,
            synced_at TEXT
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


def upsert_chroma_chunks(chunks: list[dict[str, Any]], chroma_dir: Path = CHROMA_DIR) -> None:
    if not chunks:
        return
    import chromadb

    chroma = chromadb.PersistentClient(path=str(chroma_dir))
    col = chroma.get_or_create_collection(CHROMA_COLLECTION)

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


# ========================= 阶段0：飞书实时同步 =========================
def ms_to_text(ms_val: Any) -> str:
    try:
        ts = int(ms_val) / 1000.0
        return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return ""


def extract_feishu_text(msg_type: str, raw_content: str) -> str:
    if not raw_content:
        return ""
    try:
        payload = json.loads(raw_content)
    except Exception:
        return raw_content.strip()
    if msg_type == "text" and isinstance(payload, dict):
        return str(payload.get("text", "")).strip()
    return ""


def fetch_feishu_messages(
    app_id: str,
    app_secret: str,
    chat_id: str = FEISHU_CHAT_ID,
    page_size: int = FEISHU_PAGE_SIZE,
    max_pages: int = FEISHU_MAX_PAGES,
    log_level: lark.LogLevel = lark.LogLevel.INFO,
) -> list[dict[str, Any]]:
    if not app_id or not app_secret:
        raise RuntimeError("请先设置环境变量 FEISHU_APP_ID 和 FEISHU_APP_SECRET")

    client = (
        lark.Client.builder()
        .app_id(app_id)
        .app_secret(app_secret)
        .log_level(log_level)
        .build()
    )

    items_out: list[dict[str, Any]] = []
    page_token: str | None = None

    for _ in range(max_pages):
        builder = (
            ListMessageRequest.builder()
            .container_id_type("chat")
            .container_id(chat_id)
            .sort_type("ByCreateTimeAsc")
            .page_size(page_size)
            .with_sender_name(False)
        )
        if page_token:
            builder = builder.page_token(page_token)

        response: ListMessageResponse = client.im.v1.message.list(builder.build())
        if not response.success():
            raw_bytes = response.raw.content if (response.raw and response.raw.content) else b""
            raw_text = raw_bytes.decode("utf-8", errors="replace")
            try:
                formatted = json.dumps(json.loads(raw_text), indent=2, ensure_ascii=False)
            except Exception:
                formatted = raw_text
            raise RuntimeError(
                f"message.list failed: code={response.code}, msg={response.msg}, "
                f"log_id={response.get_log_id()}, resp={formatted}"
            )

        data = response.data
        page_items = (data.items if data else None) or []
        for item in page_items:
            raw_item = json.loads(lark.JSON.marshal(item))
            if isinstance(raw_item, dict):
                raw_item.setdefault("chat_id", chat_id)
                items_out.append(raw_item)

        has_more = bool(getattr(data, "has_more", False))
        page_token = getattr(data, "page_token", None)
        if not has_more or not page_token:
            break

    return items_out


def sync_feishu_to_pipeline(
    app_id: str = FEISHU_APP_ID,
    app_secret: str = FEISHU_APP_SECRET,
    chat_id: str = FEISHU_CHAT_ID,
    sqlite_path: Path = SQLITE_PATH,
    chroma_dir: Path = CHROMA_DIR,
    log_level: lark.LogLevel = lark.LogLevel.INFO,
) -> int:
    raw_items = fetch_feishu_messages(
        app_id=app_id,
        app_secret=app_secret,
        chat_id=chat_id,
        log_level=log_level,
    )
    print(f"飞书拉取完成：共 {len(raw_items)} 条（chat_id={chat_id}）")

    conn = init_sqlite(sqlite_path)
    ensure_embedding_columns(conn)

    now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    valid_msgs: list[dict[str, Any]] = []

    with conn:
        for item in raw_items:
            msg_id = str(item.get("message_id") or "").strip()
            if not msg_id:
                continue
            msg_type = str(item.get("msg_type") or "")
            deleted = 1 if item.get("deleted") else 0
            updated = 1 if item.get("updated") else 0
            create_ms = int(item.get("create_time") or 0)
            update_ms = int(item.get("update_time") or create_ms)
            sender = item.get("sender") or {}
            sender_id = str(sender.get("id") or "")
            sender_type = str(sender.get("sender_type") or "")
            raw_content = str((item.get("body") or {}).get("content") or "")
            text = extract_feishu_text(msg_type, raw_content)

            conn.execute(
                f"""
                INSERT INTO {FEISHU_TABLE} (
                    message_id, chat_id, msg_type, sender_id, sender_type,
                    create_time_ms, update_time_ms, deleted, updated,
                    content_text, raw_json, synced_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(message_id) DO UPDATE SET
                    update_time_ms = excluded.update_time_ms,
                    deleted = excluded.deleted,
                    updated = excluded.updated,
                    content_text = excluded.content_text,
                    raw_json = excluded.raw_json,
                    synced_at = excluded.synced_at
                """,
                (
                    msg_id,
                    str(item.get("chat_id") or chat_id),
                    msg_type,
                    sender_id,
                    sender_type,
                    create_ms,
                    update_ms,
                    deleted,
                    updated,
                    text,
                    json.dumps(item, ensure_ascii=False),
                    now_iso,
                ),
            )

            if not deleted and msg_type == "text" and text:
                valid_msgs.append({
                    "msg_id": msg_id,
                    "create_time": create_ms // 1000,
                    "create_time_text": ms_to_text(create_ms),
                    "sender": sender_id or sender_type or "feishu_user",
                    "text": text,
                })

    # 按会话切块并写入 evidence（内容变化时重置 embedding_status 为 pending）
    chunks = build_chunks(
        messages=[
            {
                "id": m["msg_id"],
                "renderType": "text",
                "createTime": m["create_time"],
                "createTimeText": m["create_time_text"],
                "senderDisplayName": m["sender"],
                "content": m["text"],
            }
            for m in valid_msgs
        ],
        conv_id=chat_id,
        conv_name=f"feishu:{chat_id}",
    )

    with conn:
        for c in chunks:
            old_row = conn.execute(
                f"SELECT content_hash FROM {TABLE_NAME} WHERE chunk_id = ?",
                (c["chunk_id"],),
            ).fetchone()
            content_changed = (old_row is None) or (old_row[0] != c["content_hash"])

            conn.execute(
                f"""
                INSERT INTO {TABLE_NAME} (
                    chunk_id, conversation_id, conversation_name, acl_tag,
                    start_time, end_time, start_time_text, msg_ids, content, content_hash,
                    embedding_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
                ON CONFLICT(chunk_id) DO UPDATE SET
                    conversation_name = excluded.conversation_name,
                    start_time = excluded.start_time,
                    end_time = excluded.end_time,
                    start_time_text = excluded.start_time_text,
                    msg_ids = excluded.msg_ids,
                    content = excluded.content,
                    content_hash = excluded.content_hash,
                    embedding_status = CASE
                        WHEN {TABLE_NAME}.content_hash != excluded.content_hash
                             OR {TABLE_NAME}.embedding_blob IS NULL
                        THEN 'pending'
                        ELSE {TABLE_NAME}.embedding_status
                    END
                """,
                (
                    c["chunk_id"], c["conversation_id"], c["conversation_name"], c["acl_tag"],
                    c["start_time"], c["end_time"], c["start_time_text"], c["msg_ids"],
                    c["content"], c["content_hash"],
                ),
            )
            if content_changed:
                conn.execute(
                    f"UPDATE {TABLE_NAME} SET retry_count = 0, error_msg = NULL WHERE chunk_id = ?",
                    (c["chunk_id"],),
                )
    conn.close()

    upsert_chroma_chunks(chunks, chroma_dir=chroma_dir)
    print(f"飞书同步完成：有效文本 {len(valid_msgs)} 条 -> 合并 {len(chunks)} 个 evidence 块")
    return len(chunks)


# ========================= 阶段1：离线数据入库 =========================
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


def ingest_data(
    json_path: Path = JSON_PATH,
    sqlite_path: Path = SQLITE_PATH,
    chroma_dir: Path = CHROMA_DIR,
) -> int:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    conv = data.get("conversation", {})
    conv_id = conv.get("username", "unknown")
    conv_name = conv.get("displayName", "unknown")
    messages = data.get("messages", [])

    chunks = build_chunks(messages, conv_id, conv_name)
    print(f"原始消息 {len(messages)} 条 -> 清洗切块后 {len(chunks)} 块")

    conn = init_sqlite(sqlite_path)
    ensure_embedding_columns(conn)
    with conn:
        for c in chunks:
            conn.execute(f"""
                INSERT INTO {TABLE_NAME} (
                    chunk_id, conversation_id, conversation_name, acl_tag,
                    start_time, end_time, start_time_text, msg_ids, content, content_hash,
                    embedding_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
                ON CONFLICT(chunk_id) DO UPDATE SET
                    conversation_id = excluded.conversation_id,
                    conversation_name = excluded.conversation_name,
                    acl_tag = excluded.acl_tag,
                    start_time = excluded.start_time,
                    end_time = excluded.end_time,
                    start_time_text = excluded.start_time_text,
                    msg_ids = excluded.msg_ids,
                    content = excluded.content,
                    content_hash = excluded.content_hash,
                    embedding_status = CASE
                        WHEN {TABLE_NAME}.content_hash != excluded.content_hash
                             OR {TABLE_NAME}.embedding_blob IS NULL
                        THEN 'pending'
                        ELSE {TABLE_NAME}.embedding_status
                    END
            """, (
                c["chunk_id"], c["conversation_id"], c["conversation_name"], c["acl_tag"],
                c["start_time"], c["end_time"], c["start_time_text"], c["msg_ids"],
                c["content"], c["content_hash"],
            ))
    conn.close()

    upsert_chroma_chunks(chunks, chroma_dir=chroma_dir)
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
    conn = open_sqlite(db_path)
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
    conn = open_sqlite(db_path)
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
def main() -> None:
    parser = argparse.ArgumentParser(description="统一入库 + 飞书同步 + 向量化流水线")
    parser.add_argument("--ingest-only", action="store_true", help="只执行 messages.json 数据入库")
    parser.add_argument("--feishu-only", action="store_true", help="只拉取飞书并更新 SQLite/Chroma")
    parser.add_argument("--feishu-sync", action="store_true", help="拉取飞书并执行增量向量嵌入")
    parser.add_argument("--embed-only", action="store_true", help="只执行向量嵌入")
    parser.add_argument("--search", type=str, metavar="QUERY", help="执行相似度搜索测试")
    parser.add_argument("--debug-feishu", action="store_true", help="开启 lark_oapi DEBUG 日志")
    args = parser.parse_args()

    log_level = lark.LogLevel.DEBUG if args.debug_feishu else lark.LogLevel.INFO

    if args.ingest_only:
        ingest_data()
    elif args.feishu_only:
        sync_feishu_to_pipeline(log_level=log_level)
    elif args.feishu_sync:
        sync_feishu_to_pipeline(log_level=log_level)
        run_incremental_embed()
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