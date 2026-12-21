import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import chromadb

# ===== 1. 配置路径（全部放在 D 盘非根目录）=====
JSON_PATH = Path(r"D:\Python310\PycharmProjects\CZ AI\messages.json")  # 换成你实际的 json 路径
STORE_DIR = Path(r"D:\Python310\PycharmProjects\CZ AI\DataStore")
STORE_DIR.mkdir(parents=True, exist_ok=True)

SQLITE_PATH = STORE_DIR / "quant_memory.db"
CHROMA_DIR = STORE_DIR / "chroma_data"

ACL_TAG = "quant_internal"          # 权限标签，后续检索前置过滤用
MAX_GAP_SECONDS = 600               # 两条消息间隔超过 10 分钟就切新块
MAX_MSGS_PER_CHUNK = 12             # 单块最多 12 条消息
OVERLAP_MSGS = 2                    # 块与块之间重叠 2 条，避免上下文断裂

# 需要保留的消息类型
KEEP_TYPES = {"text", "quote", "chatHistory", "link", "file", "voice"}


# ===== 2. 初始化 SQLite =====
def init_sqlite(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS evidence (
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


# ===== 3. 清洗单条消息 =====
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


# ===== 4. 按时间窗 + 滑动重叠切块 =====
def build_chunks(messages: list[dict], conv_id: str, conv_name: str) -> list[dict]:
    # 先去重并按时间正序排列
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
            # 如果是因为条数满了而不是跨天/大间隔，保留 overlap 延续语境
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


# ===== 5. 写入 SQLite + ChromaDB =====
def main():
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    conv = data.get("conversation", {})
    conv_id = conv.get("username", "unknown")
    conv_name = conv.get("displayName", "unknown")
    messages = data.get("messages", [])

    chunks = build_chunks(messages, conv_id, conv_name)
    print(f"原始消息 {len(messages)} 条 -> 清洗切块后 {len(chunks)} 块")

    # 写 SQLite（幂等 upsert）
    conn = init_sqlite(SQLITE_PATH)
    with conn:
        for c in chunks:
            conn.execute("""
                INSERT OR REPLACE INTO evidence (
                    chunk_id, conversation_id, conversation_name, acl_tag,
                    start_time, end_time, start_time_text, msg_ids, content, content_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                c["chunk_id"], c["conversation_id"], c["conversation_name"], c["acl_tag"],
                c["start_time"], c["end_time"], c["start_time_text"], c["msg_ids"],
                c["content"], c["content_hash"],
            ))
    conn.close()

    # 写 ChromaDB（幂等 upsert）
    chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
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

    print(f"入库完成！SQLite: {SQLITE_PATH} | ChromaDB: {CHROMA_DIR}")


if __name__ == "__main__":
    main()