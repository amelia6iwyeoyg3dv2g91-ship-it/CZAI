from __future__ import annotations

"""
emotion_timeseries.py —— CZAI 项目：基于情感词典的时间序列情绪分析模块

本模块从 SQLite 的 evidence 表中提取聊天消息，使用基于中文情感词典的
轻量级算法为每条消息打分（范围 [-1.0, 1.0]），并按可配置的时间粒度
（如 1D、6H、7D）聚合成情绪时间序列，计算滚动均值、标准差、Z-Score
并识别情绪突波（spike），最终将结果写入 SQLite 的 message_sentiments 与
emotion_timeseries 两张表，供 GUI 看板或后续分析使用。

主要流程：
    1. init_emotion_tables      —— 初始化情绪相关数据库表
    2. score_text_lexicon       —— 基于词典为单条文本打情感分
    3. parse_ts_to_sec          —— 将时间戳文本解析为 Unix 秒
    4. extract_messages_from_evidence —— 从 evidence 表提取并打分所有消息
    5. compute_timeseries       —— 按时间窗聚合，计算滚动统计与突波标记
    6. run_emotion_pipeline     —— 完整流水线入口（提分 → 入库 → 聚合 → 入库）
    7. main                     —— 命令行入口
"""

import argparse
import json
import math
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 全局配置常量
# ---------------------------------------------------------------------------

DB_PATH = Path(r"D:\Python310\PycharmProjects\CZAI\DataStore\quant_memory.db")

# 正向情感词典：词 -> 权重（越大越正面）。用于词典打分的基础得分。
POS_WORDS = {
    "好": 0.6, "不错": 0.6, "赞": 0.8, "喜欢": 0.8, "成功": 0.9, "清晰": 0.6,
    "突破": 0.9, "稳": 0.7, "认可": 0.7, "开心": 0.8, "期待": 0.7, "厉害": 0.8,
}

# 负向情感词典：词 -> 权重（越小越负面，均为负数）。
NEG_WORDS = {
    "差": -0.7, "崩": -0.9, "失败": -0.9, "卡死": -0.8, "闪退": -0.8, "焦虑": -0.8,
    "烦": -0.7, "垃圾": -0.9, "错误": -0.6, "挂科": -0.9, "绝望": -1.0, "傻子": -0.6,
}

# 程度副词：出现在情感词前时，会将该词的权重乘以 1.25，加强情感强度。
INTENSIFIERS = ("非常", "特别", "极其", "太", "真", "超级", "完全")

# 否定词：出现在情感词前时，会将该词的权重取反（乘以 -0.8），实现情感极性反转。
NEGATORS = ("不", "没", "别", "非", "无")

# 正则：匹配形如 "[2024-06-21 10:00] 张三: 你好" 的单行聊天记录。
#   命名组 ts：时间戳；sender：发送人；text：消息正文。
LINE_RE = re.compile(r"^\[(?P<ts>[^\]]+)\]\s+(?P<sender>[^:：]+)[:：]\s*(?P<text>.+)$")


@dataclass
class ScoredMsg:
    """单条已打分消息的承载结构。

    Attributes:
        msg_id:   消息唯一标识（来自 evidence 表的 msg_ids 索引，或自动生成 chunk_idx）。
        source:   消息来源会话名称（conversation_name）。
        sender:   发送人昵称；未解析到发送人时为 "unknown"。
        ts_sec:   消息时间的 Unix 秒（本地时区）。
        text:     消息纯文本内容。
        score:    情感得分，范围 [-1.0, 1.0]，越正越积极，越负越消极。
        label:    情感标签："positive" / "negative" / "neutral"。
    """
    msg_id: str
    source: str
    sender: str
    ts_sec: int
    text: str
    score: float
    label: str


def init_emotion_tables(conn: sqlite3.Connection) -> None:
    """初始化情绪分析所需的两张 SQLite 表（幂等，重复调用安全）。

    表 1：message_sentiments
        存储每条消息的情感打分结果，主键为 msg_id，支持 INSERT OR REPLACE 幂等写入。

    表 2：emotion_timeseries
        存储按时间窗聚合后的情绪时间序列，主键为 (scope_type, scope_id,
        granularity, bucket_start)，支持不同粒度、不同维度（全局/会话/发送人）的
        情绪快照，并带滚动统计与突波标记。
    """
    # 开启 WAL 日志模式，提升并发读写性能并降低锁竞争。
    conn.execute("PRAGMA journal_mode=WAL;")
    # 设置繁忙超时 30 秒，避免并发写入时立即抛出 "database is locked"。
    conn.execute("PRAGMA busy_timeout=30000;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS message_sentiments (
            msg_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            sender TEXT,
            ts_sec INTEGER NOT NULL,
            score REAL NOT NULL,
            label TEXT NOT NULL,
            text_len INTEGER NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS emotion_timeseries (
            scope_type TEXT NOT NULL,   --聚合维度：global / source / sender
            scope_id TEXT NOT NULL,     --维度标识："all" / 会话名 / 发送人名
            granularity TEXT NOT NULL,  --时间粒度：如 "1d"、"6h"、"7d"
            bucket_start INTEGER NOT NULL,  --时间桶起始 Unix 秒
            bucket_text TEXT NOT NULL,      --时间桶可读文本，如 "2024-06-21 10:00"
            msg_count INTEGER NOT NULL,     --该桶内消息条数
            mean_score REAL NOT NULL,       --该桶内平均情感得分
            pos_ratio REAL NOT NULL,        --正向消息占比 [0,1]
            neg_ratio REAL NOT NULL,        --负向消息占比 [0,1]
            rolling_mean REAL NOT NULL,     --滚动窗口内的平均得分均值
            rolling_std REAL NOT NULL,      --滚动窗口内的平均得分标准差
            z_score REAL NOT NULL,          --当前桶相对滚动均值的 Z-Score
            is_spike INTEGER NOT NULL,      --是否为情绪突波：1=是，0=否
            PRIMARY KEY (scope_type, scope_id, granularity, bucket_start)
        )
        """
    )
    conn.commit()


def score_text_lexicon(text: str) -> tuple[float, str]:
    """基于中文情感词典为单条文本打情感分（无需模型，轻量级离线算法）。

    算法步骤：
        1. 去除首尾空白；空文本直接返回 (0.0, "neutral")。
        2. 遍历正向词典与负向词典，统计每个情感词在文中出现的次数。
        3. 对每个命中的情感词，检查其前 2 个字符：
           - 若包含否定词（不/没/别/非/无），将该词权重取反并衰减（× -0.8）；
           - 若包含程度副词（非常/特别/极其/太/真/超级/完全），将权重放大（× 1.25）。
        4. 累加所有情感词的加权得分得到 total。
        5. 标点修正：感叹号/问号轻微放大正负情绪（最多计 3 个，避免刷屏放大）。
        6. 用 math.tanh 将 total 压缩到 [-1.0, 1.0] 区间，避免极端值。
        7. 按阈值打标签：score >= 0.2 → positive；<= -0.2 → negative；否则 neutral。

    Args:
        text: 待打分的原始消息文本。

    Returns:
        (score, label)：score 四舍五入保留 4 位小数；label 为情感标签字符串。
    """
    cleaned = text.strip()
    if not cleaned:
        # 空文本不携带情感信息，返回中性。
        return 0.0, "neutral"

    total = 0.0
    hits = 0  # 命中情感词的总次数，用于后续判断是否为纯标点句

    # ---- 正向情感词扫描 ----
    for word, weight in POS_WORDS.items():
        cnt = cleaned.count(word)
        if cnt:
            # 取该词首次出现位置前 2 个字符作为上下文，用于检测否定词/程度副词。
            ctx_start = max(0, cleaned.find(word) - 2)
            prefix = cleaned[ctx_start:cleaned.find(word)]
            # 否定词存在：极性反转并衰减（× -0.8），把正面变负面。
            scale = -0.8 if any(n in prefix for n in NEGATORS) else 1.0
            # 程度副词存在：情感强度放大（× 1.25）。
            boost = 1.25 if any(b in prefix for b in INTENSIFIERS) else 1.0
            total += weight * cnt * scale * boost
            hits += cnt

    # ---- 负向情感词扫描 ----
    for word, weight in NEG_WORDS.items():
        cnt = cleaned.count(word)
        if cnt:
            ctx_start = max(0, cleaned.find(word) - 2)
            prefix = cleaned[ctx_start:cleaned.find(word)]
            # 负向词被否定（如“不差”），极性反转并衰减（× -0.6），把负面变正面。
            scale = -0.6 if any(n in prefix for n in NEGATORS) else 1.0
            boost = 1.25 if any(b in prefix for b in INTENSIFIERS) else 1.0
            total += weight * cnt * scale * boost
            hits += cnt

    # ---- 标点与语气轻微放大，避免长句被稀释 ----
    # 感叹号最多计 3 个，每个 +0.05；正句加分、负句减分。
    exclam = min(cleaned.count("!") + cleaned.count("！"), 3) * 0.05
    # 问号最多计 3 个，每个 -0.04；仅在全句无情感词命中时才施加轻微负面。
    quest = min(cleaned.count("?") + cleaned.count("？"), 3) * 0.04
    if total > 0:
        total += exclam
    elif total < 0:
        total -= exclam
    else:
        total -= quest * 0.5 if hits == 0 else 0.0

    # 用 tanh 压缩到 [-1.0, 1.0]，天然抑制极端异常值，且分布更平滑。
    score = max(-1.0, min(1.0, math.tanh(total)))
    if score >= 0.2:
        label = "positive"
    elif score <= -0.2:
        label = "negative"
    else:
        label = "neutral"
    return round(score, 4), label


def parse_ts_to_sec(ts_text: str, fallback_sec: int) -> int:
    """将时间戳文本解析为本地时区的 Unix 秒；全部失败时返回 fallback_sec。

    支持三种常见格式：
        "%Y-%m-%d %H:%M:%S"  (如 2024-06-21 10:00:00)
        "%Y/%m/%d %H:%M:%S"  (如 2024/06/21 10:00:00)
        "%Y-%m-%d %H:%M"     (如 2024-06-21 10:00)

    解析成功后先视作 UTC，再转换为本地时区，最后取 int 时间戳。

    Args:
        ts_text: 时间戳文本。
        fallback_sec: 所有格式均失败时的兜底秒数。

    Returns:
        解析得到的 Unix 秒（int）。
    """
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            dt = datetime.strptime(ts_text.strip(), fmt).replace(tzinfo=timezone.utc).astimezone()
            return int(dt.timestamp())
        except ValueError:
            continue
    return fallback_sec


def extract_messages_from_evidence(conn: sqlite3.Connection) -> list[ScoredMsg]:
    """从 SQLite 的 evidence 表中提取聊天消息、解析发送人/时间并打情感分。

    流程：
        1. 查询 evidence 表中 content 非空的所有行（chunk_id, conversation_name,
           start_time, msg_ids, content）。
        2. 将 msg_ids JSON 字符串反序列化为列表；解析失败则置空。
        3. 按行拆分 content，每行去除空白后过滤空行。
        4. 对每行尝试用 LINE_RE 正则匹配：
           - 匹配成功：提取 sender、text、ts；ts 再经 parse_ts_to_sec 解析。
           - 匹配失败：sender="unknown"，text=整行，ts=块级 fallback 时间。
        5. 对每条消息调用 score_text_lexicon 打分，封装为 ScoredMsg。
        6. 通过 seen_ids 集合去重，避免重复消息重复入库。

    Args:
        conn: 已打开的 sqlite3.Connection。

    Returns:
        list[ScoredMsg]：所有已打分、去重后的消息对象列表。
    """
    rows = conn.execute(
        """
        SELECT chunk_id, conversation_name, start_time, msg_ids, content
        FROM evidence
        WHERE content IS NOT NULL AND content != ''
        """
    ).fetchall()

    seen_ids: set[str] = set()  # 用于全局去重，同一 msg_id 不会被加入两次
    out: list[ScoredMsg] = []
    for chunk_id, conv_name, start_time, msg_ids_json, content in rows:
        # msg_ids 存储在 evidence 表中是 JSON 数组字符串，需反序列化。
        try:
            msg_ids = json.loads(msg_ids_json) if msg_ids_json else []
        except Exception:
            # JSON 格式异常时兜底为空列表，后续按行索引生成合成 msg_id。
            msg_ids = []
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        source = str(conv_name or "evidence")
        fallback_ts = int(start_time or 0)  # 块级起始时间，作为单行解析失败时的兜底

        for idx, line in enumerate(lines):
            # 优先使用 evidence 表记录的第 idx 个 msg_id；越界则生成合成 ID。
            msg_id = str(msg_ids[idx]) if idx < len(msg_ids) else f"{chunk_id}_{idx}"
            if msg_id in seen_ids:
                continue  # 去重：已处理过的消息跳过
            seen_ids.add(msg_id)

            m = LINE_RE.match(line)
            if m:
                # 正则匹配成功：[时间] 发送人: 正文
                sender = m.group("sender").strip()
                text = m.group("text").strip()
                ts_sec = parse_ts_to_sec(m.group("ts"), fallback_ts)
            else:
                # 正则不匹配（如单行纯文本无发送人前缀）：兜底处理。
                sender = "unknown"
                text = line
                ts_sec = fallback_ts

            # 基于情感词典为单条文本打分，得到 score 与 label。
            score, label = score_text_lexicon(text)
            out.append(
                ScoredMsg(
                    msg_id=msg_id,
                    source=source,
                    sender=sender,
                    ts_sec=ts_sec,
                    text=text,
                    score=score,
                    label=label,
                )
            )
    return out


def compute_timeseries(
    df: pd.DataFrame,
    scope_type: str,
    scope_id: str,
    rule: str = "1D",
    window: int = 7,
    spike_z: float = 1.8,
) -> list[tuple]:
    """按时间粒度聚合情感得分，计算滚动统计并识别情绪突波。

    流程：
        1. 若 df 为空，直接返回 []。
        2. 将 ts_sec（Unix 秒）转换为带时区的 datetime，设为 DataFrame 索引并排序。
        3. 使用 pandas.resample(rule) 按指定粒度（如 "1D" 天、"6H" 6小时）分桶，
           聚合计算：
           - msg_count：桶内消息条数；
           - mean_score：桶内平均情感得分；
           - pos_ratio：正向消息占比；
           - neg_ratio：负向消息占比。
        4. 丢弃 msg_count 为 0 的空桶。
        5. 计算 mean_score 的滚动均值（rolling_mean）与滚动标准差（rolling_std），
           窗口大小为 window；标准差不足 window 时填充 0。
        6. 计算 Z-Score = (mean_score - rolling_mean) / rolling_std；
           若 rolling_std 极小（接近 0），Z-Score 强制为 0 以避免除零。
        7. 当 |Z-Score| >= spike_z 时，标记 is_spike=1（情绪突波）。
        8. 将每个桶封装为元组，供后续批量写入 emotion_timeseries 表。

    Args:
        df: 包含 ts_sec、score、label 列的消息 DataFrame。
        scope_type: 聚合维度，"global" / "source" / "sender"。
        scope_id: 维度标识，"all" / 会话名 / 发送人名。
        rule: 重采样规则，pandas 时间偏移字符串，默认 "1D"（每天）。
        window: 滚动窗口大小（桶数），默认 7。
        spike_z: 突波判定的 Z-Score 阈值，默认 1.8。

    Returns:
        list[tuple]：每个元素为
        (scope_type, scope_id, granularity, bucket_start, bucket_text,
         msg_count, mean_score, pos_ratio, neg_ratio,
         rolling_mean, rolling_std, z_score, is_spike)。
    """
    if df.empty:
        return []

    work = df.copy()
    # 将 Unix 秒转为带时区的 pandas 时间戳，统一为本地时区后设为索引并排序。
    work["dt"] = pd.to_datetime(work["ts_sec"], unit="s", utc=True).dt.tz_convert(
        datetime.now().astimezone().tzinfo
    )
    work = work.set_index("dt").sort_index()

    # 按规则分桶聚合：消息数、平均得分、正/负向占比。
    grouped = work.resample(rule).agg(
        msg_count=("score", "count"),
        mean_score=("score", "mean"),
        pos_ratio=("label", lambda s: float((s == "positive").mean())),
        neg_ratio=("label", lambda s: float((s == "negative").mean())),
    )
    # 丢弃无消息的空桶，避免后续滚动计算引入噪声。
    grouped = grouped[grouped["msg_count"] > 0].copy()
    if grouped.empty:
        return []

    # 滚动均值：窗口内 mean_score 的平均值，min_periods=1 保证首桶即可计算。
    rolling_mean = grouped["mean_score"].rolling(window=window, min_periods=1).mean()
    # 滚动标准差：min_periods=2 保证至少两个点才算方差，不足则填充 0。
    rolling_std = (
        grouped["mean_score"]
        .rolling(window=window, min_periods=2)
        .std()
        .fillna(0.0)
    )
    # Z-Score：当前桶得分与滚动均值的偏差，以滚动标准差标准化。
    # rolling_std 极小时强制为 0，防止除以近似于零的数导致异常突波。
    z_score = np.where(
        rolling_std > 1e-6,
        (grouped["mean_score"] - rolling_mean) / rolling_std,
        0.0,
    )
    # |Z-Score| 超过阈值即判定为情绪突波（异常波动），is_spike 存为 0/1。
    is_spike = (np.abs(z_score) >= spike_z).astype(int)

    granularity = rule.lower()
    records: list[tuple] = []
    for ts, row in zip(grouped.index, grouped.itertuples(index=False)):
        bucket_start = int(ts.timestamp())
        bucket_text = ts.strftime("%Y-%m-%d %H:%M")
        i = len(records)
        records.append(
            (
                scope_type,
                scope_id,
                granularity,
                bucket_start,
                bucket_text,
                int(row.msg_count),
                round(float(row.mean_score), 4),
                round(float(row.pos_ratio), 4),
                round(float(row.neg_ratio), 4),
                round(float(rolling_mean.iloc[i]), 4),
                round(float(rolling_std.iloc[i]), 4),
                round(float(z_score[i]), 4),
                int(is_spike[i]),
            )
        )
    return records


def run_emotion_pipeline(
    db_path: Path = DB_PATH,
    rule: str = "1D",
    window: int = 7,
    spike_z: float = 1.8,
) -> dict[str, int]:
    """情绪时间序列分析的完整流水线入口。

    整体步骤：
        1. 连接 SQLite 数据库并初始化 message_sentiments 与 emotion_timeseries 表。
        2. 从 evidence 表提取所有消息，调用 score_text_lexicon 打分，
           得到 ScoredMsg 列表（去重后）。
        3. 将有效时间戳（ts_sec > 0）的消息以 INSERT OR REPLACE 方式
           批量写入 message_sentiments 表（幂等 upsert）。
        4. 从 message_sentiments 读回全部有效记录构建 DataFrame。
        5. 按三个维度分别计算时间序列并聚合：
           - 全局（global, "all"）：所有消息合并为一条全局时间序列。
           - 按会话（source）：每个 conversation_name 一条时间序列。
           - 按发送人（sender）：取发送消息最多的前 10 位发送人，每人一条时间序列。
        6. 将所有聚合记录以 INSERT OR REPLACE 方式批量写入 emotion_timeseries 表。
        7. 统计并返回：已打分消息数、时间序列行数、突波总数。

    Args:
        db_path: SQLite 数据库文件路径，默认使用模块级 DB_PATH。
        rule: 重采样粒度，默认 "1D"。
        window: 滚动窗口大小，默认 7。
        spike_z: 突波 Z-Score 阈值，默认 1.8。

    Returns:
        dict[str, int]：{"scored_msgs": 已打分消息数,
                         "series_rows": 写入的时间序列行数,
                         "spikes": 情绪突波总数}
    """
    conn = sqlite3.connect(str(db_path), timeout=30)
    init_emotion_tables(conn)

    # 第 1 阶段：从 evidence 提取消息并打分。
    msgs = extract_messages_from_evidence(conn)
    with conn:
        # 幂等写入 message_sentiments：相同 msg_id 会被覆盖，重复运行无脏数据。
        conn.executemany(
            """
            INSERT OR REPLACE INTO message_sentiments
                (msg_id, source, sender, ts_sec, score, label, text_len)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (m.msg_id, m.source, m.sender, m.ts_sec, m.score, m.label, len(m.text))
                for m in msgs
                if m.ts_sec > 0  # 仅写入有合法时间戳的消息
            ],
        )

    # 读回所有已打分记录，构建 DataFrame 用于时间序列聚合。
    df = pd.read_sql_query(
        "SELECT msg_id, source, sender, ts_sec, score, label FROM message_sentiments WHERE ts_sec > 0",
        conn,
    )
    if df.empty:
        conn.close()
        return {"scored_msgs": len(msgs), "series_rows": 0, "spikes": 0}

    all_rows: list[tuple] = []

    # 第 2 阶段：按维度聚合时间序列。
    # 维度 A：全局（所有会话合并）
    all_rows.extend(
        compute_timeseries(df, "global", "all", rule=rule, window=window, spike_z=spike_z)
    )

    # 维度 B：按会话（source / conversation_name）分组
    for src, sub in df.groupby("source"):
        all_rows.extend(
            compute_timeseries(sub, "source", str(src), rule=rule, window=window, spike_z=spike_z)
        )

    # 维度 C：按发送人（sender）分组，仅取 Top-10 发消息最多的发送人，
    # 避免为长尾发送人生成过多冗余时间序列。
    top_senders = df["sender"].value_counts().head(10).index.tolist()
    for sender, sub in df[df["sender"].isin(top_senders)].groupby("sender"):
        all_rows.extend(
            compute_timeseries(sub, "sender", str(sender), rule=rule, window=window, spike_z=spike_z)
        )

    # 第 3 阶段：批量写入 emotion_timeseries 表（幂等 upsert）。
    with conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO emotion_timeseries (
                scope_type, scope_id, granularity, bucket_start, bucket_text,
                msg_count, mean_score, pos_ratio, neg_ratio,
                rolling_mean, rolling_std, z_score, is_spike
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            all_rows,
        )

    # 统计突波总数（is_spike=1 的行数）并关闭连接。
    spikes = sum(r[-1] for r in all_rows)
    conn.close()
    return {"scored_msgs": len(msgs), "series_rows": len(all_rows), "spikes": spikes}


def main() -> None:
    """命令行入口。解析用户参数并运行情绪时间序列分析流水线，以 JSON 打印统计结果。"""
    parser = argparse.ArgumentParser(description="CZAI 时间序列情绪分析")
    parser.add_argument("--rule", default="1D", help="重采样周期，如 6H / 1D / 7D")
    parser.add_argument("--window", type=int, default=7, help="滚动窗口大小")
    parser.add_argument("--spike-z", type=float, default=1.8, help="异常波动 Z-score 阈值")
    args = parser.parse_args()

    stats = run_emotion_pipeline(rule=args.rule, window=args.window, spike_z=args.spike_z)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()