import os
import sqlite3
import time
from pathlib import Path
from typing import Optional

# ===== 1. 强制禁用残留代理（必须在 import akshare 之前）=====
for k in [
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
    "http_proxy", "https_proxy", "all_proxy"
]:
    os.environ.pop(k, None)

import requests
import pandas as pd

_original_session_request = requests.Session.request

def _no_proxy_request(self, method, url, **kwargs):
    self.trust_env = False
    kwargs["proxies"] = {"http": None, "https": None}
    return _original_session_request(self, method, url, **kwargs)

requests.Session.request = _no_proxy_request

import akshare as ak


# ===== 2. 配置：行情数据单独建库 =====
DATA_DIR = Path(r"D:\Python310\PycharmProjects\CZAI\DataStore")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# 不再写入 quant_memory.db，单独建行情库
MARKET_DB_PATH = DATA_DIR / "market_data.db"

SYMBOLS = ["002593"]
START_DATE = "20250101"
END_DATE = ""          # 留空取到今天
ADJUST = "qfq"         # qfq 前复权 / hfq 后复权 / "" 不复权

MAX_RETRIES = 3
RETRY_SLEEP = 3


# ===== 3. 工具函数 =====
def to_sina_symbol(code: str) -> str:
    code = code.strip().lower()
    if code.startswith(("sh", "sz", "bj")):
        return code
    if code.startswith("6"):
        return f"sh{code}"
    if code.startswith(("0", "3")):
        return f"sz{code}"
    if code.startswith(("4", "8")):
        return f"bj{code}"
    raise ValueError(f"无法识别的股票代码: {code}")


def init_market_db(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS market_bars (
            symbol TEXT NOT NULL,
            freq TEXT NOT NULL,
            ts INTEGER NOT NULL,
            date_text TEXT,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume REAL,
            amount REAL,
            source TEXT,
            pulled_at INTEGER,
            PRIMARY KEY (symbol, freq, ts)
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_market_bars_symbol_ts
        ON market_bars(symbol, ts)
    """)
    conn.commit()


def normalize_sina_df(df: pd.DataFrame, symbol: str, freq: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()

    rename_map = {
        "日期": "date",
        "开盘": "open",
        "最高": "high",
        "最低": "low",
        "收盘": "close",
        "成交量": "volume",
        "成交额": "amount",
    }
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)

    required = ["date", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"新浪返回缺少必要列: {missing}，实际列: {list(df.columns)}")

    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["ts"] = df["date"].str.replace("-", "", regex=False).astype(int)

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "amount" in df.columns:
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    else:
        df["amount"] = None

    df = df.dropna(subset=["open", "high", "low", "close", "volume"]).copy()
    df["symbol"] = symbol
    df["freq"] = freq
    df["source"] = "sina"
    df["pulled_at"] = int(time.time())

    return df[
        ["symbol", "freq", "ts", "date", "open", "high", "low",
         "close", "volume", "amount", "source", "pulled_at"]
    ].rename(columns={"date": "date_text"})


def fetch_sina_daily(code: str, start_date: str, end_date: str, adjust: str) -> pd.DataFrame:
    sina_symbol = to_sina_symbol(code)
    freq = f"1d_{adjust or 'raw'}"

    last_err: Optional[Exception] = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(f"[FETCH] {sina_symbol} {start_date} ~ {end_date or 'today'} adjust={adjust or 'none'} (第 {attempt} 次)")
            kwargs = {
                "symbol": sina_symbol,
                "start_date": start_date,
                "end_date": end_date,
                "adjust": adjust,
            }
            if not end_date:
                kwargs.pop("end_date")

            df = ak.stock_zh_a_daily(**kwargs)
            out = normalize_sina_df(df, symbol=code, freq=freq)
            print(f"[OK] {sina_symbol} 拉取 {len(out)} 行")
            return out
        except Exception as e:
            last_err = e
            print(f"[WARN] 拉取失败: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_SLEEP * attempt)

    raise RuntimeError(f"新浪拉取失败（已重试 {MAX_RETRIES} 次）: {last_err}")


def upsert_market_bars(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    if df.empty:
        return 0

    rows = [
        (
            r["symbol"], r["freq"], int(r["ts"]), r["date_text"],
            float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]),
            float(r["volume"]),
            None if pd.isna(r["amount"]) else float(r["amount"]),
            r["source"], int(r["pulled_at"]),
        )
        for _, r in df.iterrows()
    ]

    conn.executemany("""
        INSERT INTO market_bars (
            symbol, freq, ts, date_text,
            open, high, low, close,
            volume, amount, source, pulled_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol, freq, ts) DO UPDATE SET
            date_text=excluded.date_text,
            open=excluded.open,
            high=excluded.high,
            low=excluded.low,
            close=excluded.close,
            volume=excluded.volume,
            amount=excluded.amount,
            source=excluded.source,
            pulled_at=excluded.pulled_at
    """, rows)
    conn.commit()
    return len(rows)


def main() -> None:
    conn = sqlite3.connect(MARKET_DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL;")
    init_market_db(conn)

    total = 0
    try:
        for code in SYMBOLS:
            df = fetch_sina_daily(code, START_DATE, END_DATE, ADJUST)
            n = upsert_market_bars(conn, df)
            total += n

            if not df.empty:
                print(df.head(3).to_string(index=False))
                print("...")
                print(df.tail(3).to_string(index=False))

            time.sleep(2)

        print(f"\n[完成] 共写入/更新 {total} 行 -> {MARKET_DB_PATH}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()