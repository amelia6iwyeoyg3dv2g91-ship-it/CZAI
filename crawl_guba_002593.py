import os

# 清理系统代理环境变量，避免请求国内站点报 ProxyError
for var in (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
):
    os.environ.pop(var, None)

import random
import re
import time
from datetime import datetime
from typing import Dict, List, Optional
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://guba.eastmoney.com"
STOCK_CODE = "002593"  # 日上集团

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Referer": f"https://guba.eastmoney.com/list,{STOCK_CODE}.html",
}


def normalize_time_str(raw: str, ref_dt: datetime) -> str:
    """将股吧常见的 '12-31 14:20' 或 '2026-12-31 14:20' 尽量规整为标准格式"""
    raw = (raw or "").strip()
    if not raw:
        return ""
    if re.match(r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}", raw):
        return raw
    if re.match(r"^\d{2}-\d{2}\s+\d{2}:\d{2}$", raw):
        return f"{ref_dt.year}-{raw}"
    return raw


def parse_count(text: str) -> int:
    """把 '1.2万' 或 '356' 转成整数"""
    text = (text or "").strip().replace(",", "")
    if not text:
        return 0
    if text.endswith("万"):
        try:
            return int(float(text[:-1]) * 10000)
        except ValueError:
            return 0
    try:
        return int(float(text))
    except ValueError:
        return 0


def parse_list_page(html: str, stock_code: str, page: int) -> List[Dict]:
    """解析股吧列表页 HTML，兼容常见 listitem/articleh 结构"""
    soup = BeautifulSoup(html, "lxml")
    now_dt = datetime.now()
    crawled_at = now_dt.strftime("%Y-%m-%d %H:%M:%S")

    rows: List[Dict] = []

    # 东财股吧新版常用 tr.listitem，老版常用 div.articleh
    items = soup.select("tr.listitem")
    if not items:
        items = soup.select("div.articleh")

    for item in items:
        # 标题与链接
        a_tag = (
            item.select_one("div.title a")
            or item.select_one("span.l3 a")
            or item.select_one("a[href*='/news,']")
        )
        if not a_tag:
            continue

        title = a_tag.get("title") or a_tag.get_text(strip=True)
        href = a_tag.get("href", "")
        full_url = urljoin(BASE_URL, href)

        # 提取 post_id
        m = re.search(r",(\d+)\.html", full_url)
        post_id = m.group(1) if m else ""

        # 阅读数、评论数
        read_el = item.select_one("div.read") or item.select_one("span.l1")
        reply_el = item.select_one("div.reply") or item.select_one("span.l2")
        views = parse_count(read_el.get_text(strip=True) if read_el else "0")
        comments = parse_count(reply_el.get_text(strip=True) if reply_el else "0")

        # 作者
        author_el = item.select_one("div.author") or item.select_one("span.l4")
        author = author_el.get_text(strip=True) if author_el else ""

        # 最后更新时间/发布时间
        time_el = item.select_one("div.update") or item.select_one("span.l5")
        raw_time = time_el.get_text(strip=True) if time_el else ""
        published_at = normalize_time_str(raw_time, now_dt)

        rows.append(
            {
                "stock_code": stock_code,
                "post_id": post_id,
                "title": title,
                "author": author,
                "views": views,
                "comments": comments,
                "published_at_raw": raw_time,
                "published_at": published_at,
                "crawled_at": crawled_at,
                "page": page,
                "url": full_url,
            }
        )

    return rows


def crawl_guba_pages(
    stock_code: str = STOCK_CODE,
    max_pages: int = 5,
    sleep_range: tuple = (1.5, 3.0),
    timeout: int = 15,
) -> pd.DataFrame:
    session = requests.Session()
    session.trust_env = False  # 强制忽略系统环境变量代理
    session.headers.update(HEADERS)

    all_rows: List[Dict] = []

    for page in range(1, max_pages + 1):
        # f_{page} 按发帖时间排序的常见列表页；去掉 NaN 和异常 tab 参数更稳定
        url = f"{BASE_URL}/list,{stock_code},f_{page}.html"
        if page == 1:
            url = f"{BASE_URL}/list,{stock_code}.html"

        print(f"[INFO] 正在抓取第 {page}/{max_pages} 页: {url}")

        resp: Optional[requests.Response] = None
        for attempt in range(1, 4):
            try:
                resp = session.get(url, timeout=timeout)
                resp.raise_for_status()
                resp.encoding = resp.apparent_encoding or "utf-8"
                break
            except Exception as e:
                print(f"[WARN] 第 {page} 页第 {attempt} 次请求失败: {e}")
                time.sleep(2 * attempt)

        if resp is None:
            print(f"[ERROR] 第 {page} 页跳过")
            continue

        page_rows = parse_list_page(resp.text, stock_code=stock_code, page=page)
        print(f"[INFO] 第 {page} 页解析到 {len(page_rows)} 条帖子")

        if not page_rows:
            print(
                "[WARN] 未解析到帖子，可能是页面改版为前端动态渲染或触发反爬，请检查返回的 HTML。"
            )
            break

        all_rows.extend(page_rows)
        time.sleep(random.uniform(*sleep_range))

    df = pd.DataFrame(all_rows)
    if not df.empty:
        # 去重（优先按 post_id，无 post_id 按 url）
        df = df.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)
    return df


if __name__ == "__main__":
    df_posts = crawl_guba_pages(stock_code="002593", max_pages=5)
    print(f"\n共抓到 {len(df_posts)} 条去重后的帖子：")
    if not df_posts.empty:
        print(df_posts[["published_at", "views", "comments", "title"]].head(10))

        out_csv = f"guba_{STOCK_CODE}_posts.csv"
        df_posts.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"\n已保存到: {out_csv}")