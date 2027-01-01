
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import hashlib
import re
from typing import Callable, Optional

import numpy as np
import pandas as pd
from pathlib import Path
from feature_module import build_daily_emotion_features

SPAM_PATTERNS = [
    r"加[vxv微扣q]|企鹅|进群|免费领|荐股|老师|翻倍|开户|佣金",
    r"^[看涨看跌多空加油冲啊！!？?。\s]{1,8}$",
]

BULL_WORDS = (
    "涨停", "拉升", "放量突破", "利好", "中标", "回购", "预增", "扭亏",
    "超预期", "主升", "抢筹", "低吸", "承接强", "重组", "订单",
)
BEAR_WORDS = (
    "跌停", "核按钮", "出货", "砸盘", "减持", "立案", "问询", "预亏",
    "暴雷", "退市", "破位", "割肉", "闷杀", "套牢", "解禁",
)


def normalize_title(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    text = re.sub(r"[【\[].*?[】\]]", "", text)
    return text


def is_spam(title: str) -> bool:
    if not title or len(title) < 2:
        return True
    return any(re.search(pat, title, flags=re.IGNORECASE) for pat in SPAM_PATTERNS)


def rule_score_title(title: str) -> tuple[str, float, float]:
    """返回 (label, score_in_[-1,1], confidence_in_[0,1])"""
    if is_spam(title):
        return "spam", 0.0, 0.9

    bull_hits = sum(1 for w in BULL_WORDS if w in title)
    bear_hits = sum(1 for w in BEAR_WORDS if w in title)
    total = bull_hits + bear_hits

    if total == 0:
        return "neutral", 0.0, 0.25

    raw = (bull_hits - bear_hits) / total
    # 词命中越多，置信度越高，但封顶在 0.75（规则基线不宜给太高）
    conf = min(0.75, 0.35 + 0.15 * total)
    label = "bullish" if raw > 0.1 else ("bearish" if raw < -0.1 else "neutral")
    return label, float(np.clip(raw, -1.0, 1.0)), float(conf)


def extract_text_sentiment(
    df: pd.DataFrame,
    external_scorer: Optional[Callable[[list[str]], list[dict]]] = None,
) -> pd.DataFrame:
    out = df.copy()
    out["clean_title"] = out["title"].map(normalize_title)

    # 1. 去重（优先按 post_id，其次按清洗后标题指纹）
    out["title_fp"] = out["clean_title"].map(
        lambda s: hashlib.md5(s.encode("utf-8")).hexdigest()
    )
    if "post_id" in out.columns:
        has_id = out["post_id"].fillna("").astype(str).str.len() > 0
        df_id = out[has_id].drop_duplicates(subset=["post_id"], keep="first")
        df_noid = out[~has_id].drop_duplicates(subset=["title_fp"], keep="first")
        out = pd.concat([df_id, df_noid], ignore_index=True)
    else:
        out = out.drop_duplicates(subset=["title_fp"], keep="first").reset_index(drop=True)

    # 2. 规则基线
    parsed = out["clean_title"].map(rule_score_title)
    out["rule_label"] = [p[0] for p in parsed]
    out["rule_score"] = [p[1] for p in parsed]
    out["rule_conf"] = [p[2] for p in parsed]

    # 3. 可选接入金融 BERT / 本地 LLM 批量打标（返回 [{"score": float, "confidence": float, "is_relevant": bool}, ...]）
    if external_scorer is not None:
        titles = out["clean_title"].tolist()
        preds = external_scorer(titles)
        out["score"] = [
            float(p["score"]) if p.get("is_relevant", True) else 0.0 for p in preds
        ]
        out["confidence"] = [
            float(p.get("confidence", 0.5)) if p.get("is_relevant", True) else 0.0
            for p in preds
        ]
        out["is_relevant"] = [bool(p.get("is_relevant", True)) for p in preds]
    else:
        out["is_relevant"] = out["rule_label"] != "spam"
        out["score"] = np.where(out["is_relevant"], out["rule_score"], 0.0)
        out["confidence"] = np.where(out["is_relevant"], out["rule_conf"], 0.0)

    return out

class TransformerSentimentScorer:
    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        batch_size: int = 64,
        max_length: int = 128,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()

        # 尽量按 id2label 映射正/负/中性，避免写死下标顺序
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.pos_idx = next((i for i, name in id2label.items() if "pos" in name or "bull" in name), None)
        self.neg_idx = next((i for i, name in id2label.items() if "neg" in name or "bear" in name), None)

    @torch.inference_mode()
    def __call__(self, texts: list[str]) -> list[dict]:
        results: list[dict] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

            for p in probs:
                if self.pos_idx is not None and self.neg_idx is not None:
                    score = float(p[self.pos_idx] - p[self.neg_idx])
                elif probs.shape[1] == 2:
                    score = float(p[1] - p[0])
                else:
                    score = float(p[-1] - p[0])

                eps = 1e-8
                entropy = -float(np.sum(p * np.log(p + eps)))
                max_entropy = float(np.log(max(probs.shape[1], 2)))
                confidence = float(np.clip(1.0 - entropy / max_entropy, 0.0, 1.0))

                results.append(
                    {
                        "is_relevant": True,
                        "score": float(np.clip(score, -1.0, 1.0)),
                        "confidence": confidence,
                    }
                )
        return results

def main():
    csv_path = Path("guba_002593_posts.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"找不到 {csv_path}，先跑爬虫生成 CSV")

    # A. 读取原始帖子表
    raw_df = pd.read_csv(csv_path)
    raw_df["published_at"] = pd.to_datetime(raw_df["published_at"], errors="coerce")
    raw_df = raw_df.dropna(subset=["published_at", "title"]).copy()

    # B. 初始化 Transformer 打标器（替换成你本地缓存或 HF 的中文情绪/金融分类模型）
    model_name = "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"  # 示例名，需确认本地/网络可访问
    scorer = TransformerSentimentScorer(
        model_name=model_name,
        batch_size=64 if torch.cuda.is_available() else 16,
        max_length=128,
    )

    # C. 去重 + 垃圾过滤 + Transformer 批量打标
    scored_df = extract_text_sentiment(raw_df, external_scorer=scorer)
    scored_df.to_parquet("guba_002593_scored.parquet", index=False)

    # D. 构造交易日历（建议直接用 K 线表的 date 列，避免把周末当交易日）
    trade_dates = pd.DatetimeIndex(
        pd.date_range(
            start=scored_df["published_at"].dt.normalize().min(),
            end=scored_df["published_at"].dt.normalize().max(),
            freq="B",  # 仅占位；正式回测请替换为真实 A 股交易日历
        )
    )

    # E. 聚合成日度时序特征（供 LightGBM / PyTorch 读取）
    daily_features = build_daily_emotion_features(
        news_df=scored_df.rename(columns={"score": "score", "confidence": "confidence"}),
        trade_dates=trade_dates,
        halflife_days=5.0,
        z_window=20,
    )
    daily_features.to_parquet("guba_002593_emotion_daily.parquet")
    print(daily_features[["news_count", "sent_mean_w", "decay_sent", "decay_sent_z20"]].tail(10))


if __name__ == "__main__":
    main()