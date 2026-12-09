"""第 10 章: 第 9 章のハイブリッド検索の候補を、クロスエンコーダで再ランキングする。

ch09_hybrid.py と同じフォルダに置いて実行する。
"""
import os
import statistics
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ch09_hybrid import HybridSearcher, load_chunks

RERANK_MODEL = os.environ.get("RERANK_MODEL_DIR", "hotchpotch/japanese-reranker-cross-encoder-large-v1")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
RERANK_K = 30  # 再ランキングする統合後の上位件数（iKnow の既定値）


class Reranker:
    def __init__(self, name: str = RERANK_MODEL):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        dtype = torch.float16 if DEVICE == "mps" else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(name, dtype=dtype).to(DEVICE).eval()

    def score(self, query: str, passages: list[str], batch_size: int = 16) -> list[float]:
        scores: list[float] = []
        for start in range(0, len(passages), batch_size):
            batch = passages[start:start + batch_size]
            # 質問と文書を「組」にして 1 つの入力にする（[CLS] 質問 [SEP] 文書 [SEP]）
            inputs = self.tokenizer([query] * len(batch), batch, padding=True, truncation=True,
                                    max_length=512, return_tensors="pt").to(DEVICE)
            with torch.inference_mode():
                logits = self.model(**inputs).logits.float()
            scores.extend(torch.sigmoid(logits[:, 0]).cpu().tolist())  # 出力 1 つを 0〜1 に
        return scores


def rerank(reranker: Reranker, searcher: HybridSearcher, question: str) -> list[tuple[int, float, int]]:
    """[(chunk_id, 再ランキングの点数, RRF の順位)] を点数の高い順に返す。"""
    fused = searcher.search(question)["fused"][:RERANK_K]
    texts = [searcher.chunks[i].text for i, _ in fused]  # 本文だけを渡す（iKnow と同じ）
    scores = reranker.score(question, texts)
    rows = [(chunk_id, score, rrf_rank) for rrf_rank, ((chunk_id, _), score) in enumerate(zip(fused, scores), 1)]
    return sorted(rows, key=lambda row: -row[1])


def show(reranker: Reranker, searcher: HybridSearcher, question: str, top: int = 5) -> None:
    rows = rerank(reranker, searcher, question)
    print(f"\n質問: {question}")
    for rank, (chunk_id, score, rrf_rank) in enumerate(rows[:top], start=1):
        print(f"  {rank}. {score:.4f}  (RRF {rrf_rank:2d} 位)  {searcher.chunks[chunk_id].label()}")


if __name__ == "__main__":
    print(f"デバイス: {DEVICE}")
    chunks = load_chunks()
    searcher = HybridSearcher(chunks)
    reranker = Reranker()

    print("\n===== 資料に答えがある質問 =====")
    for question in ["KX-2210 の保証期間は？", "出張手当はいくら？", "日当はいくら？",
                     "パスワードは何文字以上にしますか？", "タクシーはいつ使えますか？"]:
        show(reranker, searcher, question)

    print("\n===== 第 9 章で RRF が同点になった例（本文だけを埋め込んだ索引） =====")
    body_only = HybridSearcher(chunks, use_prefix=False, embedder=searcher.embedder)
    show(reranker, body_only, "KX-2210 の保証期間は？")

    print("\n===== 資料に答えが無い質問（最高点だけ） =====")
    for question in ["社員食堂の営業時間は？", "来年の株価は？", "海外出張の日当はいくらですか？",
                     "KX-2200 の保証期間は？", "TN-55 はどのプリンター用のトナーですか？",
                     "年次有給休暇は入社 1 年後に何日もらえますか？", "育児休業は何か月取れますか？"]:
        rows = rerank(reranker, searcher, question)
        chunk_id, score, _ = rows[0]
        print(f"  最高点 {score:.4f}  {question}  → 1 位: {searcher.chunks[chunk_id].label()}")

    print("\n===== 処理時間（5 回の中央値） =====")
    passages = [c.text for c in chunks] + [c.text for c in chunks[:2]]  # 28 件 + 2 件 = 30 件
    reranker.score("出張の日当は？", passages)  # 1 回目は準備に時間がかかるので測らない
    elapsed = []
    for _ in range(5):
        start = time.perf_counter()
        reranker.score("出張の日当は？", passages)
        elapsed.append((time.perf_counter() - start) * 1000)
    print(f"  再ランキング 30 件（短いチャンク）: {statistics.median(elapsed):.0f} ミリ秒")
    # 実際のチャンク（400〜600 トークン）に近づけるため、全文書の本文をつないだ長い文を 30 件にする
    long_text = "\n".join(c.text for c in chunks)
    tokens = len(reranker.tokenizer(long_text)["input_ids"])
    for count in (10, 30, 60):
        long_passages = [long_text[i * 7:] for i in range(count)]  # 中身を少しずつずらす
        elapsed = []
        for _ in range(5):
            start = time.perf_counter()
            reranker.score("出張の日当は？", long_passages)
            elapsed.append((time.perf_counter() - start) * 1000)
        print(f"  再ランキング {count} 件（1 件 {tokens} トークン → 512 で切り詰め）: "
              f"{statistics.median(elapsed):.0f} ミリ秒")
    elapsed = []
    for _ in range(5):
        start = time.perf_counter()
        searcher.embedder.embed(["出張の日当は？"], is_query=True)
        elapsed.append((time.perf_counter() - start) * 1000)
    print(f"  質問の埋め込み 1 件（CPU）: {statistics.median(elapsed):.0f} ミリ秒")
