"""第 10 章: 再ランキングの処理時間を、件数を変えて 3 回ずつ測る（ぶれの幅を見るため）。"""
import statistics
import time

from ch09_hybrid import load_chunks
from ch10_rerank import DEVICE, Reranker

chunks = load_chunks()
reranker = Reranker()
long_text = "\n".join(c.text for c in chunks)  # 512 トークンを超える長い文（512 で切り詰められる）
reranker.score("出張の日当は？", [long_text] * 4)  # 準備のための 1 回目は測らない
print(f"デバイス: {DEVICE}")
for round_no in range(1, 4):
    row = []
    for count in (1, 10, 30, 60):
        passages = [long_text[i * 7:] for i in range(count)]
        elapsed = []
        for _ in range(5):
            start = time.perf_counter()
            reranker.score("出張の日当は？", passages)
            elapsed.append((time.perf_counter() - start) * 1000)
        row.append(f"{count} 件 {statistics.median(elapsed):5.0f} ms")
    print(f"{round_no} 回目: " + " / ".join(row))
