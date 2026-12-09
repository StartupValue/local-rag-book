"""第 16 章: 再ランキングの入力に「ファイル名 › 見出しの階層」を付けると順位がどう変わるかを測る。

ch15_retrieval_eval.py と同じフォルダに置いて実行する。
使い方: python ch16_rerank_prefix.py [samples のフォルダ] [評価データ ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

from ch15_retrieval_eval import (EMBED_MODEL, RERANK_K, RERANK_MODEL, Embedder, Reranker, build_fts,
                                 first_hit_rank, fulltext_search, load_chunks, rrf, summarize)

SAMPLES = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
GOLD_FILES = [Path(p) for p in sys.argv[2:]] or [Path("ch15_gold.jsonl")]

chunks = load_chunks(SAMPLES)
questions = [json.loads(line) for path in GOLD_FILES
             for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
embedder, reranker = Embedder(EMBED_MODEL), Reranker(RERANK_MODEL)
doc_vectors = embedder.embed([c["embed_input"] for c in chunks], "検索文書: ")
fts = build_fts(chunks)

ranks = {"text": [], "prefixed": []}
print("問   | 本文だけ      | 接頭辞あり    | 質問")
for q in questions:
    gold = {c["id"] for c in chunks for ev in q["evidence"]
            if c["file"] == ev["file"] and c["heading"] == ev["heading"]}
    query_vector = embedder.embed([q["question"]], "検索クエリ: ")[0]
    vector_ranked = [int(i) for i in np.argsort(-(doc_vectors @ query_vector))[:40]]
    fused = rrf([vector_ranked, fulltext_search(fts, q["question"], 40)])[:RERANK_K]
    cells = []
    for mode, field in (("text", "text"), ("prefixed", "embed_input")):
        scores = reranker.score(q["question"], [chunks[c][field] for c in fused])
        order = sorted(range(len(fused)), key=lambda i: -scores[i])
        ranked = [fused[i] for i in order]
        if gold:
            rank = first_hit_rank(ranked, gold)
            ranks[mode].append(rank)
            cells.append(f"{rank or '-'} 位 ({scores[order[0]]:.3f})")
        else:
            cells.append(f"(無) ({scores[order[0]]:.3f})")
    print(f"{q['id']}  | {cells[0]:<12} | {cells[1]:<12} | {q['question']}")

print()
print("方式       Recall@10   MRR    Hit@1  Hit@3   （答えのある問 %d 問）" % len(ranks["text"]))
for mode, values in ranks.items():
    s = summarize(values)
    print(f"{mode:<10} {s['Recall@10']:>8.3f} {s['MRR']:>7.3f} {s['Hit@1']:>6.3f} {s['Hit@3']:>6.3f}")
