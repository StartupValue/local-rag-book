"""第 11 章: 宿泊費を聞く質問の言い回しで、宿泊費のチャンクが何位に来るかを見る。

1 つ目は、ch11_rewrite.py の初期の版（1 問目の回答を手で書いていた版。出力は上書き済み）の書き換え結果。本では使わない。
"""
from ch09_hybrid import HybridSearcher, load_chunks
from ch10_rerank import Reranker, rerank

chunks = load_chunks()
searcher = HybridSearcher(chunks)
reranker = Reranker()
for query in ["2026 年 4 月改定の出張旅費規程で国内出張の宿泊費はいくらですか？",
              "出張の宿泊費はいくらですか？",          # 比較用に手で書いた質問
              "東京に出張するときの宿泊費の上限は？"]:  # 比較用に手で書いた質問
    print(f"\n検索する質問: {query}")
    for rank, (cid, score, _) in enumerate(rerank(reranker, searcher, query)[:4], start=1):
        print(f"  {rank}. {score:.4f}  {searcher.chunks[cid].label()}")
