"""第 9 章: 型番だけが違うチャンクがたくさんあるとき、ベクトル検索と全文検索はどうなるか。

samples/ に、型番違いの製品が並ぶ「製品仕様一覧」（このスクリプトの中で作る架空の文書）を足して検索する。
"""
from ch09_hybrid import Chunk, HybridSearcher, load_chunks, show

# KX-2200〜KX-2219 の 20 機種。型番と数値だけが違う、よく似たチャンクになる
SPEC_CHUNKS = [
    Chunk(0, "製品/製品仕様一覧.md", ["製品仕様一覧", f"KX-22{n:02d}"],
          f"KX-22{n:02d} の印刷速度は毎分 {20 + n * 2} 枚、消費電力は {300 + n * 10} W である。")
    for n in range(20)
]

if __name__ == "__main__":
    chunks = load_chunks()
    for spec in SPEC_CHUNKS:
        spec.chunk_id = len(chunks)
        chunks.append(spec)
    print(f"チャンク数: {len(chunks)}")
    searcher = HybridSearcher(chunks)
    for question in ["KX-2207 の印刷速度は？", "KX-2213 の消費電力は？", "KX-2201 の保証期間は？"]:
        show(searcher, question, top=6)
