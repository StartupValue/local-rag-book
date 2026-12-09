"""第 8 章: 全件比較と ANN（IVF-PQ）の速さと取りこぼしを、合成したベクトルで比べる。

本物の埋め込みの代わりに、「まとまり（クラスタ）のある」768 次元の乱数ベクトルを使う。
IVF-PQ のパラメータは iKnow（src/index/ann.py・vector_store.py）と同じ決め方にする:
分割数 = √行数、サブベクトル = 次元 / 16、nprobes = 20、refine_factor = 5。
"""
import math
import shutil
import statistics
import time

import lancedb
import numpy as np
import pyarrow as pa
from lancedb.index import IvfPq

ROWS, DIM, CENTERS, QUERIES, K = 60_000, 768, 1_000, 50, 10
rng = np.random.default_rng(0)


def normalize(m: np.ndarray) -> np.ndarray:
    return (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32)


centers = rng.normal(size=(CENTERS, DIM))
data = normalize(centers[rng.integers(CENTERS, size=ROWS)] + 0.5 * rng.normal(size=(ROWS, DIM)))
queries = normalize(centers[rng.integers(CENTERS, size=QUERIES)] + 0.5 * rng.normal(size=(QUERIES, DIM)))

shutil.rmtree("ann_demo", ignore_errors=True)
db = lancedb.connect("ann_demo")
table = db.create_table("vectors", data=pa.table({
    "id": np.arange(ROWS),
    "vector": pa.FixedSizeListArray.from_arrays(pa.array(data.reshape(-1)), DIM),
}))


def search_all(use_ann: bool) -> tuple[list[list[int]], list[float]]:
    results, times = [], []
    for q in queries:
        started = time.perf_counter()
        query = table.search(q).distance_type("cosine").limit(K).select(["id", "_distance"])
        if use_ann:
            query = query.nprobes(20).refine_factor(5)
        ids = query.to_arrow().column("id").to_pylist()
        times.append((time.perf_counter() - started) * 1000)
        results.append(ids)
    return results, times


exact, exact_ms = search_all(use_ann=False)
truth = [np.argsort(-(data @ q))[:K].tolist() for q in queries]  # numpy の全件の内積
print(f"{ROWS:,} 行 × {DIM} 次元、質問 {QUERIES} 件、上位 {K} 件")
print(f"全件比較: 中央値 {statistics.median(exact_ms):.1f} ms、"
      f"numpy の全件の内積との一致 {np.mean([set(a) == set(b) for a, b in zip(exact, truth)]):.2f}")

partitions, sub_vectors = int(math.sqrt(ROWS)), DIM // 16
started = time.perf_counter()
table.create_index("vector", config=IvfPq(distance_type="cosine", num_partitions=partitions,
                                          num_sub_vectors=sub_vectors))
print(f"IVF-PQ の作成（分割 {partitions}、サブベクトル {sub_vectors}）: {time.perf_counter() - started:.1f} 秒")

approx, approx_ms = search_all(use_ann=True)
recall = np.mean([len(set(a) & set(b)) / K for a, b in zip(approx, truth)])
print(f"IVF-PQ: 中央値 {statistics.median(approx_ms):.1f} ms、Recall@{K}（全件比較に対して）{recall:.3f}")
