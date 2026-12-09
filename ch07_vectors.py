"""第 7 章: 埋め込みベクトルの中身を見る・文の組の類似度行列を作る。"""
import numpy as np

from common import QUERY_PREFIX, embed

# 1. ベクトルの形と大きさ
vector = embed(["国内出張の日当は 1 日あたり 2,600 円とする。"])[0]
print(f"次元数: {vector.shape[0]}")
print("先頭の 8 個: " + ", ".join(f"{v:.4f}" for v in vector[:8]))
print(f"長さ（L2 ノルム）: {np.linalg.norm(vector):.4f}")

# 2. 正規化したベクトルでは、内積 = コサイン類似度
a, b = embed(["出張の日当", "出張手当"])
cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
print(f"\n内積 {float(a @ b):.6f} / コサイン類似度 {cosine:.6f}")

# 3. 文の組の類似度行列（どれも「検索文書: 」を付けて埋め込む）
PHRASES = [
    "出張の日当",
    "出張手当",
    "宿泊費の上限",
    "在宅勤務手当",
    "パスワードの長さ",
    "KX-2210 の保証期間",
    "KX-2201 の保証期間",
    "今日の天気",
]
vectors = embed(PHRASES)
matrix = vectors @ vectors.T
width = 10
print("\n類似度行列")
print(" " * 20 + "".join(f"{i + 1:>{width}}" for i in range(len(PHRASES))))
for i, phrase in enumerate(PHRASES):
    print(f"{i + 1}. {phrase:<16}" + "".join(f"{v:>{width}.3f}" for v in matrix[i]))

# 4. 質問と文書: 「出張手当はいくら？」に近い条文の順
passages = [
    "国内出張の日当は 1 日あたり 2,600 円（税込）とする。",
    "在宅勤務手当として月額 3,000 円を支給する。",
    "宿泊費は 1 泊あたり 12,000 円を上限として実費を支給する。",
    "業務システムのパスワードは 12 文字以上とする。",
]
query = embed(["出張手当はいくら？"], QUERY_PREFIX)[0]
sims = embed(passages) @ query
print("\n質問: 出張手当はいくら？")
for i in np.argsort(-sims):
    print(f"  {sims[i]:.3f}  {passages[i]}")
