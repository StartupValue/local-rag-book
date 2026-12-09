"""第 6 章: 埋め込みの入力に「ファイル名 › 見出しの階層」を付けると、検索の順位はどう変わるか。"""
from common import QUERY_PREFIX, build_sections, embed, label, read_samples, with_prefix

# この実験のためだけに足す文書。本文に主語（何の規程か）が書かれていない条文を含む
EXTRA_DOC = ("慶弔見舞金規程.md", """# 慶弔見舞金規程

## 第 1 条 支給額
本人が結婚したときは 30,000 円、子が生まれたときは 10,000 円を支給する。

## 第 2 条 申請の期限
前条の申請は、事由が生じた日から 3 か月以内に行う。
""")

# (質問, 正解のチャンクを見分ける文字列: ファイル名の一部と見出しの一部)
QUESTIONS = [
    ("出張でグリーン車に乗れるのはどんなとき？", "2026", "第 4 条"),
    ("出張旅費の精算の期限は？", "2026", "第 5 条"),
    ("2026 年の規程で、宿泊費の上限はいくら？", "2026", "第 3 条"),
    ("2025 年の規程で、日当はいくら？", "2025", "第 2 条"),
    ("在宅勤務は週に何日までできる？", "在宅", "第 4 条"),
    ("KX-2210 のトナーの品番は？", "製品", "トナー"),
    ("有給休暇は何日前までに申請する？", "休暇", "第 1 条"),
    ("スマートフォンをなくしたらどうする？", "セキュリティ", "第 3 条"),
    ("慶弔見舞金の申請はいつまでにする？", "慶弔", "第 2 条"),
]

chunks = build_sections(read_samples() + [EXTRA_DOC])
print(f"チャンク数: {len(chunks)}")

plain = embed([c["text"] for c in chunks])
prefixed = embed([with_prefix(c) for c in chunks])
queries = embed([q for q, _, _ in QUESTIONS], QUERY_PREFIX)

for (question, file_key, heading_key), q in zip(QUESTIONS, queries):
    answer = next(i for i, c in enumerate(chunks)
                  if file_key in c["file"] and any(heading_key in h for h in c["path"]))
    print(f"質問: {question}（正解: {label(chunks[answer])}）")
    for name, matrix in (("接頭辞なし", plain), ("接頭辞あり", prefixed)):
        sims = (matrix @ q).tolist()
        order = sorted(range(len(chunks)), key=lambda i: -sims[i])
        rank = order.index(answer) + 1
        rival = next(i for i in order if i != answer)  # 正解以外で最も近いチャンク
        print(f"  {name}: 正解 {rank} 位（{sims[answer]:.3f}） / "
              f"正解以外の最上位 {label(chunks[rival])}（{sims[rival]:.3f}）")
