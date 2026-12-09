"""第 9 章: FTS5 の trigram が「何に当たり、何に当たらないか」を確かめる。"""
import sqlite3

conn = sqlite3.connect(":memory:")
conn.execute("CREATE VIRTUAL TABLE docs USING fts5(text, tokenize='trigram')")
conn.executemany("INSERT INTO docs(text) VALUES (?)", [
    ("業務用プリンター KX-2210 の保証期間は、購入日から 3 年間である。",),
    ("旧モデル KX-2201 の保証期間は、購入日から 1 年間である。",),
    ("国内出張の日当は 1 日あたり 2,600 円（税込）とする。",),
    ("プリンター ＫＸ－２２１０ の取扱説明書",),  # 全角で書かれた型番
])
print(f"SQLite {sqlite3.sqlite_version}")
for match in ['"KX-2210"', '"kx-2210"', '"保証期間"', '"日当"', '"国内出張の日当"', '"出張手当"',
              '"KX-2210" OR "保証期間"', '"KX-2210" AND "保証期間"']:
    rows = conn.execute("SELECT rowid, bm25(docs) FROM docs WHERE docs MATCH ? ORDER BY bm25(docs)",
                        (match,)).fetchall()
    print(f"{match:28s} → " + (", ".join(f"文書{r} ({s:.3f})" for r, s in rows) or "該当なし"))
# 3 文字ずつの断片（trigram）がどう切られるかを、文字列の側で確かめる
word = "保証期間"
print(f"{word} の trigram: {[word[i:i + 3] for i in range(len(word) - 2)]}")
