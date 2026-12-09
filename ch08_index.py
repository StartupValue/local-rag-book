"""第 8 章: SQLite の台帳（正）と LanceDB のベクトル表（従属）に samples/ を入れて検索する。

- 台帳: files・chunks・FTS5（trigram）・embedding_cache（iKnow の src/index/ledger.py を大幅に簡略化）
- ベクトル表: chunk_id と絞り込み用の列とベクトル（iKnow の src/index/vector_store.py を簡略化）
"""
import hashlib
import shutil
import sqlite3
import time
from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa

from common import QUERY_PREFIX, build_sections, embed, read_samples, with_prefix

WORK = Path("index_demo")
shutil.rmtree(WORK, ignore_errors=True)
WORK.mkdir()

# --- 1. 台帳（SQLite）を作る -------------------------------------------------
ledger = sqlite3.connect(WORK / "ledger.sqlite3")
ledger.executescript("""
CREATE TABLE files (file_id TEXT PRIMARY KEY, folder TEXT, path TEXT UNIQUE, mtime INTEGER);
CREATE TABLE chunks (id INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE, file_id TEXT, seq INTEGER,
                     locator TEXT, text TEXT, text_hash TEXT);
CREATE VIRTUAL TABLE chunks_fts USING fts5(text, content='chunks', content_rowid='id', tokenize='trigram');
CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TABLE embedding_cache (model_id TEXT, text_hash TEXT, vector BLOB, PRIMARY KEY (model_id, text_hash));
""")
MODEL_ID = "ruri-v3-310m"


def text_hash(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def embed_with_cache(inputs: list[str]) -> tuple[np.ndarray, int]:
    """キャッシュに無い入力だけを埋め込む。(ベクトル, モデルに送った件数) を返す。"""
    hashes = [text_hash(t) for t in inputs]
    cached = {h: np.frombuffer(v, dtype=np.float32) for h, v in ledger.execute(
        f"SELECT text_hash, vector FROM embedding_cache WHERE model_id = ? "
        f"AND text_hash IN ({','.join('?' * len(hashes))})", [MODEL_ID, *hashes])}
    missing = [(h, t) for h, t in zip(hashes, inputs) if h not in cached]
    if missing:
        fresh = embed([t for _, t in missing])
        for (h, _), v in zip(missing, fresh):
            ledger.execute("INSERT INTO embedding_cache VALUES (?, ?, ?)", (MODEL_ID, h, v.tobytes()))
            cached[h] = v
    return np.stack([cached[h] for h in hashes]), len(missing)


# 更新日（UNIX 秒）は架空の値。2025 年版だけ古くしておく
MTIMES = {"出張旅費規程_2025.md": 1743465600}  # 2025-04-01
DEFAULT_MTIME = 1775001600  # 2026-04-01
files = read_samples()
sections = build_sections(files)
folder_of = {p.name: p.parent.name for p in Path("samples").rglob("*.*")}

rows = []
for seq, chunk in enumerate(sections):
    file_id = text_hash(chunk["file"])[:8]
    ledger.execute("INSERT OR IGNORE INTO files VALUES (?, ?, ?, ?)",
                   (file_id, folder_of[chunk["file"]], chunk["file"], MTIMES.get(chunk["file"], DEFAULT_MTIME)))
    chunk_id = f"{file_id}:{seq:05d}"
    embedding_input = with_prefix(chunk)  # 埋め込むのは接頭辞付き、台帳の text は本文だけ
    ledger.execute("INSERT INTO chunks (chunk_id, file_id, seq, locator, text, text_hash) VALUES (?, ?, ?, ?, ?, ?)",
                   (chunk_id, file_id, seq, " › ".join(chunk["path"]), chunk["text"], text_hash(embedding_input)))
    rows.append((chunk_id, file_id, embedding_input))

started = time.perf_counter()
vectors, sent = embed_with_cache([r[2] for r in rows])
ledger.commit()
print(f"1 回目の取り込み: {len(rows)} チャンク、モデルに送った件数 {sent}、{time.perf_counter() - started:.2f} 秒")
started = time.perf_counter()
_, sent = embed_with_cache([r[2] for r in rows])
print(f"2 回目の取り込み: {len(rows)} チャンク、モデルに送った件数 {sent}、{time.perf_counter() - started:.2f} 秒")


# --- 2. ベクトル表（LanceDB）を台帳から作る -----------------------------------
def build_vector_table(db, name: str):
    """台帳の chunks と embedding_cache だけからベクトル表を作る（文書ファイルは読まない）。"""
    records = ledger.execute("""
        SELECT c.chunk_id, c.file_id, f.folder, f.mtime, e.vector
        FROM chunks c JOIN files f USING (file_id)
        JOIN embedding_cache e ON e.text_hash = c.text_hash AND e.model_id = ?
        ORDER BY c.seq""", [MODEL_ID]).fetchall()
    matrix = np.stack([np.frombuffer(r[4], dtype=np.float32) for r in records])
    table = pa.table({
        "chunk_id": [r[0] for r in records], "file_id": [r[1] for r in records],
        "folder": [r[2] for r in records], "mtime": pa.array([r[3] for r in records], type=pa.int64()),
        "vector": pa.FixedSizeListArray.from_arrays(pa.array(matrix.reshape(-1)), matrix.shape[1]),
    })
    return db.create_table(name, data=table, mode="overwrite")


db = lancedb.connect(str(WORK / "vectors.lance"))
table = build_vector_table(db, f"chunks__{MODEL_ID.replace('-', '_')}")
print(f"ベクトル表: {table.count_rows()} 行、列 {table.schema.names}")


def show(chunk_ids: list[str], scores: list[float], score_name: str) -> None:
    for chunk_id, score in zip(chunk_ids, scores):
        file_name, locator = ledger.execute(
            "SELECT f.path, c.locator FROM chunks c JOIN files f USING (file_id) WHERE chunk_id = ?",
            [chunk_id]).fetchone()
        print(f"  {score_name} {score:.4f}  {file_name} / {locator}")


# --- 3. LanceDB の検索と、numpy の全件の内積を比べる ------------------------
question = "出張でグリーン車に乗れるのはどんなとき？"
q = embed([question], QUERY_PREFIX)[0]
hits = table.search(q).distance_type("cosine").limit(5).select(["chunk_id", "_distance"]).to_arrow()
lance_ids = hits.column("chunk_id").to_pylist()
lance_dist = hits.column("_distance").to_pylist()
print(f"\n質問: {question}\nLanceDB（コサイン距離。小さいほど近い）")
show(lance_ids, lance_dist, "距離")

all_ids = [r[0] for r in rows]
sims = vectors @ q
top = np.argsort(-sims)[:5]
print("numpy の全件の内積（コサイン類似度。大きいほど近い）")
show([all_ids[i] for i in top], [float(sims[i]) for i in top], "類似度")
same = lance_ids == [all_ids[i] for i in top]
max_gap = max(abs((1 - d) - float(sims[all_ids.index(c)])) for c, d in zip(lance_ids, lance_dist))
print(f"順位が一致: {same}、1 − 距離 と 類似度 の差の最大: {max_gap:.2e}")

# --- 4. 事前フィルタ（絞り込んでから近い順に取る） -----------------------------
question = "出張の日当はいくら？"
q = embed([question], QUERY_PREFIX)[0]
print(f"\n質問: {question}")
for where in (None, f"mtime >= {DEFAULT_MTIME}", "folder = 'マニュアル'"):
    query = table.search(q).distance_type("cosine").limit(3).select(["chunk_id", "_distance"])
    if where:
        query = query.where(where, prefilter=True)
    result = query.to_arrow()
    print(f"条件: {where or 'なし'}")
    show(result.column("chunk_id").to_pylist(), result.column("_distance").to_pylist(), "距離")

# --- 5. 全文検索（FTS5 trigram）も同じ台帳で引ける ----------------------------
print("\n全文検索: 'KX-2201'")
for chunk_id, score in ledger.execute(
        "SELECT c.chunk_id, bm25(chunks_fts) FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
        "WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT 3", ['"KX-2201"']):
    show([chunk_id], [score], "bm25")

# --- 6. ベクトル表を消しても、台帳から作り直せる -------------------------------
db.drop_table(table.name)
started = time.perf_counter()
rebuilt = build_vector_table(db, table.name)
print(f"\nベクトル表を消して台帳から作り直し: {rebuilt.count_rows()} 行、"
      f"モデルの呼び出し 0 回、{(time.perf_counter() - started) * 1000:.0f} ms")
