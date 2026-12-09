"""第 9 章: ベクトル検索・全文検索（FTS5 trigram）・RRF の順位を並べて比べる。

第 4 章で作った samples/ を使う。iKnow と同じく、
- チャンクは Markdown の見出しごと（txt は空行で区切った段落ごと）
- 全文検索の対象と再ランキングの入力は「本文だけ」
- 埋め込みの入力は「ファイル名 › 見出しの階層」を本文の前に付けたもの
にしている。
"""
import os
import re
import sqlite3
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

EMBED_MODEL = os.environ.get("EMBED_MODEL_DIR", "cl-nagoya/ruri-v3-310m")
SAMPLES = Path(os.environ.get("SAMPLES_DIR", "samples"))
RRF_K = 60


@dataclass
class Chunk:
    chunk_id: int
    path: str  # samples/ からの相対パス
    headings: list[str] = field(default_factory=list)
    text: str = ""  # 本文だけ（見出しは含めない）

    def embedding_input(self) -> str:
        prefix = " › ".join([Path(self.path).name, *self.headings])
        return f"{prefix}\n{self.text}"

    def label(self) -> str:
        last = self.headings[-1] if self.headings else self.text.split("\n")[0][:12]
        return f"{Path(self.path).stem} › {last}"


def load_chunks(root: Path = SAMPLES) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(root.rglob("*")):
        if path.suffix not in (".md", ".txt"):
            continue
        rel = str(path.relative_to(root))
        stack: list[tuple[int, str]] = []
        body: list[str] = []

        def flush() -> None:
            text = "\n".join(line for line in body if line.strip()).strip()
            if text:
                chunks.append(Chunk(len(chunks), rel, [t for _, t in stack], text))
            body.clear()

        for line in path.read_text(encoding="utf-8").split("\n"):
            heading = re.match(r"^(#{1,6})\s+(.+)$", line) if path.suffix == ".md" else None
            if heading:
                flush()
                level = len(heading.group(1))
                stack = [(lv, t) for lv, t in stack if lv < level] + [(level, heading.group(2).strip())]
            elif path.suffix == ".txt" and not line.strip():
                flush()  # txt は空行で段落に分ける
            else:
                body.append(line)
        flush()
    return chunks


# ---- ベクトル検索 ----
class Embedder:
    def __init__(self, name: str = EMBED_MODEL):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()

    def embed(self, texts: list[str], is_query: bool) -> np.ndarray:
        prefix = "検索クエリ: " if is_query else "検索文書: "
        inputs = self.tokenizer([prefix + t for t in texts], padding=True, return_tensors="pt")
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        vectors = ((hidden * mask).sum(1) / mask.sum(1)).numpy()  # mean pooling
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)  # L2 正規化


def vector_search(embedder: Embedder, doc_vectors: np.ndarray, question: str, k: int) -> list[tuple[int, float]]:
    query = embedder.embed([question], is_query=True)[0]
    similarities = doc_vectors @ query  # 正規化済みなので内積 = コサイン類似度
    order = np.argsort(-similarities)[:k]
    return [(int(i), float(similarities[i])) for i in order]


# ---- 全文検索（FTS5 trigram） ----
SPLIT = re.compile(r"[\s\u3040-\u309f、。，．,!?！？「」『』（）()\[\]{}【】:：;；\"'・…~〜]+")  # \u3040-\u309f はひらがな


def extract_terms(question: str) -> list[str]:
    """空白・記号・ひらがなで区切り、3 文字以上の語だけを残す（iKnow と同じ考え方）。"""
    text = unicodedata.normalize("NFKC", question)
    terms: list[str] = []
    for raw in SPLIT.split(text):
        term = raw.strip("-_./#+%$")
        if len(term) >= 3 and term not in terms:
            terms.append(term)
    return terms


def build_fts(chunks: list[Chunk]) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(text, tokenize='trigram')")
    conn.executemany("INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)", [(c.chunk_id, c.text) for c in chunks])
    return conn


def fulltext_search(conn: sqlite3.Connection, question: str, k: int) -> list[tuple[int, float]]:
    terms = extract_terms(question)
    if not terms:
        return []  # 3 文字以上の語が無ければ全文検索をしない
    match = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)
    sql = "SELECT rowid, bm25(chunks_fts) AS score FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?"
    return [(int(r[0]), float(r[1])) for r in conn.execute(sql, (match, k))]


# ---- RRF ----
def rrf_fuse(ranked_lists: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """score = Σ 1/(k + rank)。同点は「どれかのリストでの最良の順位」→ 先に現れた順（iKnow と同じ）。"""
    scores: dict[int, float] = {}
    best_rank: dict[int, int] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            best_rank[chunk_id] = min(best_rank.get(chunk_id, rank), rank)
    # sorted は安定ソートなので、ここまで同じなら辞書に入った順（先に現れた順）になる
    return sorted(scores.items(), key=lambda item: (-item[1], best_rank[item[0]]))


class HybridSearcher:
    def __init__(self, chunks: list[Chunk], use_prefix: bool = True, embedder: Embedder | None = None):
        self.chunks = chunks
        self.embedder = embedder or Embedder()
        # use_prefix=False は「見出しの無い文書」を想定して、本文だけを埋め込む
        inputs = [c.embedding_input() if use_prefix else c.text for c in chunks]
        self.doc_vectors = self.embedder.embed(inputs, is_query=False)
        self.fts = build_fts(chunks)

    def search(self, question: str, k: int = 40) -> dict[str, list]:
        vec = vector_search(self.embedder, self.doc_vectors, question, k)
        fts = fulltext_search(self.fts, question, k)
        fused = rrf_fuse([[i for i, _ in vec], [i for i, _ in fts]])
        return {"vector": vec, "fulltext": fts, "fused": fused}


def show(searcher: HybridSearcher, question: str, top: int = 5) -> None:
    result = searcher.search(question)
    print(f"\n質問: {question}")
    print(f"全文検索の語: {extract_terms(question)}")
    vec_rank = {i: r for r, (i, _) in enumerate(result["vector"], start=1)}
    fts_rank = {i: r for r, (i, _) in enumerate(result["fulltext"], start=1)}
    for name, hits in result.items():
        print(f"  [{name}]")
        if not hits:
            print("    （該当なし）")
        for rank, (chunk_id, score) in enumerate(hits[:top], start=1):
            extra = ""
            if name == "fused":
                extra = f"  (ベクトル {vec_rank.get(chunk_id, '-')} 位 / 全文 {fts_rank.get(chunk_id, '-')} 位)"
            print(f"    {rank}. {score:7.4f}  {searcher.chunks[chunk_id].label()}{extra}")


if __name__ == "__main__":
    chunks = load_chunks()
    print(f"チャンク数: {len(chunks)}")
    searcher = HybridSearcher(chunks)
    for question in [
        "KX-2201 の保証期間は？",
        "KX-2210 の保証期間は？",
        "KX-2200 の保証期間は？",
        "TN-55 とは何ですか？",
        "出張手当はいくら？",
        "日当はいくら？",
        "パスワードの使い回しは許されますか？",
    ]:
        show(searcher, question)

    print("\n===== 見出しの接頭辞を付けずに、本文だけを埋め込んだ場合 =====")
    body_only = HybridSearcher(chunks, use_prefix=False, embedder=searcher.embedder)
    show(body_only, "KX-2210 の保証期間は？")
