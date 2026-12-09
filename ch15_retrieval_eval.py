"""第 15 章: 評価データで検索の精度（Recall@10・MRR）を測り、3 つの方式を比べる。

方式:
  vector  … ベクトル検索だけ（上位 10 件）
  hybrid  … ベクトル検索 40 件 + 全文検索（FTS5 trigram）40 件を RRF（k = 60）で統合
  rerank  … hybrid の上位 30 件を再ランキングモデルで並べ直す

使い方: python ch15_retrieval_eval.py [samples のフォルダ] [評価データ]
"""
import json
import os
import re
import sqlite3
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

EMBED_MODEL = os.environ.get("EMBED_MODEL_DIR", "cl-nagoya/ruri-v3-310m")
RERANK_MODEL = os.environ.get("RERANK_MODEL_DIR", "hotchpotch/japanese-reranker-cross-encoder-large-v1")
SAMPLES = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
GOLD = Path(sys.argv[2] if len(sys.argv) > 2 else "ch15_gold.jsonl")
OUT_JSON = Path(os.environ.get("OUT_JSON", "ch15_rankings.json"))
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

VECTOR_K, FULLTEXT_K, RRF_K, RERANK_K, RECALL_K = 40, 40, 60, 30, 10


# ---- 1. チャンク分割: Markdown は「## 見出し」ごと、txt はファイル全体を 1 チャンクにする ----
def load_chunks(root: Path) -> list[dict]:
    chunks = []
    for path in sorted(root.rglob("*")):
        if path.suffix not in (".md", ".txt"):
            continue
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".txt":
            chunks.append({"file": rel, "heading": "", "path": [], "text": text.strip()})
            continue
        title, heading, body = "", None, []
        for line in text.splitlines() + ["## (end)"]:
            if line.startswith("# "):
                title = line[2:].strip()
            elif line.startswith("## "):
                if heading is not None and "".join(body).strip():
                    chunks.append({"file": rel, "heading": heading, "path": [title, heading],
                                   "text": "\n".join(b for b in body if b.strip())})
                heading, body = line[3:].strip(), []
            else:
                body.append(line)
    for i, chunk in enumerate(chunks):
        chunk["id"] = i
        # 埋め込みの入力には「ファイル名 › 見出しの階層」を付ける（第 6 章）
        prefix = " › ".join([Path(chunk["file"]).name, *chunk["path"]])
        chunk["embed_input"] = f"{prefix}\n{chunk['text']}"
    return chunks


# ---- 2. ベクトル検索（Ruri v3: 接頭辞・mean pooling・L2 正規化） ----
class Embedder:
    def __init__(self, name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(DEVICE).eval()

    @torch.inference_mode()
    def embed(self, texts: list[str], prefix: str) -> np.ndarray:
        inputs = self.tokenizer([prefix + t for t in texts], padding=True, truncation=True,
                                max_length=512, return_tensors="pt").to(DEVICE)
        hidden = self.model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = ((hidden * mask).sum(1) / mask.sum(1)).float().cpu().numpy()
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)


# ---- 3. 全文検索（SQLite FTS5 trigram + BM25） ----
SPLIT = re.compile(r"[\s぀-ゟ、。，．,!?！？「」『』（）()\[\]{}【】:：;；\"'・…~〜]+")


def extract_terms(question: str) -> list[str]:
    """空白・記号・ひらがなで区切り、3 文字以上の語だけを残す（trigram は 3 文字未満に当たらない）。"""
    terms = []
    for raw in SPLIT.split(unicodedata.normalize("NFKC", question)):
        term = raw.strip("-_./#+%$")
        if len(term) >= 3 and term not in terms:
            terms.append(term)
    return terms


def build_fts(chunks: list[dict]) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(text, tokenize='trigram')")
    conn.executemany("INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)",
                     [(c["id"], c["text"]) for c in chunks])
    return conn


def fulltext_search(conn: sqlite3.Connection, question: str, k: int) -> list[int]:
    terms = extract_terms(question)
    if not terms:
        return []
    match = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)
    rows = conn.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? "
                        "ORDER BY bm25(chunks_fts) LIMIT ?", (match, k)).fetchall()
    return [row[0] for row in rows]


# ---- 4. RRF（順位だけで統合する） ----
def rrf(lists: list[list[int]], k: int = RRF_K) -> list[int]:
    scores: dict[int, float] = {}
    for ranked in lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda cid: -scores[cid])


# ---- 5. 再ランキング（クロスエンコーダ。点数は sigmoid で 0〜1） ----
class Reranker:
    def __init__(self, name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(DEVICE).eval()

    @torch.inference_mode()
    def score(self, query: str, passages: list[str]) -> list[float]:
        inputs = self.tokenizer([query] * len(passages), passages, padding=True, truncation=True,
                                max_length=512, return_tensors="pt").to(DEVICE)
        return torch.sigmoid(self.model(**inputs).logits[:, 0].float()).cpu().tolist()


# ---- 6. 指標 ----
def first_hit_rank(ranked: list[int], gold: set[int], k: int = RECALL_K) -> int | None:
    for rank, chunk_id in enumerate(ranked[:k], start=1):
        if chunk_id in gold:
            return rank
    return None


def summarize(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks)
    return {
        "Recall@10": sum(r is not None for r in ranks) / n,
        "MRR": sum(1 / r for r in ranks if r) / n,
        "Hit@1": sum(r == 1 for r in ranks) / n,
        "Hit@3": sum(r is not None and r <= 3 for r in ranks) / n,
    }


def main() -> None:
    chunks = load_chunks(SAMPLES)
    questions = [json.loads(line) for line in GOLD.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"チャンク {len(chunks)} 件 / 質問 {len(questions)} 問（答えの無い問 "
          f"{sum(not q['evidence'] for q in questions)} 問） / device={DEVICE}")

    embedder = Embedder(EMBED_MODEL)
    reranker = Reranker(RERANK_MODEL)
    doc_vectors = embedder.embed([c["embed_input"] for c in chunks], "検索文書: ")
    fts = build_fts(chunks)

    results, ranks = [], {"vector": [], "hybrid": [], "rerank": []}
    for q in questions:
        # 正解の根拠（ファイル＋見出し）を、それに当たるチャンクの ID の集合に展開する
        gold = {c["id"] for c in chunks for ev in q["evidence"]
                if c["file"] == ev["file"] and c["heading"] == ev["heading"]}
        t0 = time.perf_counter()
        query_vector = embedder.embed([q["question"]], "検索クエリ: ")[0]
        vector_ranked = [int(i) for i in np.argsort(-(doc_vectors @ query_vector))[:VECTOR_K]]
        fulltext_ranked = fulltext_search(fts, q["question"], FULLTEXT_K)
        fused = rrf([vector_ranked, fulltext_ranked])
        t1 = time.perf_counter()
        targets = fused[:RERANK_K]
        scores = reranker.score(q["question"], [chunks[cid]["text"] for cid in targets])
        order = sorted(range(len(targets)), key=lambda i: -scores[i])
        reranked = [targets[i] for i in order]
        rerank_scores = [scores[i] for i in order]
        t2 = time.perf_counter()

        row = {"id": q["id"], "question": q["question"], "gold": sorted(gold),
               "terms": extract_terms(q["question"]),
               "vector": vector_ranked[:RECALL_K], "fulltext": fulltext_ranked[:RECALL_K],
               "hybrid": fused[:RECALL_K], "rerank": reranked[:RECALL_K],
               "rerank_scores": [round(s, 4) for s in rerank_scores[:RECALL_K]],
               "search_ms": round((t1 - t0) * 1000, 1), "rerank_ms": round((t2 - t1) * 1000, 1)}
        results.append(row)
        if gold:
            for mode in ranks:
                ranks[mode].append(first_hit_rank(row[mode], gold))

    print()
    print("問   | vector | hybrid | rerank | 最高点 | 質問")
    for row in results:
        gold = set(row["gold"])
        cells = [str(first_hit_rank(row[m], gold) or "-") if gold else "(無)" for m in ("vector", "hybrid", "rerank")]
        print(f"{row['id']}  | {cells[0]:>6} | {cells[1]:>6} | {cells[2]:>6} | {row['rerank_scores'][0]:.3f}  | {row['question']}")

    print()
    print("方式     Recall@10   MRR    Hit@1  Hit@3")
    for mode, values in ranks.items():
        s = summarize(values)
        print(f"{mode:<8} {s['Recall@10']:>8.3f} {s['MRR']:>7.3f} {s['Hit@1']:>6.3f} {s['Hit@3']:>6.3f}")

    search = sorted(r["search_ms"] for r in results)
    rerank = sorted(r["rerank_ms"] for r in results)
    print()
    print(f"検索（埋め込み＋全文＋RRF）の中央値 {search[len(search) // 2]:.1f} ms / "
          f"再ランキングの中央値 {rerank[len(rerank) // 2]:.1f} ms")
    OUT_JSON.write_text(json.dumps({"chunks": [{k: c[k] for k in ("id", "file", "heading")} for c in chunks],
                                    "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
