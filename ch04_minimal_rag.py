"""第 4 章: 最小の RAG。使い方: python ch04_minimal_rag.py "質問 1" "質問 2" ..."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from transformers import AutoModel, AutoTokenizer

# 手元にダウンロード済みのフォルダを使うときは環境変数で上書きする
EMBED_MODEL = os.environ.get("EMBED_DIR", "cl-nagoya/ruri-v3-310m")
LLM_MODEL = os.environ.get("MODEL_DIR", "mlx-community/Qwen3-8B-4bit")
SAMPLES = Path(os.environ.get("SAMPLES_DIR", "samples"))
TOP_K = 3

# --- 1. 文書を読み、見出し（## または空行）で分割する -------------------------
def split_document(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    marker = "\n## " if path.suffix == ".md" else "\n\n"
    chunks = []
    for part in text.split(marker)[1:]:  # 先頭は文書の題名だけなので捨てる
        body = ("## " + part if marker == "\n## " else part).strip()
        chunks.append({"source": str(path.relative_to(SAMPLES)), "text": body})
    return chunks


chunks = [c for p in sorted(SAMPLES.rglob("*")) if p.suffix in (".md", ".txt") for c in split_document(p)]

# --- 2. 埋め込み（文章 → ベクトル）-------------------------------------------
embed_tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
embed_model = AutoModel.from_pretrained(EMBED_MODEL).eval()


def embed(texts: list[str], prefix: str) -> np.ndarray:
    batch = embed_tokenizer([prefix + t for t in texts], padding=True, return_tensors="pt")
    with torch.no_grad():
        hidden = embed_model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1)
    vectors = (hidden * mask).sum(1) / mask.sum(1)  # mean pooling: 全トークンの平均
    vectors = torch.nn.functional.normalize(vectors, dim=-1)  # 長さ 1 にそろえる
    return vectors.numpy()


chunk_vectors = embed([c["text"] for c in chunks], prefix="検索文書: ")

# --- 3. 検索（コサイン類似度の上位 K 件）-------------------------------------
def search(question: str) -> list[tuple[float, dict]]:
    query_vector = embed([question], prefix="検索クエリ: ")[0]
    scores = chunk_vectors @ query_vector  # 長さ 1 同士なので内積 = コサイン類似度
    best = np.argsort(-scores)[:TOP_K]
    return [(float(scores[i]), chunks[i]) for i in best]


# --- 4. 生成（資料を添えて LLM に聞く）---------------------------------------
llm, llm_tokenizer = load(LLM_MODEL)
SYSTEM = "あなたは社内資料に基づいて答えるアシスタントです。与えられた資料だけを根拠に、簡潔に答えてください。"


def answer(question: str, hits: list[tuple[float, dict]]) -> str:
    context = "\n\n".join(f"[{n}] {c['source']}\n{c['text']}" for n, (_, c) in enumerate(hits, start=1))
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"## 資料\n\n{context}\n\n## 質問\n{question}"},
    ]
    prompt = llm_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return generate(llm, llm_tokenizer, prompt=prompt, max_tokens=300, sampler=make_sampler(temp=0.0))


print(f"チャンク数: {len(chunks)}")
for question in sys.argv[1:]:
    hits = search(question)
    print(f"\n質問: {question}")
    for score, chunk in hits:
        heading = chunk["text"].splitlines()[0]
        print(f"  {score:.3f}  {chunk['source']}  {heading}")
    print("回答: " + answer(question, hits).strip())
