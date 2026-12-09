"""第 5 章: 表（CSV）を「行のまま」と「列見出し付き」でテキストにして、埋め込みの類似度を比べる。

iKnow の xlsx / csv は各チャンクの先頭に列見出しの行を付ける（src/ingest/parsers/tabular.py）。
docx / pptx の表は「列見出し: 値」の形にする（src/ingest/parsers/docx.py）。
"""
import csv
import io
import os

import torch
from transformers import AutoModel, AutoTokenizer

MODEL = os.environ.get("MODEL_DIR", "cl-nagoya/ruri-v3-310m")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

CSV_TEXT = """品番,品名,単価,保証年数,在庫拠点
KX-2210,業務用プリンター,128000,3,東京
KX-2201,業務用プリンター（旧モデル）,98000,1,大阪
TN-55,交換用トナー,4800,0,東京
DR-10,ドラムユニット,15000,1,大阪
"""

QUESTIONS = [
    "交換用トナーの単価はいくら？",
    "業務用プリンター KX-2210 の保証は何年？",
    "大阪に在庫がある品目は？",
]

rows = list(csv.reader(io.StringIO(CSV_TEXT)))
header, body = rows[0], rows[1:]


def as_raw(body_rows: list[list[str]]) -> str:
    """(a) 列見出しなし。30 行ごとに分けた 2 つ目以降のチャンクはこうなる。"""
    return "\n".join(",".join(r) for r in body_rows)


def with_header_line(body_rows: list[list[str]]) -> str:
    """(b) 先頭に列見出しの行を付ける（iKnow の xlsx / csv の形）。"""
    lines = [" / ".join(header)] + [" / ".join(r) for r in body_rows]
    return "\n".join(lines)


def as_key_value(body_rows: list[list[str]]) -> str:
    """(c) 各セルに列見出しを付ける（iKnow の docx / pptx の表の形）。"""
    return "\n".join(" / ".join(f"{h}: {v}" for h, v in zip(header, r)) for r in body_rows)


tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL).to(DEVICE).eval()


def embed(texts: list[str], prefix: str) -> torch.Tensor:
    batch = tokenizer([prefix + t for t in texts], padding=True, truncation=True,
                      max_length=512, return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        hidden = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)  # mean pooling
    return torch.nn.functional.normalize(mean, dim=-1).cpu()


formats = {
    "(a) 行のまま": as_raw,
    "(b) 列見出しの行": with_header_line,
    "(c) 列見出し: 値": as_key_value,
}

print("=== 表全体を 1 チャンクにした場合 ===")
for name, render in formats.items():
    print(f"\n{name}:\n{render(body)}")

passages = embed([render(body) for render in formats.values()], "検索文書: ")
queries = embed(QUESTIONS, "検索クエリ: ")
print("\n質問とのコサイン類似度")
print(f"{'質問':<26}" + "".join(f"{name:>14}" for name in formats))
for question, q in zip(QUESTIONS, queries):
    sims = passages @ q
    print(f"{question:<26}" + "".join(f"{s:>14.3f}" for s in sims.tolist()))

print("\n=== 1 行を 1 チャンクにした場合（質問ごとに 4 行を類似度の順に並べる） ===")
for name, render in formats.items():
    row_vectors = embed([render([r]) for r in body], "検索文書: ")
    print(f"\n{name}  例: {render([body[2]])!r}")
    for question, q in zip(QUESTIONS, queries):
        sims = (row_vectors @ q).tolist()
        order = sorted(range(len(body)), key=lambda i: -sims[i])
        ranking = " > ".join(f"{body[i][0]}({sims[i]:.3f})" for i in order)
        print(f"  {question}: {ranking}")
