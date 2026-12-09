"""第 6 章: 第 4 章の最小 RAG のチャンク（「## 見出し」＋本文）と、
iKnow 風のチャンク（「ファイル名 › 題名 › 見出し」＋本文）で、第 4 章の 2 つの質問の上位 5 件を比べる。
"""
from pathlib import Path

from common import QUERY_PREFIX, build_sections, embed, read_samples, with_prefix

SAMPLES = Path("samples")


def split_like_chapter4(path: Path) -> list[dict]:
    """第 4 章の split_document と同じ切り方（md は「## 」、txt は空行で切り、題名は捨てる）。"""
    text = path.read_text(encoding="utf-8")
    marker = "\n## " if path.suffix == ".md" else "\n\n"
    out = []
    for part in text.split(marker)[1:]:
        body = ("## " + part if marker == "\n## " else part).strip()
        out.append({"file": path.name, "text": body, "heading": body.splitlines()[0]})
    return out


minimal = [c for p in sorted(SAMPLES.rglob("*.*")) for c in split_like_chapter4(p)]
sections = build_sections(read_samples())
iknow = [{"file": c["file"], "text": with_prefix(c), "heading": c["path"][-1] if c["path"] else ""}
         for c in sections]

QUESTIONS = ["当社の国内出張の日当はいくらですか？", "第 3 条には何が書いてありますか？"]
queries = embed(QUESTIONS, QUERY_PREFIX)

for name, chunks in (("第 4 章の形（## 見出し＋本文）", minimal), ("iKnow の形（ファイル名 › 題名 › 見出し＋本文）", iknow)):
    vectors = embed([c["text"] for c in chunks])
    print(f"=== {name}: {len(chunks)} チャンク ===")
    for question, q in zip(QUESTIONS, queries):
        sims = vectors @ q
        print(f"質問: {question}")
        for i in sims.argsort()[::-1][:5]:
            print(f"  {sims[i]:.3f}  {chunks[i]['file']}  {chunks[i]['heading']}")
    print()
