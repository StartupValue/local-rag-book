"""第 6〜8 章の実験で共通に使う部品: samples/ を見出しの節に分ける・Ruri v3 で埋め込む。"""
import os
from functools import cache
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from ch05_parse import parse_markdown

# 手元にダウンロード済みのフォルダを使うときは MODEL_DIR で上書きする
MODEL = os.environ.get("MODEL_DIR", "cl-nagoya/ruri-v3-310m")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
QUERY_PREFIX = "検索クエリ: "
PASSAGE_PREFIX = "検索文書: "


def build_sections(files: list[tuple[str, str]]) -> list[dict]:
    """(ファイル名, 本文) の列を、見出しの階層が同じ段落ごとのチャンクにする（見出しの境界をまたがない）。"""
    chunks: list[dict] = []
    for name, text in files:
        if name.endswith(".md"):
            units = parse_markdown(text)
        else:  # txt は見出しらしい行が無いので、ファイル全体が見出し無しの 1 節
            units = [{"text": text.strip(), "locator": {"kind": "heading", "path": []}}]
        for unit in units:
            heading_path = unit["locator"]["path"]
            if chunks and chunks[-1]["file"] == name and chunks[-1]["path"] == heading_path:
                chunks[-1]["text"] += "\n" + unit["text"]
            else:
                chunks.append({"file": name, "path": heading_path, "text": unit["text"]})
    return chunks


def read_samples(root: str = "samples") -> list[tuple[str, str]]:
    return [(p.name, p.read_text(encoding="utf-8")) for p in sorted(Path(root).rglob("*.*"))]


def with_prefix(chunk: dict) -> str:
    """iKnow と同じ形: 「ファイル名 › 見出し › 見出し」の行を本文の前に付ける。"""
    return " › ".join([chunk["file"], *chunk["path"]]) + "\n" + chunk["text"]


def label(chunk: dict) -> str:
    return f"{chunk['file']} {chunk['path'][-1] if chunk['path'] else ''}".strip()


@cache
def _load() -> tuple:
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(DEVICE).eval()
    return tokenizer, model


def embed(texts: list[str], prefix: str = PASSAGE_PREFIX, batch_size: int = 32):
    """文の列を、L2 正規化した埋め込みベクトルの行列（numpy, 文の数 × 768）にする。"""
    tokenizer, model = _load()
    rows = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer([prefix + t for t in texts[start:start + batch_size]], padding=True,
                          truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)  # mean pooling
        rows.append(torch.nn.functional.normalize(mean, dim=-1).cpu())
    return torch.cat(rows).numpy()
