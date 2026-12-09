"""第 4 章: 最小の RAG が LLM に渡す user の発言を表示する（LLM は読み込まない）。"""
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

EMBED_MODEL = os.environ.get("EMBED_DIR", "cl-nagoya/ruri-v3-310m")
SAMPLES = Path(os.environ.get("SAMPLES_DIR", "samples"))
src = Path(__file__).with_name("ch04_minimal_rag.py").read_text(encoding="utf-8")
# 分割・埋め込み・検索の部分だけを実行する（生成の段は読み込まない）
exec(src.split("# --- 4.")[0].split('from mlx_lm')[0] + src.split("from transformers import AutoModel, AutoTokenizer")[1].split("# --- 4.")[0])
question = "当社の国内出張の日当はいくらですか？"
hits = search(question)
context = "\n\n".join(f"[{n}] {c['source']}\n{c['text']}" for n, (_, c) in enumerate(hits, start=1))
print(f"## 資料\n\n{context}\n\n## 質問\n{question}")
