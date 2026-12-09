"""第 3 章: 「全部の文書をコンテキストに入れる」と、入力の長さで処理時間とメモリがどう変わるかを測る。

samples/ の文書を全部つないだものを基本に、出張旅費規程以外の文書を繰り返して長い入力を作る。
2026 年版の出張旅費規程は、入力のちょうど真ん中に 1 回だけ置く。
"""
import os
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

MODEL = os.environ.get("MODEL_DIR", "mlx-community/Qwen3-8B-4bit")
SAMPLES = Path(os.environ.get("SAMPLES_DIR", "samples"))
QUESTION = "国内出張の日帰りの日当はいくらですか？"
SYSTEM = "あなたは社内資料に基づいて答えるアシスタントです。与えられた資料だけを根拠に、簡潔に答えてください。"

model, tokenizer = load(MODEL)

docs = {p.relative_to(SAMPLES).as_posix(): p.read_text(encoding="utf-8") for p in sorted(SAMPLES.rglob("*")) if p.is_file()}
target = docs["規程/出張旅費規程_2026.md"]
fillers = [text for name, text in docs.items() if "出張旅費規程" not in name]
all_text = "\n\n".join(docs.values())
print(f"samples の全文書: {len(docs)} 本、{len(tokenizer.encode(all_text)):,} トークン")


def build_context(repeat: int) -> str:
    """出張旅費規程以外を repeat 回繰り返し、真ん中に 2026 年版を 1 回だけ置く。"""
    blocks = fillers * repeat
    middle = len(blocks) // 2
    return "\n\n".join(blocks[:middle] + [target] + blocks[middle:])


def run(context: str, max_tokens: int) -> None:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"## 資料\n\n{context}\n\n## 質問\n{QUESTION}"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    mx.reset_peak_memory()
    started = time.perf_counter()
    first_token_at = None
    text = ""
    for response in stream_generate(model, tokenizer, prompt, max_tokens=max_tokens, sampler=make_sampler(temp=0.0)):
        if first_token_at is None:
            first_token_at = time.perf_counter()  # 最初のトークンが出た時刻
        text += response.text
    total = time.perf_counter() - started
    print(
        f"入力 {response.prompt_tokens:>6,} トークン | 最初の文字まで {first_token_at - started:5.2f} 秒"
        f" | 全体 {total:5.2f} 秒 | ピークメモリ {mx.get_peak_memory() / 1e9:4.1f} GB"
    )
    print(f"  回答: {text.strip()}")


print("\n[2026 年版だけ]（RAG が正しい資料を見つけた場合に近い）")
run(target, max_tokens=100)
print("\n[samples の全文書 8 本]（2025 年版も含む）")
run(all_text, max_tokens=100)
for repeat in (4, 9, 18, 36):
    print(f"\n[2026 年版 + ほかの文書 {repeat} 回分]")
    run(build_context(repeat), max_tokens=100)
