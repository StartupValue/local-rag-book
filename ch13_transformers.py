"""第 13 章: Windows（CUDA / CPU）向けに、transformers で Qwen3 8B を逐次生成し、TTFT と速度を測る。

    python ch13_transformers.py

筆者の Mac では Qwen/Qwen3-8B（bf16 版、約 16 GB）をダウンロードしていないので、本番のモデルでは実行していない。
TINY=1 を付けると、同じコードを乱数の重みの小さな Qwen3 で動かし、API の使い方が正しいことだけを確かめる
（出力は意味の無い文字列になる）。
"""
import copy
import os
import threading
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, TextIteratorStreamer

MODEL = os.environ.get("MODEL_DIR", "Qwen/Qwen3-8B")
TOKENIZER = os.environ.get("TOKENIZER_DIR", MODEL)

if torch.cuda.is_available():
    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
else:
    device, dtype = "cpu", torch.float32  # CPU は 16 ビットの計算が遅いことが多いので float32（iKnow と同じ）

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
if os.environ.get("TINY"):
    from transformers import Qwen3Config

    config = Qwen3Config(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    model = AutoModelForCausalLM.from_config(config).to(device, dtype).eval()
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()

messages = [
    {"role": "system", "content": "与えられた資料だけを根拠に、簡潔に答えてください。"},
    {"role": "user", "content": "## 資料\n\n[1] 出張旅費規程_2026.md\n国内出張の日当は 1 日あたり 2,600 円（税込）とする。"
                                "\n\n## 質問\n国内出張の日当はいくらですか？"},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tokenizer(prompt, return_tensors="pt").to(device)


def stream(extra: dict) -> None:
    # generate() は終わるまで戻らないので別スレッドで回し、こちらで断片を受け取る
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    kwargs = {**inputs, "max_new_tokens": 100, "do_sample": False, "streamer": streamer, **extra}
    worker = threading.Thread(target=lambda: model.generate(**kwargs))
    started = time.perf_counter()
    worker.start()
    first, pieces = None, []
    for piece in streamer:
        if first is None and piece:
            first = time.perf_counter() - started
        pieces.append(piece)
    worker.join()
    total = time.perf_counter() - started
    n = len(tokenizer.encode("".join(pieces), add_special_tokens=False))
    print(f"TTFT {first:.2f} 秒 / {n} トークン / {n / max(total - first, 1e-9):.1f} トークン/秒")
    print("".join(pieces)[:80])


print(f"デバイス: {device}、精度: {dtype}、入力 {inputs['input_ids'].shape[1]} トークン")
stream({})

# システムプロンプト部分の KV を前計算し、質問ごとに複製して渡す（iKnow の Windows 版のプロンプトキャッシュ）
prefix = os.path.commonprefix([
    tokenizer.apply_chat_template([messages[0], {"role": "user", "content": p}], tokenize=False,
                                  add_generation_prompt=True, enable_thinking=False) for p in ("甲", "乙")])
prefix_ids = tokenizer(prefix, return_tensors="pt")["input_ids"].to(device)
prefix_cache = DynamicCache()
with torch.inference_mode():
    model(input_ids=prefix_ids, cache=prefix_cache, use_cache=True)
print(f"前置き {prefix_ids.shape[1]} トークンの KV を前計算（キャッシュの長さ {prefix_cache.get_seq_length()}）")
stream({"cache": copy.deepcopy(prefix_cache)})
