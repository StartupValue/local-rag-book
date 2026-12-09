"""第 13・14 章: 3 つの常駐モデル（埋め込み・再ランキング・LLM）を iKnow と同じ精度で読み込み、
使用メモリと、取り込みの 1 単位（埋め込み 32 件）・再ランキング 30 件にかかる時間を測る。

macOS（Apple Silicon）向け。埋め込み・再ランキングは torch の MPS（float16）、LLM は mlx-lm。
"""
import os
import time
from pathlib import Path

import mlx.core as mx
import torch
from mlx_lm import load
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

EMB = os.environ.get("EMB_DIR", "cl-nagoya/ruri-v3-310m")
RERANKER = os.environ.get("RERANKER_DIR", "hotchpotch/japanese-reranker-cross-encoder-large-v1")
LLM = os.environ.get("MODEL_DIR", "mlx-community/Qwen3-8B-4bit")
SAMPLES = Path(os.environ.get("SAMPLES_DIR", "samples"))
GB = 1024**3
DEVICE = "mps"


def mps_gb() -> float:
    torch.mps.synchronize()
    return torch.mps.current_allocated_memory() / GB


def texts_of_tokens(tokenizer, tokens: int, count: int) -> list[str]:
    """samples の全文をつなげ、およそ tokens トークンずつに切った文を count 個作る（長さをそろえて測るため）。"""
    corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted(SAMPLES.rglob("*")) if p.is_file())
    ids = tokenizer.encode(corpus, add_special_tokens=False)
    out = []
    start = 0
    while len(out) < count:
        piece = ids[start:start + tokens]
        if len(piece) < tokens:
            start = 0
            continue
        out.append(tokenizer.decode(piece))
        start += tokens // 2
    return out


def timed(fn, repeat: int = 3) -> list[float]:
    fn()  # 1 回目は準備（MPS のカーネルの用意）なので外す
    out = []
    for _ in range(repeat):
        started = time.perf_counter()
        fn()
        torch.mps.synchronize()
        out.append(time.perf_counter() - started)
    return out


def main() -> None:
    print(f"開始時: MPS {mps_gb():.2f} GB / MLX {mx.get_active_memory() / GB:.2f} GB")

    t0 = time.perf_counter()
    emb_tok = AutoTokenizer.from_pretrained(EMB)
    emb = AutoModel.from_pretrained(EMB, dtype=torch.float16).to(DEVICE).eval()
    print(f"\n[埋め込み] 読み込み {time.perf_counter() - t0:.1f} 秒 / MPS の使用量 {mps_gb():.2f} GB")
    before = mps_gb()

    t0 = time.perf_counter()
    rr_tok = AutoTokenizer.from_pretrained(RERANKER)
    rr = AutoModelForSequenceClassification.from_pretrained(RERANKER, dtype=torch.float16).to(DEVICE).eval()
    print(f"[再ランキング] 読み込み {time.perf_counter() - t0:.1f} 秒 / MPS の増分 {mps_gb() - before:.2f} GB")

    t0 = time.perf_counter()
    model, tokenizer = load(LLM)
    print(f"[LLM] 読み込み {time.perf_counter() - t0:.1f} 秒 / MLX の使用量 {mx.get_active_memory() / GB:.2f} GB")
    print(f"3 つの合計（読み込み直後）: {mps_gb() + mx.get_active_memory() / GB:.2f} GB")

    # 取り込みの 1 単位: 500 トークン前後のチャンク 32 件を埋め込む
    passages = ["検索文書: " + t for t in texts_of_tokens(emb_tok, 480, 32)]

    def embed_batch() -> None:
        inputs = emb_tok(passages, padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            hidden = emb(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            vectors = (hidden * mask).sum(1) / mask.sum(1)
            torch.nn.functional.normalize(vectors, dim=-1).cpu()

    lengths = [len(emb_tok.encode(p)) for p in passages]
    times = timed(embed_batch)
    print(f"\n埋め込み 32 件（各 {min(lengths)}〜{max(lengths)} トークン）: " + ", ".join(f"{t:.2f}" for t in times) + " 秒")
    print(f"埋め込みの後: MPS の使用量（ピークではなく現在値） {mps_gb():.2f} GB")

    # 質問 1 回ぶんの再ランキング: 30 件
    rr_passages = texts_of_tokens(rr_tok, 400, 30)
    question = "国内出張の日当はいくらですか？"

    def rerank() -> None:
        inputs = rr_tok([question] * 30, rr_passages, padding=True, truncation=True, max_length=512,
                        return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            torch.sigmoid(rr(**inputs).logits[:, 0]).float().cpu()

    times = timed(rerank)
    print(f"再ランキング 30 件（各 400 トークン前後）: " + ", ".join(f"{t:.2f}" for t in times) + " 秒")

    # 第 12 章で回答に混ざった「�」の正体を、トークン単位で確かめる
    text = "1 泊あたり 14,000 円"
    ids = tokenizer.encode(text)
    print(f"\n「{text}」のトークン: " + " | ".join(f"{i}:{tokenizer.decode([i])!r}" for i in ids))
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    from ch12_answer import SYSTEM_PROMPT, iknow_user_message, load_chunks, pick
    chunks = load_chunks()
    evidence = [pick(chunks, "出張旅費規程_2026.md", "宿泊費"), pick(chunks, "出張旅費規程_2025.md", "宿泊費"),
                pick(chunks, "出張旅費規程_2026.md", "日当")]
    q = "東京 23 区に 2 泊したときの宿泊費の上限は合計いくらですか？"
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": iknow_user_message(q, evidence)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    generated = [r.token for r in stream_generate(model, tokenizer, prompt, max_tokens=60,
                                                  sampler=make_sampler(temp=0.0))]
    print("生成したトークン: " + " | ".join(f"{i}:{tokenizer.decode([i])!r}" for i in generated[:30]))
    print("まとめて戻した文字列: " + repr(tokenizer.decode(generated)))


if __name__ == "__main__":
    main()
